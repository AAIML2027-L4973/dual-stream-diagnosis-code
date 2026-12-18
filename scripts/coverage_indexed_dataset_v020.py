"""Accepted new-protocol (v020) source train/validation loader over audited recipes.

Differences from the v011 prototype, all bound to user records:
- the three documented Phase23 failures (v017 exceptions) are the ONLY permitted
  unusable primary rows: training omits them, validation keeps them as explicit
  preprocessing_failed plans with null predictions (never dropped or fabricated);
- production access requires reports/audit/new_protocol_acceptance_v020.json with
  every gate true and every bound file unchanged;
- exact crops are served from a condition-scoped, prewarmed, hash-verified
  shared-memory pool (/dev/shm/original_recipe_v020_*), released after use.
Test partitions are never loadable here.
"""
from collections import OrderedDict
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import shutil
import tempfile

import numpy as np
import pyarrow.parquet as pq

from scripts.phase_common import ROOT, atomic_write_json, sha256_file, utc_now
from scripts.coverage_indexed_dataset_v011 import IndexedRecipeClips, POPULATION
from scripts.coverage_recipe_memory_cache_v006 import verify_pixels
from scripts.coverage_frame_recipe_v008 import regenerate
from swinfusionpp.data.augmentation import TrainingRandAugment
from swinfusionpp.data.evaluation_anchors import anchor_starts
from swinfusionpp.training.source_data import CONDITIONS
from swinfusionpp.evaluation.video_aggregation import EvaluationRun, VideoPlan, Anchor

ACCEPTANCE = ROOT/'reports/audit/new_protocol_acceptance_v020.json'
EXCEPTIONS = ROOT/'configs/experiments/phase23_preprocessing_exceptions_v017.json'
READINESS = ROOT/'artifacts/preprocessing/phase23_42_remediation_v015/videos.json'
POOL_PREFIX = 'original_recipe_v020_'
POOL_STATUS = 'READY_NEW_PROTOCOL_V020'
GATES = ('full_manifest_coverage_accepted', 'quality_accepted', 'evaluation_protocol_accepted', 'budget_preflight_accepted')
# Frozen evidence-policy reason codes for the documented v017 exception reasons.
REASON_MAP = {'insufficient_valid_clips_after_frozen_recovery_tiers': 'insufficient_valid_clips',
              'native_source_has_one_frame': 'insufficient_valid_frames'}


def documented_exceptions(condition, partition):
    """Return {file_id: frozen reason code} for v017 exceptions in this scope."""
    record = json.loads(EXCEPTIONS.read_text())
    if record['status'] != 'USER_AUTHORIZED_PREPROCESSING_FAILURE_DISPOSITION_ONLY' or record['drop_from_manifest_or_coverage_denominator']:
        raise ValueError('documented_exception_authority_invalid')
    return {row['file_id']: REASON_MAP[row['reason_code']] for row in record['known_primary_exceptions']
            if row['condition'] == condition and row['partition'] == partition}


def authorize_v020(condition, partition, acceptance):
    if condition not in CONDITIONS or partition not in ('train', 'validation'):
        raise ValueError('source_train_validation_only')
    if not acceptance or acceptance.get('status') != 'ACCEPTED_FOR_NEW_PROTOCOL_V020':
        raise ValueError('explicit_v020_acceptance_required')
    if not all(acceptance.get(k) is True for k in GATES):
        raise ValueError('all_v020_acceptance_gates_required')
    for name, digest in acceptance['bindings'].items():
        if sha256_file(ROOT/name) != digest:
            raise ValueError('v020_acceptance_binding_changed:'+name)


def require_owned_pool(directory):
    directory = Path(directory)
    if directory.is_symlink() or directory.resolve().parent != Path('/dev/shm') or not directory.name.startswith(POOL_PREFIX):
        raise ValueError('owned_v020_shared_memory_pool_required')
    return directory


def _warm(item):
    recipe_path, expected, directory = item
    if sha256_file(ROOT/recipe_path) != expected:
        raise ValueError('recipe_changed')
    pixels = regenerate(json.loads((ROOT/recipe_path).read_text()))
    path = require_owned_pool(directory)/(expected+'.npy')
    with path.open('xb') as out:
        np.save(out, pixels, allow_pickle=False)
    path.chmod(0o444)
    return expected, dict(name=path.name, bytes=path.stat().st_size, sha256=sha256_file(path), frames=len(pixels))


def build_pool(condition, journal, workers=12):
    """Prewarm exact crops for one condition's primary train+validation rows."""
    recipes = {}
    for partition in ('train', 'validation'):
        for video in AcceptedRecipeClips.catalog_rows(condition, partition).values():
            if video['candidate_ready']:
                recipes[video['records']['recipe']['sha256']] = video['records']['recipe']
    required = sum(len(json.loads((ROOT/p['path']).read_text())['frames'])*224*224*3+1024 for p in recipes.values())
    if shutil.disk_usage('/dev/shm').free < required+1_000_000_000:
        raise RuntimeError('shared_memory_headroom_required:%d' % required)
    directory = Path(tempfile.mkdtemp(prefix=POOL_PREFIX+CONDITIONS[condition]+'_', dir='/dev/shm'))
    atomic_write_json(journal, dict(at=utc_now(), directory=str(directory), state='PREWARMING', condition=condition,
                                    expected_recipes=len(recipes), required_bytes=required))
    entries = {}
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context('spawn')) as pool:
        jobs = [pool.submit(_warm, (p['path'], p['sha256'], str(directory))) for p in recipes.values()]
        for future in as_completed(jobs):
            key, entry = future.result()
            entries[key] = entry
    manifest = directory/'pool.json'
    atomic_write_json(manifest, dict(status=POOL_STATUS, condition=condition, entries=entries, at=utc_now()))
    digest = sha256_file(manifest)
    atomic_write_json(journal, dict(at=utc_now(), directory=str(directory), state='READY', condition=condition,
                                    manifest=str(manifest), manifest_sha256=digest, entries=len(entries), required_bytes=required))
    return str(manifest), digest


def release_pool(manifest_path, manifest_sha256):
    manifest_path = Path(manifest_path)
    directory = require_owned_pool(manifest_path.parent)
    if sha256_file(manifest_path) != manifest_sha256:
        raise ValueError('refuse_cleanup_changed_pool_manifest')
    entries = json.loads(manifest_path.read_text())['entries']
    if {p.name for p in directory.iterdir()} != {e['name'] for e in entries.values()}|{'pool.json'}:
        raise ValueError('refuse_cleanup_unexpected_pool_members')
    for entry in entries.values():
        (directory/entry['name']).unlink()
    manifest_path.unlink()
    directory.rmdir()


class SharedPoolV020:
    """Read-only access to one prewarmed pool; verifies bytes on every read."""
    def __init__(self, manifest_path, expected_sha256):
        self.path = Path(manifest_path)
        self.directory = require_owned_pool(self.path.parent)
        if self.path.name != 'pool.json' or sha256_file(self.path) != expected_sha256:
            raise ValueError('shared_pool_manifest_changed')
        self.manifest = json.loads(self.path.read_text())
        if self.manifest['status'] != POOL_STATUS:
            raise ValueError('shared_pool_not_ready')
        self.entries = self.manifest['entries']

    def get(self, recipe_path, *, expected_sha256):
        if sha256_file(Path(recipe_path)) != expected_sha256:
            raise ValueError('immutable_recipe_changed')
        entry = self.entries.get(expected_sha256)
        if entry is None:
            raise ValueError('recipe_not_in_bound_shared_pool')
        path = self.directory/entry['name']
        if path.name != expected_sha256+'.npy' or path.is_symlink():
            raise ValueError('shared_pixel_path_not_owned')
        pixels = np.load(path, mmap_mode='r', allow_pickle=False)
        verify_pixels(pixels, json.loads(Path(recipe_path).read_text()))
        return pixels


class AcceptedRecipeClips(IndexedRecipeClips):
    """Production v020 loader; reuses the v011 clip/record access unchanged."""

    @staticmethod
    def catalog_rows(condition, partition):
        catalog_condition = CONDITIONS[condition]
        videos = json.loads((POPULATION/'videos.json').read_text())
        return {v['file_id']: v for v in videos if v['condition'] == catalog_condition
                and v['partition'] == partition and v['primary_include']}

    def __init__(self, condition, partition, *, pool_manifest, pool_sha256, augmentation=False):
        acceptance = json.loads(ACCEPTANCE.read_text()) if ACCEPTANCE.exists() else None
        authorize_v020(condition, partition, acceptance)
        if augmentation and partition != 'train':
            raise ValueError('training_augmentation_only')
        self.condition = CONDITIONS[condition]
        self.partition = partition
        self.mode = 'accepted_production_v020'
        self.cache_bytes = 0
        self._cache = None
        self._pid = None
        self._metadata = OrderedDict()
        self.pool_path = str(pool_manifest)
        self.pool_sha256 = pool_sha256
        self.augment = TrainingRandAugment(partition='train') if augmentation else None
        context_path = POPULATION/'context.json'
        context = json.loads(context_path.read_text())
        if sha256_file(context_path) != acceptance['catalog_context_sha256']:
            raise ValueError('accepted_catalog_changed')
        for filename, proof in context['files'].items():
            if sha256_file(POPULATION/filename) != proof['sha256']:
                raise ValueError('catalog_file_changed')
        self.context = context
        self.record_base = ROOT/'artifacts/preprocessing/coverage_measurement_v008'
        rows = self.catalog_rows(condition, partition)
        exceptions = documented_exceptions(self.condition, partition)
        readiness = {v['file_id']: v for v in json.loads(READINESS.read_text())}
        split_path = ROOT/f'splits/{self.condition}/split_manifest_v001.parquet'
        split_hash = sha256_file(split_path)
        freeze = json.loads((ROOT/'reports/audit/coverage_measurement_freeze_v008.json').read_text())
        if split_hash != freeze['denominator']['split_sha256'][str(split_path.relative_to(ROOT))]:
            raise ValueError('accepted_split_changed')
        if context['measurement_context_sha256'] != freeze['context_sha256']:
            raise ValueError('accepted_measurement_context_changed')
        split_partition = 'val' if partition == 'validation' else 'train'
        splits = {r['file_id']: r for r in pq.read_table(split_path).to_pylist()
                  if r['partition'] == split_partition and r['primary_include']}
        if set(rows) != set(splits):
            raise ValueError('catalog_split_membership_mismatch')
        failed = {f for f, v in rows.items() if not v['candidate_ready']}
        if failed != set(exceptions):
            raise ValueError('undocumented_or_missing_preprocessing_failure')
        for video_id, v in rows.items():
            if v['label'] != splits[video_id]['label'] or v['dependency_cluster'] != splits[video_id]['dependency_cluster']:
                raise ValueError('catalog_label_or_sampling_group_changed')
            merged = readiness[video_id]
            if merged['candidate_ready'] != v['candidate_ready']:
                raise ValueError('v015_readiness_disagrees_with_catalog')
            if v['candidate_ready']:
                if merged['records']['recipe']['sha256'] != v['records']['recipe']['sha256']:
                    raise ValueError('v015_recipe_disagrees_with_catalog')
                for kind, proof in v['records'].items():
                    if (ROOT/proof['path']).resolve() != (self.record_base/'records'/video_id/(kind+'.json')).resolve():
                        raise ValueError('catalog_record_path_mismatch')
        self.failures = {f: dict(reason_code=exceptions[f], label=rows[f]['label'], source_group=rows[f]['source_group'])
                         for f in sorted(failed)}
        self.videos = {f: v for f, v in rows.items() if v['candidate_ready']}
        clip_path = POPULATION/(self.condition+'__'+partition+'__primary.parquet')
        self.clips = pq.read_table(clip_path).to_pylist()
        self.by_id = {}
        for index, clip in enumerate(self.clips):
            v = self.videos.get(clip['video_id'])
            if v is None or (clip['condition'], clip['partition'], clip['label'], clip['dependency_cluster']) != (self.condition, partition, v['label'], v['dependency_cluster']):
                raise ValueError('compact_clip_manifest_mismatch')
            if clip['clip_id'] in self.by_id:
                raise ValueError('duplicate_compact_clip_id')
            if clip['clip_offset'] < 0 or clip['clip_id'] != context['measurement_context_sha256']+':'+clip['video_id']+':'+str(clip['start_index']):
                raise ValueError('compact_clip_identity_changed')
            self.by_id[clip['clip_id']] = index
        if {c['video_id'] for c in self.clips} != set(self.videos):
            raise ValueError('compact_clip_video_missing')
        pool = SharedPoolV020(self.pool_path, self.pool_sha256)
        if pool.manifest['condition'] != condition or not {v['records']['recipe']['sha256'] for v in self.videos.values()} <= set(pool.entries):
            raise ValueError('shared_pool_membership_mismatch')
        self.binding = dict(scope=self.mode, condition=self.condition, partition=partition, split_sha256=split_hash,
                            contract_sha256=context['measurement_context_sha256'], clip_manifest_sha256=sha256_file(clip_path),
                            anchor_manifest_sha256=sha256_file(POPULATION/'videos.json'),
                            catalog_context_sha256=sha256_file(context_path), acceptance_sha256=sha256_file(ACCEPTANCE),
                            exceptions_sha256=sha256_file(EXCEPTIONS), documented_failures=sorted(failed))
        self.anchor_decision = hashlib.sha256(json.dumps(dict(k_eval=7, rule='evenly_spaced_valid_starts_round',
            code_sha256=sha256_file(ROOT/'src/swinfusionpp/data/evaluation_anchors.py')), sort_keys=True).encode()).hexdigest()

    def cache(self):
        if self._cache is None or self._pid != os.getpid():
            self._cache = SharedPoolV020(self.pool_path, self.pool_sha256)
            self._pid = os.getpid()
            self._metadata = OrderedDict()
        return self._cache

    def validation_plans(self, model, checkpoint_sha256, seed):
        if self.partition != 'validation' or self.mode != 'accepted_production_v020':
            raise ValueError('accepted_source_validation_only')
        starts = {}
        for clip in self.clips:
            starts.setdefault(clip['video_id'], {})[clip['start_index']] = clip['clip_id']
        run = EvaluationRun(model, checkpoint_sha256, seed, self.condition, 'validation', self.binding['split_sha256'],
                            self.binding['anchor_manifest_sha256'], self.binding['contract_sha256'], self.anchor_decision)
        plans = []
        indices = []
        for video_id in sorted(set(self.videos)|set(self.failures)):
            if video_id in self.failures:
                failure = self.failures[video_id]
                plans.append(VideoPlan(self.condition, video_id, failure['label'], failure['source_group'],
                                       'preprocessing_failed', failure['reason_code'], ()))
                continue
            v = self.videos[video_id]
            expected = list(anchor_starts(sorted(starts[video_id]), 7))
            if v['anchor_starts'] != expected:
                raise ValueError('locked_validation_anchor_changed')
            anchors = tuple(Anchor(i, start, starts[video_id][start]) for i, start in enumerate(expected))
            plans.append(VideoPlan(self.condition, video_id, v['label'], v['source_group'], 'analyzed', None, anchors))
            indices.extend(self.by_id[a.clip_id] for a in anchors)
        return run, tuple(plans), indices
