"""Held-out (test / frozen-transfer) evaluation on the v020 protocol.

Order enforced per checkpoint: (1) its source-validation operating point is frozen,
(2) deterministic inference on the target test partition writes SEALED clip logits
with no labels in the inference process, (3) a separate metric step joins labels,
aggregates the frozen mean-of-seven clip logits per video, applies the SOURCE
operating point unchanged and computes the video-level metric set. Transfer uses the
source checkpoint/operating point with no target adaptation. Every manifest video
keeps one outcome row. Protocol: configs/experiments/evaluation_protocol_v020.json.
"""
from collections import OrderedDict
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from torch.utils.data import DataLoader
import yaml

from scripts.phase_common import ROOT, atomic_write_json, atomic_write_parquet, sha256_file, utc_now
from scripts.phase_freeze_io import immutable_json
from scripts.coverage_indexed_dataset_v011 import IndexedRecipeClips, POPULATION
from scripts.coverage_indexed_dataset_v020 import SharedPoolV020, require_owned_pool, _warm, POOL_PREFIX, POOL_STATUS
from scripts.operating_points_v020 import load_frozen
from swinfusionpp.data.evaluation_anchors import anchor_starts
from swinfusionpp.training.engine import build_model
from swinfusionpp.training.source_data import CONDITIONS, worker_init
from swinfusionpp.models.checkpoints import normalize_rgb
from swinfusionpp.training.durability import CONFIG, upload_verified

PROTOCOL = ROOT/'configs/experiments/evaluation_protocol_v020.json'
RAW = ROOT/'results/raw_predictions_v020'
METRICS = ROOT/'results/metrics_v020'
POOLS = ROOT/'logs/evaluation_v020/pools'


def test_rows(condition):
    """Primary test manifest rows for a condition (catalog v010 records == v015)."""
    videos = json.loads((POPULATION/'videos.json').read_text())
    rows = {v['file_id']: v for v in videos if v['condition'] == CONDITIONS[condition] and v['partition'] == 'test' and v['primary_include']}
    if not rows or not all(v['candidate_ready'] for v in rows.values()):
        raise ValueError('all_primary_test_rows_ready_required')
    return rows


def build_test_pool(condition):
    from concurrent.futures import ProcessPoolExecutor, as_completed
    import multiprocessing
    journal = POOLS/f'{condition}.json'
    journal.parent.mkdir(parents=True, exist_ok=True)
    if journal.exists():
        record = json.loads(journal.read_text())
        if record['state'] == 'READY' and Path(record['manifest']).exists():
            SharedPoolV020(record['manifest'], record['manifest_sha256'])
            return record['manifest'], record['manifest_sha256']
    recipes = {v['records']['recipe']['sha256']: v['records']['recipe'] for v in test_rows(condition).values()}
    directory = Path(tempfile.mkdtemp(prefix=POOL_PREFIX+'test_'+CONDITIONS[condition]+'_', dir='/dev/shm'))
    atomic_write_json(journal, dict(at=utc_now(), directory=str(directory), state='PREWARMING', condition=condition))
    entries = {}
    with ProcessPoolExecutor(max_workers=12, mp_context=multiprocessing.get_context('spawn')) as pool:
        for future in as_completed([pool.submit(_warm, (p['path'], p['sha256'], str(directory))) for p in recipes.values()]):
            key, entry = future.result()
            entries[key] = entry
    manifest = directory/'pool.json'
    atomic_write_json(manifest, dict(status=POOL_STATUS, condition=condition, partition='test', entries=entries, at=utc_now()))
    digest = sha256_file(manifest)
    atomic_write_json(journal, dict(at=utc_now(), directory=str(directory), state='READY', condition=condition,
                                    manifest=str(manifest), manifest_sha256=digest))
    return str(manifest), digest


def release_test_pool(condition):
    from scripts.coverage_indexed_dataset_v020 import release_pool
    journal = POOLS/f'{condition}.json'
    if journal.exists():
        record = json.loads(journal.read_text())
        if record['state'] == 'READY' and Path(record['manifest']).exists():
            release_pool(record['manifest'], record['manifest_sha256'])
            atomic_write_json(journal, dict(record, state='RELEASED', released_at=utc_now()))


class HeldoutRecipeClips(IndexedRecipeClips):
    """Anchor clips of one condition's primary TEST partition; no training access."""

    def __init__(self, condition, *, pool_manifest, pool_sha256):
        protocol = json.loads(PROTOCOL.read_text())
        if protocol['status'] != 'FROZEN_BY_USER_DECISION':
            raise ValueError('frozen_evaluation_protocol_required')
        self.condition = CONDITIONS[condition]
        self.partition = 'test'
        self.mode = 'heldout_evaluation_v020'
        self.augment = None
        self.cache_bytes = 0
        self._cache = None
        self._pid = None
        self._metadata = OrderedDict()
        self.pool_path, self.pool_sha256 = str(pool_manifest), pool_sha256
        self.record_base = ROOT/'artifacts/preprocessing/coverage_measurement_v008'
        context_path = POPULATION/'context.json'
        context = json.loads(context_path.read_text())
        for filename, proof in context['files'].items():
            if sha256_file(POPULATION/filename) != proof['sha256']:
                raise ValueError('catalog_file_changed')
        self.videos = test_rows(condition)
        split_path = ROOT/f'splits/{self.condition}/split_manifest_v001.parquet'
        splits = {r['file_id']: r for r in pq.read_table(split_path).to_pylist() if r['partition'] == 'test' and r['primary_include']}
        if set(splits) != set(self.videos):
            raise ValueError('test_split_membership_mismatch')
        clip_path = POPULATION/(self.condition+'__test__primary.parquet')
        self.clips = pq.read_table(clip_path).to_pylist()
        self.by_id = {c['clip_id']: i for i, c in enumerate(self.clips)}
        if len(self.by_id) != len(self.clips) or {c['video_id'] for c in self.clips} != set(self.videos):
            raise ValueError('test_clip_manifest_mismatch')
        pool = SharedPoolV020(self.pool_path, self.pool_sha256)
        if not {v['records']['recipe']['sha256'] for v in self.videos.values()} <= set(pool.entries):
            raise ValueError('test_pool_membership_mismatch')
        self.binding = dict(scope=self.mode, condition=self.condition, partition='test', split_sha256=sha256_file(split_path),
                            clip_manifest_sha256=sha256_file(clip_path), anchor_manifest_sha256=sha256_file(POPULATION/'videos.json'),
                            contract_sha256=context['measurement_context_sha256'])

    def cache(self):
        if self._cache is None or self._pid != os.getpid():
            self._cache = SharedPoolV020(self.pool_path, self.pool_sha256)
            self._pid = os.getpid()
            self._metadata = OrderedDict()
        return self._cache

    def anchor_plan(self):
        """Seven locked anchors per video; returns {video_id: [clip indices]} with NO labels."""
        starts = {}
        for index, clip in enumerate(self.clips):
            starts.setdefault(clip['video_id'], {})[clip['start_index']] = index
        plan = {}
        for video_id, v in sorted(self.videos.items()):
            expected = list(anchor_starts(sorted(starts[video_id]), 7))
            if v['anchor_starts'] != expected:
                raise ValueError('locked_test_anchor_changed')
            plan[video_id] = [starts[video_id][s] for s in expected]
        return plan


def restore_checkpoint(result, run_id):
    """Local best checkpoint, or an independently restored B2 copy verified by SHA256."""
    best = result['best']
    local = ROOT/best['checkpoint']
    if local.exists() and sha256_file(local) == best['checkpoint_sha256']:
        return local, None
    remote = f'REMOTE:BUCKET/training_runs/{run_id}/{best["checkpoint"]}'
    temporary = Path(tempfile.mkdtemp(prefix='heldout_ckpt_', dir=ROOT/'artifacts/reproducibility'))
    target = temporary/Path(best['checkpoint']).name
    subprocess.run(['rclone', '--config', str(CONFIG), 'copyto', remote, str(target)], check=True, capture_output=True, text=True)
    if sha256_file(target) != best['checkpoint_sha256']:
        raise ValueError('restored_checkpoint_hash_mismatch')
    return target, temporary


def seal_inference(run_dir, target_condition, pool):
    """Deterministic inference; writes sealed clip logits without any labels."""
    result = json.loads((run_dir/'result.json').read_text())
    config = json.loads((run_dir/'config.json').read_text())
    direction = f'{config["condition"]}_to_{target_condition}'
    out = RAW/direction/f'{config["run_id"]}.clip_logits.parquet'
    receipt = out.with_suffix('.sealed.json')
    if receipt.exists():
        return json.loads(receipt.read_text())
    dataset = HeldoutRecipeClips(target_condition, pool_manifest=pool[0], pool_sha256=pool[1])
    plan = dataset.anchor_plan()
    indices = [i for v in plan.values() for i in v]
    checkpoint, temporary = restore_checkpoint(result, config['run_id'])
    policy = yaml.safe_load((ROOT/'configs/training/resource_policy.yaml').read_text())
    torch.set_num_threads(policy['cpu_threads'])
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    payload = torch.load(checkpoint, map_location='cpu', weights_only=True)
    if payload['bindings'] != result['bindings']:
        raise ValueError('checkpoint_binding_mismatch')
    model = build_model(config['model'])
    model.load_state_dict(payload['model'], strict=True)
    del payload
    model.cuda().eval()
    loader = DataLoader(dataset, batch_size=policy['models'][config['model']]['microbatch'], sampler=indices, num_workers=8,
                        pin_memory=True, prefetch_factor=2, worker_init_fn=worker_init, multiprocessing_context='spawn')
    rows = []
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
        for batch in loader:
            x = normalize_rgb(batch['rgb'].cuda(non_blocking=True))
            logits = model(x).float().cpu().flatten().tolist()
            flipped = model(torch.flip(x, dims=[-1])).float().cpu().flatten().tolist()  # pre-declared flip TTA (A-13)
            for clip_id, video_id, logit, flip in zip(batch['clip_id'], batch['video_id'], logits, flipped):
                if not (math.isfinite(logit) and math.isfinite(flip)):
                    raise FloatingPointError('nonfinite_test_logit')
                rows.append(dict(clip_id=clip_id, video_id=video_id, clip_logit=float(logit), clip_logit_flip=float(flip)))
    del model, loader
    torch.cuda.empty_cache()
    if temporary is not None:
        checkpoint.unlink()
        temporary.rmdir()
    if len(rows) != len(indices):
        raise RuntimeError('incomplete_test_inference')
    atomic_write_parquet(out, pa.Table.from_pylist(rows))
    sealed = dict(at=utc_now(), run_id=config['run_id'], source_condition=config['condition'], target_condition=target_condition,
                  checkpoint_sha256=result['best']['checkpoint_sha256'], clip_logits=str(out.relative_to(ROOT)),
                  clip_logits_sha256=sha256_file(out), target_binding=dataset.binding, videos=len(plan), clips=len(rows),
                  labels_in_inference_process=False, optimizer_or_adaptation=False)
    immutable_json(receipt, sealed)
    upload_verified(out, config['run_id'])
    upload_verified(receipt, config['run_id'])
    return sealed


def video_metrics(labels, logits, threshold):
    from sklearn.metrics import roc_auc_score, average_precision_score
    y = np.asarray(labels, dtype=np.int64)
    z = np.asarray(logits, dtype=np.float64)
    p = z >= threshold
    tp, tn = int((p & (y == 1)).sum()), int((~p & (y == 0)).sum())
    fp, fn = int((p & (y == 0)).sum()), int((~p & (y == 1)).sum())
    div = lambda a, b: a/b if b else float('nan')
    precision, recall = div(tp, tp+fp), div(tp, tp+fn)
    return dict(roc_auc=float(roc_auc_score(y, z)), pr_auc=float(average_precision_score(y, z)), accuracy=div(tp+tn, len(y)),
                precision=precision, recall=recall, specificity=div(tn, tn+fp),
                f1=div(2*precision*recall, precision+recall) if precision == precision and recall == recall else float('nan'),
                fpr=div(fp, fp+tn), fnr=div(fn, fn+tp), tp=tp, tn=tn, fp=fp, fn=fn, analyzed_videos=len(y))


def score(sealed, tta=False):
    """Metric step: join labels to sealed logits; apply the source operating point.
    tta=True uses mean(plain, flip) clip logits with the TTA operating point fitted on
    source validation TTA logits (pre-declared, A-13)."""
    points = load_frozen()
    point = points[sealed['run_id']+('__tta' if tta else '')]
    if point['checkpoint_sha256'] != sealed['checkpoint_sha256']:
        raise ValueError('operating_point_checkpoint_mismatch')
    path = ROOT/sealed['clip_logits']
    if sha256_file(path) != sealed['clip_logits_sha256']:
        raise ValueError('sealed_logits_changed')
    clips = pq.read_table(path).to_pylist()
    by_video = {}
    for clip in clips:
        value = (clip['clip_logit']+clip['clip_logit_flip'])/2 if tta else clip['clip_logit']
        by_video.setdefault(clip['video_id'], []).append(value)
    rows = test_rows(sealed['target_condition'])
    split = {r['file_id']: r for r in pq.read_table(ROOT/f'splits/{CONDITIONS[sealed["target_condition"]]}/split_manifest_v001.parquet').to_pylist()}
    predictions = []
    for video_id, v in sorted(rows.items()):
        logits = by_video.get(video_id, [])
        if len(logits) != 7:
            raise ValueError('seven_clip_logits_required:'+video_id)
        logit = float(np.mean(logits))
        predictions.append(dict(video_id=video_id, label=int(v['label']), video_logit=logit, analysis_status='analyzed',
                                predicted_class=int(logit >= point['threshold_logit']),
                                calibrated_probability=1/(1+math.exp(-logit/point['temperature'])) if point['temperature'] else None,
                                model_score_uncalibrated=1/(1+math.exp(-logit)),
                                dependency_cluster=v['dependency_cluster'], source_group=v['source_group'],
                                global_cluster=split[video_id]['global_cross_dataset_dependency_cluster']))
    metrics = video_metrics([p['label'] for p in predictions], [p['video_logit'] for p in predictions], point['threshold_logit'])
    metrics.update(n_manifest_videos=len(rows), n_analyzed=len(predictions), n_preprocessing_failed=0, coverage=1.0,
                   preprocessing_failure_rate=0.0, threshold_origin=point['operating_point_id'], variant='tta_flip' if tta else 'plain',
                   threshold_logit=point['threshold_logit'], calibration_temperature=point['temperature'])
    return predictions, metrics


def validation_tta_logits(run_dir, pool):
    """Source-VALIDATION flip-TTA video logits for one run (for the TTA operating point)."""
    from scripts.coverage_indexed_dataset_v020 import AcceptedRecipeClips
    result = json.loads((run_dir/'result.json').read_text())
    config = json.loads((run_dir/'config.json').read_text())
    out = RAW/'validation_tta'/f'{config["run_id"]}.parquet'
    if out.exists():
        return pq.read_table(out).to_pylist()
    dataset = AcceptedRecipeClips(config['condition'], 'validation', pool_manifest=pool[0], pool_sha256=pool[1])
    _, plans, indices = dataset.validation_plans(config['model'], result['best']['checkpoint_sha256'], config['seed'])
    checkpoint, temporary = restore_checkpoint(result, config['run_id'])
    policy = yaml.safe_load((ROOT/'configs/training/resource_policy.yaml').read_text())
    torch.use_deterministic_algorithms(True)
    payload = torch.load(checkpoint, map_location='cpu', weights_only=True)
    model = build_model(config['model'])
    model.load_state_dict(payload['model'], strict=True)
    del payload
    model.cuda().eval()
    loader = DataLoader(dataset, batch_size=policy['models'][config['model']]['microbatch'], sampler=indices, num_workers=8,
                        pin_memory=True, prefetch_factor=2, worker_init_fn=worker_init, multiprocessing_context='spawn')
    by_video = {}
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
        for batch in loader:
            x = normalize_rgb(batch['rgb'].cuda(non_blocking=True))
            a = model(x).float().cpu().flatten().tolist()
            b = model(torch.flip(x, dims=[-1])).float().cpu().flatten().tolist()
            for video_id, plain, flip in zip(batch['video_id'], a, b):
                by_video.setdefault(video_id, []).append((plain+flip)/2)
    del model, loader
    torch.cuda.empty_cache()
    if temporary is not None:
        checkpoint.unlink()
        temporary.rmdir()
    rows = []
    for plan in plans:
        if plan.analysis_status == 'analyzed':
            if len(by_video[plan.video_id]) != 7:
                raise ValueError('seven_validation_tta_logits_required')
            rows.append(dict(video_id=plan.video_id, label=plan.label, analysis_status='analyzed', video_logit=float(np.mean(by_video[plan.video_id])),
                             run=dict(partition='validation', condition=dataset.condition, checkpoint_sha256=result['best']['checkpoint_sha256'])))
        else:
            rows.append(dict(video_id=plan.video_id, label=plan.label, analysis_status=plan.analysis_status, video_logit=None,
                             run=dict(partition='validation', condition=dataset.condition, checkpoint_sha256=result['best']['checkpoint_sha256'])))
    atomic_write_parquet(out, pa.Table.from_pylist(rows))
    return rows
