"""Immutable, content-addressed RGB cache with explicit per-video provenance."""
from __future__ import annotations

from dataclasses import asdict, fields
from pathlib import Path
import contextlib
import fcntl
import hashlib
import json
import os
import shutil
import subprocess
import resource
import tempfile
import time

import cv2
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
import yaml

from .alignment import align_face, AlignmentError
from .bounded_decoder import BoundedTimestampDecoder
from .clips import FrameSlot, TrackedFrame, construct_clip, valid_clip_starts
from .decoder import probe_video, requested_timestamps, sha256_file
from .evaluation_anchors import video_anchor_rows
from .evidence_policy import MODEL_OUTPUT_FIELDS, REASON_CODES, primary_reason
from .face_detection import UniversalMTCNNDetector
from .identity_tracking import FaceCandidate, FaceNetEmbedder, track_sequence


ROOT = Path(__file__).resolve().parents[3]
CONDITIONS = ('ffpp_deepfakes_hq', 'ffpp_deepfakes_lq', 'celeb_df_v2', 'deeperforensics_1_0')
POLICIES = ('frame_sampling_v001.yaml', 'face_detection_universal_v001.yaml',
            'low_light_universal_v001.yaml', 'alignment_universal_v001.yaml',
            'identity_tracking_universal_v001.yaml', 'evidence_policy_universal_v001.yaml',
            'clip_construction_v001.yaml', 'evaluation_anchors_v001.yaml')


def canonical_bytes(value):
    return (json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False) + '\n').encode()


def digest(value):
    return hashlib.sha256(canonical_bytes(value)).hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix='.' + path.name, suffix='.partial', dir=path.parent)
    try:
        with os.fdopen(fd, 'wb') as out:
            out.write(canonical_bytes(value)); out.flush(); os.fsync(out.fileno())
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def load_rows():
    hashes = {r['file_id']: r['sha256'] for r in pq.read_table(ROOT/'manifests/video_integrity_v001.parquet').to_pylist()}
    rows = []
    for condition in CONDITIONS:
        for row in pq.read_table(ROOT/f'splits/{condition}/split_manifest_v001.parquet').to_pylist():
            row['source_sha256'] = hashes[row['file_id']]
            row['partition'] = {'val': 'validation'}.get(row['partition'], row['partition'])
            rows.append(row)
    ids = [r['file_id'] for r in rows]
    manifest = pq.read_table(ROOT/'manifests/video_manifest_v001.parquet', columns=['file_id'])['file_id'].to_pylist()
    if len(ids) != len(set(ids)) or set(ids) != set(manifest):
        raise RuntimeError('split_manifest_coverage_mismatch')
    return sorted(rows, key=lambda r: (CONDITIONS.index(r['dataset_condition']),
                  ('train', 'validation', 'test').index(r['partition']), r['file_id']))


def make_contract(software_commit):
    import facenet_pytorch
    import importlib.metadata
    weights = Path(facenet_pytorch.__file__).parent/'data'
    paths = [ROOT/'configs/data'/name for name in POLICIES]
    paths += [ROOT/f'splits/{c}/split_manifest_v001.parquet' for c in CONDITIONS]
    paths += [ROOT/'manifests/video_manifest_v001.parquet', ROOT/'manifests/video_integrity_v001.parquet',
              ROOT/'scripts/phase23_materialize.py']
    code = sorted((ROOT/'src/swinfusionpp/data').glob('*.py'))
    contract = dict(schema_version=1, cache_version='v001', software_commit=software_commit,
        input_hashes={str(p.relative_to(ROOT)): sha256_file(p) for p in paths},
        code_hashes={str(p.relative_to(ROOT)): sha256_file(p) for p in code},
        weight_hashes={p.name: sha256_file(p) for p in sorted(weights.glob('*.pt'))},
        embedding_sha256=sha256_file(ROOT/'artifacts/pretrained/torch/checkpoints/20180402-114759-vggface2.pt'),
        versions={name: importlib.metadata.version(name) for name in ('torch','torchvision','facenet-pytorch','av','numpy','opencv-python-headless')},
        representation='one selected neutral RGB uint8 N2242243 array per source content; clip references; no normalization or augmentation',
        precision='float32; TF32 disabled; deterministic CUDA; one-image detector; embedding microbatch 16',
        compute=dict(device_type='cuda',gpu_name=torch.cuda.get_device_name(0),
            compute_capability=list(torch.cuda.get_device_capability(0)),
            torch_cuda_version=torch.version.cuda,cudnn_version=torch.backends.cudnn.version(),
            driver_version=subprocess.check_output(['nvidia-smi','--query-gpu=driver_version',
                '--format=csv,noheader'],text=True).splitlines()[0]),
        frame_rate_fps=2.0, clip_length=16, minimum_valid_frames=14,
        maximum_consecutive_gaps=2, minimum_training_clips=2, k_eval=7,
        crop_margin=0.35, detector_confidence=0.98, detector_minimum_side=96.0)
    # Fail closed if historical policy content changes outside this implementation.
    frame = yaml.safe_load((ROOT/'configs/data/frame_sampling_v001.yaml').read_text())
    light = yaml.safe_load((ROOT/'configs/data/low_light_universal_v001.yaml').read_text())
    if frame['selected_target_rate_fps'] != 2.0 or light['enabled']:
        raise RuntimeError('sampling_contract_changed')
    expected_policies = {
        'alignment_universal_v001.yaml': {'crop_margin_fraction': 0.35},
        'identity_tracking_universal_v001.yaml': {'embedding_cosine_distance_max_inclusive': 0.35,
            'spatial_center_distance_max_inclusive': 0.50, 'initialization_confidence_min_inclusive': 0.98,
            'ambiguity_cost_delta_inclusive': 0.05, 'maximum_consecutive_gaps': 2},
        'evidence_policy_universal_v001.yaml': {'clip_length_frames':16,
            'minimum_valid_frames_per_clip_inclusive':14, 'minimum_valid_clips_per_video_inclusive':2,
            'maximum_consecutive_track_gaps':2},
        'clip_construction_v001.yaml': {'clip_length_frames':16,'minimum_valid_frames':14,
            'maximum_consecutive_gaps':2, 'valid_clip_start_stride_frames':{'pilot':8,'materialization':1}},
    }
    for name, expected in expected_policies.items():
        policy = yaml.safe_load((ROOT/'configs/data'/name).read_text())
        if any(policy.get(k) != v for k,v in expected.items()):
            raise RuntimeError('unsupported_policy_change:'+name)
    detector = yaml.safe_load((ROOT/'configs/data/face_detection_universal_v001.yaml').read_text())
    if (detector['universal_post_detection_rule']['confidence_threshold_inclusive'] != 0.98 or
            detector['universal_post_detection_rule']['minimum_box_side_px_inclusive'] != 96.0):
        raise RuntimeError('unsupported_detector_policy_change')
    decision = json.loads((ROOT/'artifacts/temporal_anchors/keval_decision_v001.json').read_text())
    if decision['selected_k_eval'] != 7:
        raise RuntimeError('unsupported_anchor_policy_change')
    contract['low_light_policy'] = light
    contract['contract_sha256'] = digest(contract)
    return contract


def cache_key(source_sha256, contract):
    return digest({'source_sha256': source_sha256, 'contract_sha256': contract['contract_sha256']})


class CacheIntegrityError(RuntimeError):
    pass


def verify_entry(directory, key, contract_sha256):
    directory = Path(directory)
    try:
        marker = json.loads((directory/'complete.json').read_text())
        if marker['key'] != key or marker['contract_sha256'] != contract_sha256:
            raise CacheIntegrityError('cache_binding_mismatch')
        expected_names = {'frames.npy', 'embeddings.npy', 'audit.json'}
        if set(marker['files']) != expected_names:
            raise CacheIntegrityError('cache_file_set_mismatch')
        for name, expected in marker['files'].items():
            if sha256_file(directory/name) != expected:
                raise CacheIntegrityError('cache_checksum_mismatch:' + name)
        return json.loads((directory/'audit.json').read_text())
    except (OSError, ValueError, KeyError) as exc:
        raise CacheIntegrityError(str(exc)) from exc


def check_capacity(root, minimum_free_gib=50):
    if shutil.disk_usage(root).free < minimum_free_gib * 1024**3:
        raise RuntimeError('storage_safety_floor_reached')


class Materializer:
    def __init__(self, contract, cache_root, device='cpu'):
        self.contract = contract
        self.cache_root = Path(cache_root).resolve()
        for name in ('FaceForensics++','Celeb-DF-v2','DeeperForensics-1.0'):
            if self.cache_root.is_relative_to((ROOT/name).resolve()):
                raise ValueError('cache_inside_protected_source_root')
        self.cache_root.mkdir(parents=True, exist_ok=True)
        self.device = device
        if not str(device).startswith('cuda'):
            raise ValueError('frozen_materialization_requires_validated_cuda_environment')
        if torch.cuda.get_device_name(device) != contract['compute']['gpu_name']:
            raise ValueError('gpu_differs_from_frozen_cache_contract')
        torch.set_num_threads(2); cv2.setNumThreads(1)
        torch.manual_seed(20260905)
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        self.detector = UniversalMTCNNDetector(confidence_threshold=0.98,
                                              minimum_box_side_px=96.0, device=device)
        self.embedder = FaceNetEmbedder(ROOT/'artifacts/pretrained/torch/checkpoints/20180402-114759-vggface2.pt', device=device)
        self.decoder = BoundedTimestampDecoder()

    def process(self, row):
        start_time = time.monotonic()
        if hasattr(self, 'device'):
            torch.cuda.reset_peak_memory_stats(self.device)
        check_capacity(self.cache_root)
        key = cache_key(row['source_sha256'], self.contract)
        destination = self.cache_root/key[:2]/key
        destination.parent.mkdir(parents=True, exist_ok=True)
        lock_root = self.cache_root/'locks'; lock_root.mkdir(exist_ok=True)
        with (lock_root/(key + '.lock')).open('a') as lock:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
            source = ROOT/row['relative_path']
            before = source.stat()
            if before.st_size != row['size_bytes']:
                raise RuntimeError('source_size_mismatch:' + row['relative_path'])
            if destination.exists():
                # Also rehash the physical alias, not only the cached original.
                if sha256_file(source) != row['source_sha256']:
                    raise RuntimeError('source_hash_mismatch:' + row['relative_path'])
                try:
                    audit = verify_entry(destination, key, self.contract['contract_sha256'])
                    return self._summary(row, key, audit, True, start_time)
                except CacheIntegrityError:
                    quarantine = self.cache_root/'quarantine'; quarantine.mkdir(exist_ok=True)
                    destination.rename(quarantine/(key + '-' + str(time.time_ns())))
            audit, images, embeddings = self._compute(row)
            after = source.stat()
            if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
                raise RuntimeError('source_changed_during_materialization')
            temporary = Path(tempfile.mkdtemp(prefix='.' + key + '-', suffix='.partial', dir=destination.parent))
            try:
                for name, array in [('frames.npy', images), ('embeddings.npy', embeddings)]:
                    with (temporary/name).open('wb') as out:
                        np.save(out, array, allow_pickle=False); out.flush(); os.fsync(out.fileno())
                atomic_json(temporary/'audit.json', audit)
                atomic_json(temporary/'complete.json', dict(key=key, contract_sha256=self.contract['contract_sha256'],
                            source_sha256=row['source_sha256'],
                            files={name: sha256_file(temporary/name) for name in ('frames.npy','embeddings.npy','audit.json')}))
                os.rename(temporary, destination)
                fd = os.open(destination.parent, os.O_RDONLY)
                try: os.fsync(fd)
                finally: os.close(fd)
            finally:
                if temporary.exists(): shutil.rmtree(temporary)
            return self._summary(row, key, audit, False, start_time)

    def _compute(self, row):
        source = ROOT/row['relative_path']
        metadata = probe_video(source)
        if metadata.input_sha256 != row['source_sha256']:
            raise RuntimeError('source_hash_mismatch:' + row['relative_path'])
        timestamps = requested_timestamps(float(row['duration_seconds']), 2.0)
        decoded = self.decoder.decode_many(source, timestamps)
        if any(f.input_sha256 != row['source_sha256'] for f in decoded):
            raise RuntimeError('source_changed_during_decode')
        candidate_frames = [[] for _ in timestamps]
        candidates = []; crops = []; layout = []; detection_audit = []; alignment_audit = []
        for index, frame in enumerate(decoded):
            if frame.status != 'ok':
                detection_audit.append(None); continue
            rgb = frame.rgb
            rotation = metadata.rotation_degrees
            if rotation:
                rgb = np.ascontiguousarray(np.rot90(rgb, k=-(rotation // 90)))
            detection = self.detector.detect(rgb, frame_id=str(index))
            if detection.status == 'detector_error':
                # Runtime/backend errors must halt for correction, not silently
                # turn infrastructure failures into dataset coverage failures.
                raise RuntimeError('detector_backend_error:' + str(detection.error))
            detection_audit.append(detection.to_dict())
            for candidate in detection.candidates:
                if not candidate.accepted: continue
                try:
                    crop, align = align_face(rgb, candidate.landmarks_xy, crop_margin_fraction=0.35)
                except AlignmentError as exc:
                    alignment_audit.append(dict(frame=index, candidate=candidate.candidate_index, error=str(exc)))
                    continue
                crops.append(crop); layout.append((index, candidate)); alignment_audit.append(dict(frame=index,
                    candidate=candidate.candidate_index, audit=align.to_dict()))
            frame.rgb = None
        embedding_batches = [self.embedder.embed(crops[i:i+16]) for i in range(0, len(crops), 16)]
        embeddings = np.concatenate(embedding_batches) if embedding_batches else np.empty((0,512), np.float32)
        crop_by_id = {}
        for embedding, crop, (index, candidate) in zip(embeddings, crops, layout):
            identifier = f'f{index:04d}c{candidate.candidate_index}'
            candidate_frames[index].append(FaceCandidate(identifier, candidate.box_xyxy, candidate.score,
                                                         tuple(map(float, embedding))))
            crop_by_id[identifier] = crop
        decisions = track_sequence(timestamps, candidate_frames, embedding_distance_max=0.35,
            spatial_distance_max=0.50, initialization_confidence_min=0.98,
            ambiguity_cost_delta=0.05, maximum_consecutive_gaps=2)
        valid_indices = [i for i,d in enumerate(decisions) if d.status in ('initialized','associated')]
        selected = [crop_by_id[decisions[i].selected_candidate_id] for i in valid_indices]
        images = np.stack(selected) if selected else np.empty((0,224,224,3), np.uint8)
        slots = [FrameSlot(t, object() if i in valid_indices else None) for i,t in enumerate(timestamps)]
        starts = valid_clip_starts(slots, stride=1, minimum_valid_frames=14, maximum_consecutive_gaps=2)
        reasons = []
        if metadata.status != 'ok': reasons.append('metadata_error')
        if any(f.status in ('decode_failed','metadata_error') for f in decoded): reasons.append('decode_failed')
        if not valid_indices:
            if any(d and d['status']=='low_detection_confidence' for d in detection_audit): reasons.append('low_detection_confidence')
            elif not any(candidate_frames): reasons.append('no_face')
        if any(d.ambiguity for d in decisions): reasons.append('multiple_face_ambiguity')
        if any(d.status=='terminated' for d in decisions): reasons.append('identity_track_failed')
        audit = dict(schema_version=1, source_sha256=row['source_sha256'], rotation_degrees=metadata.rotation_degrees,
            timestamps_seconds=timestamps, decoded=[{f.name:getattr(d,f.name) for f in fields(d)
                        if f.name not in ('rgb','input_path')} for d in decoded],
            detections=detection_audit, alignments=alignment_audit,
            embedding_layout=[dict(frame=i, candidate=c.candidate_index) for i,c in layout],
            tracking=[d.to_dict() for d in decisions], selected_frame_indices=valid_indices,
            valid_clip_starts=list(starts), observed_reasons=sorted(set(reasons)),
            decoded_count=sum(d.status=='ok' for d in decoded), accepted_faces=len(crops),
            valid_track_frames=len(valid_indices), valid_clips=len(starts),
            frame_pixel_sha256=[hashlib.sha256(x.tobytes()).hexdigest() for x in images],
            frame_representation='RGB uint8 224x224; no model normalization; no augmentation')
        return audit, images, embeddings

    def _summary(self, row, key, audit, hit, start):
        return dict(file_id=row['file_id'], cache_key=key, cache_hit=hit,
                    requested_frames=len(audit['timestamps_seconds']), decoded_frames=audit['decoded_count'],
                    accepted_faces=audit['accepted_faces'], valid_track_frames=audit['valid_track_frames'],
                    valid_clips=audit['valid_clips'], seconds=time.monotonic()-start,
                    peak_host_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
                    peak_gpu_bytes=torch.cuda.max_memory_allocated(self.device) if hasattr(self,'device') else None,
                    cache_bytes=sum(p.stat().st_size for p in (self.cache_root/key[:2]/key).iterdir() if p.is_file()))


def row_artifacts(row, key, audit, contract):
    """Attach split/class semantics only in indexes; shared pixel cache is neutral."""
    selected = {frame_index:i for i,frame_index in enumerate(audit['selected_frame_indices'])}
    slots = []
    for index,t in enumerate(audit['timestamps_seconds']):
        frame = None
        if index in selected:
            frame = TrackedFrame(row['dataset_condition'], row['partition'], row['label_name'],
                row['source_group'], row['identity_group'] or '', row['file_id'], row['derivative_group'],
                'track-0001', audit['decoded'][index]['returned_timestamp_seconds'], f'{key}:{selected[index]}')
        slots.append(FrameSlot(t,frame))
    starts = audit['valid_clip_starts']
    minimum = 2 if row['partition']=='train' else contract['k_eval']
    reason = None
    if len(starts) < minimum:
        observed = audit['observed_reasons']
        reason = primary_reason(observed) if observed else ('insufficient_valid_frames' if not starts else 'insufficient_valid_clips')
    outcome = {k:row[k] for k in ('file_id','dataset_condition','partition','label','label_name','source_group',
                'identity_group','derivative_group','perturbation','experiment_role','primary_include','relative_path','source_sha256')}
    outcome.update(cache_key=key, contract_sha256=contract['contract_sha256'],
        analysis_status='preprocessing_failed' if reason else 'analyzed', reason_code=reason,
        requested_frames=len(slots), decoded_frames=audit['decoded_count'], accepted_faces=audit['accepted_faces'],
        valid_track_frames=audit['valid_track_frames'], valid_clip_count=len(starts))
    outcome.update({k:None for k in MODEL_OUTPUT_FIELDS})
    clips = []
    if reason is None:
        for start in starts:
            clip = construct_clip(slots[start:start+16], start_index=start).to_dict()
            clip.update(cache_key=key, contract_sha256=contract['contract_sha256'], experiment_role=row['experiment_role'],
                        primary_include=row['primary_include'])
            clips.append(clip)
    anchors = []
    if row['partition'] in ('validation','test'):
        decision = json.loads((ROOT/'artifacts/temporal_anchors/keval_decision_v001.json').read_text())
        anchors = video_anchor_rows(video_id=row['file_id'], partition=row['partition'], valid_starts=starts,
            k_eval=contract['k_eval'], decision_sha256=decision['decision_sha256'])
        for anchor in anchors:
            anchor.update(dataset_condition=row['dataset_condition'], cache_key=key,
                          contract_sha256=contract['contract_sha256'], experiment_role=row['experiment_role'])
    return outcome, clips, anchors
