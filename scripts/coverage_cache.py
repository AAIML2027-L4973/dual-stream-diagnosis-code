"""Verify and persist candidate ORIGINAL RGB clips without changing v002 data."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
import numpy as np
from scripts.phase_common import ROOT,atomic_write_json,sha256_file
from swinfusionpp.data.clips import FrameSlot,TrackedFrame,construct_clip,valid_clip_starts
from swinfusionpp.data.evaluation_anchors import anchor_starts


def require_allowed_partition(row):
    if row['partition']=='train':return
    if row['partition'] not in ('validation','test'):raise ValueError('unknown_preprocessing_partition')
    receipt=ROOT/'reports/audit/coverage_policy_freeze_v003.json'
    if not receipt.exists():raise ValueError('evaluation_preprocessing_requires_policy_freeze')
    frozen=json.loads(receipt.read_text())
    if frozen.get('status')!='FROZEN' or not frozen.get('development_acceptance_passed'):
        raise ValueError('evaluation_preprocessing_policy_not_accepted')
    if not frozen.get('scientific_code_sha256'):raise ValueError('frozen_scientific_code_bindings_missing')
    for path,digest in frozen['scientific_code_sha256'].items():
        if sha256_file(ROOT/path)!=digest:raise ValueError('frozen_preprocessing_code_changed')


def prepare_payload(row,payload,*,policy_sha256,tier):
    pixels=np.asarray(payload['frames']);indices=payload['selected_frame_indices'];decoded=payload['decoded']
    report=payload['report'];selected=report['tracking']['selected']
    if pixels.dtype!=np.uint8 or pixels.ndim!=4 or pixels.shape[1:]!=(224,224,3):
        raise ValueError('original_RGB_uint8_N2242243_required')
    if len(indices)!=len(pixels) or len(indices)!=len(set(indices)) or indices!=sorted(indices):
        raise ValueError('selected_frame_index_mismatch')
    if report['source_sha256']!=row['source_sha256']:raise ValueError('source_binding_mismatch')
    if selected is None or selected['selected_indices']!=indices:raise ValueError('selected_track_mismatch')
    native_indices=[decoded[i]['returned_frame_index'] for i in indices]
    if len(native_indices)!=len(set(native_indices)) or any(decoded[i]['status']!='ok' for i in indices):
        raise ValueError('fabricated_or_duplicate_native_frame')
    key=hashlib.sha256((policy_sha256+':'+row['file_id']+':'+row['source_sha256']).encode()).hexdigest()
    mapping={index:position for position,index in enumerate(indices)}
    slots=[]
    for i,frame in enumerate(decoded):
        tracked=None
        if i in mapping:
            tracked=TrackedFrame(row['dataset_condition'],row['partition'],row['label_name'],row['source_group'],
                row['identity_group'] or '',row['file_id'],row['derivative_group'],
                'segment-'+str(selected['segment_id']),frame['returned_timestamp_seconds'],f'{key}:{mapping[i]}')
        slots.append(FrameSlot(frame['requested_timestamp_seconds'],tracked))
    starts=valid_clip_starts(slots,stride=1,minimum_valid_frames=14,maximum_consecutive_gaps=2)
    if list(starts)!=selected['valid_clip_starts']:raise ValueError('independent_clip_reconstruction_mismatch')
    if len(starts)<7:raise ValueError('seven_valid_clips_required')
    clips=[construct_clip(slots[s:s+16],start_index=s).to_dict() for s in starts]
    anchors=anchor_starts(starts,7)
    records=dict(file_id=row['file_id'],dataset_condition=row['dataset_condition'],partition=row['partition'],
        experiment_role=row['experiment_role'],source_sha256=row['source_sha256'],policy_sha256=policy_sha256,
        cache_key=key,tier=tier,source_relative_path=row['relative_path'],
        selected_frame_indices=indices,native_frame_indices=native_indices,
        selected_source_timestamps=[decoded[i]['returned_timestamp_seconds'] for i in indices],
        requested_timestamps=[f['requested_timestamp_seconds'] for f in decoded],
        frame_pixel_sha256=[hashlib.sha256(p.tobytes()).hexdigest() for p in pixels],
        valid_clip_starts=list(starts),anchor_starts=list(anchors),
        classifier_pixels='original_target_frame_RGB_geometrically_aligned_only',
        full_dataset_coverage_accepted=False,face_quality_audit_complete=False)
    # The temporal tier explicitly records the ORIGINAL crop hash separately
    # from its auxiliary tracking view; never serialize the latter as evidence.
    if tier=='scrfd_temporal_metadata':
        by_id={entry['candidate_id']:entry['classifier_crop_sha256'] for entry in report['layout']}
        expected=[by_id[report['tracking']['decisions'][i]['selected_candidate_id']] for i in indices]
        if records['frame_pixel_sha256']!=expected:raise ValueError('auxiliary_pixels_cannot_replace_original_classifier_crops')
    return pixels,records,clips


def verify_cache(directory,*,file_id,source_sha256,policy_sha256):
    directory=Path(directory);marker=json.loads((directory/'complete.json').read_text())
    if (marker['file_id'],marker['source_sha256'],marker['policy_sha256'])!=(file_id,source_sha256,policy_sha256):
        raise ValueError('candidate_cache_binding_mismatch')
    if set(marker['files'])!={'frames.npy','audit.json','clips.json'}:raise ValueError('candidate_cache_file_set_mismatch')
    for name,digest in marker['files'].items():
        if sha256_file(directory/name)!=digest:raise ValueError('candidate_cache_checksum_mismatch:'+name)
    pixels=np.load(directory/'frames.npy',mmap_mode='r',allow_pickle=False)
    audit=json.loads((directory/'audit.json').read_text());clips=json.loads((directory/'clips.json').read_text())
    if pixels.dtype!=np.uint8 or pixels.shape!=(len(audit['selected_frame_indices']),224,224,3):raise ValueError('candidate_RGB_shape_mismatch')
    if [hashlib.sha256(p.tobytes()).hexdigest() for p in pixels]!=audit['frame_pixel_sha256']:
        raise ValueError('candidate_original_pixel_hash_mismatch')
    if len(clips)<7 or [c['start_index'] for c in clips]!=audit['valid_clip_starts'] or len(set(audit['anchor_starts']))!=7:
        raise ValueError('candidate_clip_or_anchor_count_mismatch')
    framekeys={f"{audit['cache_key']}:{i}":i for i in range(len(pixels))}
    for clip in clips:
        if clip['video_id']!=file_id or clip['partition']!=audit['partition'] or len(clip['frames'])!=16:
            raise ValueError('candidate_cross_video_or_partition_clip')
        if clip['original_valid_frame_count']<14:raise ValueError('insufficient_original_frames')
        original=[]
        for frame in clip['frames']:
            if frame['source_frame_key'] not in framekeys:raise ValueError('candidate_unbacked_frame_reference')
            if not frame['is_filled_repeat']:original.append(frame['source_frame_key'])
        if len(original)!=len(set(original)):raise ValueError('candidate_unflagged_duplicate_frame')
    return dict(file_id=file_id,model_input_checks_passed=True,frames=len(pixels),clips=len(clips),tier=audit['tier'],
                source_sha256=source_sha256,policy_sha256=policy_sha256,
                bytes=sum(p.stat().st_size for p in directory.iterdir() if p.is_file()),full_coverage_accepted=False)


def write_cache(directory,row,payload,*,policy_sha256,tier):
    directory=Path(directory)
    if directory.exists():return verify_cache(directory,file_id=row['file_id'],source_sha256=row['source_sha256'],policy_sha256=policy_sha256)
    pixels,audit,clips=prepare_payload(row,payload,policy_sha256=policy_sha256,tier=tier)
    directory.parent.mkdir(parents=True,exist_ok=True)
    if shutil.disk_usage(directory.parent).free<55*1024**3:raise RuntimeError('candidate_cache_storage_safety_floor')
    temporary=Path(tempfile.mkdtemp(prefix='.'+directory.name+'-',suffix='.partial',dir=directory.parent))
    try:
        with (temporary/'frames.npy').open('xb') as out:
            np.save(out,pixels,allow_pickle=False);out.flush();os.fsync(out.fileno())
        atomic_write_json(temporary/'audit.json',audit);atomic_write_json(temporary/'clips.json',clips)
        marker=dict(file_id=row['file_id'],source_sha256=row['source_sha256'],policy_sha256=policy_sha256,
            files={name:sha256_file(temporary/name) for name in ('frames.npy','audit.json','clips.json')},
            status='CANDIDATE_MODEL_INPUTS_VERIFIED_NOT_FINAL_COVERAGE_ACCEPTANCE')
        atomic_write_json(temporary/'complete.json',marker)
        result=verify_cache(temporary,file_id=row['file_id'],source_sha256=row['source_sha256'],policy_sha256=policy_sha256)
        os.rename(temporary,directory)
        descriptor=os.open(directory.parent,os.O_RDONLY)
        try:os.fsync(descriptor)
        finally:os.close(descriptor)
        return result
    finally:
        if temporary.exists():shutil.rmtree(temporary)
