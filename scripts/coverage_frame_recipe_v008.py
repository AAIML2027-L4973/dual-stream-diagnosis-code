"""Frozen-measurement lossless regeneration from original frames and frozen geometry.

No detector rerun, altered classifier pixels, synthetic frames, or production
loader changes. Native-frame and per-crop hashes remain mandatory.
"""
import hashlib
import re

import av
import cv2
import numpy as np

from scripts.phase_common import ROOT, sha256_file
from swinfusionpp.data.alignment import align_face


def make_recipe(report, audit, rotation):
    if report['file_id'] != audit['file_id'] or report['source_sha256'] != audit['source_sha256']:
        raise ValueError('source_binding_mismatch')
    if report['partition'] not in ('train', 'validation', 'test') or report['partition'] != audit['partition']:
        raise ValueError('matching_declared_partitions_required')
    if audit['tier'] not in ('mtcnn_base', 'mtcnn_dense', 'scrfd_temporal_metadata'):
        raise ValueError('unsupported_geometry_tier')
    if rotation not in (0, 90, 180, 270):
        raise ValueError('unsupported_rotation')
    indices = audit['selected_frame_indices']
    if not indices or indices != sorted(set(indices)):
        raise ValueError('invalid_selected_indices')
    if any(len(audit[k]) != len(indices) for k in ('native_frame_indices', 'selected_source_timestamps', 'frame_pixel_sha256')):
        raise ValueError('unaligned_frame_metadata')
    native = audit['native_frame_indices']
    if native != sorted(set(native)) or native[0] < 0:
        raise ValueError('invalid_native_indices')
    frames = []
    for position, index in enumerate(indices):
        decision = report['tracking']['decisions'][index]
        match = re.fullmatch(r'f(\d+)c(\d+)', decision['selected_candidate_id'] or '')
        if not match or int(match[1]) != index:
            raise ValueError('selected_candidate_frame_mismatch')
        if audit['tier'] == 'scrfd_temporal_metadata':
            candidates = [c for c in report['layout'] if c['candidate_id'] == decision['selected_candidate_id']]
            if len(candidates) != 1 or candidates[0]['frame'] != index:
                raise ValueError('temporal_candidate_binding_mismatch')
            candidate = candidates[0]
            if candidate['classifier_crop_sha256'] != audit['frame_pixel_sha256'][position]:
                raise ValueError('auxiliary_pixels_cannot_replace_original')
            if report.get('geometry_schema_version') != 1:
                raise ValueError('temporal_geometry_metadata_missing')
            points = candidate['original_landmarks_xy']
        else:
            candidates = [c for c in report['detections'][index]['candidates'] if c['candidate_index'] == int(match[2])]
            if len(candidates) != 1 or not candidates[0]['accepted']:
                raise ValueError('unverified_selected_candidate')
            points = candidates[0]['landmarks_xy']
        if np.asarray(points).shape != (5, 2) or not np.isfinite(points).all():
            raise ValueError('invalid_original_landmarks')
        decoded = report['decoded'][index]
        if decoded['status'] != 'ok' or decoded['returned_frame_index'] != native[position]:
            raise ValueError('native_frame_binding_mismatch')
        if decoded['input_sha256'] != audit['source_sha256']:
            raise ValueError('decoded_source_mismatch')
        if decoded['returned_timestamp_seconds'] != audit['selected_source_timestamps'][position]:
            raise ValueError('native_timestamp_binding_mismatch')
        frames.append(dict(native_index=native[position], timestamp_seconds=audit['selected_source_timestamps'][position],
                           landmarks_xy=points, pixel_sha256=audit['frame_pixel_sha256'][position]))
    return dict(schema_version=1, file_id=audit['file_id'], source_relative_path=audit['source_relative_path'],
                source_sha256=audit['source_sha256'], policy_sha256=audit['policy_sha256'],
                localization_tier=audit['tier'], recipe_generation='v008_frozen_coverage_measurement',
                rotation_degrees=rotation, crop_margin_fraction=0.35, frames=frames,
                av_version=av.__version__, opencv_version=cv2.__version__,
                alignment_sha256=sha256_file(ROOT/'src/swinfusionpp/data/alignment.py'),
                storage_role='experimental_regeneration_recipe_not_new_preprocessing_policy',
                full_dataset_coverage_accepted=False)


def regenerate(recipe):
    from swinfusionpp.data.decoder import round_timestamp
    if recipe['av_version'] != av.__version__ or recipe['opencv_version'] != cv2.__version__:
        raise ValueError('regeneration_environment_changed')
    if recipe['alignment_sha256'] != sha256_file(ROOT/'src/swinfusionpp/data/alignment.py'):
        raise ValueError('alignment_code_changed')
    source = (ROOT/recipe['source_relative_path']).resolve()
    if not source.is_relative_to(ROOT.resolve()) or sha256_file(source) != recipe['source_sha256']:
        raise ValueError('source_path_or_hash_mismatch')
    expected = {f['native_index']: f for f in recipe['frames']}
    if len(expected) != len(recipe['frames']) or not expected:
        raise ValueError('invalid_recipe_native_membership')
    if list(expected) != sorted(expected):
        raise ValueError('unordered_recipe_native_frames')
    pixels = []
    cv2.setNumThreads(1)
    with av.open(str(source), mode='r') as container:
        stream = container.streams.video[0]
        stream.codec_context.thread_count = 2
        for index, frame in enumerate(container.decode(stream)):
            if index in expected:
                entry = expected[index]
                if frame.pts is None or frame.time_base is None:
                    raise ValueError('native_pts_missing')
                timestamp = round_timestamp(float(frame.pts*frame.time_base))
                if timestamp != entry['timestamp_seconds']:
                    raise ValueError('decoded_native_pts_changed')
                rgb = frame.to_ndarray(format='rgb24')
                if recipe['rotation_degrees']:
                    rgb = np.ascontiguousarray(np.rot90(rgb, k=-(recipe['rotation_degrees']//90)))
                crop, _ = align_face(rgb, entry['landmarks_xy'], crop_margin_fraction=recipe['crop_margin_fraction'])
                if hashlib.sha256(crop.tobytes()).hexdigest() != entry['pixel_sha256']:
                    raise ValueError('regenerated_original_pixels_changed')
                pixels.append(crop)
            if index >= max(expected):
                break
    if len(pixels) != len(expected):
        raise ValueError('native_frames_missing')
    return np.stack(pixels)
