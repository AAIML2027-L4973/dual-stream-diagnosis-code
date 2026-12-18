"""Face crops for new videos, made with the paper's own pipeline.

The project code in ROOT is used unchanged. Only the parts that tie it to the original
22,529-video denominator are bypassed: the row check and the reuse of older detections
(new videos have none, so every frame is detected afresh).

For each video the three tiers are tried in the original order (MTCNN base, MTCNN dense,
SCRFD temporal) until seven clips are available. Output: OUT/<file_id>.npz with the face crops
(frames, uint8) and the seven clips as frame numbers (index, 7 x 16), and OUT/<file_id>.json
with the recipe hash and status.

    python prepare_faces.py --root ROOT --list videos.json --out OUT [--workers 2]

videos.json is a list of rows: file_id, relative_path, label, kind, cluster, and, for videos
that are already in the paper, expected_recipe_sha256.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import multiprocessing
from pathlib import Path
import sys
import time
import traceback
from unittest.mock import patch

_state = {}


def setup(root):
    root = Path(root).resolve()
    sys.path[:0] = [str(root), str(root / 'src')]
    freeze = json.loads((root / 'reports/audit/coverage_measurement_freeze_v008.json').read_text())
    from scripts.phase_common import sha256_file
    for name, expected in freeze['scientific_code_sha256'].items():
        if sha256_file(root / name) != expected:
            raise ValueError('frozen_measurement_code_changed:' + name)
    _state.update(root=root, freeze=freeze)


def probes(name, settings):
    from scripts.coverage_recovery.probe_faces import Probe
    from scripts.coverage_temporal_geometry_v007 import TemporalProbe
    if name == 'scrfd_temporal_metadata':
        if 'temporal' not in _state:
            _state['temporal'] = TemporalProbe()
        return _state['temporal']
    if 'ordinary' not in _state:
        _state['ordinary'] = Probe('cpu')
    probe = _state['ordinary']
    probe.target_rate = settings['target_rate_fps']
    probe.minimum_samples = settings['minimum_samples']
    return probe


def empty_legacy_cache(root, file_id):
    """The pipeline looks up older detections first. New videos have none: an empty record says so."""
    from scripts.phase_common import atomic_write_json, sha256_file
    key = 'zz' + file_id
    directory = root / f'artifacts/preprocessing/cache_v002/{key[:2]}/{key}'
    if not (directory / 'complete.json').exists():
        atomic_write_json(directory / 'audit.json', dict(decoded=[], detections=[]))
        atomic_write_json(directory / 'complete.json', dict(files={'audit.json': sha256_file(directory / 'audit.json')}))
    return key


def process(entry, out):
    import numpy as np
    from scripts.coverage_cache import prepare_payload
    from scripts.coverage_frame_recipe_v008 import make_recipe, regenerate
    from scripts.coverage_recovery.primary_tracks_v005 import select_continuous_relative_primary_track
    from scripts.phase_common import sha256_file
    from swinfusionpp.data.decoder import probe_video
    import scripts.coverage_indexed_dataset_v011 as indexed
    clip_pixels = indexed.clip_pixels

    root, freeze = _state['root'], _state['freeze']
    out = Path(out)
    report_file = out / (entry['file_id'] + '.json')
    if report_file.exists():
        return json.loads(report_file.read_text())
    started = time.time()
    source = root / entry['relative_path']
    metadata = probe_video(source)
    row = dict(file_id=entry['file_id'], dataset_condition=entry.get('condition', 'ffpp_unseen_c23'), partition='test',
               experiment_role='primary', label=entry['label'], label_name='fake' if entry['label'] else 'real',
               relative_path=entry['relative_path'], source_sha256=sha256_file(source), source_group=entry['cluster'],
               identity_group='', derivative_group=entry['file_id'], reason_code='new_video', valid_clip_count=0,
               cache_key=entry.get('legacy_cache_key') or empty_legacy_cache(root, entry['file_id']))
    attempts, result = [], None
    with patch('scripts.coverage_cache.require_allowed_partition', lambda r: None), \
         patch('scripts.coverage_recovery.probe_faces.select_continuous_track', select_continuous_relative_primary_track):
        for tier in freeze['base_contract']['tiers']:
            name = tier['name']
            payload = probes(name, tier['contract']['parameters']).run(
                row, root / 'artifacts/pilots/unseen' / name, export_inputs=True)
            report = payload['report']
            attempts.append(dict(tier=name, valid_clips=report['candidate_valid_clips'],
                                 accepted_faces=report['accepted_faces'],
                                 decode_counts=report['decode_counts']))
            if not report['seven_clips_available']:
                continue
            pixels, audit, clips = prepare_payload(row, payload, policy_sha256=freeze['stage_sha256'][name], tier=name)
            recipe = make_recipe(report, audit, metadata.rotation_degrees)
            if not np.array_equal(regenerate(recipe), pixels):
                raise ValueError('measurement_source_replay_mismatch')
            text = json.dumps(recipe, indent=2, sort_keys=False) + '\n'
            by_start = {c['start_index']: c for c in clips}
            index = np.array([[int(f['source_frame_key'].rsplit(':', 1)[1]) for f in by_start[s]['frames']]
                              for s in audit['anchor_starts']], dtype=np.int16)
            stack = np.stack([clip_pixels(pixels, by_start[s], audit['cache_key']) for s in audit['anchor_starts']])
            if not np.array_equal(pixels[index], stack):
                raise ValueError('clip_index_does_not_rebuild_clips')
            np.savez_compressed(out / (entry['file_id'] + '.npz'), frames=pixels, index=index)
            result = dict(tier=name, recipe_sha256=hashlib.sha256(text.encode()).hexdigest(), frames=len(pixels),
                          clips=len(clips), anchor_starts=list(audit['anchor_starts']),
                          frame_pixel_sha256=audit['frame_pixel_sha256'],
                          clips_sha256=hashlib.sha256(stack.tobytes()).hexdigest())
            break
    record = dict(entry, ready=result is not None, attempts=attempts, source_sha256=row['source_sha256'],
                  duration_seconds=metadata.duration_seconds, seconds=round(time.time() - started, 1), **(result or {}))
    if entry.get('expected_recipe_sha256'):
        record['recipe_matches_paper'] = bool(result) and result['recipe_sha256'] == entry['expected_recipe_sha256']
    report_file.write_text(json.dumps(record, indent=1))
    return record


def guarded(entry, out):
    try:
        return process(entry, out)
    except Exception as error:
        return dict(entry, ready=False, error=f'{type(error).__name__}: {error}', trace=traceback.format_exc()[-1500:])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', required=True)
    parser.add_argument('--list', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--workers', type=int, default=2)
    args = parser.parse_args()
    entries = json.loads(Path(args.list).read_text())
    Path(args.out).mkdir(parents=True, exist_ok=True)
    done = []
    with ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context('spawn'),
                             initializer=setup, initargs=(args.root,)) as pool:
        for future in as_completed([pool.submit(guarded, e, args.out) for e in entries]):
            r = future.result()
            done.append(r)
            print(json.dumps({k: r.get(k) for k in ('file_id', 'kind', 'ready', 'tier', 'recipe_matches_paper', 'seconds', 'error')}),
                  flush=True)
    failed = [r for r in done if r.get('error')]
    print(json.dumps(dict(videos=len(done), ready=sum(r['ready'] for r in done), errors=len(failed),
                          checked=sum('recipe_matches_paper' in r for r in done),
                          matched=sum(bool(r.get('recipe_matches_paper')) for r in done))), flush=True)
    for r in failed[:3]:
        print(r['trace'])


if __name__ == '__main__':
    main()
