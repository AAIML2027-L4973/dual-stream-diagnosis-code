"""Native-rate anchor-window face cache (D-21 amendment, decision A-08).

For models whose mechanism needs CONSECUTIVE native frames (I3D, TALL-Swin, FTCN,
SFormer, optical-flow CNN-LSTM). Per primary video (v015 population, documented
failures excluded):
- 7 windows of W=32 consecutive native frames at the frozen normalized anchor
  locations, start = round(loc*(N-W)) (configs/data/evaluation_anchors_v001.yaml);
- ONE similarity transform per window (Umeyama to the shared 224 template, margin
  0.35, bilinear, black padding) from the per-point median of the audited recipe
  landmarks inside the window (nearest recipe frames if none inside), so the same
  detector/identity track is reused and no new face detection is run;
- frames stored as JPEG (quality 95; declared deviation) in one container per video
  with a JSON index of offsets, sizes and per-frame SHA256.
Models that need fewer than 32 frames take a centred sub-window. Pixels only: no
labels are stored. Resumable; runs niced on spare CPU cores.
"""
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import av
import cv2
import numpy as np

from scripts.phase_common import ROOT, atomic_write_json, sha256_file, utc_now
from swinfusionpp.data.alignment import canonical_template, similarity_transform

VIDEOS = ROOT/'artifacts/preprocessing/phase23_42_remediation_v015/videos.json'
TARGET = ROOT/'artifacts/preprocessing/native_windows_v020'
LOCATIONS = (0.0, 1/6, 1/3, 0.5, 2/3, 5/6, 1.0)
WINDOW = 32
QUALITY = 95
MARGIN = 0.35
SIZE = 224


def window_transform(recipe, start, window):
    frames = recipe['frames']
    inside = [f for f in frames if start <= f['native_index'] < start+window]
    source = 'inside'
    if not inside:
        centre = start+window/2
        ranked = sorted(frames, key=lambda f: abs(f['native_index']-centre))
        inside = [f for f in ranked[:2] if abs(f['native_index']-centre) <= 2*window]
        source = 'nearest'
    if not inside:
        return None, dict(status='failed', reason='no_recipe_landmarks_near_window')
    points = np.median(np.asarray([f['landmarks_xy'] for f in inside], dtype=np.float64), axis=0)
    matrix = similarity_transform(points, canonical_template(SIZE, MARGIN))
    return matrix, dict(status='ok', landmark_source=source, landmark_frames=[f['native_index'] for f in inside])


def decode_windows(path, rotation, windows):
    """Single decode pass; warp only the frames that belong to a window."""
    wanted = {}
    for k, (start, matrix) in windows.items():
        for i in range(start, start+WINDOW):
            wanted.setdefault(i, []).append((k, matrix))
    last = max(wanted)
    out = {k: {} for k in windows}
    count = 0
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        stream.codec_context.thread_count = 1
        for index, frame in enumerate(container.decode(stream)):
            count = index+1
            if index in wanted:
                rgb = frame.to_ndarray(format='rgb24')
                if rotation:
                    rgb = np.ascontiguousarray(np.rot90(rgb, k=-(rotation//90)))
                for k, matrix in wanted[index]:
                    out[k][index] = cv2.warpAffine(rgb, matrix, (SIZE, SIZE), flags=cv2.INTER_LINEAR,
                                                   borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
            if index > last:
                count = None  # stopped early; total unknown but all wanted frames seen
                break
    return out, count


def process(row):
    cv2.setNumThreads(1)
    file_id = row['file_id']
    directory = TARGET/file_id[6:8]
    index_path = directory/f'{file_id}.json'
    if index_path.exists():
        return json.loads(index_path.read_text())['status']
    proof = row['records']['recipe']
    if sha256_file(ROOT/proof['path']) != proof['sha256']:
        raise ValueError('recipe_changed:'+file_id)
    recipe = json.loads((ROOT/proof['path']).read_text())
    source = ROOT/recipe['source_relative_path']
    if sha256_file(source) != recipe['source_sha256']:
        raise ValueError('source_changed:'+file_id)
    with av.open(str(source)) as container:
        total = sum(1 for _ in container.decode(container.streams.video[0]))
    if total < WINDOW:
        record = dict(file_id=file_id, status='failed', reason='insufficient_native_frames', native_frames=total, at=utc_now())
        directory.mkdir(parents=True, exist_ok=True)
        atomic_write_json(index_path, record)
        return 'failed'
    # The frozen rule start=round(loc*(N-W)) is applied to the native frames of the
    # audited face-track span (first..last recipe frame), matching the shared anchors,
    # which are placed over valid clips; short spans centre one window inside the video.
    first = min(f['native_index'] for f in recipe['frames'])
    last = max(f['native_index'] for f in recipe['frames'])
    span = last-first+1
    windows, meta = {}, {}
    for k, loc in enumerate(LOCATIONS):
        if span >= WINDOW:
            start = first+int(round(loc*(span-WINDOW)))
        else:
            start = min(max(0, int(round((first+last)/2-WINDOW/2))), total-WINDOW)
        matrix, info = window_transform(recipe, start, WINDOW)
        meta[k] = dict(info, location=loc, start=start)
        if matrix is not None:
            windows[k] = (start, matrix)
            meta[k]['matrix'] = matrix.tolist()
    frames, _ = decode_windows(source, recipe['rotation_degrees'], windows)
    blob, entries = bytearray(), []
    for k in sorted(windows):
        start = windows[k][0]
        if sorted(frames[k]) != list(range(start, start+WINDOW)):
            raise ValueError(f'window_frames_missing:{file_id}:{k}')
        for i in range(start, start+WINDOW):
            ok, encoded = cv2.imencode('.jpg', cv2.cvtColor(frames[k][i], cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, QUALITY])
            if not ok:
                raise ValueError('jpeg_encode_failed')
            data = encoded.tobytes()
            entries.append(dict(window=k, native_index=i, offset=len(blob), length=len(data), sha256=hashlib.sha256(data).hexdigest()))
            blob.extend(data)
    directory.mkdir(parents=True, exist_ok=True)
    container_path = directory/f'{file_id}.bin'
    temporary = container_path.with_suffix('.bin.partial')
    temporary.write_bytes(bytes(blob))
    os.replace(temporary, container_path)
    status = 'ok' if len(windows) == len(LOCATIONS) else 'partial'
    atomic_write_json(index_path, dict(file_id=file_id, status=status, native_frames=total, window=WINDOW, quality=QUALITY,
                                      rotation_degrees=recipe['rotation_degrees'], recipe_sha256=proof['sha256'],
                                      face_track_span=[first, last],
                                      source_sha256=recipe['source_sha256'], windows=meta, frames=entries,
                                      container=container_path.name, container_sha256=sha256_file(container_path),
                                      container_bytes=container_path.stat().st_size, at=utc_now()))
    return status


def main(workers=20, limit=None):
    os.nice(10)
    rows = [r for r in json.loads(VIDEOS.read_text()) if r['experiment_role'] == 'primary' and r.get('candidate_ready')]
    rows.sort(key=lambda r: r['file_id'])
    if limit:
        rows = rows[:limit]
    TARGET.mkdir(parents=True, exist_ok=True)
    started, done, statuses = time.monotonic(), 0, {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(process, r): r['file_id'] for r in rows}
        for future in as_completed(futures):
            status = future.result()
            statuses[status] = statuses.get(status, 0)+1
            done += 1
            if done % 250 == 0 or done == len(rows):
                print(json.dumps(dict(at=utc_now(), done=done, total=len(rows), statuses=statuses,
                                      rate_per_min=round(done/(time.monotonic()-started)*60, 1))), flush=True)
    atomic_write_json(TARGET/'COMPLETE.json' if not limit else TARGET/'PILOT.json',
                      dict(at=utc_now(), videos=len(rows), statuses=statuses, window=WINDOW, quality=QUALITY,
                           locations=LOCATIONS, code_sha256=sha256_file(ROOT/'scripts/native_window_cache_v020.py')))


if __name__ == '__main__':
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 20, int(sys.argv[2]) if len(sys.argv) > 2 else None)
