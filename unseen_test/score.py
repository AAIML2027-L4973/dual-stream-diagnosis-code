"""Score saved models on prepared face crops. One process per GPU.

    python score.py --root ROOT --runs runs.json --crops CROPS_DIR --out OUT --dtype bf16|fp32 [--limit N]

Same protocol as the paper: seven clips per video, video score = mean clip logit. Labels are only
copied to the output table; no accuracy is computed or printed here.
"""
import argparse, hashlib, json, math, os, sys, time, urllib.parse, urllib.request
from pathlib import Path

p = argparse.ArgumentParser()
for a in ('root', 'runs', 'crops', 'out', 'dtype'): p.add_argument('--' + a, required=True)
p.add_argument('--links'); p.add_argument('--weights'); p.add_argument('--tmp', default='/tmp'); p.add_argument('--batch', type=int, default=7)
p.add_argument('--deadline', type=float, default=0); p.add_argument('--limit', type=int, default=0); p.add_argument('--device', default='cuda')
a = p.parse_args()
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
root = Path(a.root).resolve(); sys.path[:0] = [str(root), str(root / 'src')]
import numpy as np, pandas as pd, torch
from swinfusionpp.models.checkpoints import normalize_rgb
from swinfusionpp.training.engine import build_model
torch.use_deterministic_algorithms(True)
torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False


def build(run):
    if run['family'] == 'gate_open':
        from scripts import tier_b_v020
        return tier_b_v020.build_variant('no_gate')
    return build_model({'swinfusionpp': 'full', 'gate_lr30': 'full', 'topology_control': 'topology', 'capacity_control': 'capacity',
                        'swin_b': 'spatial', 'video_swin_b': 'video'}[run['family']])


def weights(run):
    if run.get('file'):
        path = next(Path(a.weights).rglob(run['file'])); return path, False
    links = json.loads(Path(a.links).read_text()); token = next(t for k, t in links['tokens'].items() if run['checkpoint'].startswith(k))
    url = f"{links['base']}/file/{links['bucket']}/" + urllib.parse.quote(run['checkpoint'], safe='/'); path = Path(a.tmp) / (run['run_id'] + '.pt')
    for attempt in range(5):
        try:
            h = hashlib.sha256()
            with urllib.request.urlopen(urllib.request.Request(url, headers={'Authorization': token}), timeout=300) as r, open(path, 'wb') as f:
                while b := r.read(1 << 22): f.write(b); h.update(b)
            if h.hexdigest() == run['sha256']: return path, True
        except Exception as e: print('retry', type(e).__name__, getattr(e, 'code', ''), flush=True)
        time.sleep(10 * (attempt + 1))
    raise RuntimeError('checkpoint download failed: ' + run['run_id'])


records = [json.loads(f.read_text()) for f in sorted(Path(a.crops).glob('*.json'))]
records = [r for r in records if r['ready']]
if a.limit: records = records[:a.limit]
crops = []
for r in records:
    z = np.load(Path(a.crops) / (r['file_id'] + '.npz')); crops.append((z['frames'], z['index']))
print(len(records), 'videos loaded', flush=True)
Path(a.out).mkdir(parents=True, exist_ok=True)
amp = dict(bf16=torch.bfloat16, fp32=None)[a.dtype]
for run in json.loads(Path(a.runs).read_text()):
    target = Path(a.out) / (run['run_id'] + '.parquet')
    if target.exists(): continue
    if a.deadline and time.time() > a.deadline: print('time budget reached, leaving the rest for a second run', flush=True); break
    t0 = time.time(); path, temporary = weights(run); t1 = time.time()
    model = build(run); model.load_state_dict(torch.load(path, map_location='cpu', weights_only=True, mmap=True)['model'], strict=True)
    if temporary: path.unlink()
    model.to(a.device).eval(); rows = []
    with torch.no_grad(), torch.autocast(a.device, dtype=amp or torch.bfloat16, enabled=amp is not None):
        for r, (frames, index) in zip(records, crops):
            logits = []
            for i in range(0, 7, a.batch):
                x = torch.from_numpy(frames[index[i:i + a.batch]]).permute(0, 1, 4, 2, 3).to(a.device)
                logits += model(normalize_rgb(x)).float().cpu().flatten().tolist()
            if len(logits) != 7 or not all(map(math.isfinite, logits)): raise ValueError('seven finite clip logits required')
            rows.append(dict(run_id=run['run_id'], video_id=r['file_id'], kind=r['kind'], label=r['label'], cluster=r['cluster'],
                             video_logit=float(np.mean(logits)), precision=a.dtype))
    pd.DataFrame(rows).to_parquet(target)
    print(json.dumps(dict(run=run['run_id'], videos=len(rows), load_s=round(t1 - t0), score_s=round(time.time() - t1))), flush=True)
    del model
    if a.device == 'cuda': torch.cuda.empty_cache()
