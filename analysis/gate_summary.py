"""Gate magnitudes |tanh(g)| at the selected checkpoint of every fusion run.

Usage: python gate_summary.py <training_runs dir> <output csv>
"""
import csv
import glob
import json
import math
import os
import re
import sys

runs_dir, out = sys.argv[1], sys.argv[2]
rows = []
for run in sorted(glob.glob(os.path.join(runs_dir, 'principal_*'))):
    name = os.path.basename(run)
    m = re.match(r'principal_(swinfusionpp|capacity_control)_(.+?)_(fixed_no_bo|dataset_specific_bo)_s(\d)', name)
    result = glob.glob(os.path.join(run, 'logs', '**', 'result.json'), recursive=True)
    if not m or not result:
        continue
    best = json.load(open(result[0])).get('best', {})
    gates = (best.get('training') or {}).get('gates') or {}
    for key, value in sorted(gates.items()):
        stage = int(re.search(r'stages\.(\d)\.', key).group(1)) + 1
        rows.append(dict(model=m.group(1), train=m.group(2), regimen=m.group(3), seed=m.group(4), best_epoch=best.get('epoch'),
                         stage=stage, gate=key.rsplit('.', 1)[-1], raw=value, abs_tanh=abs(math.tanh(value))))
with open(out, 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
for model in ('swinfusionpp', 'capacity_control'):
    for kind, names in (('attention', ('alpha', 'beta')), ('feed-forward', ('gamma_spatial', 'gamma_video'))):
        v = [r['abs_tanh'] for r in rows if r['model'] == model and r['gate'] in names]
        print(f'{model:17s} {kind:12s} n={len(v):3d} max={max(v):.3f} mean={sum(v)/len(v):.4f}')
