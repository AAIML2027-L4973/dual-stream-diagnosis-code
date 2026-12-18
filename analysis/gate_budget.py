"""Gate travel budget: how far each gate could move, and how far it did.

Usage: python gate_budget.py <training_runs dir> <output dir>

For every SwinFusion++ run with per-epoch logs (principal runs and tuning trials) it sums
the new-module learning rate over all optimizer steps. Under AdamW a scalar parameter
moves by at most about one learning rate per step, so this sum bounds the distance a
zero-initialized gate can travel. Writes gate_budget_runs.csv (one row per run) and
gate_trajectories.csv (one row per run and epoch).
"""
import csv
import glob
import json
import math
import os
import re
import statistics as st
import sys

runs_dir, out = sys.argv[1], sys.argv[2]
runs, epochs = [], []
for run in sorted(glob.glob(os.path.join(runs_dir, '*'))):
    name = os.path.basename(run)
    principal = re.match(r'principal_(swinfusionpp|gate_lr30|gate_open)_(.+?)_(fixed_no_bo|dataset_specific_bo)_s(\d)', name)
    trial = re.match(r'hpo_(.+?)_v002_t(\d+)$', name)
    if not (principal or trial):
        continue
    files = sorted(glob.glob(os.path.join(run, 'logs', '**', 'training_*.json'), recursive=True))
    travel, peak, last = 0.0, 0.0, None
    for f in files:
        d = json.load(open(f))
        if not d.get('gates'):
            last = None
            break
        gate_lr = [max(s['lrs']) for s in d['steps']]  # the gates sit in the highest-rate group
        travel += sum(gate_lr)
        peak = max(peak, max(gate_lr))
        attention = [abs(v) for k, v in d['gates'].items() if k.endswith(('alpha', 'beta'))]
        ffn = [abs(v) for k, v in d['gates'].items() if 'gamma' in k]
        last = dict(run=name, epoch=d['epoch'], travel_budget=travel, attention_max=max(attention), attention_mean=st.mean(attention),
                    ffn_max=max(ffn), ffn_mean=st.mean(ffn))
        epochs.append(last)
    if last:
        kind = 'principal' if principal else 'tuning_trial'
        train = (principal.group(2) if principal else trial.group(1))
        runs.append(dict(run=name, kind=kind, family=principal.group(1) if principal else 'swinfusionpp', train=train,
                         regimen=principal.group(3) if principal else 'tuning', epochs=last['epoch'], peak_lr=peak,
                         travel_budget=travel, attention_max=last['attention_max'], attention_mean=last['attention_mean'],
                         ffn_max=last['ffn_max'], ffn_mean=last['ffn_mean'],
                         attention_share=last['attention_max'] / travel, ffn_share=last['ffn_max'] / travel))
for name, rows in (('gate_budget_runs.csv', runs), ('gate_trajectories.csv', epochs)):
    with open(os.path.join(out, name), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def corr(a, b):
    ma, mb = st.mean(a), st.mean(b)
    return sum((x - ma) * (y - mb) for x, y in zip(a, b)) / math.sqrt(sum((x - ma) ** 2 for x in a) * sum((y - mb) ** 2 for y in b))


default = [r for r in runs if r['family'] == 'swinfusionpp']
print(f'runs with gate logs: {len(default)} ({sum(r["kind"] == "principal" for r in default)} principal, '
      f'{sum(r["kind"] == "tuning_trial" for r in default)} tuning trials)')
for train in ('ffpp_c23', 'ffpp_c40', 'celeb_df_v2', 'deeperforensics_1_0'):
    fixed = [r for r in default if r['train'] == train and r['regimen'] == 'fixed_no_bo']
    print(f'fixed recipe {train:20s} budget {min(r["travel_budget"] for r in fixed):.3f}-{max(r["travel_budget"] for r in fixed):.3f} | '
          f'attention max {max(r["attention_max"] for r in fixed):.3f} (share {min(r["attention_share"] for r in fixed):.2f}-{max(r["attention_share"] for r in fixed):.2f}) | '
          f'ffn max {max(r["ffn_max"] for r in fixed):.3f} (share {min(r["ffn_share"] for r in fixed):.2f}-{max(r["ffn_share"] for r in fixed):.2f})')
logs = lambda key: [math.log10(r[key]) for r in default]
print(f'correlation over {len(default)} runs, log scale: peak lr vs ffn_mean {corr(logs("peak_lr"), logs("ffn_mean")):.2f}; '
      f'peak lr vs attention_mean {corr(logs("peak_lr"), logs("attention_mean")):.2f}; '
      f'budget vs ffn_mean {corr(logs("travel_budget"), logs("ffn_mean")):.2f}')
