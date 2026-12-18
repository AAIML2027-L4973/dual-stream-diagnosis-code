"""Gate values reached by the gate-analysis runs (Section VI).

Usage: python gate_new_runs.py <logs/training_v020/gate_analysis dir> <output dir>
Reads gate_run_summary.json of every finished run and writes gate_new_runs.csv:
|tanh(g)| at the selected checkpoint, summarized over the eight attention gates
(alpha, beta) and the eight feed-forward gates (gamma) of each run.
"""
import glob, json, math, os, sys
import pandas as pd

ROOT, OUT = sys.argv[1], sys.argv[2]
rows = []
for f in sorted(glob.glob(os.path.join(ROOT, '*', '*', 'seed_*', 'gate_run_summary.json'))):
    family, condition, seed = f.split(os.sep)[-4:-1]
    if family.startswith('_'):
        continue
    d = json.load(open(f))
    g = d.get('gates_at_best') or {}
    att = [abs(math.tanh(v)) for k, v in g.items() if k.endswith(('alpha', 'beta'))]
    ffn = [abs(math.tanh(v)) for k, v in g.items() if 'gamma' in k]
    rows.append(dict(family=family, condition=condition, seed=int(seed.split('_')[1]), best_epoch=d['best_epoch'],
                     epochs=d['completed_epochs'], val_auc=d['best_val_auc'], hours=d['hours'],
                     attention_max=max(att) if att else float('nan'), attention_mean=sum(att) / len(att) if att else float('nan'),
                     ffn_max=max(ffn) if ffn else float('nan'), ffn_mean=sum(ffn) / len(ffn) if ffn else float('nan')))
df = pd.DataFrame(rows)
df.to_csv(os.path.join(OUT, 'gate_new_runs.csv'), index=False)
pd.set_option('display.width', 220); pd.set_option('display.float_format', lambda v: f'{v:.4f}')
print(df.to_string(index=False))
lr = df[df.family == 'gate_lr30']
print('\ngate_lr30 over all runs: attention max %.3f (range of run maxima %.3f-%.3f), mean %.3f; ffn max %.3f (range %.3f-%.3f), mean %.3f' % (
    lr.attention_max.max(), lr.attention_max.min(), lr.attention_max.max(), lr.attention_mean.mean(),
    lr.ffn_max.max(), lr.ffn_max.min(), lr.ffn_max.max(), lr.ffn_mean.mean()))
