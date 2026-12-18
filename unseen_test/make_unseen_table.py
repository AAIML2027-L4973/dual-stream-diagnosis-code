"""Writes the table rows and the quoted numbers of the unseen-manipulation section from the result files.

    python make_unseen_table.py RESULTS_DIR OUT_DIR

RESULTS_DIR holds unseen_model_auc.csv and unseen_paired_tests.csv (from unseen_stats.py).
Writes OUT_DIR/unseen_rows.tex and OUT_DIR/unseen_facts.txt. No number is typed by hand.
"""
import sys
import pandas as pd

res, out = sys.argv[1], sys.argv[2]
m = pd.read_csv(f'{res}/unseen_model_auc.csv'); p = pd.read_csv(f'{res}/unseen_paired_tests.csv')
NAME = {'C23': 'FF-C23', 'C40': 'FF-C40', 'CDF': 'CDF', 'DFo': 'DFo'}
mean = m[m.type == 'mean'].set_index(['train', 'model']).auc


def test(family, train, a, b, kind='mean'):
    r = p[(p.family == family) & (p.train == train) & (p.a == a) & (p.b == b) & (p.type == kind)]
    return r.iloc[0] if len(r) else None


def cell(train, model, family=None, a=None, b=None, mark='*'):
    if (train, model) not in mean.index: return '--'
    s = f'{mean[train, model]:.3f}'
    r = test(family, train, a, b) if family else None
    if r is not None and r.holm < 0.05: s += r'\rlap{$^{' + mark + '}$}'
    return s


rows = []
for t in NAME:
    rows.append(' & '.join([NAME[t], cell(t, 'sf'), cell(t, 'swin', 'primary', 'sf', 'swin'), cell(t, 'vswin', 'primary', 'sf', 'vswin'),
                            cell(t, 'topology', 'sf_vs_topology', 'sf', 'topology'),
                            cell(t, 'gate_lr30', 'open_gates_vs_topology', 'gate_lr30', 'topology', r'\dagger'),
                            cell(t, 'gate_open', 'open_gates_vs_topology', 'gate_open', 'topology', r'\dagger')]) + r' \\')
open(f'{out}/unseen_rows.tex', 'w').write('\n'.join(rows) + '\n')

f = []
for _, r in p[p.type == 'mean'].iterrows():
    f.append(f'{r.family:24s} {NAME[r.train]:7s} {r.a:9s} - {r.b:9s} delta {r.delta:+.3f} [{r.ci_low:+.3f}, {r.ci_high:+.3f}] p {r.p:.4f} holm {r.holm:.3f} m {int(r.m)}')
t = p[p.family == 'per_type']
f.append(f'per-type: {int(((t.holm < 0.05) & (t.delta > 0)).sum())} favour SwinFusion++, {int(((t.holm < 0.05) & (t.delta < 0)).sum())} favour an encoder, {int((t.holm >= 0.05).sum())} n.s., of {len(t)}')
for _, r in t[(t.holm < 0.05) & (t.delta < 0)].iterrows():
    f.append(f'  against: {NAME[r.train]} sf - {r.b} {r.type} {r.delta:+.3f} holm {r.holm:.3f}')
mm = m[m.type == 'mean']; f.append(f'mean ROC-AUC, all models: {mm.auc.min():.3f} to {mm.auc.max():.3f}')
for k in ('Face2Face', 'FaceSwap', 'NeuralTextures', 'FaceShifter'):
    x = m[m.type == k]; f.append(f'{k:15s} all models {x.auc.min():.3f} to {x.auc.max():.3f}; whole interval below 0.5 in {int((x.ci_high < 0.5).sum())} of {len(x)}')
f.append('capacity control (FF-C23) mean ' + f"{mean['C23', 'capacity']:.3f}")
open(f'{out}/unseen_facts.txt', 'w').write('\n'.join(f) + '\n')
print('\n'.join(rows)); print('\n'.join(f))
