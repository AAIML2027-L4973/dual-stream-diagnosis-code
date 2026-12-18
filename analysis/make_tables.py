"""Write the LaTeX table bodies and figure data from the statistics CSVs.

Usage: python make_tables.py <analysis dir> <paper dir>
"""
import os
import sys

import pandas as pd

A, P = sys.argv[1], sys.argv[2]
models = pd.read_csv(os.path.join(A, 'model_auc.csv'))
pairs = pd.read_csv(os.path.join(A, 'paired_tests.csv'))
NAME = {'C23': 'FF-C23', 'C40': 'FF-C40', 'CDF': 'CDF', 'DFo': 'DFo'}
ORDER = [('C23', 'C23'), ('C40', 'C40'), ('CDF', 'CDF'), ('DFo', 'DFo'),
         ('C23', 'C40'), ('C23', 'CDF'), ('C23', 'DFo'), ('CDF', 'C23'), ('CDF', 'C40'), ('CDF', 'DFo'),
         ('DFo', 'C23'), ('DFo', 'C40'), ('DFo', 'CDF')]


def auc(train, test, model):
    return float(models[(models.train == train) & (models.test == test) & (models.model == model)].auc.iloc[0])


def pair(train, test, a, b):
    return pairs[(pairs.train == train) & (pairs.test == test) & (pairs.a == a) & (pairs.b == b)].iloc[0]


def signed(v):
    return ('$+$' if v >= 0 else '$-$') + f'{abs(v):.4f}'


def delta(train, test, a, b):
    r = pair(train, test, a, b)
    return signed(r.delta) + (r'\rlap{$^{*}$}' if r.holm < 0.05 else '')


def pvalue(v):
    return '$<$.005' if v < 0.005 else f'{v:.3f}'.lstrip('0') if v < 1 else '1.000'


os.makedirs(os.path.join(P, 'tables'), exist_ok=True)
os.makedirs(os.path.join(P, 'figures'), exist_ok=True)

# Table II: all 13 conditions, fixed recipe.
lines = []
for i, (tr, te) in enumerate(ORDER):
    if i == 0:
        lines.append(r'\multicolumn{8}{l}{\textit{Within dataset}}\\')
    if i == 4:
        lines.append(r'\midrule')
        lines.append(r'\multicolumn{8}{l}{\textit{Cross-dataset transfer (no target data used)}}\\')
    best = max(auc(tr, te, m) for m in ('sf', 'swin', 'vswin', 'late'))
    cells = []
    for m in ('sf', 'swin', 'vswin', 'late'):
        v = auc(tr, te, m)
        cells.append((r'\textbf{%.4f}' if round(v, 4) == round(best, 4) else '%.4f') % v)
    lines.append(f'{NAME[tr]} $\\rightarrow$ {NAME[te]} & ' + ' & '.join(cells) + ' & ' +
                 ' & '.join(delta(tr, te, 'sf', b) for b in ('swin', 'vswin', 'late')) + r' \\')
open(os.path.join(P, 'tables', 'main_rows.tex'), 'w').write('\n'.join(lines) + '\n')

# Table III: matched controls trained on FF-C23.
lines = []
for te in ('C23', 'C40', 'CDF', 'DFo'):
    t, c = pair('C23', te, 'sf', 'topo'), pair('C23', te, 'sf', 'cap')
    lines.append(f'{NAME[te]} & {auc("C23", te, "sf"):.4f} & {auc("C23", te, "topo"):.4f} & {auc("C23", te, "cap"):.4f} & '
                 f'{signed(t.delta)} & {pvalue(t.holm)} & {signed(c.delta)} & {pvalue(c.holm)} \\\\')
open(os.path.join(P, 'tables', 'control_rows.tex'), 'w').write('\n'.join(lines) + '\n')

# Fig. 2: transfer differences with 95% intervals, split by comparator and significance.
transfer = [o for o in ORDER if o[0] != o[1]]
for b, offset in (('swin', 0.17), ('vswin', -0.17)):
    for sig in (True, False):
        rows = ['y delta lo hi']
        for k, (tr, te) in enumerate(transfer):
            r = pair(tr, te, 'sf', b)
            if (r.holm < 0.05) == sig:
                rows.append(f'{len(transfer) - k + offset:.2f} {r.delta:.4f} {r.delta - r.ci_low:.4f} {r.ci_high - r.delta:.4f}')
        open(os.path.join(P, 'figures', f'forest_{b}_{"sig" if sig else "ns"}.dat'), 'w').write('\n'.join(rows) + '\n')
labels = ','.join(f'{{{NAME[tr]}$\\rightarrow${NAME[te]}}}' for tr, te in reversed(transfer))
open(os.path.join(P, 'figures', 'forest_labels.tex'), 'w').write(labels + '\n')
print('tables and figure data written')

# Fig. 3: final gate size against peak learning rate (from gate_budget.py).
budget_path = os.path.join(A, 'gate_budget_runs.csv')
if os.path.exists(budget_path):
    runs = pd.read_csv(budget_path)
    runs = runs[runs.family == 'swinfusionpp']
    with open(os.path.join(P, 'figures', 'gate_lr.dat'), 'w') as f:
        f.write('lr ffn attention\n')
        for _, r in runs.iterrows():
            f.write(f'{r.peak_lr:.6e} {r.ffn_mean:.6e} {r.attention_mean:.6e}\n')
    print('gate figure data written:', len(runs), 'runs')

# Table IV: open-gate runs and the test-time knockout (from gate_stats.py).
gate_models_path = os.path.join(A, 'gate_model_auc.csv')
if os.path.exists(gate_models_path):
    gm = pd.read_csv(gate_models_path)
    gp = pd.read_csv(os.path.join(A, 'gate_paired_tests.csv'))

    def gauc(train, test, model):
        return float(gm[(gm.train == train) & (gm.test == test) & (gm.model == model)].auc.iloc[0])

    def gpair(train, test, a, b):
        return gp[(gp.train == train) & (gp.test == test) & (gp.a == a) & (gp.b == b)].iloc[0]

    star = r'\rlap{$^{*}$}'
    lines = []
    for train, tests in (('C23', ('C23', 'C40', 'CDF', 'DFo')), ('DFo', ('DFo', 'C23', 'C40', 'CDF'))):
        if lines:
            lines.append(r'\midrule')
        lines.append(r'\multicolumn{8}{@{}l}{\textit{Trained on %s}}\\' % NAME[train])
        for te in tests:
            cells = ['%.4f' % gauc(train, te, 'topology'), '%.4f' % gauc(train, te, 'default')]
            for m in ('gate_lr30', 'gate_open'):
                cells.append('%.4f' % gauc(train, te, m) + (star if gpair(train, te, m, 'topology').holm < 0.05 else ''))
            for m in ('default', 'gate_lr30', 'gate_open'):
                r = gpair(train, te, m, m + '_knockout')
                v = -r.delta  # knockout minus intact
                sign = '' if abs(v) < 0.0005 else ('$+$' if v > 0 else '$-$')
                cells.append(sign + ('%.3f' % abs(v)) + (star if r.holm < 0.05 else ''))
            lines.append(NAME[te] + ' & ' + ' & '.join(cells) + r' \\')
    open(os.path.join(P, 'tables', 'gate_rows.tex'), 'w').write('\n'.join(lines) + '\n')
    print('gate table written')
