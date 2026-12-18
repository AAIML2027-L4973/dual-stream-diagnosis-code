"""Statistics for the gate-analysis runs (Section VI).

Usage: python gate_stats.py <original raw_predictions_v020 dir> <gate raw_predictions_gate dir> <output dir>

Builds three-seed mean-logit ensembles for every model trained on a source dataset that
has gate-analysis runs, and compares the two interventions (gate_lr30, gate_open) with the
unchanged model and the controls. Same resampling and tests as paper_stats.py:
class-preserving cluster bootstrap, rank-based cluster permutation test, Holm adjustment.
Knockout scores (exchange switched off at test time) are compared within each model.

Post hoc families (added after the planned ones, labelled so in the paper): the topology control and
the default model with its exchange removed, each against the two encoders, on the six transfer
directions and two within-dataset conditions where they exist. The `default_vs_encoders` family repeats
the main comparison on the same conditions for reference; the paper's values for it come from
paper_stats.py, where the family covers all nine directions.
"""
import glob
import os
import re
import sys

import numpy as np
import pandas as pd
from scipy.stats import rankdata

ORIGINAL, GATE, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
DRAWS, SEED = 5000, 20260930
SHORT = {'ffpp_c23': 'C23', 'ffpp_c40': 'C40', 'celeb_df_v2': 'CDF', 'deeperforensics_1_0': 'DFo'}
PAT = re.compile(r'principal_(swinfusionpp|swin_b|video_swin_b|topology_control|capacity_control|gate_lr30|gate_open|'
                 r'default_replication)_(.+?)_fixed_no_bo_s(\d)_v002(__knockout)?\.video_predictions\.parquet$')
TAG = {'swinfusionpp': 'default', 'swin_b': 'swin', 'video_swin_b': 'vswin', 'topology_control': 'topology',
       'capacity_control': 'capacity', 'gate_lr30': 'gate_lr30', 'gate_open': 'gate_open', 'default_replication': 'replication'}


def auc(y, s):
    n1 = int(y.sum()); n0 = len(y) - n1
    r = rankdata(s)
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def auc_rows(y, m):
    n1 = int(y.sum()); n0 = len(y) - n1
    r = rankdata(m, axis=1)
    return (r[:, y == 1].sum(axis=1) - n1 * (n1 + 1) / 2) / (n1 * n0)


def cluster_draws(clusters, labels):
    uniq = sorted(set(clusters.tolist()))
    mem = {c: np.flatnonzero(clusters == c) for c in uniq}
    kind = {c: ('mixed' if len(set(labels[mem[c]].tolist())) > 1 else ('fake' if labels[mem[c]][0] == 1 else 'real')) for c in uniq}
    groups = [[c for c in uniq if kind[c] == k] for k in ('real', 'fake', 'mixed')]
    rng = np.random.default_rng(SEED)
    out = []
    for _ in range(DRAWS):
        chosen = []
        for g in groups:
            if g:
                chosen.extend(mem[g[i]] for i in rng.integers(0, len(g), len(g)))
        out.append(np.concatenate(chosen))
    return out


def rank_permutation_p(y, a, b, clusters):
    ra, rb = rankdata(a), rankdata(b)
    observed = auc(y, ra) - auc(y, rb)
    uniq, inverse = np.unique(clusters, return_inverse=True)
    rng = np.random.default_rng(SEED + 1)
    extreme = 0
    for start in range(0, DRAWS, 500):
        n = min(500, DRAWS - start)
        swap = rng.integers(0, 2, (n, len(uniq))).astype(bool)[:, inverse]
        diff = auc_rows(y, np.where(swap, rb, ra)) - auc_rows(y, np.where(swap, ra, rb))
        extreme += int((np.abs(diff) >= abs(observed) - 1e-15).sum())
    return (extreme + 1) / (DRAWS + 1)


def holm(p):
    p = np.asarray(p, float); order = np.argsort(p); adjusted = np.empty(len(p)); running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(p) - rank) * p[i])); adjusted[i] = running
    return adjusted


data = {}
for root in (ORIGINAL, GATE):
    for d in sorted(glob.glob(os.path.join(root, '*_to_*'))):
        src, tgt = os.path.basename(d).split('_to_')
        for f in sorted(glob.glob(os.path.join(d, '*.video_predictions.parquet'))):
            if '__tta' in f:
                continue
            m = PAT.search(os.path.basename(f))
            if not m or m.group(2) != src:
                continue
            tag = TAG[m.group(1)] + ('_knockout' if m.group(4) else '')
            df = pd.read_parquet(f)
            if 'analysis_status' in df:
                df = df[df.analysis_status == 'analyzed']
            data.setdefault((src, tgt), {}).setdefault(tag, {})[int(m.group(3))] = df.set_index('video_id')

sources = sorted({s for (s, t), fams in data.items() if any(k.startswith('gate_') for k in fams)})
seed_rows, model_rows, pair_rows = [], [], []
for (src, tgt), fams in sorted(data.items(), key=lambda kv: (kv[0][0], kv[0][0] != kv[0][1], kv[0][1])):
    if src not in sources:
        continue
    complete = {tag: runs for tag, runs in fams.items() if set(runs) >= {1, 2, 3}}
    single = {tag: runs for tag, runs in fams.items() if tag not in complete}
    if 'default' not in complete:
        continue
    ids = sorted(set.intersection(*[set(r.index) for runs in complete.values() for r in runs.values()]))
    base = complete['default'][1].loc[ids]
    y = base.label.to_numpy(); clusters = base.dependency_cluster.to_numpy()
    samples = cluster_draws(clusters, y)
    scores = {tag: np.mean([runs[s].loc[ids, 'video_logit'].to_numpy() for s in (1, 2, 3)], axis=0) for tag, runs in complete.items()}
    boot = {tag: np.array([auc(y[s], z[s]) for s in samples]) for tag, z in scores.items()}
    kind = 'within' if src == tgt else 'transfer'
    for tag, runs in list(complete.items()) + list(single.items()):
        for seed, df in sorted(runs.items()):
            seed_rows.append(dict(train=SHORT[src], test=SHORT[tgt], model=tag, seed=seed,
                                  auc=auc(df.loc[ids, 'label'].to_numpy(), df.loc[ids, 'video_logit'].to_numpy())))
    for tag, z in scores.items():
        seeds = [r['auc'] for r in seed_rows if (r['train'], r['test'], r['model']) == (SHORT[src], SHORT[tgt], tag)]
        model_rows.append(dict(train=SHORT[src], test=SHORT[tgt], kind=kind, model=tag, auc=auc(y, z),
                               ci_low=float(np.percentile(boot[tag], 2.5)), ci_high=float(np.percentile(boot[tag], 97.5)),
                               seed_mean=float(np.mean(seeds)), seed_sd=float(np.std(seeds, ddof=1)),
                               seed_min=float(min(seeds)), seed_max=float(max(seeds)), videos=len(ids)))
    comparisons = [(a, b, 'intervention_vs_topology') for a in ('gate_lr30', 'gate_open') for b in ('topology',)] + \
                  [(a, b, 'intervention_vs_default') for a in ('gate_lr30', 'gate_open') for b in ('default',)] + \
                  [(a, a + '_knockout', 'knockout') for a in ('default', 'gate_lr30', 'gate_open')] + \
                  [('default', 'topology', 'default_vs_topology')] + \
                  [(a, b, a + '_vs_encoders') for a in ('topology', 'default_knockout', 'default') for b in ('swin', 'vswin')]
    for a, b, family in comparisons:
        if a not in scores or b not in scores:
            continue
        d = boot[a] - boot[b]
        signs = [np.sign(x - yv) for x in [r['auc'] for r in seed_rows if (r['train'], r['test'], r['model']) == (SHORT[src], SHORT[tgt], a)]
                 for yv in [r['auc'] for r in seed_rows if (r['train'], r['test'], r['model']) == (SHORT[src], SHORT[tgt], b)]]
        pair_rows.append(dict(family=family, kind=kind, train=SHORT[src], test=SHORT[tgt], a=a, b=b,
                              delta=auc(y, scores[a]) - auc(y, scores[b]), ci_low=float(np.percentile(d, 2.5)),
                              ci_high=float(np.percentile(d, 97.5)), p_rank=rank_permutation_p(y, scores[a], scores[b], clusters),
                              seed_pairs_positive=int(sum(s > 0 for s in signs)), seed_pairs=len(signs)))

models, pairs, seeds = pd.DataFrame(model_rows), pd.DataFrame(pair_rows), pd.DataFrame(seed_rows)
if len(pairs):
    pairs['holm'] = np.nan
    # Holm families: interventions against the topology control, interventions against the default model,
    # and the knockout, each split into within-dataset and transfer over both sources. The default model
    # against the topology control is one family per source dataset (the FF-C23 family in the paper also
    # holds the capacity control and is computed by paper_stats.py).
    pairs['holm_family'] = pairs.family + '/' + pairs.kind
    own = pairs.family == 'default_vs_topology'
    pairs.loc[own, 'holm_family'] = pairs.family[own] + '/' + pairs.kind[own] + '/' + pairs.train[own]
    for _, idx in pairs.groupby('holm_family').groups.items():
        pairs.loc[idx, 'holm'] = holm(pairs.loc[idx, 'p_rank'].to_numpy())
        pairs.loc[idx, 'm'] = len(idx)
os.makedirs(OUT, exist_ok=True)
models.to_csv(os.path.join(OUT, 'gate_model_auc.csv'), index=False)
pairs.to_csv(os.path.join(OUT, 'gate_paired_tests.csv'), index=False)
seeds.to_csv(os.path.join(OUT, 'gate_seed_auc.csv'), index=False)
pd.set_option('display.width', 250); pd.set_option('display.max_rows', 400); pd.set_option('display.float_format', lambda v: f'{v:.4f}')
print('three-seed ensembles (ROC-AUC):')
print(models.pivot_table(index=['train', 'test'], columns='model', values='auc', sort=False).to_string())
print('\nseed spread (min-max of single-seed ROC-AUC):')
print(models.assign(spread=models.seed_min.map('{:.3f}'.format) + '-' + models.seed_max.map('{:.3f}'.format))
      .pivot_table(index=['train', 'test'], columns='model', values='spread', aggfunc='first', sort=False).to_string())
print('\npaired comparisons:')
print(pairs.to_string(index=False))
