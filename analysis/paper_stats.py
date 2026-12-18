"""Statistics for the AAIML paper, recomputed from the saved video predictions.

Usage: python paper_stats.py <raw_predictions_v020 dir> <splits dir> <output dir>

For every training/test condition it builds three-seed mean-logit ensembles and reports
ROC-AUC with a class-preserving cluster-bootstrap 95% interval, paired AUC differences
with the same resamples, a rank-based cluster permutation test (ranks of each model's
video scores are exchanged within randomly chosen dependency clusters), and Holm
adjustment within families. It also scores a late-fusion baseline: the mean of the
Swin-B and Video Swin-B ensemble scores after source-validation temperature scaling.
"""
import glob
import os
import re
import sys

import numpy as np
import pandas as pd
from scipy.stats import rankdata

ROOT, SPLITS, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
DRAWS = 5000
SEED = 20260930
SHORT = {'ffpp_c23': 'C23', 'ffpp_c40': 'C40', 'celeb_df_v2': 'CDF', 'deeperforensics_1_0': 'DFo'}
SPLIT_DIR = {'ffpp_c23': 'ffpp_deepfakes_hq', 'ffpp_c40': 'ffpp_deepfakes_lq',
             'celeb_df_v2': 'celeb_df_v2', 'deeperforensics_1_0': 'deeperforensics_1_0'}
PAT = re.compile(r'principal_(swinfusionpp|swin_b|video_swin_b|topology_control|capacity_control)_(.+?)_'
                 r'(fixed_no_bo|dataset_specific_bo)_s(\d)_v002\.video_predictions\.parquet$')


def auc(y, s):
    """Mann-Whitney ROC-AUC with midranks."""
    n1 = int(y.sum())
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return float('nan')
    r = rankdata(s)
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def auc_rows(y, m):
    """ROC-AUC for every row of a score matrix."""
    n1 = int(y.sum())
    n0 = len(y) - n1
    r = rankdata(m, axis=1)
    return (r[:, y == 1].sum(axis=1) - n1 * (n1 + 1) / 2) / (n1 * n0)


def cluster_draws(clusters, labels, draws=DRAWS, seed=SEED):
    """Class-preserving cluster resamples (same scheme and seed as the original analysis)."""
    uniq = sorted(set(clusters.tolist()))
    mem = {c: np.flatnonzero(clusters == c) for c in uniq}
    kind = {c: ('mixed' if len(set(labels[mem[c]].tolist())) > 1 else ('fake' if labels[mem[c]][0] == 1 else 'real'))
            for c in uniq}
    groups = [[c for c in uniq if kind[c] == k] for k in ('real', 'fake', 'mixed')]
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(draws):
        chosen = []
        for g in groups:
            if g:
                chosen.extend(mem[g[i]] for i in rng.integers(0, len(g), len(g)))
        out.append(np.concatenate(chosen))
    return out


def interval(values):
    values = values[np.isfinite(values)]
    return float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))


def rank_permutation_p(y, a, b, clusters, perms=DRAWS, seed=SEED + 1):
    """Two-sided rank-based cluster permutation test for a paired AUC difference."""
    ra, rb = rankdata(a), rankdata(b)
    observed = auc(y, ra) - auc(y, rb)
    uniq, inverse = np.unique(clusters, return_inverse=True)
    rng = np.random.default_rng(seed)
    extreme = 0
    for start in range(0, perms, 500):
        n = min(500, perms - start)
        swap = rng.integers(0, 2, (n, len(uniq))).astype(bool)[:, inverse]
        pa = np.where(swap, rb, ra)
        pb = np.where(swap, ra, rb)
        diff = auc_rows(y, pa) - auc_rows(y, pb)
        extreme += int((np.abs(diff) >= abs(observed) - 1e-15).sum())
    return (extreme + 1) / (perms + 1)


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    adjusted = np.empty(len(p))
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(p) - rank) * p[i]))
        adjusted[i] = running
    return adjusted


def load():
    data = {}
    for d in sorted(glob.glob(os.path.join(ROOT, '*_to_*'))):
        src, tgt = os.path.basename(d).split('_to_')
        for f in sorted(glob.glob(os.path.join(d, '*.video_predictions.parquet'))):
            if '__tta' in f:
                continue
            m = PAT.search(os.path.basename(f))
            if not m or m.group(2) != src:
                continue
            fam, _, reg, seed = m.groups()
            df = pd.read_parquet(f)
            df = df[df.analysis_status == 'analyzed'].set_index('video_id')
            p = df.calibrated_probability.clip(1e-12, 1 - 1e-12)
            df['cal_logit'] = np.log(p / (1 - p))
            data.setdefault((fam, reg, src, tgt), {})[int(seed)] = df
    return data


def ensemble(runs, ids, col='video_logit'):
    return np.mean([runs[s].loc[ids, col].to_numpy() for s in (1, 2, 3)], axis=0)


def lineage_free(src, tgt_frame):
    """Target test videos whose cross-dataset cluster is absent from source train/validation."""
    man = pd.read_parquet(os.path.join(SPLITS, SPLIT_DIR[src], 'split_manifest_v001.parquet'))
    col = 'global_cross_dataset_dependency_cluster'
    if col not in man.columns:
        return None
    seen = set(man.loc[man.partition.isin(['train', 'val']), col].dropna().tolist())
    return ~tgt_frame.global_cluster.isin(seen).to_numpy()


data = load()
conditions = sorted({(s, t) for (_, _, s, t) in data}, key=lambda c: (c[0] != c[1], c))
MODELS = [('swinfusionpp', 'fixed_no_bo', 'sf'), ('swin_b', 'fixed_no_bo', 'swin'), ('video_swin_b', 'fixed_no_bo', 'vswin'),
          ('swinfusionpp', 'dataset_specific_bo', 'sf_bo'), ('topology_control', 'fixed_no_bo', 'topo'),
          ('capacity_control', 'fixed_no_bo', 'cap')]
PAIRS = [('sf', 'swin', 'arch'), ('sf', 'vswin', 'arch'), ('sf_bo', 'swin', 'tuned'), ('sf_bo', 'vswin', 'tuned'),
         ('sf_bo', 'sf', 'tuning_effect'), ('sf', 'topo', 'controls'), ('sf', 'cap', 'controls'),
         ('sf', 'late', 'late_fusion'), ('late', 'swin', 'late_vs_encoder'), ('late', 'vswin', 'late_vs_encoder')]
model_rows, pair_rows = [], []
for src, tgt in conditions:
    present = {tag: data[(fam, reg, src, tgt)] for fam, reg, tag in MODELS if (fam, reg, src, tgt) in data}
    ids = sorted(set.intersection(*[set(r.index) for runs in present.values() for r in runs.values()]))
    base = present['sf'][1].loc[ids]
    y = base.label.to_numpy()
    clusters = base.dependency_cluster.to_numpy()
    samples = cluster_draws(clusters, y)
    scores = {tag: ensemble(runs, ids) for tag, runs in present.items()}
    scores['late'] = (ensemble(present['swin'], ids, 'cal_logit') + ensemble(present['vswin'], ids, 'cal_logit')) / 2
    scores['late_raw'] = (scores['swin'] + scores['vswin']) / 2
    scores['late_rank'] = (rankdata(scores['swin']) + rankdata(scores['vswin'])) / 2
    boot = {tag: np.array([auc(y[s], z[s]) for s in samples]) for tag, z in scores.items()}
    free = lineage_free(src, base) if src != tgt else None
    for tag, z in scores.items():
        lo, hi = interval(boot[tag])
        row = dict(train=SHORT[src], test=SHORT[tgt], model=tag, auc=auc(y, z), ci_low=lo, ci_high=hi,
                   videos=len(ids), fake=int(y.sum()), clusters=len(set(clusters.tolist())))
        if tag in present:
            seeds = [auc(y, present[tag][s].loc[ids, 'video_logit'].to_numpy()) for s in (1, 2, 3)]
            row.update(seed_mean=float(np.mean(seeds)), seed_sd=float(np.std(seeds, ddof=1)))
        if free is not None and free.sum() and len(set(y[free].tolist())) == 2:
            row.update(lineage_free_videos=int(free.sum()), lineage_free_auc=auc(y[free], z[free]))
        model_rows.append(row)
    for a, b, family in PAIRS:
        if a not in scores or b not in scores:
            continue
        lo, hi = interval(boot[a] - boot[b])
        pair_rows.append(dict(family=family, kind='within' if src == tgt else 'transfer', train=SHORT[src], test=SHORT[tgt],
                              a=a, b=b, delta=auc(y, scores[a]) - auc(y, scores[b]), ci_low=lo, ci_high=hi,
                              p_rank=rank_permutation_p(y, scores[a], scores[b], clusters)))
    print('done', SHORT[src], '->', SHORT[tgt], flush=True)

models = pd.DataFrame(model_rows)
pairs = pd.DataFrame(pair_rows)
pairs['holm'] = np.nan
pairs['m'] = 0
for (family, kind), idx in pairs.groupby(['family', 'kind']).groups.items():
    pairs.loc[idx, 'holm'] = holm(pairs.loc[idx, 'p_rank'].to_numpy())
    pairs.loc[idx, 'm'] = len(idx)
os.makedirs(OUT, exist_ok=True)
models.to_csv(os.path.join(OUT, 'model_auc.csv'), index=False)
pairs.to_csv(os.path.join(OUT, 'paired_tests.csv'), index=False)
pd.set_option('display.width', 220)
pd.set_option('display.max_rows', 400)
pd.set_option('display.float_format', lambda v: f'{v:.4f}')
print(models.pivot_table(index=['train', 'test'], columns='model', values='auc', sort=False).to_string())
print(pairs.to_string(index=False))
