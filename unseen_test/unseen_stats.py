"""Statistics for the unseen-manipulation test. Follows ANALYSIS_PLAN.md.

    python unseen_stats.py SCORES_DIR OUT_DIR [--fake]      (--fake: self-test on random scores)

SCORES_DIR holds one parquet per run: run_id, video_id, kind, label, cluster, video_logit.
Resampling, rank test and Holm adjustment are the functions of paper/analysis/gate_stats.py.
"""
import glob, os, re, sys
import numpy as np
import pandas as pd
from scipy.stats import rankdata

DRAWS, SEED = 5000, 20260930
TYPES = ['Face2Face', 'FaceSwap', 'NeuralTextures', 'FaceShifter']
SHORT = {'ffpp_c23': 'C23', 'ffpp_c40': 'C40', 'celeb_df_v2': 'CDF', 'deeperforensics_1_0': 'DFo'}
TAG = {'swinfusionpp': 'sf', 'swin_b': 'swin', 'video_swin_b': 'vswin', 'topology_control': 'topology',
       'capacity_control': 'capacity', 'gate_lr30': 'gate_lr30', 'gate_open': 'gate_open'}
PAT = re.compile(r'principal_(swinfusionpp|swin_b|video_swin_b|topology_control|capacity_control|gate_lr30|gate_open)_'
                 r'(ffpp_c23|ffpp_c40|celeb_df_v2|deeperforensics_1_0)_fixed_no_bo_s(\d)_v002$')


def auc(y, s):
    n1 = int(y.sum()); n0 = len(y) - n1
    return float((rankdata(s)[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def auc_rows(y, m):
    n1 = int(y.sum()); n0 = len(y) - n1
    return (rankdata(m, axis=1)[:, y == 1].sum(axis=1) - n1 * (n1 + 1) / 2) / (n1 * n0)


def holm(p):
    p = np.asarray(p, float); order = np.argsort(p); adjusted = np.empty(len(p)); running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(p) - rank) * p[i])); adjusted[i] = running
    return adjusted


class Bench:
    """Scores of every model on the reals plus each type's fakes, with shared clusters."""

    def __init__(self, table):
        self.info = table.drop_duplicates('video_id').set_index('video_id')[['kind', 'label', 'cluster']].sort_index()
        self.sets = {t: self.info.index[(self.info.kind == t) | (self.info.label == 0)] for t in TYPES}
        self.clusters = np.array(sorted(self.info.cluster.unique()))
        pos = {c: i for i, c in enumerate(self.clusters)}
        self.y = {t: self.info.loc[v, 'label'].to_numpy() for t, v in self.sets.items()}
        self.c = {t: self.info.loc[v, 'cluster'].map(pos).to_numpy() for t, v in self.sets.items()}
        rng = np.random.default_rng(SEED)
        self.draws = rng.integers(0, len(self.clusters), (DRAWS, len(self.clusters)))
        self.members = {t: [np.flatnonzero(self.c[t] == i) for i in range(len(self.clusters))] for t in TYPES}

    def s(self, series, t):
        return series.loc[self.sets[t]].to_numpy()

    def aucs(self, series):
        return {t: auc(self.y[t], self.s(series, t)) for t in TYPES}

    def boot(self, series):
        out = {t: np.empty(DRAWS) for t in TYPES}
        for t in TYPES:
            z, y = self.s(series, t), self.y[t]
            for i, d in enumerate(self.draws):
                idx = np.concatenate([self.members[t][j] for j in d])
                out[t][i] = auc(y[idx], z[idx])
        return out

    def permutation(self, a, b):
        """p for the mean over types (cluster labels swapped jointly) and for each type."""
        ra = {t: rankdata(self.s(a, t)) for t in TYPES}; rb = {t: rankdata(self.s(b, t)) for t in TYPES}
        obs = {t: auc(self.y[t], ra[t]) - auc(self.y[t], rb[t]) for t in TYPES}
        obs_mean = np.mean(list(obs.values())); rng = np.random.default_rng(SEED + 1)
        hit = dict.fromkeys(TYPES, 0); hit_mean = 0
        for start in range(0, DRAWS, 500):
            n = min(500, DRAWS - start); flip = rng.integers(0, 2, (n, len(self.clusters))).astype(bool); total = 0
            for t in TYPES:
                w = flip[:, self.c[t]]
                d = auc_rows(self.y[t], np.where(w, rb[t], ra[t])) - auc_rows(self.y[t], np.where(w, ra[t], rb[t]))
                hit[t] += int((np.abs(d) >= abs(obs[t]) - 1e-15).sum()); total = total + d / len(TYPES)
            hit_mean += int((np.abs(total) >= abs(obs_mean) - 1e-15).sum())
        return (hit_mean + 1) / (DRAWS + 1), {t: (hit[t] + 1) / (DRAWS + 1) for t in TYPES}


def analyse(table, out):
    bench = Bench(table); models, seeds = {}, []
    for run, g in table.groupby('run_id'):
        family, source, seed = PAT.match(run).groups()
        if set(g.video_id) != set(bench.info.index): raise ValueError('incomplete run ' + run)
        series = g.set_index('video_id').video_logit; models.setdefault((SHORT[source], TAG[family]), {})[int(seed)] = series
        seeds += [dict(train=SHORT[source], model=TAG[family], seed=int(seed), type=t, auc=v) for t, v in bench.aucs(series).items()]
    ens, boots, rows = {}, {}, []
    for key, runs in sorted(models.items()):
        if set(runs) != {1, 2, 3}: raise ValueError(f'three seeds required: {key}')
        ens[key] = sum(runs[s].loc[bench.info.index] for s in (1, 2, 3)) / 3; boots[key] = bench.boot(ens[key])
        a = bench.aucs(ens[key]); m = np.mean([boots[key][t] for t in TYPES], axis=0)
        rows.append(dict(train=key[0], model=key[1], type='mean', auc=np.mean(list(a.values())), ci_low=np.percentile(m, 2.5), ci_high=np.percentile(m, 97.5)))
        rows += [dict(train=key[0], model=key[1], type=t, auc=a[t], ci_low=np.percentile(boots[key][t], 2.5), ci_high=np.percentile(boots[key][t], 97.5)) for t in TYPES]
    plan = [('sf', 'swin', 'primary'), ('sf', 'vswin', 'primary'), ('sf', 'topology', 'sf_vs_topology'),
            ('topology', 'swin', 'topology_vs_encoders'), ('topology', 'vswin', 'topology_vs_encoders'),
            ('gate_lr30', 'topology', 'open_gates_vs_topology'), ('gate_open', 'topology', 'open_gates_vs_topology')]
    pairs = []
    for train in SHORT.values():
        for a, b, family in plan:
            if (train, a) not in ens or (train, b) not in ens: continue
            A, B = ens[train, a], ens[train, b]; p_mean, p_type = bench.permutation(A, B)
            d = {t: boots[train, a][t] - boots[train, b][t] for t in TYPES}; dm = np.mean(list(d.values()), axis=0)
            aa, ab = bench.aucs(A), bench.aucs(B)
            pairs.append(dict(family=family, train=train, a=a, b=b, type='mean', delta=np.mean([aa[t] - ab[t] for t in TYPES]),
                              ci_low=np.percentile(dm, 2.5), ci_high=np.percentile(dm, 97.5), p=p_mean))
            if family == 'primary':
                pairs += [dict(family='per_type', train=train, a=a, b=b, type=t, delta=aa[t] - ab[t], ci_low=np.percentile(d[t], 2.5),
                               ci_high=np.percentile(d[t], 97.5), p=p_type[t]) for t in TYPES]
    pairs = pd.DataFrame(pairs)
    for _, idx in pairs.groupby('family').groups.items():
        pairs.loc[idx, 'holm'] = holm(pairs.loc[idx, 'p'].to_numpy()); pairs.loc[idx, 'm'] = len(idx)
    os.makedirs(out, exist_ok=True)
    pd.DataFrame(rows).to_csv(f'{out}/unseen_model_auc.csv', index=False); pairs.to_csv(f'{out}/unseen_paired_tests.csv', index=False)
    pd.DataFrame(seeds).to_csv(f'{out}/unseen_seed_auc.csv', index=False)
    return pd.DataFrame(rows), pairs


if __name__ == '__main__':
    if '--fake' in sys.argv:
        rng = np.random.default_rng(1); rows = []
        cl = [f'p{i:02d}' for i in range(70)]
        vids = [(f'r{i}', 'real', 0, cl[i // 2]) for i in range(140)] + [(f'{t}{i}', t, 1, cl[i // 2]) for t in TYPES for i in range(140)]
        for fam, gain in (('swinfusionpp', 1.2), ('swin_b', 0.5), ('video_swin_b', 1.2), ('topology_control', 1.2)):
            for s in (1, 2, 3):
                rows += [dict(run_id=f'principal_{fam}_ffpp_c23_fixed_no_bo_s{s}_v002', video_id=v, kind=k, label=l, cluster=c,
                              video_logit=gain * l + rng.normal()) for v, k, l, c in vids]
        table = pd.DataFrame(rows)
    else:
        table = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(sys.argv[1] + '/*.parquet'))])
    m, p = analyse(table, sys.argv[2])
    pd.set_option('display.width', 220); pd.set_option('display.max_rows', 400)
    print(m.pivot_table(index=['train', 'type'], columns='model', values='auc', sort=False).round(4).to_string())
    print(p.round(4).to_string(index=False))
