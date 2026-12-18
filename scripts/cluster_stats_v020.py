"""D-40 / D-19 statistics (v020): cluster-aware uncertainty, paired effects, Holm.

- Class-preserving cluster bootstrap: clusters are grouped by class composition
  (all-real, all-fake, mixed) and resampled with replacement within each group, so
  class balance is preserved; >= 5000 draws; indices frozen by seed and saved.
- Paired ROC-AUC differences use the SAME cluster draws for both models on the
  common analyzed videos.
- Cluster-level paired permutation test: for each cluster, the two models' logits
  are swapped jointly with probability 1/2 (fixed seed, >= 5000 permutations).
- Seeds are never stacked as extra videos: per-seed metrics -> mean +/- SD; the
  three-seed ensemble averages video logits before thresholding.
- Holm adjustment within each predeclared family.
"""
import numpy as np
from sklearn.metrics import roc_auc_score

DRAWS = 5000
SEED = 20260930


def cluster_draws(clusters, labels, draws=DRAWS, seed=SEED):
    """Frozen class-preserving cluster resamples -> list of video index arrays."""
    clusters = np.asarray(clusters)
    labels = np.asarray(labels)
    unique = sorted(set(clusters.tolist()))
    members = {c: np.flatnonzero(clusters == c) for c in unique}
    kind = {c: ('mixed' if len(set(labels[members[c]].tolist())) > 1 else ('fake' if labels[members[c]][0] == 1 else 'real')) for c in unique}
    groups = {k: [c for c in unique if kind[c] == k] for k in ('real', 'fake', 'mixed')}
    rng = np.random.default_rng(seed)
    samples = []
    for _ in range(draws):
        chosen = []
        for group in groups.values():
            if group:
                picks = rng.integers(0, len(group), len(group))
                chosen.extend(members[group[i]] for i in picks)
        samples.append(np.concatenate(chosen))
    return samples, dict(clusters=len(unique), groups={k: len(v) for k, v in groups.items()}, draws=draws, seed=seed)


def safe_auc(labels, logits):
    if len(set(np.asarray(labels).tolist())) < 2:
        return float('nan')
    return float(roc_auc_score(labels, logits))


def bootstrap_interval(labels, logits, samples, metric=safe_auc):
    labels, logits = np.asarray(labels), np.asarray(logits)
    values = np.array([metric(labels[s], logits[s]) for s in samples])
    values = values[np.isfinite(values)]
    return dict(estimate=metric(labels, logits), ci_low=float(np.percentile(values, 2.5)),
                ci_high=float(np.percentile(values, 97.5)), valid_draws=int(len(values)))


def paired_auc_difference(labels, logits_a, logits_b, samples):
    labels, a, b = np.asarray(labels), np.asarray(logits_a), np.asarray(logits_b)
    diffs = np.array([safe_auc(labels[s], a[s])-safe_auc(labels[s], b[s]) for s in samples])
    diffs = diffs[np.isfinite(diffs)]
    estimate = safe_auc(labels, a)-safe_auc(labels, b)
    p_boot = float(min(1.0, 2*min((diffs <= 0).mean(), (diffs >= 0).mean())))
    return dict(auc_difference=estimate, ci_low=float(np.percentile(diffs, 2.5)), ci_high=float(np.percentile(diffs, 97.5)),
                bootstrap_two_sided_p=p_boot, valid_draws=int(len(diffs)))


def cluster_permutation_test(labels, logits_a, logits_b, clusters, permutations=DRAWS, seed=SEED+1):
    labels, a, b, clusters = map(np.asarray, (labels, logits_a, logits_b, clusters))
    observed = safe_auc(labels, a)-safe_auc(labels, b)
    unique = sorted(set(clusters.tolist()))
    index = {c: np.flatnonzero(clusters == c) for c in unique}
    rng = np.random.default_rng(seed)
    extreme = 0
    for _ in range(permutations):
        swap = np.zeros(len(labels), dtype=bool)
        for c, flip in zip(unique, rng.integers(0, 2, len(unique))):
            if flip:
                swap[index[c]] = True
        pa, pb = np.where(swap, b, a), np.where(swap, a, b)
        if abs(safe_auc(labels, pa)-safe_auc(labels, pb)) >= abs(observed)-1e-15:
            extreme += 1
    return dict(observed_auc_difference=observed, permutation_p=(extreme+1)/(permutations+1), permutations=permutations,
                clusters=len(unique), seed=seed)


def holm(pvalues):
    """Holm step-down adjusted p-values, same order as input."""
    order = np.argsort(pvalues)
    m = len(pvalues)
    adjusted = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m-rank)*pvalues[i]))
        adjusted[i] = running
    return adjusted.tolist()


def seed_summary(values):
    values = np.asarray(values, dtype=np.float64)
    return dict(mean=float(values.mean()), sd=float(values.std(ddof=1)) if len(values) > 1 else float('nan'), seeds=int(len(values)))
