"""Phase 160 logic (v020): source-validation operating points, frozen before test access.

D-11: threshold = argmax source-validation Youden J over candidate logit thresholds
(predict fake when logit >= t); ties resolved to the LOWER threshold.
D-12: one positive temperature fitted only on that checkpoint's source-validation
video logits (NLL); the calibrated probability is 'verified' only when the fit
converges and lowers validation NLL versus T=1, otherwise outputs remain an
explicitly labelled uncalibrated Model Score. Test/target/clip rows are rejected.
"""
import json
import math

import numpy as np

from scripts.phase_common import ROOT, sha256_file

POINTS = ROOT/'results/metrics/source_validation_operating_points_v020.parquet'


def youden_threshold(labels, logits):
    labels = np.asarray(labels, dtype=np.int64)
    logits = np.asarray(logits, dtype=np.float64)
    if set(labels.tolist()) != {0, 1} or not np.isfinite(logits).all():
        raise ValueError('two_class_finite_validation_required')
    positives, negatives = labels.sum(), (1-labels).sum()
    best = None
    for threshold in np.unique(logits):  # ascending: first maximum is the lower threshold
        predicted = logits >= threshold
        j = (predicted & (labels == 1)).sum()/positives-(predicted & (labels == 0)).sum()/negatives
        if best is None or j > best[0]+1e-15:
            best = (float(j), float(threshold))
    return dict(threshold_logit=best[1], youden_j=best[0], tie_rule='lower_threshold', candidates=int(len(np.unique(logits))))


def nll(labels, logits, temperature):
    z = np.asarray(logits, dtype=np.float64)/temperature
    y = np.asarray(labels, dtype=np.float64)
    return float(np.mean(np.logaddexp(0, z)-y*z))


def fit_temperature(labels, logits):
    """Golden-section search on log T in [-4, 4]; deterministic."""
    lo, hi = -4.0, 4.0
    ratio = (math.sqrt(5)-1)/2
    a, b = hi-ratio*(hi-lo), lo+ratio*(hi-lo)
    fa, fb = nll(labels, logits, math.exp(a)), nll(labels, logits, math.exp(b))
    for _ in range(200):
        if fa < fb:
            hi, b, fb = b, a, fa
            a = hi-ratio*(hi-lo)
            fa = nll(labels, logits, math.exp(a))
        else:
            lo, a, fa = a, b, fb
            b = lo+ratio*(hi-lo)
            fb = nll(labels, logits, math.exp(b))
        if hi-lo < 1e-10:
            break
    log_t = (lo+hi)/2
    temperature = math.exp(log_t)
    converged = hi-lo < 1e-6 and -3.99 < log_t < 3.99
    before, after = nll(labels, logits, 1.0), nll(labels, logits, temperature)
    verified = bool(converged and after < before)
    return dict(temperature=temperature if verified else None, fitted_temperature=temperature, converged=converged,
                validation_nll_uncalibrated=before, validation_nll_calibrated=after, calibration_verified=verified,
                displayed_value='Validation-Calibrated Estimated Probability' if verified else 'Model Score (uncalibrated)')


def operating_point(videos, *, checkpoint_sha256, source_condition, split_sha256, run_id):
    """One operating point from exactly one source-validation row per video."""
    seen = set()
    labels, logits = [], []
    for video in videos:
        run = video['run']
        if run['partition'] != 'validation' or run['condition'] != source_condition:
            raise ValueError('only_source_validation_rows_allowed')
        if run['checkpoint_sha256'] != checkpoint_sha256:
            raise ValueError('checkpoint_mismatch')
        if video['video_id'] in seen:
            raise ValueError('duplicate_validation_video')
        seen.add(video['video_id'])
        if video['analysis_status'] == 'analyzed':
            labels.append(int(video['label']))
            logits.append(float(video['video_logit']))
    threshold = youden_threshold(labels, logits)
    calibration = fit_temperature(labels, logits)
    return dict(operating_point_id=f'op_v020_{run_id}', run_id=run_id, source_condition=source_condition,
                checkpoint_sha256=checkpoint_sha256, source_split_sha256=split_sha256, n_validation_videos=len(seen),
                n_analyzed=len(labels), **threshold, **calibration, fitting='source_validation_video_logits_only')


def load_frozen():
    import pyarrow.parquet as pq
    rows = pq.read_table(POINTS).to_pylist()
    receipt = json.loads(POINTS.with_suffix('.json').read_text())
    if sha256_file(POINTS) != receipt['sha256']:
        raise ValueError('operating_point_registry_changed')
    return {r['run_id']: r for r in rows}
