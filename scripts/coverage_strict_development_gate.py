"""Metadata-only prospective gate; neither pixel access nor untouched-data certification."""
from collections import Counter
import json
from pathlib import Path

import pyarrow.parquet as pq

from scripts.coverage_recovery.denominator import inspect_denominator
from scripts.phase_common import ROOT, atomic_write_json, sha256_file, utc_now


def select_development(rows):
    """Exclude entire connected components touching any validation/test partition.

    Connections use recorded global lineage, exact physical ID, and content hash.
    Unknown lineage or physical identity makes this prospective screen fail closed.
    Numeric identity strings are NOT presumed comparable across datasets.
    """
    ids = [r['file_id'] for r in rows]
    if len(set(ids)) != len(ids):
        raise ValueError('duplicate_manifest_id')
    parent = {i: i for i in ids}

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    seen = {}
    for r in rows:
        if r['partition'] not in ('train', 'val', 'validation', 'test'):
            raise ValueError('unknown_partition')
        for key in ('global_cross_dataset_dependency_cluster', 'physical_file_id', 'source_sha256'):
            value = r.get(key)
            if not value:
                raise ValueError('missing_required_source_metadata:' + key)
            token = (key, value)
            if token in seen:
                parent[root(r['file_id'])] = root(seen[token])
            else:
                seen[token] = r['file_id']
    protected = {root(r['file_id']) for r in rows if r['partition'] != 'train'}
    candidates = [r for r in rows if r['dataset_condition'] == 'ffpp_deepfakes_hq'
                  and r['partition'] == 'train' and r['experiment_role'] == 'primary']
    allowed = sorted(r['file_id'] for r in candidates if root(r['file_id']) not in protected)
    excluded = sorted(r['file_id'] for r in candidates if root(r['file_id']) in protected)
    return dict(allowed_development_ids=allowed, excluded_development_ids=excluded,
                candidate_rows=len(candidates), allowed_rows=len(allowed),
                excluded_rows=len(excluded),
                allowed_components=len({root(i) for i in allowed}))


def main():
    target = ROOT / 'reports/audit/coverage_strict_development_gate_v006.json'
    if target.exists():
        raise FileExistsError('preserve_immutable_gate_receipt')
    denominator = inspect_denominator()
    outcome_path = ROOT / 'artifacts/preprocessing/indexes_v002/analysis_outcomes_v002.parquet'
    outcomes = pq.read_table(outcome_path).to_pylist()
    by_id = {r['file_id']: r for r in outcomes}
    if len(by_id) != len(outcomes):
        raise ValueError('duplicate_outcome_id')
    rows = []
    for name in denominator['split_sha256']:
        for row in pq.read_table(ROOT / name).to_pylist():
            old = by_id[row['file_id']]
            for key in ('dataset_condition', 'label', 'experiment_role', 'relative_path'):
                if row[key] != old[key]:
                    raise ValueError('outcome_manifest_mismatch:' + key)
            normalize = lambda p: 'validation' if p == 'val' else p
            if normalize(row['partition']) != normalize(old['partition']):
                raise ValueError('outcome_partition_mismatch')
            rows.append(dict(row, source_sha256=old['source_sha256']))
    result = select_development(rows)
    allowed = set(result['allowed_development_ids'])
    classes = Counter(r['label'] for r in rows if r['file_id'] in allowed)
    failures = Counter(by_id[i]['reason_code'] for i in allowed)
    report = dict(at=utc_now(), status='PROSPECTIVE_METADATA_GATE_ONLY',
                  coverage_denominator=denominator['total_unique_manifest_ids'],
                  membership_sha256=denominator['membership_sha256'],
                  split_sha256=denominator['split_sha256'],
                  outcomes_sha256=sha256_file(outcome_path),
                  script_sha256=sha256_file(Path(__file__)), **result,
                  allowed_class_counts=dict(classes), allowed_outcome_reason_counts=dict(failures),
                  pixel_access_performed=False, splits_modified=False,
                  coverage_accepted=False, untouched_evaluation_certified=False,
                  production_policy_frozen=False,
                  limitations=[
                      'Recorded linkage screen does not resolve unknown real-world or donor identities.',
                      'Historical pooled preprocessing development and model selection remain disclosed.',
                      'Allowed means prospectively disjoint from recorded held-out lineage, not unseen.',
                      'All 22529 manifest videos remain required for preprocessing coverage.',
                      'Independent evaluation provenance and policy freeze are separate required gates.'])
    atomic_write_json(target, report)
    print(json.dumps({k: v for k, v in report.items() if not k.endswith('_ids')}, indent=2))


if __name__ == '__main__':
    main()
