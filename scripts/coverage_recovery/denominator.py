"""Manifest membership is fixed before recovery; failures cannot shrink it."""
from collections import Counter
import hashlib
import json
import pyarrow.parquet as pq
import yaml
from scripts.phase_common import ROOT,sha256_file


def inspect_denominator(root=ROOT):
    requestpath=root/'configs/experiments/coverage_recovery_request_v001.yaml'
    request=yaml.safe_load(requestpath.read_text());rows=[];bindings={}
    counts=Counter();roles=Counter()
    for condition in request['conditions']:
        path=root/f'splits/{condition}/split_manifest_v001.parquet'
        bindings[str(path.relative_to(root))]=sha256_file(path)
        values=pq.read_table(path).to_pylist()
        for row in values:
            partition={'val':'validation'}.get(row['partition'],row['partition'])
            if partition not in request['partitions']:raise ValueError('unexpected_manifest_partition')
            if row['dataset_condition']!=condition:raise ValueError('manifest_condition_mismatch')
            counts[(condition,partition)]+=1;roles[(condition,partition,row['experiment_role'])]+=1
            rows.append(dict(file_id=row['file_id'],condition=condition,partition=partition,
                             experiment_role=row['experiment_role'],label=row['label']))
        expected=request['expected_manifest_counts'][condition]
        if len(values)!=expected['total'] or any(counts[(condition,p)]!=expected[p] for p in request['partitions']):
            raise ValueError('frozen_manifest_count_changed')
    if len({r['file_id'] for r in rows})!=len(rows) or len(rows)!=request['expected_total_unique_manifest_ids']:
        raise ValueError('manifest_membership_collision_or_changed_total')
    membership=hashlib.sha256(json.dumps(sorted(rows,key=lambda r:r['file_id']),sort_keys=True,separators=(',',':')).encode()).hexdigest()
    return dict(passed=True,total_unique_manifest_ids=len(rows),membership_sha256=membership,split_sha256=bindings,
        condition_partition_counts=[dict(condition=c,partition=p,count=n) for (c,p),n in sorted(counts.items())],
        condition_partition_role_counts=[dict(condition=c,partition=p,role=r,count=n) for (c,p,r),n in sorted(roles.items())],
        rows=rows,coverage_achieved=False)
