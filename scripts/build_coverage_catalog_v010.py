"""Post-audit compact metadata indexes; no pixel reads or training acceptance."""
from collections import defaultdict
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import time

import pyarrow as pa
import pyarrow.parquet as pq

from scripts.phase_common import ROOT,atomic_write_json,sha256_file,utc_now
from scripts.coverage_population_v008 import RUN,FREEZE,load_rows,check_code,require_measurement_row

TARGET=ROOT/'artifacts/preprocessing/coverage_catalog_v010'
SCHEMA=pa.schema([(name,pa.string()) for name in ('clip_id','video_id','condition','partition','experiment_role',
    'dependency_cluster','source_group','cache_key','policy_sha256')]+[
    ('label',pa.int8()),('start_index',pa.int32()),('clip_offset',pa.int32())])


def compact_clips(row,audit,clips,context_sha256):
    if len(clips)!=len(audit['valid_clip_starts']) or [c['start_index'] for c in clips]!=audit['valid_clip_starts']:
        raise ValueError('catalog_clip_order_mismatch')
    if not row.get('dependency_cluster'):raise ValueError('catalog_sampling_group_missing')
    result=[]
    for offset,clip in enumerate(clips):
        if (clip['video_id'],clip['partition'],clip['class_label'])!=(row['file_id'],row['partition'],row['label_name']):
            raise ValueError('catalog_clip_membership_mismatch')
        result.append(dict(clip_id=context_sha256+':'+row['file_id']+':'+str(clip['start_index']),
            video_id=row['file_id'],condition=row['dataset_condition'],partition=row['partition'],
            experiment_role=row['experiment_role'],dependency_cluster=row['dependency_cluster'],source_group=row['source_group'],
            cache_key=audit['cache_key'],policy_sha256=audit['policy_sha256'],label=row['label'],
            start_index=clip['start_index'],clip_offset=offset))
    return result


def main():
    receipt_path=ROOT/'reports/audit/coverage_population_v008.json'
    if TARGET.exists():raise FileExistsError('preserve_compact_catalog')
    while not receipt_path.exists():
        observed=subprocess.run(['supervisorctl','status','original_coverage_population_v008'],capture_output=True,text=True,timeout=5)
        fields=observed.stdout.split()
        if len(fields)<2 or fields[1] not in ('STARTING','RUNNING'):
            raise RuntimeError('population_not_live_and_independent_audit_missing')
        print(json.dumps(dict(at=utc_now(),waiting_on=fields[0],state=fields[1])),flush=True);time.sleep(30)
    receipt=json.loads(receipt_path.read_text());context=json.loads(FREEZE.read_text())
    if not receipt['passed_record_and_replay_audit'] or receipt['audited']!=22529 or receipt['context_sha256']!=context['context_sha256']:
        raise ValueError('complete_bound_population_audit_required')
    check_code(context)
    rows,denominator,outcomes_hash=load_rows()
    if denominator!=context['denominator'] or outcomes_hash!=context['outcomes_sha256']:raise ValueError('catalog_input_population_changed')
    groups={}
    for name in denominator['split_sha256']:
        for row in pq.read_table(ROOT/name,columns=['file_id','dependency_cluster','primary_include']).to_pylist():
            groups[row['file_id']]=row
    for row in rows:row.update({k:groups[row['file_id']][k] for k in ('dependency_cluster','primary_include')})
    if shutil.disk_usage(ROOT).used>=385_000_000_000:raise RuntimeError('catalog_disk_headroom_required')
    temporary=Path(tempfile.mkdtemp(prefix='.coverage_catalog_v010_',dir=TARGET.parent))
    writers={};buffers=defaultdict(list);counts=defaultdict(lambda:dict(videos=0,ready=0,clips=0,expanded_pixel_bytes=0));videos=[]
    def flush(key):
        if buffers[key]:writers[key].write_table(pa.Table.from_pylist(buffers[key],schema=SCHEMA));buffers[key].clear()
    try:
        for row in sorted(rows,key=lambda r:r['file_id']):
            require_measurement_row(row,context)
            record=json.loads((RUN/'outcomes'/(row['file_id']+'.json')).read_text())
            if record['context_sha256']!=context['context_sha256']:raise ValueError('catalog_outcome_context_changed')
            key=(row['dataset_condition'],row['partition'],row['experiment_role']);count=counts[key];count['videos']+=1
            video=dict(file_id=row['file_id'],condition=key[0],partition=key[1],experiment_role=key[2],
                label=row['label'],primary_include=row['primary_include'],dependency_cluster=row['dependency_cluster'],
                source_group=row['source_group'],source_sha256=row['source_sha256'],candidate_ready=record['candidate_ready'])
            if record['candidate_ready']:
                values={}
                for kind,proof in record['records'].items():
                    path=ROOT/proof['path']
                    if path.resolve()!=(RUN/'records'/row['file_id']/(kind+'.json')).resolve() or sha256_file(path)!=proof['sha256']:
                        raise ValueError('catalog_record_binding_changed')
                    values[kind]=json.loads(path.read_text())
                compact=compact_clips(row,values['audit'],values['clips'],context['context_sha256'])
                if key not in writers:
                    path=temporary/('__'.join(key)+'.parquet');writers[key]=pq.ParquetWriter(path,SCHEMA,compression='zstd')
                buffers[key].extend(compact)
                if len(buffers[key])>=4096:flush(key)
                pixel_bytes=len(values['recipe']['frames'])*224*224*3
                if pixel_bytes!=record['expanded_pixel_bytes']:raise ValueError('catalog_pixel_size_mismatch')
                count['ready']+=1;count['clips']+=len(compact);count['expanded_pixel_bytes']+=pixel_bytes
                video.update(records=record['records'],anchor_starts=values['audit']['anchor_starts'],expanded_pixel_bytes=pixel_bytes)
            videos.append(video)
        for key in writers:flush(key)
    finally:
        for writer in writers.values():writer.close()
    if len(videos)!=22529 or len({r['file_id'] for r in videos})!=22529:raise ValueError('catalog_denominator_mismatch')
    sizes=[]
    for condition in sorted({r['dataset_condition'] for r in rows}):
        primary=[v for v in videos if v['condition']==condition and v['partition'] in ('train','validation') and v['primary_include']]
        raw=sum(v.get('expanded_pixel_bytes',0) for v in primary)
        sizes.append(dict(condition=condition,primary_train_validation_videos=len(primary),ready=sum(v['candidate_ready'] for v in primary),
            exact_ready_crop_bytes=raw,estimated_npy_bytes=raw+len(primary)*128,
            all_primary_ready=all(v['candidate_ready'] for v in primary),
            fits_28_decimal_GB_shared_pool_if_all_ready=all(v['candidate_ready'] for v in primary) and raw+len(primary)*128<=28_000_000_000))
    atomic_write_json(temporary/'videos.json',videos)
    files={p.name:dict(bytes=p.stat().st_size,sha256=sha256_file(p)) for p in temporary.iterdir() if p.is_file()}
    report=dict(at=utc_now(),status='AUDITED_MEASUREMENT_INDEX_NOT_TRAINING_ACCEPTANCE',videos=len(videos),
        input_audit_sha256=sha256_file(receipt_path),measurement_context_sha256=context['context_sha256'],files=files,
        groups=[dict(condition=c,partition=p,role=r,**n) for (c,p,r),n in sorted(counts.items())],active_condition_sizes=sizes,
        source_pixels_read=False,full_dataset_coverage_accepted=False,new_hpo_authorized=False,
        code_sha256=sha256_file(ROOT/'scripts/build_coverage_catalog_v010.py'),
        limitations=['Pool-size metadata only; runtime physical RAM, shared-memory and GPU headroom still require checks.',
                     'Unresolved videos remain in videos.json and counts; no fabricated clips.',
                     'Compact clips reference per-video records; avoid duplicating full frame dictionaries in loader workers.'])
    atomic_write_json(temporary/'context.json',report);temporary.rename(TARGET)
    print(json.dumps(dict(videos=len(videos),active_condition_sizes=sizes,catalog=str(TARGET.relative_to(ROOT)))),flush=True)


if __name__=='__main__':main()
