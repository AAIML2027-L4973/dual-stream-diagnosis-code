"""Independent metadata/clip audit and second source replay of eligible development."""
import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
import json
import multiprocessing
from pathlib import Path
import subprocess
import time

import pyarrow.parquet as pq

from scripts.phase_common import ROOT,atomic_write_json,sha256_file,utc_now
from scripts.coverage_strict_development_gate import select_development
from scripts.coverage_frame_recipe_v007 import regenerate
from swinfusionpp.data.evaluation_anchors import anchor_starts

RUN=ROOT/'artifacts/pilots/coverage_source_population_v007'


def inspect_records(row,audit,clips,recipe):
    for key in ('file_id','dataset_condition','partition','experiment_role','source_sha256'):
        if audit[key]!=row[key]:raise ValueError('audit_manifest_mismatch:'+key)
    if row['partition']!='train' or row['dataset_condition']!='ffpp_deepfakes_hq':
        raise ValueError('source_training_required')
    if recipe['file_id']!=row['file_id'] or recipe['source_sha256']!=row['source_sha256'] or recipe['source_relative_path']!=row['relative_path']:
        raise ValueError('recipe_source_mismatch')
    if recipe['policy_sha256']!=audit['policy_sha256']:raise ValueError('recipe_policy_mismatch')
    indices=audit['selected_frame_indices'];native=audit['native_frame_indices']
    timestamps=audit['selected_source_timestamps'];requested=audit['requested_timestamps']
    if not indices or indices!=sorted(set(indices)) or native!=sorted(set(native)):
        raise ValueError('invalid_frame_order')
    if any(len(x)!=len(indices) for x in (native,timestamps,audit['frame_pixel_sha256'],recipe['frames'])):
        raise ValueError('frame_metadata_length_mismatch')
    if any(i<0 or i>=len(requested) for i in indices):raise ValueError('frame_index_out_of_range')
    if any(a>=b for values in (timestamps,requested) for a,b in zip(values,values[1:])):
        raise ValueError('nonmonotonic_timestamps')
    for position,frame in enumerate(recipe['frames']):
        if (frame['native_index'],frame['timestamp_seconds'],frame['pixel_sha256'])!=(native[position],timestamps[position],audit['frame_pixel_sha256'][position]):
            raise ValueError('recipe_frame_binding_mismatch')
    available=set(indices);starts=[]
    for start in range(max(0,len(requested)-15)):
        present=[i for i in range(start,start+16) if i in available]
        gap=longest=0
        for i in range(start,start+16):
            gap=0 if i in available else gap+1;longest=max(longest,gap)
        if len(present)>=14 and longest<=2:starts.append(start)
    if len(starts)<7 or audit['valid_clip_starts']!=starts or [c['start_index'] for c in clips]!=starts:
        raise ValueError('clip_starts_mismatch')
    if audit['anchor_starts']!=list(anchor_starts(starts,7)):raise ValueError('anchor_mismatch')
    mapping={index:p for p,index in enumerate(indices)}
    metadata=dict(dataset=row['dataset_condition'],partition=row['partition'],class_label=row['label_name'],
                  source_group=row['source_group'],identity_group=row['identity_group'] or '',
                  video_id=row['file_id'],derivative_id=row['derivative_group'],evidence_status='valid')
    for clip in clips:
        if any(clip[k]!=v for k,v in metadata.items()):raise ValueError('clip_manifest_mismatch')
        if len(clip['frames'])!=16:raise ValueError('clip_frame_count_mismatch')
        start=clip['start_index'];present=[i for i in range(start,start+16) if i in available]
        if clip['original_valid_frame_count']!=len(present):raise ValueError('original_valid_count_mismatch')
        for offset,reference in enumerate(clip['frames']):
            index=start+offset;source=min(present,key=lambda i:(abs(i-index),i))
            expected=dict(position=offset,requested_timestamp_seconds=requested[index],source_timestamp_seconds=timestamps[mapping[source]],
                          source_frame_key=f"{audit['cache_key']}:{mapping[source]}",is_filled_repeat=index not in available,
                          fill_distance_positions=abs(source-index))
            if reference!=expected:raise ValueError('clip_frame_reference_mismatch')


def verify_one(item):
    row,record,context=item
    if record['context_sha256']!=context['context_sha256'] or record['source_sha256']!=row['source_sha256']:
        raise ValueError('outcome_binding_mismatch')
    for attempt in record['attempts']:
        if sha256_file(ROOT/attempt['report'])!=attempt['report_sha256']:raise ValueError('tier_report_changed')
    if not record['candidate_ready']:
        return dict(file_id=row['file_id'],candidate_ready=False,unresolved_retained=True)
    if set(record['records'])!={'recipe','audit','clips'}:raise ValueError('record_set_mismatch')
    values={}
    for kind,proof in record['records'].items():
        path=ROOT/proof['path'];expected=RUN/'records'/row['file_id']/(kind+'.json')
        if path.resolve()!=expected.resolve() or path.is_symlink():raise ValueError('unexpected_record_path')
        if sha256_file(path)!=proof['sha256']:raise ValueError('record_hash_changed')
        values[kind]=json.loads(path.read_text())
    if values['audit']['policy_sha256']!=context['stage_sha256'][record['tier']]:raise ValueError('stage_binding_mismatch')
    inspect_records(row,values['audit'],values['clips'],values['recipe'])
    report=json.loads((ROOT/record['attempts'][-1]['report']).read_text())
    if report['tracking']['selected']['selected_indices']!=values['audit']['selected_frame_indices']:
        raise ValueError('selected_track_mismatch')
    pixels=regenerate(values['recipe'])
    return dict(file_id=row['file_id'],candidate_ready=True,clips=len(values['clips']),frames=len(pixels),
                exact_source_pixels_regenerated=True,recipe_sha256=record['records']['recipe']['sha256'])


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--wait',action='store_true');args=parser.parse_args()
    while not (RUN/'summary.json').exists():
        if not args.wait:raise RuntimeError('source_job_not_complete')
        p=subprocess.run(['supervisorctl','status','original_coverage_source_v007'],capture_output=True,text=True)
        fields=p.stdout.split()
        if len(fields)<2 or fields[1] not in ('RUNNING','STARTING'):raise RuntimeError('source_job_not_live_and_summary_missing')
        print(json.dumps(dict(at=utc_now(),waiting_on='original_coverage_source_v007',state=fields[1])),flush=True)
        time.sleep(10)
    target=ROOT/'reports/audit/coverage_source_population_v007.json'
    if target.exists():raise FileExistsError('preserve_independent_source_audit')
    context=json.loads((RUN/'context.json').read_text());summary=json.loads((RUN/'summary.json').read_text())
    if summary['context_sha256']!=context['context_sha256'] or not summary['completed']:raise ValueError('terminal_binding_mismatch')
    for name,expected in dict(context['base_contract']['scientific_code_sha256'],**context['sources']).items():
        if sha256_file(ROOT/name)!=expected:raise ValueError('scientific_source_changed')
    gate_path=ROOT/'reports/audit/coverage_strict_development_gate_v006.json'
    if sha256_file(gate_path)!=context['gate_sha256']:raise ValueError('gate_changed')
    gate=json.loads(gate_path.read_text());op=ROOT/'artifacts/preprocessing/indexes_v002/analysis_outcomes_v002.parquet'
    if sha256_file(op)!=gate['outcomes_sha256']:raise ValueError('source_metadata_changed')
    by_id={r['file_id']:r for r in pq.read_table(op).to_pylist()};rows=[]
    for name,expected in gate['split_sha256'].items():
        if sha256_file(ROOT/name)!=expected:raise ValueError('split_changed')
        rows.extend(dict(r,source_sha256=by_id[r['file_id']]['source_sha256']) for r in pq.read_table(ROOT/name).to_pylist())
    if select_development(rows)['allowed_development_ids']!=context['chosen_ids']:raise ValueError('source_gate_replay_changed')
    records=[json.loads(p.read_text()) for p in sorted((RUN/'outcomes').glob('*.json'))]
    if len(records)!=len(context['chosen_ids']) or {r['file_id'] for r in records}!=set(context['chosen_ids']):
        raise ValueError('incomplete_or_duplicate_development_outcomes')
    results=[]
    with ProcessPoolExecutor(max_workers=6,mp_context=multiprocessing.get_context('spawn')) as pool:
        for future in as_completed([pool.submit(verify_one,(by_id[r['file_id']],r,context)) for r in records]):
            results.append(future.result())
            if len(results)%50==0:print(json.dumps(dict(audited=len(results),total=len(records))),flush=True)
    ready=sum(r['candidate_ready'] for r in results)
    if ready!=summary['candidate_ready']:raise ValueError('summary_count_mismatch')
    result=dict(at=utc_now(),passed_consistency_and_regeneration_audit=True,development_videos=len(results),
                candidate_ready=ready,all_source_development_ready=ready==len(results),
                unresolved_ids=[r['file_id'] for r in results if not r['candidate_ready']],
                source_context_sha256=context['context_sha256'],summary_sha256=sha256_file(RUN/'summary.json'),
                auditor_sha256=sha256_file(Path(__file__)),full_dataset_coverage_accepted=False,
                untouched_evaluation_certified=False,quality_review_complete=False,rows=results)
    atomic_write_json(target,result);print(json.dumps({k:v for k,v in result.items() if k!='rows'},indent=2),flush=True)


if __name__=='__main__':main()
