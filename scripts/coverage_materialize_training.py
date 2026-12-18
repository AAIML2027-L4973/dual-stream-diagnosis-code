"""Resumable candidate inputs for training only; old experiment remains intact."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor,as_completed
import hashlib
import importlib.metadata
import json
import multiprocessing
from pathlib import Path
import traceback
import pyarrow.parquet as pq
import yaml

from scripts.phase_common import ROOT,atomic_write_json,sha256_file,utc_now
from scripts.coverage_cache import verify_cache,write_cache
from scripts.coverage_recovery.denominator import inspect_denominator
from scripts.coverage_recovery.probe_faces import Probe
from scripts.coverage_temporal_pipeline import TemporalProbe

_ordinary=None;_temporal=None;_contract=None;_run=None


def digest(value):return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def make_contract():
    import facenet_pytorch
    policy_path=ROOT/'configs/data/coverage_candidate_v003.yaml'
    policy=yaml.safe_load(policy_path.read_text())
    scientific=list((ROOT/'src/swinfusionpp/data').glob('*.py'))
    scientific += [ROOT/name for name in ('scripts/coverage_cache.py','scripts/coverage_recovery/decoder.py',
        'scripts/coverage_recovery/tracks.py','scripts/coverage_recovery/probe_faces.py')]
    extra=[ROOT/name for name in ('scripts/coverage_temporal_pipeline.py','scripts/coverage_scrfd_probe.py','scripts/coverage_detector_probe.py')]
    basecode={str(p.relative_to(ROOT)):sha256_file(p) for p in scientific}
    extracode={str(p.relative_to(ROOT)):sha256_file(p) for p in extra}
    versions={n:importlib.metadata.version(n) for n in ('torch','torchvision','facenet-pytorch','av','numpy','opencv-python-headless','onnxruntime','onnx')}
    directory=Path(facenet_pytorch.__file__).parent/'data'
    weights={p.name:sha256_file(p) for p in sorted(directory.glob('*.pt'))}
    weights['FaceNet']=sha256_file(ROOT/'artifacts/pretrained/torch/checkpoints/20180402-114759-vggface2.pt')
    legacy=dict(cache_contract_sha256=sha256_file(ROOT/'configs/data/preprocessing_cache_v002.yaml'),
        outcomes_sha256=sha256_file(ROOT/'artifacts/preprocessing/indexes_v002/analysis_outcomes_v002.parquet'))
    tiers=[]
    for tier in policy['tiers']:
        data=dict(parameters=tier,scientific_code_sha256=basecode,weights_sha256=weights,
                  versions=versions,legacy_proposals=legacy,device='cpu',torch_threads=2)
        if tier['name']=='scrfd_temporal_metadata':
            data=dict(data,scientific_code_sha256=dict(basecode,**extracode),
                scrfd_sha256=sha256_file(ROOT/'artifacts/pretrained/coverage_scrfd/det_10g.onnx'),
                scrfd_code_sha256=sha256_file(ROOT/'artifacts/pretrained/coverage_scrfd/upstream_scrfd.py'))
        tiers.append(dict(name=tier['name'],sha256=digest(data),contract=data))
    result=dict(schema_version=1,policy_file_sha256=sha256_file(policy_path),policy=policy,tiers=tiers,
        scientific_code_sha256=dict(basecode,**extracode),runner_sha256=sha256_file(Path(__file__)),
        denominator=inspect_denominator())
    return dict(result,contract_sha256=digest(result))


def check_code(contract):
    for path,expected in contract['scientific_code_sha256'].items():
        if sha256_file(ROOT/path)!=expected:raise ValueError('candidate_scientific_code_changed:'+path)


def initialize(contract,run):
    global _ordinary,_contract,_run
    _contract=contract;_run=Path(run);check_code(contract)
    _ordinary=Probe('cpu')


def process(row):
    global _temporal
    if row['partition']!='train':raise ValueError('training_materializer_rejects_evaluation')
    check_code(_contract)
    attempts=[]
    for tier in _contract['tiers']:
        name=tier['name'];stage_sha=tier['sha256']
        cache=ROOT/f'artifacts/preprocessing/recovery_stage_cache/{stage_sha}/{row["file_id"]}'
        if cache.exists():
            checked=verify_cache(cache,file_id=row['file_id'],source_sha256=row['source_sha256'],policy_sha256=stage_sha)
            result=dict(checked,status='CANDIDATE_READY',cache_path=str(cache.relative_to(ROOT)),
                condition=row['dataset_condition'],partition=row['partition'],experiment_role=row['experiment_role'],
                global_contract_sha256=_contract['contract_sha256'],cache_hit=True)
            atomic_write_json(_run/'outcomes'/f'{row["file_id"]}.json',result);return result
        settings=tier['contract']['parameters']
        if name=='scrfd_temporal_metadata':
            if _temporal is None:_temporal=TemporalProbe()
            payload=_temporal.run(row,_run/'tier_reports'/name,export_inputs=True)
        else:
            _ordinary.target_rate=settings['target_rate_fps'];_ordinary.minimum_samples=settings['minimum_samples']
            payload=_ordinary.run(row,_run/'tier_reports'/name,export_inputs=True)
        attempts.append(dict(tier=name,frames=len(payload['frames']),clips=payload['report']['candidate_valid_clips']))
        if payload['report']['seven_clips_available']:
            checked=write_cache(cache,row,payload,policy_sha256=stage_sha,tier=name)
            check_code(_contract)
            result=dict(checked,status='CANDIDATE_READY',cache_path=str(cache.relative_to(ROOT)),
                condition=row['dataset_condition'],partition=row['partition'],experiment_role=row['experiment_role'],
                global_contract_sha256=_contract['contract_sha256'],attempts=attempts,cache_hit=False)
            atomic_write_json(_run/'outcomes'/f'{row["file_id"]}.json',result);return result
    result=dict(file_id=row['file_id'],condition=row['dataset_condition'],partition=row['partition'],
        experiment_role=row['experiment_role'],source_sha256=row['source_sha256'],status='UNRESOLVED_PREPROCESSING',
        global_contract_sha256=_contract['contract_sha256'],attempts=attempts,full_coverage_accepted=False)
    atomic_write_json(_run/'outcomes'/f'{row["file_id"]}.json',result);return result


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--mode',choices=['development','train'],required=True)
    parser.add_argument('--workers',type=int,default=6);args=parser.parse_args()
    if not 1<=args.workers<=6:raise ValueError('bounded_CPU_worker_count_required')
    contract=make_contract();run=ROOT/f'logs/preprocessing/coverage_candidate_v003/{args.mode}'
    run.mkdir(parents=True,exist_ok=True);context=run/'context.json'
    if context.exists():
        if json.loads(context.read_text())!=contract:raise ValueError('changed_candidate_context_requires_new_version')
    else:atomic_write_json(context,contract)
    rows=pq.read_table(ROOT/'artifacts/preprocessing/indexes_v002/analysis_outcomes_v002.parquet',filters=[('partition','=','train')]).to_pylist()
    expected={r['file_id'] for r in contract['denominator']['rows'] if r['partition']=='train'}
    if {r['file_id'] for r in rows}!=expected:raise ValueError('training_manifest_membership_mismatch')
    if args.mode=='development':
        ids=set(json.loads((ROOT/'artifacts/pilots/coverage_development_sweep_v001/context.json').read_text())['chosen_ids'])
        rows=[r for r in rows if r['file_id'] in ids]
        if {r['file_id'] for r in rows}!=ids:raise ValueError('development_membership_mismatch')
    else:
        prerequisite=ROOT/'logs/preprocessing/coverage_candidate_v003/development/summary.json'
        development=json.loads(prerequisite.read_text())
        if not development['all_candidate_model_inputs_verified'] or development['contract_sha256']!=contract['contract_sha256']:
            raise ValueError('verified_development_materialization_required')
    rows=sorted(rows,key=lambda r:r['file_id'])
    previous=[];remaining=[]
    for row in rows:
        path=run/'outcomes'/f'{row["file_id"]}.json'
        if not path.exists():remaining.append(row);continue
        result=json.loads(path.read_text())
        if result['global_contract_sha256']!=contract['contract_sha256']:raise ValueError('outcome_policy_mismatch')
        if result['status']=='CANDIDATE_READY':
            verify_cache(ROOT/result['cache_path'],file_id=row['file_id'],source_sha256=row['source_sha256'],policy_sha256=result['policy_sha256'])
        previous.append(result)
    print(json.dumps(dict(mode=args.mode,total=len(rows),remaining=len(remaining),at=utc_now())),flush=True)
    try:
        with ProcessPoolExecutor(max_workers=args.workers,mp_context=multiprocessing.get_context('spawn'),initializer=initialize,initargs=(contract,str(run))) as pool:
            futures=[pool.submit(process,row) for row in remaining]
            for future in as_completed(futures):
                result=future.result();previous.append(result)
                print(json.dumps(dict(completed=len(previous),total=len(rows),file_id=result['file_id'],status=result['status'],tier=result.get('tier'))),flush=True)
    except Exception as error:
        atomic_write_json(run/('failure_'+utc_now().replace(':','')+'.json'),dict(error=type(error).__name__,message=str(error),traceback=traceback.format_exc()))
        raise
    check_code(contract)
    ready=[r for r in previous if r['status']=='CANDIDATE_READY']
    summary=dict(at=utc_now(),mode=args.mode,completed=True,videos=len(rows),candidate_ready=len(ready),
        unresolved_ids=[r['file_id'] for r in previous if r['status']!='CANDIDATE_READY'],
        all_candidate_model_inputs_verified=len(ready)==len(rows),
        tier_counts=dict(Counter(r['tier'] for r in ready)),saved_bytes=sum(r['bytes'] for r in ready),
        contract_sha256=contract['contract_sha256'],full_dataset_coverage_accepted=False,quality_review_complete=False,
        validation_or_test_pixels_accessed=False)
    atomic_write_json(run/'summary.json',summary);print(json.dumps(summary),flush=True)


if __name__=='__main__':main()
