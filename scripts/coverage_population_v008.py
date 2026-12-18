"""Immutable all-manifest coverage MEASUREMENT, never automatic HPO acceptance.

The explicit v008 gate replaces the historical training-only access guard only
inside a hash-bound worker call. No legacy freeze receipt is fabricated. Fixed
fallbacks are applied uniformly without classification scores or manual choices.
"""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor,as_completed
import json
import multiprocessing
import resource
import shutil
from unittest.mock import patch

import numpy as np
import pyarrow.parquet as pq
import yaml

from scripts.phase_common import ROOT,atomic_write_json,sha256_file,utc_now
from scripts.coverage_materialize_training import make_contract,digest
from scripts.coverage_recovery.denominator import inspect_denominator
from scripts.coverage_recovery.probe_faces import Probe
from scripts.coverage_temporal_geometry_v007 import TemporalProbe
from scripts.coverage_recovery.primary_tracks_v005 import select_continuous_relative_primary_track
from scripts.coverage_cache import prepare_payload
from scripts.coverage_frame_recipe_v008 import make_recipe,regenerate
from scripts.coverage_clip_audit_v008 import inspect_records
from swinfusionpp.data.decoder import probe_video

RUN=ROOT/'artifacts/preprocessing/coverage_measurement_v008'
FREEZE=ROOT/'reports/audit/coverage_measurement_freeze_v008.json'
SOURCES=['scripts/coverage_population_v008.py','scripts/coverage_frame_recipe_v008.py',
         'scripts/audit_coverage_population_v008.py',
         'scripts/coverage_clip_audit_v008.py','scripts/coverage_temporal_geometry_v007.py',
         'scripts/coverage_recovery/primary_tracks_v005.py','scripts/coverage_recovery/primary_tracks.py']
_context=None;_ordinary=None;_temporal=None


def row_binding(row):
    return digest({k:row[k] for k in ('file_id','dataset_condition','partition','experiment_role','label',
        'relative_path','source_sha256','duration_seconds','width','height')})


def require_measurement_row(row,context):
    if context['status']!='FROZEN_COVERAGE_MEASUREMENT_NOT_TRAINING':raise ValueError('measurement_freeze_required')
    if row['partition'] not in ('train','validation','test'):raise ValueError('undeclared_partition')
    if context['row_bindings'].get(row['file_id'])!=row_binding(row):raise ValueError('frozen_manifest_row_required')
    if not 0<row['duration_seconds']<=80 or not 0<row['width']<=1920 or not 0<row['height']<=1080:
        raise ValueError('measurement_resource_envelope_exceeded')


def check_code(context):
    for name,expected in context['scientific_code_sha256'].items():
        if sha256_file(ROOT/name)!=expected:raise ValueError('frozen_measurement_code_changed:'+name)


def load_rows():
    denominator=inspect_denominator()
    oldpath=ROOT/'artifacts/preprocessing/indexes_v002/analysis_outcomes_v002.parquet'
    old=pq.read_table(oldpath).to_pylist();by_id={r['file_id']:r for r in old}
    if len(by_id)!=len(old):raise ValueError('duplicate_original_outcome')
    rows=[]
    for name in denominator['split_sha256']:
        for split in pq.read_table(ROOT/name).to_pylist():
            row=dict(by_id[split['file_id']])
            for key in ('dataset_condition','experiment_role','label','relative_path'):
                if row[key]!=split[key]:raise ValueError('manifest_outcome_mismatch')
            partition='validation' if split['partition']=='val' else split['partition']
            if row['partition']!=partition:raise ValueError('manifest_partition_mismatch')
            row.update({k:split[k] for k in ('duration_seconds','width','height')})
            rows.append(row)
    if len(rows)!=22529 or len({r['file_id'] for r in rows})!=22529:raise ValueError('full_denominator_required')
    return rows,denominator,sha256_file(oldpath)


def freeze(rows,denominator,outcomes_sha256):
    request=yaml.safe_load((ROOT/'configs/experiments/coverage_recovery_request_v001.yaml').read_text())
    if request['status']!='STRICT_REDESIGN_APPROVED_DEVELOPMENT_IN_PROGRESS' or not request['required_before_full_hpo']:
        raise ValueError('renewed_user_authorization_required')
    receipts={name:ROOT/'reports/audit'/name for name in ('coverage_source_population_v007.json',
        'coverage_source_context_review_v008.json','coverage_decoder_envelope_v008.json')}
    source=json.loads(receipts['coverage_source_population_v007.json'].read_text())
    quality=json.loads(receipts['coverage_source_context_review_v008.json'].read_text())
    envelope=json.loads(receipts['coverage_decoder_envelope_v008.json'].read_text())
    if not source['passed_consistency_and_regeneration_audit'] or source['candidate_ready']!=776:
        raise ValueError('source_development_verification_required')
    if quality['reviewed_videos']!=18 or not quality['sampled_presenter_consistency']:
        raise ValueError('limited_source_context_review_required')
    if not envelope['passed'] or envelope['stress_original_frames']<envelope['maximum_requested_frames_at_4fps_or_64_minimum']:
        raise ValueError('decoder_envelope_evidence_required')
    base=make_contract();code=dict(base['scientific_code_sha256'],**{n:sha256_file(ROOT/n) for n in SOURCES})
    context=dict(status='FROZEN_COVERAGE_MEASUREMENT_NOT_TRAINING',schema_version=1,
        coverage_denominator=22529,denominator=denominator,base_contract=base,
        scientific_code_sha256=code,outcomes_sha256=outcomes_sha256,
        prerequisite_sha256={n:sha256_file(p) for n,p in receipts.items()},
        row_bindings={r['file_id']:row_binding(r) for r in rows},
        stage_sha256={t['name']:digest(dict(tier=t,scientific_code=code,scope='coverage_measurement_v008')) for t in base['tiers']},
        resources=dict(workers=4,torch_threads_per_worker=2,disk_stop_bytes=390_000_000_000,
                       max_selected_pixel_payload_bytes=200_000_000,max_duration_seconds=80),
        classifier_scores_permitted=False,automatic_hpo_authorized=False,
        preprocessing_quality_final_acceptance=False,untouched_evaluation_certified=False,
        historical_pooled_prototype_exposure_disclosed=True,
        limitations=['Prospective immutable measurement only; historical target/held-out lineage exposure cannot be erased.',
            'Limited source visual review is not all-frame manipulated-subject localization certification.',
            'Do not adapt this policy using target failures or classification scores; unresolved rows remain failures.',
            'Full measurement and independent audit do not waive fresh study, evaluation provenance, or resource budget gates.'])
    context['context_sha256']=digest(context)
    for row in rows:require_measurement_row(row,context)
    if FREEZE.exists():
        if json.loads(FREEZE.read_text())!=context:raise ValueError('immutable_measurement_freeze_changed')
    else:atomic_write_json(FREEZE,context)
    return context


def initialize(context):
    global _context,_ordinary
    check_code(context);_context=context;_ordinary=Probe('cpu')


def process(row):
    global _temporal
    context=_context;require_measurement_row(row,context);check_code(context)
    if shutil.disk_usage(ROOT).used>=context['resources']['disk_stop_bytes']:raise RuntimeError('measurement_disk_headroom_required')
    attempts=[];result=None
    # Deliberate versioned authorization, not a bypass of the legacy freeze.
    with patch('scripts.coverage_cache.require_allowed_partition',lambda r:require_measurement_row(r,context)), \
         patch('scripts.coverage_recovery.probe_faces.select_continuous_track',select_continuous_relative_primary_track):
        for tier in context['base_contract']['tiers']:
            name=tier['name'];settings=tier['contract']['parameters']
            if name=='scrfd_temporal_metadata':
                if _temporal is None:_temporal=TemporalProbe()
                probe=_temporal
            else:
                probe=_ordinary;probe.target_rate=settings['target_rate_fps'];probe.minimum_samples=settings['minimum_samples']
            payload=probe.run(row,RUN/'tier_reports'/name,export_inputs=True)
            report_path=RUN/'tier_reports'/name/row['file_id']/'report.json'
            attempts.append(dict(tier=name,report=str(report_path.relative_to(ROOT)),report_sha256=sha256_file(report_path),
                                 valid_clips=payload['report']['candidate_valid_clips']))
            if not payload['report']['seven_clips_available']:continue
            if payload['frames'].nbytes>context['resources']['max_selected_pixel_payload_bytes']:raise RuntimeError('selected_pixel_payload_bound_exceeded')
            pixels,audit,clips=prepare_payload(row,payload,policy_sha256=context['stage_sha256'][name],tier=name)
            metadata=probe_video(ROOT/row['relative_path'])
            recipe=make_recipe(payload['report'],audit,metadata.rotation_degrees)
            inspect_records(row,audit,clips,recipe)
            if not np.array_equal(regenerate(recipe),pixels):raise ValueError('measurement_source_replay_mismatch')
            bindings={}
            for kind,value in {'recipe':recipe,'audit':audit,'clips':clips}.items():
                path=RUN/'records'/row['file_id']/(kind+'.json')
                if path.exists() and json.loads(path.read_text())!=value:raise ValueError('immutable_measurement_record_changed')
                if not path.exists():atomic_write_json(path,value)
                bindings[kind]=dict(path=str(path.relative_to(ROOT)),sha256=sha256_file(path),bytes=path.stat().st_size)
            result=dict(candidate_ready=True,tier=name,records=bindings,frames=len(pixels),clips=len(clips),
                        exact_source_pixels_regenerated=True,expanded_pixel_bytes=pixels.nbytes)
            break
    result=dict(at=utc_now(),file_id=row['file_id'],partition=row['partition'],condition=row['dataset_condition'],
        experiment_role=row['experiment_role'],source_sha256=row['source_sha256'],attempts=attempts,
        context_sha256=context['context_sha256'],quality_final_acceptance=False,full_dataset_coverage_accepted=False,
        worker_peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        **(result or dict(candidate_ready=False,exact_source_pixels_regenerated=False)))
    check_code(context)
    if shutil.disk_usage(ROOT).used>=context['resources']['disk_stop_bytes']:raise RuntimeError('measurement_disk_headroom_required')
    atomic_write_json(RUN/'outcomes'/(row['file_id']+'.json'),result)
    return result


def main():
    rows,denominator,outcomes_sha256=load_rows();context=freeze(rows,denominator,outcomes_sha256)
    completed=[];remaining=[]
    for row in rows:
        path=RUN/'outcomes'/(row['file_id']+'.json')
        if not path.exists():remaining.append(row);continue
        record=json.loads(path.read_text())
        if record['context_sha256']!=context['context_sha256'] or record['source_sha256']!=row['source_sha256']:
            raise ValueError('saved_measurement_context_changed')
        for proof in list(record.get('records',{}).values())+[dict(path=a['report'],sha256=a['report_sha256']) for a in record['attempts']]:
            if sha256_file(ROOT/proof['path'])!=proof['sha256']:raise ValueError('saved_measurement_record_changed')
        completed.append(record)
    print(json.dumps(dict(at=utc_now(),total=len(rows),remaining=len(remaining),context_sha256=context['context_sha256'])),flush=True)
    with ProcessPoolExecutor(max_workers=context['resources']['workers'],mp_context=multiprocessing.get_context('spawn'),
                             initializer=initialize,initargs=(context,)) as pool:
        for future in as_completed([pool.submit(process,row) for row in sorted(remaining,key=lambda r:(r['dataset_condition'],r['partition'],r['file_id']))]):
            result=future.result();completed.append(result)
            print(json.dumps(dict(at=utc_now(),completed=len(completed),total=len(rows),file_id=result['file_id'],
                candidate_ready=result['candidate_ready'],peak_worker_rss_bytes=result['worker_peak_rss_bytes'])),flush=True)
    groups=Counter((r['condition'],r['partition'],r['experiment_role'],r['candidate_ready']) for r in completed)
    summary=dict(at=utc_now(),completed=True,coverage_denominator=22529,processed=len(completed),
        candidate_ready=sum(r['candidate_ready'] for r in completed),unresolved_ids=[r['file_id'] for r in completed if not r['candidate_ready']],
        groups=[dict(condition=c,partition=p,role=role,candidate_ready=ready,count=n) for (c,p,role,ready),n in sorted(groups.items())],
        context_sha256=context['context_sha256'],full_dataset_coverage_accepted=False,independent_audit_pending=True,
        quality_final_acceptance=False,untouched_evaluation_certified=False,automatic_hpo_authorized=False)
    atomic_write_json(RUN/'summary.json',summary);print(json.dumps(summary,indent=2),flush=True)


if __name__=='__main__':main()
