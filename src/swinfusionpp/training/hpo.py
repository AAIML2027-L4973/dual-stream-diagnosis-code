"""Exact four-study TPE specification with delayed pruning and persistent lineage."""
import json
from pathlib import Path
import sqlite3
import pickle

import optuna
from optuna.trial import TrialState
import yaml

from scripts.phase_common import ROOT,atomic_write_json,atomic_write_bytes,sha256_file
from .recipe import FIXED,rank
from .source_data import derive_seed

SPEC=ROOT/'configs/hpo/provisional_search_space_v001.yaml'


def specification():return yaml.safe_load(SPEC.read_text())


def create_study(condition,root=ROOT):
    spec=specification()
    if condition not in spec['study_seeds']:raise ValueError('unregistered_study_condition')
    directory=root/'logs/hpo'/condition;directory.mkdir(parents=True,exist_ok=True)
    database=directory/'study_v001.sqlite3';seed=spec['study_seeds'][condition]
    samplerfile=directory/'sampler.pkl';receipt=directory/'sampler.json'
    if samplerfile.exists():
        if not receipt.exists() or sha256_file(samplerfile)!=json.loads(receipt.read_text())['sha256']:
            raise RuntimeError('sampler_state_integrity_mismatch')
        # Only our own integrity-bound sampler file; never an external pickle.
        sampler=pickle.loads(samplerfile.read_bytes())
    else:sampler=optuna.samplers.TPESampler(seed=seed,n_startup_trials=4)
    pruner=optuna.pruners.MedianPruner(n_startup_trials=4,n_warmup_steps=10,interval_steps=1)
    study=optuna.create_study(study_name=f'swinfusionpp_{condition}_v001',direction='maximize',
        storage='sqlite:///'+str(database),sampler=sampler,pruner=pruner,load_if_exists=True)
    expected=dict(condition=condition,study_seed=seed,spec_sha256=sha256_file(SPEC),
        architecture_sha256=sha256_file(ROOT/'configs/models/swinfusionpp_full.yaml'),
        protocol_sha256=sha256_file(ROOT/'configs/experiments/master_experiment_matrix_protocol_freeze_v002.yaml'))
    for key,value in expected.items():
        if key in study.user_attrs and study.user_attrs[key]!=value:raise ValueError('study_lineage_mismatch:'+key)
        study.set_user_attr(key,value)
    if study.trials and not samplerfile.exists():raise RuntimeError('sampler_state_missing_for_existing_study')
    return study,database


def save_sampler(study,database):
    path=Path(database).parent/'sampler.pkl'
    atomic_write_bytes(path,pickle.dumps(study.sampler,protocol=pickle.HIGHEST_PROTOCOL))
    atomic_write_json(path.with_suffix('.json'),dict(sha256=sha256_file(path),study=study.study_name,trials=len(study.trials)))
    return path


def trial_config(trial,condition,purpose,data_protocol=None):
    spec=specification();space=spec['search_space']
    if trial.study.user_attrs.get('condition')!=condition:raise ValueError('cross_study_trial')
    params={}
    for name in ('new_lr','backbone_lr','weight_decay'):params[name]=trial.suggest_float(name,**space[name])
    params['schedule']=trial.suggest_categorical('schedule',space['schedule'])
    params['effective_batch']=trial.suggest_categorical('effective_batch',space['effective_batch'])
    seed=derive_seed(spec['study_seeds'][condition],trial.number)
    run_id=f'hpo_{condition}_v001_t{trial.number:03d}'
    logs,checkpoints=f'logs/hpo/{condition}',f'checkpoints/hpo/{condition}'
    if data_protocol=='recipe_v020':
        run_id=f'hpo_{condition}_v002_t{trial.number:03d}'
        logs,checkpoints=f'logs/hpo_v020/{condition}',f'checkpoints/hpo_v020/{condition}'
    config=dict(FIXED,**{k:v for k,v in params.items() if k!='schedule'})
    config.update(spec['schedules'][params['schedule']])
    config.update(model='full',condition=condition,optimization_regimen='dataset_specific_bo',purpose=purpose,
        partition_access=['train','validation'],max_epochs=24,patience=5,min_delta=.001,min_stop_epoch=10,
        seed=seed,study_seed=spec['study_seeds'][condition],study_id=trial.study.study_name,trial_number=trial.number,
        schedule=params['schedule'],fusion_dropout=.10,classifier_dropout=.30,run_id=run_id,
        output_dir=f'{logs}/trial_{trial.number:03d}',checkpoint_dir=f'{checkpoints}/trial_{trial.number:03d}',
        architecture_sha256=sha256_file(ROOT/'configs/models/swinfusionpp_full.yaml'),spec_sha256=sha256_file(SPEC))
    if data_protocol is not None:config['data_protocol']=data_protocol
    validate_hpo(config);return config


def validate_hpo(config):
    spec=specification()
    if config.get('model')!='full' or config.get('partition_access')!=['train','validation']:raise ValueError('full_model_source_only_hpo')
    if config.get('condition') not in spec['study_seeds']:raise ValueError('unregistered_study_condition')
    condition=config['condition']
    if config.get('data_protocol') not in (None,'recipe_v020'):raise ValueError('unregistered_data_protocol')
    version='v002' if config.get('data_protocol')=='recipe_v020' else 'v001'
    if config['study_seed']!=spec['study_seeds'][condition] or config['study_id']!=f'swinfusionpp_{condition}_{version}':raise ValueError('cross_study_resume')
    if config['seed']!=derive_seed(config['study_seed'],config['trial_number']):raise ValueError('trial_seed_mismatch')
    for name in ('new_lr','backbone_lr','weight_decay'):
        bounds=spec['search_space'][name]
        if not bounds['low']<=config[name]<=bounds['high']:raise ValueError('search_bound_violation:'+name)
    locked=dict(model='full',fusion_dropout=.10,classifier_dropout=.30,max_epochs=24,patience=5,min_delta=.001,min_stop_epoch=10,
        optimizer='AdamW',betas=[.9,.999],eps=1e-8,loss='BCEWithLogitsLoss',precision='bfloat16',gradient_clip_norm=1.,warmup_fraction=.1,
        architecture_sha256=sha256_file(ROOT/'configs/models/swinfusionpp_full.yaml'),spec_sha256=sha256_file(SPEC))
    for key,value in locked.items():
        if config.get(key)!=value:raise ValueError('locked_hpo_field_changed:'+key)
    for forbidden in ('window_size','head_dimension','clip_length','stage_dimensions','attention_directions','target_calibration','test_dataset'):
        if forbidden in config:raise ValueError('architecture_or_target_search_forbidden')
    if config['schedule'] not in spec['schedules'] or config['effective_batch'] not in (8,16):raise ValueError('invalid_schedule_or_batch')
    for key,value in spec['schedules'][config['schedule']].items():
        if config[key]!=value:raise ValueError('unfreezing_schedule_changed')


def pruning_allowed(epoch,first_unfreeze_epoch):
    return epoch>=10 and epoch-first_unfreeze_epoch+1>=2


def report_epoch(trial,config,epoch,metrics):
    trial.report(metrics['roc_auc'],step=epoch)
    return pruning_allowed(epoch,config['unfreeze_stage4_epoch']) and trial.should_prune()


def snapshot_database(database,output):
    with sqlite3.connect(database) as source,sqlite3.connect(output) as destination:source.backup(destination)
    with sqlite3.connect(output) as connection:
        if connection.execute('PRAGMA integrity_check').fetchone()[0]!='ok':raise RuntimeError('database_snapshot_corrupt')


def audit_study(study,root=ROOT):
    """Recompute trial selections independently of training callbacks."""
    import pyarrow.parquet as pq
    from .engine import video_metrics
    complete=[];rows=[]
    for trial in study.get_trials(deepcopy=False):
        condition=study.user_attrs['condition'];directory=root/f'logs/hpo/{condition}/trial_{trial.number:03d}'
        row=dict(number=trial.number,state=trial.state.name,params=trial.params)
        if trial.state==TrialState.COMPLETE:
            result=json.loads((directory/'result.json').read_text());config=json.loads((directory/'config.json').read_text());validate_hpo(config)
            records=[]
            for epoch in result['history']:
                path=root/epoch['predictions']
                if sha256_file(path)!=epoch['predictions_sha256']:raise RuntimeError('prediction_hash_changed')
                videos=pq.read_table(path).to_pylist();seen=set();labels=[];logits=[]
                for video in videos:
                    key=(video['dataset'],video['video_id'])
                    if key in seen or video['run']['partition']!='validation' or video['run']['condition']!=result['bindings']['validation']['condition']:
                        raise RuntimeError('cross_study_or_duplicate_video_prediction')
                    seen.add(key)
                    if video['analysis_status']=='analyzed':labels.append(video['label']);logits.append(video['video_logit'])
                    elif video['video_logit'] is not None:raise RuntimeError('fabricated_failure_prediction')
                metrics=video_metrics(labels,logits)
                for key in ('roc_auc','pr_auc','bce'):
                    if abs(metrics[key]-epoch['metrics'][key])>1e-12:raise RuntimeError('objective_recomputation_mismatch')
                records.append(dict(epoch=epoch['epoch'],metrics=metrics))
            best=max(records,key=lambda r:rank(r['metrics'],r['epoch']))
            if best['epoch']!=result['best']['epoch'] or abs(trial.value-best['metrics']['roc_auc'])>1e-12:raise RuntimeError('selected_trial_objective_mismatch')
            row.update(metrics=best['metrics'],config_path=str((directory/'config.json').relative_to(root)),best=result['best']);complete.append(row)
        rows.append(row)
    if not complete:raise RuntimeError('no_valid_complete_trials')
    selected=max(complete,key=lambda r:rank(r['metrics'],r['number']))
    return dict(passed=True,study=study.study_name,condition=study.user_attrs['condition'],trials=rows,selected=selected,
        terminal_trials=sum(t.state in (TrialState.COMPLETE,TrialState.FAIL,TrialState.PRUNED) for t in study.trials))
