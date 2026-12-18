"""Fresh v002 Bayesian-optimization studies for the v020 recipe protocol.

Same frozen search space, sampler, pruner and locked recipe as v001, but every
path, study name and run id is new: logs/hpo_v020/<condition>/study_v002.sqlite3,
checkpoints/hpo_v020/..., run ids hpo_<condition>_v002_tNNN. Historical v001
studies are never opened, extended or modified here.
"""
import json
import pickle

import optuna
from optuna.trial import TrialState

from scripts.phase_common import ROOT, atomic_write_bytes, atomic_write_json, sha256_file
from swinfusionpp.training.hpo import SPEC, specification, trial_config, validate_hpo
from swinfusionpp.training.recipe import rank

BASE = ROOT/'logs/hpo_v020'
ACCEPTANCE = ROOT/'reports/audit/new_protocol_acceptance_v020.json'


def study_directory(condition):
    return BASE/condition


def create_study_v020(condition):
    spec = specification()
    if condition not in spec['study_seeds']:
        raise ValueError('unregistered_study_condition')
    directory = study_directory(condition)
    directory.mkdir(parents=True, exist_ok=True)
    database = directory/'study_v002.sqlite3'
    seed = spec['study_seeds'][condition]
    samplerfile = directory/'sampler.pkl'
    receipt = directory/'sampler.json'
    if samplerfile.exists():
        if not receipt.exists() or sha256_file(samplerfile) != json.loads(receipt.read_text())['sha256']:
            raise RuntimeError('sampler_state_integrity_mismatch')
        sampler = pickle.loads(samplerfile.read_bytes())  # only our own integrity-bound file
    else:
        sampler = optuna.samplers.TPESampler(seed=seed, n_startup_trials=4)
    pruner = optuna.pruners.MedianPruner(n_startup_trials=4, n_warmup_steps=10, interval_steps=1)
    study = optuna.create_study(study_name=f'swinfusionpp_{condition}_v002', direction='maximize',
                                storage='sqlite:///'+str(database), sampler=sampler, pruner=pruner, load_if_exists=True)
    expected = dict(condition=condition, study_seed=seed, spec_sha256=sha256_file(SPEC),
                    architecture_sha256=sha256_file(ROOT/'configs/models/swinfusionpp_full.yaml'),
                    protocol_sha256=sha256_file(ROOT/'configs/experiments/master_experiment_matrix_protocol_freeze_v002.yaml'),
                    data_protocol='recipe_v020', acceptance_sha256=sha256_file(ACCEPTANCE))
    for key, value in expected.items():
        if key in study.user_attrs and study.user_attrs[key] != value:
            raise ValueError('study_lineage_mismatch:'+key)
        study.set_user_attr(key, value)
    if study.trials and not samplerfile.exists():
        raise RuntimeError('sampler_state_missing_for_existing_study')
    return study, database


def save_sampler(study, database):
    path = database.parent/'sampler.pkl'
    atomic_write_bytes(path, pickle.dumps(study.sampler, protocol=pickle.HIGHEST_PROTOCOL))
    atomic_write_json(path.with_suffix('.json'), dict(sha256=sha256_file(path), study=study.study_name, trials=len(study.trials)))
    return path


def trial_config_v020(trial, condition, purpose):
    if trial.study.study_name != f'swinfusionpp_{condition}_v002':
        raise ValueError('v002_study_required')
    # Frozen suggestions, seed and locked recipe; v002 ids and paths.
    config = trial_config(trial, condition, purpose, data_protocol='recipe_v020')
    config['acceptance_sha256'] = sha256_file(ACCEPTANCE)
    validate_hpo(config)
    return config


def audit_study_v020(study):
    """Independently recompute every committed epoch objective from saved predictions."""
    import pyarrow.parquet as pq
    from swinfusionpp.training.engine import video_metrics
    condition = study.user_attrs['condition']
    complete = []
    rows = []
    for trial in study.get_trials(deepcopy=False):
        directory = study_directory(condition)/f'trial_{trial.number:03d}'
        row = dict(number=trial.number, state=trial.state.name, params=trial.params)
        if trial.state == TrialState.COMPLETE:
            result = json.loads((directory/'result.json').read_text())
            config = json.loads((directory/'config.json').read_text())
            validate_hpo(config)
            if config.get('data_protocol') != 'recipe_v020':
                raise RuntimeError('non_v020_trial_in_v002_study')
            records = []
            for epoch in result['history']:
                path = ROOT/epoch['predictions']
                if sha256_file(path) != epoch['predictions_sha256']:
                    raise RuntimeError('prediction_hash_changed')
                videos = pq.read_table(path).to_pylist()
                seen = set()
                labels = []
                logits = []
                failed = 0
                for video in videos:
                    key = (video['dataset'], video['video_id'])
                    if key in seen or video['run']['partition'] != 'validation' or video['run']['condition'] != result['bindings']['validation']['condition']:
                        raise RuntimeError('cross_study_or_duplicate_video_prediction')
                    seen.add(key)
                    if video['analysis_status'] == 'analyzed':
                        labels.append(video['label'])
                        logits.append(video['video_logit'])
                    elif video['video_logit'] is not None:
                        raise RuntimeError('fabricated_failure_prediction')
                    else:
                        failed += 1
                if failed != len(result['bindings']['validation']['documented_failures']):
                    raise RuntimeError('documented_failure_rows_not_preserved')
                metrics = video_metrics(labels, logits)
                for key in ('roc_auc', 'pr_auc', 'bce'):
                    if abs(metrics[key]-epoch['metrics'][key]) > 1e-12:
                        raise RuntimeError('objective_recomputation_mismatch')
                records.append(dict(epoch=epoch['epoch'], metrics=metrics, validation_rows=len(videos), null_prediction_rows=failed))
            best = max(records, key=lambda r: rank(r['metrics'], r['epoch']))
            if best['epoch'] != result['best']['epoch'] or abs(trial.value-best['metrics']['roc_auc']) > 1e-12:
                raise RuntimeError('selected_trial_objective_mismatch')
            row.update(metrics=best['metrics'], epochs=records, config_path=str((directory/'config.json').relative_to(ROOT)), best=result['best'])
            complete.append(row)
        rows.append(row)
    if not complete:
        raise RuntimeError('no_valid_complete_trials')
    selected = max(complete, key=lambda r: rank(r['metrics'], r['number']))
    return dict(passed=True, study=study.study_name, condition=condition, trials=rows, selected=selected,
                terminal_trials=sum(t.state in (TrialState.COMPLETE, TrialState.FAIL, TrialState.PRUNED) for t in study.trials))
