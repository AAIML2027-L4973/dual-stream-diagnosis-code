"""Principal (M5) training on the v020 protocol: identities, ledger, runs, phase closes.

Each principal run trains from the original official pretrained initialization with a
frozen recipe (fixed_no_bo) or the frozen BO-selected training parameters
(dataset_specific_bo), on the acceptance-gated v020 loader, with lean durable
checkpoints. After training: clean-process replay of the selected checkpoint,
independent recomputation of the source-validation objective, fairness-labelled
source-validation output, remote proofs and a ledger transition. No test access.
Decisions: docs/decisions/autonomous_decisions_v020.md (A-01..A-05).
"""
from contextlib import contextmanager
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import traceback

import pyarrow as pa
import pyarrow.parquet as pq
import yaml

from scripts.phase_common import ROOT, atomic_write_json, atomic_write_parquet, sha256_file, utc_now
from scripts.phase_freeze_io import immutable_json
from scripts.coverage_indexed_dataset_v020 import AcceptedRecipeClips, SharedPoolV020, build_pool, release_pool
from swinfusionpp.training.durability import upload_verified, REMOTE
from swinfusionpp.training.recipe import FIXED, validate_fixed

CONDITIONS = ('ffpp_c23', 'ffpp_c40', 'celeb_df_v2', 'deeperforensics_1_0')
FAMILIES = {'swin_b': 'spatial', 'video_swin_b': 'video', 'swinfusionpp': 'full',
            'topology_control': 'topology', 'capacity_control': 'capacity'}
CONTROL_TYPE = {'swin_b': 'none', 'video_swin_b': 'none', 'swinfusionpp': 'full_fusion',
                'topology_control': 'topology_non_attentive', 'capacity_control': 'capacity_matched_no_exchange'}
SEEDS = {1: 260901, 2: 260902, 3: 260903}
LEDGER = ROOT/'state/run_ledger_v020.parquet'
LEDGER_INITIAL = ROOT/'state/run_ledger_v020_initial.parquet'
EVENTS = ROOT/'state/run_ledger_v020_events'
FROZEN_SELECTED = ROOT/'configs/training/bo_selected_v020_frozen'
POOLS = ROOT/'logs/training_v020/pools'
STATES = ['RESERVED', 'RUNNING', 'RESUMED', 'COMPLETED', 'FAILED_INFRASTRUCTURE', 'FAILED_NUMERICAL',
          'CONTAMINATED', 'INVALIDATED', 'SKIPPED_APPROVED']
TRANSITIONS = {'RESERVED': {'RUNNING', 'INVALIDATED', 'SKIPPED_APPROVED'},
               'RUNNING': {'COMPLETED', 'FAILED_INFRASTRUCTURE', 'FAILED_NUMERICAL', 'CONTAMINATED'},
               'FAILED_INFRASTRUCTURE': {'RESUMED', 'INVALIDATED'},
               'RESUMED': {'COMPLETED', 'FAILED_INFRASTRUCTURE', 'FAILED_NUMERICAL', 'CONTAMINATED'},
               'CONTAMINATED': {'INVALIDATED'}, 'FAILED_NUMERICAL': {'INVALIDATED'},
               'COMPLETED': set(), 'INVALIDATED': set(), 'SKIPPED_APPROVED': set()}


def phase_for(family, condition, regimen, slot):
    """Plan phase numbers; controls on every condition map to Phases 89-91 (decision A-03)."""
    if condition not in CONDITIONS or slot not in SEEDS:
        raise ValueError('unknown_condition_or_seed_slot')
    if regimen == 'dataset_specific_bo':
        if family != 'swinfusionpp':
            raise ValueError('only_fusion_has_bo')
        return {'ffpp_c23': 56, 'ffpp_c40': 65, 'celeb_df_v2': 74, 'deeperforensics_1_0': 83}[condition]+slot-1
    if family == 'swinfusionpp':
        return 86+slot-1
    if family in ('topology_control', 'capacity_control'):
        return 89+slot-1
    start = {'ffpp_c23': 50, 'ffpp_c40': 59, 'celeb_df_v2': 68, 'deeperforensics_1_0': 77}[condition]
    return start+(0 if family == 'swin_b' else 3)+slot-1


def identity(family, condition, regimen, slot):
    phase = phase_for(family, condition, regimen, slot)
    run_id = f'principal_{family}_{condition}_{regimen}_s{slot}_v002'
    canonical = {'swin_b': 'standalone_swin_b', 'video_swin_b': 'standalone_video_swin_b'}.get(family, family)
    branch = canonical if family in ('swin_b', 'video_swin_b') else canonical+'/'+regimen
    name = f'{canonical}_{condition}_seed_{slot}' if family in ('swin_b', 'video_swin_b') else f'{canonical}_{condition}_{regimen}_seed_{slot}'
    return dict(run_id=run_id, phase_id=phase, family=family, condition=condition, optimization_regimen=regimen,
                seed_slot=slot, seed=SEEDS[slot], output_dir=f'logs/training_v020/{branch}/{condition}/seed_{slot}',
                checkpoint_dir=f'checkpoints/training_v020/{branch}/{condition}/seed_{slot}',
                source_validation_output=f'results/metrics/source_validation_v020/{name}.parquet',
                priority=0 if family in FAMILIES and (condition == 'ffpp_c23' or family not in ('topology_control', 'capacity_control')) else 1)


def all_identities():
    rows = []
    for condition in CONDITIONS:
        for family in FAMILIES:
            # A-12: topology/capacity controls on FF++ C23 only (plan Phases 89-91).
            if family in ('topology_control', 'capacity_control') and condition != 'ffpp_c23':
                continue
            for slot in SEEDS:
                rows.append(identity(family, condition, 'fixed_no_bo', slot))
        for slot in SEEDS:
            rows.append(identity('swinfusionpp', condition, 'dataset_specific_bo', slot))
    return rows


def base_config(family, condition, regimen):
    if regimen == 'fixed_no_bo':
        path = ROOT/f'configs/training/fixed_no_bo/{family}_{condition}.yaml'
        config = yaml.safe_load(path.read_text())
        validate_fixed(config)
        if config['model'] != FAMILIES[family] or config['condition'] != condition:
            raise ValueError('fixed_config_identity_mismatch')
    else:
        path = FROZEN_SELECTED/f'swinfusionpp_{condition}.yaml'
        config = yaml.safe_load(path.read_text())
        validate_principal_bo(config)
    return path, config


def validate_principal_bo(config):
    """Frozen BO-selected principal config: selected training parameters only."""
    if config.get('optimization_regimen') != 'dataset_specific_bo' or config.get('model') != 'full':
        raise ValueError('bo_principal_regimen_or_model')
    if config.get('partition_access') != ['train', 'validation'] or config.get('seed_slots') != list(SEEDS.values()):
        raise ValueError('bo_principal_partition_or_seeds')
    if config.get('max_epochs') != 30 or config.get('data_protocol') != 'recipe_v020':
        raise ValueError('bo_principal_policy')
    allowed = {'new_lr', 'backbone_lr', 'weight_decay', 'effective_batch', 'unfreeze_stage4_epoch', 'unfreeze_stage3_epoch'}
    for key, value in FIXED.items():
        if key not in allowed and key != 'max_epochs' and config.get(key) != value:
            raise ValueError('bo_principal_recipe_drift:'+key)
    if config['effective_batch'] not in (8, 16):
        raise ValueError('bo_principal_batch')
    if config.get('initialization') != 'original_official_pretrained_backbones_and_seeded_new_modules_not_trial_checkpoint':
        raise ValueError('bo_principal_initialization')


def run_config(info):
    path, base = base_config(info['family'], info['condition'], info['optimization_regimen'])
    config = dict(base, run_id=info['run_id'], seed=info['seed'], purpose='principal', data_protocol='recipe_v020',
                  output_dir=info['output_dir'], checkpoint_dir=info['checkpoint_dir'],
                  base_config=str(path.relative_to(ROOT)), base_config_sha256=sha256_file(path))
    return config


@contextmanager
def principal_validation():
    """Adapter: the engine validates BO configs as HPO trials; principal BO runs use
    validate_principal_bo instead. Fixed-recipe validation is unchanged."""
    from swinfusionpp.training import engine
    original = engine.validate_config

    def validate(config):
        if config.get('purpose') == 'principal' and config.get('optimization_regimen') == 'dataset_specific_bo':
            validate_principal_bo(config)
            if config['model'] != 'full' or config['effective_batch'] not in (8, 16):
                raise ValueError('bo_principal_model_or_batch')
            return
        return original(config)
    engine.validate_config = validate
    try:
        yield
    finally:
        engine.validate_config = original


def ensure_pool(condition):
    journal = POOLS/f'{condition}.json'
    journal.parent.mkdir(parents=True, exist_ok=True)
    for other in CONDITIONS:
        if other != condition:
            release(other)
    if journal.exists():
        record = json.loads(journal.read_text())
        if record['state'] == 'READY' and Path(record['manifest']).exists():
            SharedPoolV020(record['manifest'], record['manifest_sha256'])
            return record['manifest'], record['manifest_sha256']
        if record['state'] == 'PREWARMING' and Path(record['directory']).exists():
            raise RuntimeError('stale_pool_requires_manual_review:'+record['directory'])
        if record['state'] in ('READY', 'PREWARMING'):
            atomic_write_json(journal, dict(record, state='LOST', lost_at=utc_now()))
    return build_pool(condition, journal)


def release(condition):
    journal = POOLS/f'{condition}.json'
    if journal.exists():
        record = json.loads(journal.read_text())
        if record['state'] == 'READY' and Path(record['manifest']).exists():
            release_pool(record['manifest'], record['manifest_sha256'])
            atomic_write_json(journal, dict(record, state='RELEASED', released_at=utc_now()))


def validate_ledger(rows):
    for field in ('run_id', 'config_path', 'output_dir', 'checkpoint_dir', 'source_validation_output'):
        values = [r[field] for r in rows]
        if len(values) != len(set(values)):
            raise ValueError('ownership_collision:'+field)
    for row in rows:
        if row['state'] not in STATES or not re.fullmatch('[0-9a-f]{64}', row['config_sha256']):
            raise ValueError('invalid_ledger_row')
    return True


def transition(run_id, new_state, evidence):
    rows = pq.read_table(LEDGER).to_pylist()
    row = next(r for r in rows if r['run_id'] == run_id)
    if not evidence or new_state not in TRANSITIONS[row['state']]:
        raise ValueError(f'invalid_run_state_transition:{row["state"]}->{new_state}')
    if sha256_file(ROOT/row['config_path']) != row['config_sha256']:
        raise ValueError('reserved_config_changed')
    events = json.loads(row['events_json'])
    events.append(dict(previous=row['state'], state=new_state, at=utc_now(), evidence=evidence))
    row.update(state=new_state, events_json=json.dumps(events, sort_keys=True), updated_at=utc_now())
    validate_ledger(rows)
    snapshot = EVENTS/f'{run_id}_{len(events):03d}_{new_state}.parquet'
    if snapshot.exists():
        raise ValueError('immutable_ledger_event_exists')
    table = pa.Table.from_pylist(rows)
    atomic_write_parquet(snapshot, table)
    atomic_write_parquet(LEDGER, table)
    return snapshot


def ledger_row(run_id):
    return next(r for r in pq.read_table(LEDGER).to_pylist() if r['run_id'] == run_id)


def recompute(videos, documented_failures):
    """Independent source-validation objective from saved video logits."""
    from swinfusionpp.training.engine import video_metrics
    labels, logits, failed, seen = [], [], 0, set()
    for video in videos:
        if video['video_id'] in seen or video['run']['partition'] != 'validation':
            raise ValueError('duplicate_or_non_validation_prediction')
        seen.add(video['video_id'])
        if video['analysis_status'] == 'analyzed':
            labels.append(video['label'])
            logits.append(video['video_logit'])
        elif video['video_logit'] is not None:
            raise ValueError('fabricated_failure_prediction')
        else:
            failed += 1
    if failed != len(documented_failures):
        raise ValueError('documented_failure_rows_not_preserved')
    return video_metrics(labels, logits)


def costs():
    standalone = json.loads((ROOT/'results/efficiency/standalone_operator_costs_v001.json').read_text())
    state = yaml.safe_load((ROOT/'state/phase_state.yaml').read_text())
    row = next(p for p in state['phases'] if p['phase_id'] == 34)
    controls = json.loads((ROOT/row['acceptance_report']).read_text())['measurements']
    if not standalone['passed'] or not controls['passed']:
        raise ValueError('operator_cost_report_not_passed')
    return dict(standalone['models'], **controls['models'])


def run_principal(run_id):
    """Train (or resume) one reserved principal run and complete its evidence."""
    from scripts import principal_retention_v020 as retention
    from swinfusionpp.training.engine import run_training
    row = ledger_row(run_id)
    if row['state'] == 'COMPLETED':
        return row
    config = json.loads((ROOT/row['config_path']).read_text())
    directory = ROOT/config['output_dir']
    directory.mkdir(parents=True, exist_ok=True)
    if row['state'] in ('RESERVED', 'FAILED_INFRASTRUCTURE'):
        snapshot = transition(run_id, 'RUNNING' if row['state'] == 'RESERVED' else 'RESUMED', 'principal_v020 start/resume')
        upload_verified(snapshot, run_id, restore=True)
    elif row['state'] not in ('RUNNING', 'RESUMED'):
        raise ValueError('terminal_run_cannot_be_silently_replaced:'+row['state'])
    try:
        manifest, digest = ensure_pool(config['condition'])
        datasets = (AcceptedRecipeClips(config['condition'], 'train', pool_manifest=manifest, pool_sha256=digest, augmentation=True),
                    AcceptedRecipeClips(config['condition'], 'validation', pool_manifest=manifest, pool_sha256=digest))

        def callback(epoch, metrics, summary):
            print(json.dumps(dict(retention=retention.prune(config), run_id=run_id, epoch=epoch)), flush=True)
            return False
        with principal_validation(), retention.guarded_uploads(config):
            result = run_training(config, callback=callback, datasets=datasets)
        if result['state'] != 'COMPLETED' or result['test_or_target_access']:
            raise ValueError('principal_result_not_completed_source_only')
        best = result['best']
        checkpoint = ROOT/best['checkpoint']
        if sha256_file(checkpoint) != best['checkpoint_sha256']:
            raise ValueError('selected_checkpoint_hash_changed')
        replay = directory/'checkpoint_replay.json'
        if not replay.exists():
            with (directory/'checkpoint_replay.log').open('w') as output:
                subprocess.run([sys.executable, '-m', 'scripts.verify_selected_checkpoint_v020', '--result', str(directory/'result.json'),
                                '--output', str(replay), '--pool-manifest', manifest, '--pool-sha256', digest],
                               cwd=ROOT, env=dict(os.environ, PYTHONPATH='src:.', CUBLAS_WORKSPACE_CONFIG=':4096:8'),
                               stdout=output, stderr=subprocess.STDOUT, check=True)
        if not json.loads(replay.read_text())['passed']:
            raise ValueError('principal_checkpoint_replay_failed')
        predictions = ROOT/best['predictions']
        if sha256_file(predictions) != best['predictions_sha256']:
            raise ValueError('selected_prediction_hash_changed')
        videos = pq.read_table(predictions).to_pylist()
        metrics = recompute(videos, result['bindings']['validation']['documented_failures'])
        for key in ('roc_auc', 'pr_auc', 'bce'):
            if abs(metrics[key]-best['metrics'][key]) > 1e-12:
                raise ValueError('independent_principal_metric_mismatch')
        cost = costs()[FAMILIES[row['family']]]
        for video in videos:
            video.update(optimization_regimen=row['optimization_regimen'], recipe_config_sha256=config['base_config_sha256'],
                         parameter_count=cost['parameters'], clip_flops=cost['clip_flops'], control_type=CONTROL_TYPE[row['family']],
                         principal_run_id=run_id, principal_config_sha256=row['config_sha256'])
        outputpath = ROOT/row['source_validation_output']
        atomic_write_parquet(outputpath, pa.Table.from_pylist(videos))
        acceptance = directory/'principal_acceptance.json'
        audit = dict(passed=True, run_id=run_id, phase_id=row['phase_id'], selected_epoch=best['epoch'], metrics=metrics,
                     config_sha256=row['config_sha256'], checkpoint_sha256=best['checkpoint_sha256'],
                     predictions_sha256=sha256_file(outputpath), replay_sha256=sha256_file(replay),
                     epochs=len(result['history']), test_or_target_access=False, at=utc_now())
        atomic_write_json(acceptance, audit)
        print(json.dumps(dict(terminal_retention=retention.finish_run(config), run_id=run_id)), flush=True)
        for path in (outputpath, acceptance, replay, directory/'result.json'):
            upload_verified(path, run_id)
        snapshot = transition(run_id, 'COMPLETED', str(acceptance.relative_to(ROOT)))
        atomic_write_json(directory/'completed_ledger_remote_restore.json', upload_verified(snapshot, run_id, restore=True))
        retention.release_local_after_completion(config)
        return ledger_row(run_id)
    except Exception as error:
        numerical = isinstance(error, (FloatingPointError, ValueError)) or 'nonfinite' in str(error)
        failure = directory/('failure_'+utc_now().replace(':', '')+'.json')
        atomic_write_json(failure, dict(error=type(error).__name__, message=str(error), traceback=traceback.format_exc(),
                                        classification='failed_numerical_or_contract' if numerical else 'failed_infrastructure_resumable',
                                        run_id=run_id, at=utc_now()))
        current = ledger_row(run_id)
        if current['state'] in ('RUNNING', 'RESUMED'):
            transition(run_id, 'FAILED_NUMERICAL' if numerical else 'FAILED_INFRASTRUCTURE', str(failure.relative_to(ROOT)))
        raise
