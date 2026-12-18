"""Tier B exploratory ablation runs (Phases 154-159) after the principal runs finish.

Each variant trains once on FF++ C23 with the BO-selected C23 training parameters
(frozen registry, Phase 47), seed 260901, the same engine/recipe/early stopping/
validation/replay/lean checkpoints as the principal runs, and is labelled
exploratory_single_seed. Only the declared factor differs (scripts/tier_b_v020.py).
Requires Phase 153 PASSED (definitions, gamma trigger) and M5_COMPLETE (GPU free).
"""
from contextlib import contextmanager
import json
import os
import subprocess
import sys
import time
import traceback

import pyarrow as pa
import pyarrow.parquet as pq
import torch
import yaml

from scripts.phase_common import ROOT, atomic_write_json, atomic_write_parquet, sha256_file, utc_now
from scripts.phase_freeze_io import immutable_json
from scripts import principal_v020 as principal
from scripts import tier_b_v020 as tier_b
from scripts.coverage_indexed_dataset_v020 import AcceptedRecipeClips
from scripts.coverage_recipe_dataset_v008 import clip_pixels
from swinfusionpp.training.durability import upload_verified

LEDGER = ROOT/'state/tier_b_ledger_v020.parquet'
EVENTS = ROOT/'state/tier_b_ledger_v020_events'
TRIGGER = ROOT/'results/statistics/tier_b_gamma_trigger_v020.json'
DONE = ROOT/'logs/training_v020/tier_b/TIER_B_COMPLETE.json'
CONDITION = 'ffpp_c23'


class GammaRecipeClips(AcceptedRecipeClips):
    """Accepted loader with the D-08 clip-level gamma applied before augmentation."""

    def __init__(self, *args, trigger, **kwargs):
        super().__init__(*args, **kwargs)
        self.trigger = trigger

    def __getitem__(self, key):
        index, seed = key if isinstance(key, tuple) else (key, 0)
        flat = self.clips[index]
        clips = self.video_clips(flat['video_id'])
        clip = clips[flat['clip_offset']]
        proof = self.videos[flat['video_id']]['records']['recipe']
        pixels = self.cache().get(ROOT/proof['path'], expected_sha256=proof['sha256'])
        rgb, _ = tier_b.gamma_clip(clip_pixels(pixels, clip, flat['cache_key']), self.trigger)
        if self.augment:
            rgb, _ = self.augment.apply(rgb, seed=seed)
        return dict(rgb=torch.from_numpy(rgb).permute(0, 3, 1, 2), label=torch.tensor([flat['label']], dtype=torch.float32),
                    clip_id=flat['clip_id'], video_id=flat['video_id'])


def model_name(variant):
    return f'tierb_{variant}' if variant in tier_b.MODEL_VARIANTS else 'full'


@contextmanager
def tier_b_adapters():
    from swinfusionpp.training import engine
    original_build, original_validate = engine.build_model, engine.validate_config

    def build(name):
        return tier_b.build_variant(name[len('tierb_'):]) if name.startswith('tierb_') else original_build(name)

    def validate(config):
        if config.get('tier_b_variant'):
            principal.validate_principal_bo(dict(config, model='full'))
            return
        return original_validate(config)
    class PolicyYaml:
        # Variants use the full model's frozen resource entry (same graph and memory).
        def __getattr__(self, name):
            return getattr(original_yaml, name)

        def safe_load(self, text):
            value = original_yaml.safe_load(text)
            if isinstance(value, dict) and 'models' in value and 'loader_workers' in value:
                value = dict(value, models=dict(value['models'], **{model_name(v): value['models']['full'] for v in tier_b.MODEL_VARIANTS}))
            return value
    original_yaml = engine.yaml
    engine.build_model, engine.validate_config, engine.yaml = build, validate, PolicyYaml()
    try:
        yield
    finally:
        engine.build_model, engine.validate_config, engine.yaml = original_build, original_validate, original_yaml


def run_config(variant):
    path = principal.FROZEN_SELECTED/f'swinfusionpp_{CONDITION}.yaml'
    base = yaml.safe_load(path.read_text())
    principal.validate_principal_bo(base)
    run_id = f'principal_tierb_{variant}_{CONDITION}_dataset_specific_bo_s1_v002'
    return dict(base, model=model_name(variant), tier_b_variant=variant, purpose='principal', data_protocol='recipe_v020',
                evidence_level='exploratory_single_seed', exploratory_single_seed=True, run_id=run_id, seed=tier_b.SEED,
                output_dir=f'logs/training_v020/tier_b/{variant}/{CONDITION}/seed_1',
                checkpoint_dir=f'checkpoints/training_v020/tier_b/{variant}/{CONDITION}/seed_1',
                base_config=str(path.relative_to(ROOT)), base_config_sha256=sha256_file(path),
                tier_b_definitions_sha256=sha256_file(ROOT/'scripts/tier_b_v020.py'),
                gamma_trigger=json.loads(TRIGGER.read_text())['trigger'] if variant == 'gamma_on' else None,
                augmentation_off=variant == 'randaugment_off')


def ensure_ledger():
    rows = pq.read_table(LEDGER).to_pylist() if LEDGER.exists() else []
    known = {r['run_id'] for r in rows}
    for variant in tier_b.MODEL_VARIANTS:  # A-12: preprocessing ablations (158-159) skipped
        config = run_config(variant)
        if config['run_id'] in known:
            continue
        path = ROOT/f'configs/training/tier_b_runs_v020/{config["run_id"]}.json'
        immutable_json(path, config)
        rows.append(dict(run_id=config['run_id'], variant=variant, phase_id=tier_b.PHASES[variant], condition=CONDITION, seed_slot=1,
                         output_dir=config['output_dir'], source_validation_output=f'results/metrics/source_validation_v020/tierb_{variant}_{CONDITION}.parquet',
                         state='RESERVED', config_path=str(path.relative_to(ROOT)), config_sha256=sha256_file(path), updated_at=utc_now(),
                         events_json=json.dumps([dict(state='RESERVED', at=utc_now(), evidence='tier_b_v020 reservation')])))
    atomic_write_parquet(LEDGER, pa.Table.from_pylist(rows))
    return rows


def transition(run_id, new_state, evidence):
    rows = pq.read_table(LEDGER).to_pylist()
    row = next(r for r in rows if r['run_id'] == run_id)
    if new_state not in principal.TRANSITIONS[row['state']]:
        raise ValueError(f'invalid_run_state_transition:{row["state"]}->{new_state}')
    events = json.loads(row['events_json'])
    events.append(dict(previous=row['state'], state=new_state, at=utc_now(), evidence=evidence))
    row.update(state=new_state, events_json=json.dumps(events, sort_keys=True), updated_at=utc_now())
    snapshot = EVENTS/f'{run_id}_{len(events):03d}_{new_state}.parquet'
    atomic_write_parquet(snapshot, pa.Table.from_pylist(rows))
    atomic_write_parquet(LEDGER, pa.Table.from_pylist(rows))
    return snapshot


def datasets(config, manifest, digest):
    if config['tier_b_variant'] == 'gamma_on':
        return (GammaRecipeClips(CONDITION, 'train', pool_manifest=manifest, pool_sha256=digest, augmentation=True, trigger=config['gamma_trigger']),
                GammaRecipeClips(CONDITION, 'validation', pool_manifest=manifest, pool_sha256=digest, trigger=config['gamma_trigger']))
    return (AcceptedRecipeClips(CONDITION, 'train', pool_manifest=manifest, pool_sha256=digest, augmentation=not config['augmentation_off']),
            AcceptedRecipeClips(CONDITION, 'validation', pool_manifest=manifest, pool_sha256=digest))


def run_variant(row):
    from scripts import principal_retention_v020 as retention
    from swinfusionpp.training.engine import run_training
    config = json.loads((ROOT/row['config_path']).read_text())
    directory = ROOT/config['output_dir']
    directory.mkdir(parents=True, exist_ok=True)
    if row['state'] in ('RESERVED', 'FAILED_INFRASTRUCTURE'):
        upload_verified(transition(row['run_id'], 'RUNNING' if row['state'] == 'RESERVED' else 'RESUMED', 'tier_b start/resume'), row['run_id'], restore=True)
    try:
        manifest, digest = principal.ensure_pool(CONDITION)
        def callback(epoch, metrics, summary):
            print(json.dumps(dict(retention=retention.prune(config), run_id=row['run_id'], epoch=epoch, roc_auc=metrics['roc_auc'])), flush=True)
            return False
        with tier_b_adapters(), retention.guarded_uploads(config):
            result = run_training(config, callback=callback, datasets=datasets(config, manifest, digest))
        if result['state'] != 'COMPLETED' or result['test_or_target_access']:
            raise ValueError('tier_b_result_not_completed_source_only')
        best = result['best']
        replay = directory/'checkpoint_replay.json'
        if not replay.exists():
            with (directory/'checkpoint_replay.log').open('w') as output:
                subprocess.run([sys.executable, '-m', 'scripts.tier_b_replay_v020', '--result', str(directory/'result.json'), '--output', str(replay),
                                '--pool-manifest', manifest, '--pool-sha256', digest], cwd=ROOT, env=dict(os.environ), stdout=output,
                               stderr=subprocess.STDOUT, check=True)
        if not json.loads(replay.read_text())['passed']:
            raise ValueError('tier_b_replay_failed')
        videos = pq.read_table(ROOT/best['predictions']).to_pylist()
        metrics = principal.recompute(videos, result['bindings']['validation']['documented_failures'])
        for key in ('roc_auc', 'pr_auc', 'bce'):
            if abs(metrics[key]-best['metrics'][key]) > 1e-12:
                raise ValueError('independent_tier_b_metric_mismatch')
        for video in videos:
            video.update(tier_b_variant=config['tier_b_variant'], evidence_level='exploratory_single_seed', principal_run_id=row['run_id'])
        output = ROOT/row['source_validation_output']
        atomic_write_parquet(output, pa.Table.from_pylist(videos))
        acceptance = directory/'principal_acceptance.json'
        atomic_write_json(acceptance, dict(passed=True, run_id=row['run_id'], phase_id=row['phase_id'], variant=config['tier_b_variant'],
                                           selected_epoch=best['epoch'], metrics=metrics, checkpoint_sha256=best['checkpoint_sha256'],
                                           exploratory_single_seed=True, test_or_target_access=False, at=utc_now()))
        retention.finish_run(config)
        for path in (output, acceptance, replay, directory/'result.json'):
            upload_verified(path, row['run_id'])
        upload_verified(transition(row['run_id'], 'COMPLETED', str(acceptance.relative_to(ROOT))), row['run_id'], restore=True)
        retention.release_local_after_completion(config)
    except Exception as error:
        numerical = isinstance(error, (FloatingPointError, ValueError)) or 'nonfinite' in str(error)
        failure = directory/('failure_'+utc_now().replace(':', '')+'.json')
        atomic_write_json(failure, dict(error=type(error).__name__, message=str(error), traceback=traceback.format_exc(), run_id=row['run_id'],
                                        classification='failed_numerical_or_contract' if numerical else 'failed_infrastructure_resumable', at=utc_now()))
        current = next(r for r in pq.read_table(LEDGER).to_pylist() if r['run_id'] == row['run_id'])
        if current['state'] in ('RUNNING', 'RESUMED'):
            transition(row['run_id'], 'FAILED_NUMERICAL' if numerical else 'FAILED_INFRASTRUCTURE', str(failure.relative_to(ROOT)))
        raise


def phase_status(phase):
    state = yaml.safe_load((ROOT/'state/phase_state.yaml').read_text())
    return next(r for r in state['phases'] if r['phase_id'] == phase)['status']


def main():
    while phase_status(153) != 'PASSED':
        if phase_status(48) == 'PASSED' and phase_status(152) == 'PASSED':
            from scripts import tier_b_freeze_v020
            tier_b_freeze_v020.main()
            continue
        print(json.dumps(dict(at=utc_now(), waiting_on='Phase 48 (then Phase 153 freeze)')), flush=True)
        time.sleep(600)
    # Also wait for the evaluation service's operating-point freeze: its source-validation
    # TTA pass cycles the shared training pools, which Tier B must not lose mid-run.
    points = ROOT/'results/metrics/source_validation_operating_points_v020.json'
    while not (ROOT/'logs/training_v020/M5_COMPLETE.json').exists() or not points.exists():
        print(json.dumps(dict(at=utc_now(), waiting_on='M5_COMPLETE and operating-point freeze')), flush=True)
        time.sleep(600)
    from scripts.model_phase_record import begin, close
    for row in ensure_ledger():
        if phase_status(row['phase_id']) == 'PASSED':
            continue
        contexts = ROOT/'logs/execution/v020_contexts'
        path = contexts/f'phase{row["phase_id"]}.json'
        if not path.exists():
            _, context = begin(row['phase_id'], [153], [ROOT/row['config_path']])
            atomic_write_json(path, context)
        if row['state'] != 'COMPLETED':
            print(json.dumps(dict(action='tier_b_start_or_resume', run_id=row['run_id'], at=utc_now())), flush=True)
            run_variant(row)
        acceptance = ROOT/row['output_dir']/'principal_acceptance.json'
        close(json.loads(path.read_text()), goal=f'Train and source-validate Tier B variant {row["variant"]} on FF++ C23 (exploratory single seed).',
              commands=[sys.executable+' -m scripts.tier_b_runner_v020'], decisions='D-33 frozen definitions (Phase 153).',
              criteria=[dict(criterion=k, status='PASS', evidence=v) for k, v in [
                  ('Config/topology diff verified; only the declared factor differs', 'tests/models/test_tier_b_definitions_v020.py'),
                  ('Source-only training; video-level validation; checkpoint replayed', str(acceptance.relative_to(ROOT))),
                  ('exploratory_single_seed labelled; no held-out scoring', str(acceptance.relative_to(ROOT)))]],
              outputs=[acceptance, ROOT/row['source_validation_output']], measurements=json.loads(acceptance.read_text())['metrics'],
              risks='Single exploratory seed; descriptive evidence only.', handoff='Held-out C23 evaluation in Phase 161.')
    atomic_write_json(DONE, dict(at=utc_now()))
    print('TIER_B_COMPLETE', flush=True)


if __name__ == '__main__':
    main()
