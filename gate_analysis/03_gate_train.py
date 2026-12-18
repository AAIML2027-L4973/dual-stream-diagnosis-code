"""Gate analysis - step 03: train the gate-analysis runs.

Each run uses the original fixed recipe (configs/training/fixed_no_bo/*.yaml), the original
engine, the original seeds and the original data loader. Only the stated factor differs:

    gate_lr30         the 16 scalar gates get a 30x learning rate (still initialized at zero)
    gate_open         all gates fixed at 1, so the exchange is always on
    topology_control  no exchange blocks (the original control, on a new source dataset)

Usage, from the project root:

    # one-epoch smoke test (writes under .../gate_analysis/_smoke, safe to delete)
    python "gate_analysis/03_gate_train.py" --family gate_lr30 --condition ffpp_c23 --seed 1 --smoke

    # the planned 15 runs, in order; finished runs are skipped, interrupted runs resume
    python "gate_analysis/03_gate_train.py" --plan core

    # optional, 1.2 GPU-hours: retrain the unchanged original model to compare with the original log
    python "gate_analysis/03_gate_train.py" --plan replication

    # a single run
    python "gate_analysis/03_gate_train.py" --family gate_open --condition deeperforensics_1_0 --seed 2
"""
import argparse
import json
import sys
import time

import gate_common as G
from gate_common import ROOT

# Planned runs: FF++ C23 first (existing controls there), then DeeperForensics-1.0.
PLAN_CORE = [(family, condition, slot)
             for condition, families in (('ffpp_c23', ('gate_lr30', 'gate_open')),
                                         ('deeperforensics_1_0', ('gate_lr30', 'gate_open', 'topology_control')))
             for family in families for slot in (1, 2, 3)]


# Optional: retrain the unchanged original model (FF++ C23, seed 1) to compare with the original log.
PLAN_REPLICATION = [('default_replication', 'ffpp_c23', 1)]


def make_config(family, condition, slot, smoke=False):
    import yaml
    from swinfusionpp.training.recipe import validate_fixed
    spec = G.FAMILIES[family]
    path = ROOT / f'configs/training/fixed_no_bo/{spec["base_config"]}_{condition}.yaml'
    base = yaml.safe_load(path.read_text())
    validate_fixed(base)  # refuses any deviation from the fixed recipe
    if base['model'] != spec['engine_model'] or base['condition'] != condition:
        raise ValueError('fixed_config_identity_mismatch')
    output_dir, checkpoint_dir = G.run_dirs(family, condition, slot, smoke)
    config = dict(base, run_id=G.run_id(family, condition, slot, smoke), seed=G.SEEDS[slot], purpose='principal',
                  data_protocol='recipe_v020', output_dir=output_dir, checkpoint_dir=checkpoint_dir,
                  base_config=str(path.relative_to(ROOT)), base_config_sha256=G.sha256_file(path),
                  gate_family=family, gate_lr_multiplier=spec['gate_lr_multiplier'],
                  gate_analysis_code_sha256=G.sha256_file(G.HERE / 'gate_common.py'))
    if family in ('gate_lr30', 'gate_open'):
        config['model'] = family  # resolved by gate_common.engine_adapters
    return config


def train_one(family, condition, slot, smoke=False):
    from scripts import principal_v020 as principal
    from scripts.coverage_indexed_dataset_v020 import AcceptedRecipeClips
    from swinfusionpp.training.engine import run_training
    config = make_config(family, condition, slot, smoke)
    directory = ROOT / config['output_dir']
    result_path = directory / 'result.json'
    if result_path.exists():
        result = json.loads(result_path.read_text())
        print(json.dumps(dict(skip='already finished', run_id=config['run_id'], state=result['state'],
                              best_epoch=result['best']['epoch'], best_auc=result['best']['metrics']['roc_auc'])), flush=True)
        return result
    G.install_reconstructed_data_layer()
    manifest, digest = principal.ensure_pool(condition)  # in-memory clip pool for this source dataset
    datasets = (AcceptedRecipeClips(condition, 'train', pool_manifest=manifest, pool_sha256=digest, augmentation=True),
                AcceptedRecipeClips(condition, 'validation', pool_manifest=manifest, pool_sha256=digest))
    print(json.dumps(dict(start=config['run_id'], family=family, condition=condition, seed=config['seed'],
                          train_clips=len(datasets[0].clips), validation_clips=len(datasets[1].clips), smoke=smoke)), flush=True)
    started = time.monotonic()

    def callback(epoch, metrics, summary):
        gates = summary['training'].get('gates') or {}
        largest = max((abs(v) for v in gates.values()), default=0.0)
        print(json.dumps(dict(run_id=config['run_id'], epoch=epoch, val_auc=round(metrics['roc_auc'], 5),
                              largest_raw_gate=round(largest, 4), minutes=round((time.monotonic() - started) / 60, 1))), flush=True)
        return smoke  # the smoke test stops after its first epoch

    with G.engine_adapters():
        result = run_training(config, callback=callback, datasets=datasets)
    if result['test_or_target_access']:
        raise RuntimeError('source_only_training_violated')
    if not smoke and result['state'] != 'COMPLETED':
        raise RuntimeError('run_did_not_complete:' + result['state'])
    best = result['best']
    summary = dict(run_id=config['run_id'], state=result['state'], completed_epochs=result['completed_epochs'],
                   best_epoch=best['epoch'], best_val_auc=best['metrics']['roc_auc'], checkpoint=best['checkpoint'],
                   hours=round(result['elapsed_seconds'] / 3600, 2), gates_at_best=best['training'].get('gates'))
    (directory / 'gate_run_summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(dict(finished=config['run_id'], best_epoch=best['epoch'], best_val_auc=best['metrics']['roc_auc'],
                          hours=summary['hours'])), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--plan', choices=['core', 'replication'],
                        help="core: the planned 15 runs in order; replication: one optional run of the unchanged original model")
    parser.add_argument('--family', choices=sorted(G.FAMILIES))
    parser.add_argument('--condition', choices=G.CONDITIONS)
    parser.add_argument('--seed', type=int, choices=[1, 2, 3], help='seed slot (1, 2 or 3)')
    parser.add_argument('--smoke', action='store_true', help='train one epoch into a separate _smoke folder, then stop')
    parser.add_argument('--list', action='store_true', help='print the planned runs and their status, then exit')
    args = parser.parse_args()
    if args.list or args.plan:
        todo = []
        plan = PLAN_REPLICATION if args.plan == 'replication' else PLAN_CORE
        for family, condition, slot in plan:
            done = (ROOT / G.run_dirs(family, condition, slot)[0] / 'result.json').exists()
            print(f'{"done   " if done else "pending"}  {G.run_id(family, condition, slot)}')
            if not done:
                todo.append((family, condition, slot))
        if args.list:
            return 0
        with G.training_lock():
            for family, condition, slot in todo:
                train_one(family, condition, slot)
        print('GATE_REPLICATION_COMPLETE' if args.plan == 'replication' else 'GATE_TRAINING_PLAN_COMPLETE', flush=True)
        return 0
    if not (args.family and args.condition and args.seed):
        parser.error('give --plan core, or --family, --condition and --seed')
    with G.training_lock():
        train_one(args.family, args.condition, args.seed, smoke=args.smoke)
    return 0


if __name__ == '__main__':
    sys.exit(main())
