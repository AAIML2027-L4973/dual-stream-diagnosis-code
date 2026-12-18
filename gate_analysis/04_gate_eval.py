"""Gate analysis - step 04: score runs on the held-out test sets.

For each run it loads the selected (best-validation) checkpoint, scores seven clips
per test video with the original test loader, averages the clip logits per video, and
writes one prediction table per test set:

    results/raw_predictions_gate/<source>_to_<target>/<run_id>[__knockout].video_predictions.parquet

No threshold is fitted or applied here. The tables carry the labels and dependency
clusters that the paper statistics need (ROC-AUC, cluster bootstrap, permutation test).

``--knockout`` switches the exchange blocks off at test time (the model then follows
the topology-control path with its own trained weights). The difference to the normal
score measures how much the model relies on the exchange.

Usage, from the project root:

    # 1. check the pipeline against the original: re-score one existing original run
    python "gate_analysis/04_gate_eval.py" --run-dir logs/training_v020/swinfusionpp/fixed_no_bo/ffpp_c23/seed_1 \
        --targets ffpp_c23 --verify-against results/raw_predictions_v020

    # 2. score every finished gate-analysis run on all four test sets
    python "gate_analysis/04_gate_eval.py" --all-gate-runs

    # 3. knockout scores for the original default models and the gate_lr30 and gate_open models
    python "gate_analysis/04_gate_eval.py" --knockout-plan
"""
import argparse
import json
import math
from pathlib import Path
import sys

import gate_common as G
from gate_common import ROOT

# Original runs whose saved checkpoints are re-scored with the exchange knocked out.
ORIGINAL_DEFAULT_RUNS = [f'logs/training_v020/swinfusionpp/fixed_no_bo/{c}/seed_{s}'
                       for c in ('ffpp_c23', 'deeperforensics_1_0') for s in (1, 2, 3)]


def gate_run_dirs(families=None):
    base = ROOT / G.OUT_LOGS
    found = []
    for family in sorted(families or G.FAMILIES):
        for result in sorted((base / family).glob('*/seed_*/result.json')):
            found.append(result.parent)
    return found


def load_model(config, knockout):
    from swinfusionpp.training.engine import build_model
    family = config.get('gate_family')
    model = G.build_gate_model(family) if family in ('gate_lr30', 'gate_open') else build_model(config['model'])
    # original runs and default_replication carry model='full'; topology_control carries model='topology'
    return model, (G.knock_out_exchange if knockout else (lambda m: 0))


def prepare_run(run_dir):
    """Read a run folder and check that its selected checkpoint is present and intact."""
    run_dir = Path(run_dir)
    run_dir = run_dir if run_dir.is_absolute() else ROOT / run_dir
    result = json.loads((run_dir / 'result.json').read_text())
    config = json.loads((run_dir / 'config.json').read_text())
    if result['state'] != 'COMPLETED':
        print(json.dumps(dict(skip='run not completed', run_id=config['run_id'], state=result['state'])), flush=True)
        return None
    best = result['best']
    checkpoint = ROOT / best['checkpoint']
    if not checkpoint.exists():
        sys.exit(f'Checkpoint missing: {checkpoint}\nRestore it from your backup.')
    if G.sha256_file(checkpoint) != best['checkpoint_sha256']:
        sys.exit(f'Checkpoint hash mismatch: {checkpoint}')
    return dict(config=config, best=best, checkpoint=checkpoint)


def score_target(target, jobs, verify_against=None, workers=8):
    """Score every (run, knockout) job on one test set; the test pool is built once."""
    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq
    import torch
    from torch.utils.data import DataLoader
    import yaml
    from sklearn.metrics import roc_auc_score
    from scripts import heldout_eval_v020 as heldout
    from swinfusionpp.models.checkpoints import normalize_rgb
    from swinfusionpp.training.source_data import CONDITIONS, worker_init

    def output_path(run, knockout):
        direction = f'{run["config"]["condition"]}_to_{target}'
        name = f'{run["config"]["run_id"]}{"__knockout" if knockout else ""}.video_predictions.parquet'
        return direction, ROOT / G.OUT_PREDICTIONS / direction / name

    pending = [(run, knockout) for run, knockout in jobs if verify_against or not output_path(run, knockout)[1].exists()]
    summaries, context = [], None
    if pending:
        policy = yaml.safe_load((ROOT / 'configs/training/resource_policy.yaml').read_text())
        torch.set_num_threads(policy['cpu_threads'])
        torch.use_deterministic_algorithms(True)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        pool = heldout.build_test_pool(target)
        dataset = heldout.HeldoutRecipeClips(target, pool_manifest=pool[0], pool_sha256=pool[1])
        plan = dataset.anchor_plan()  # seven locked clips per video, no labels
        indices = [i for clip_indices in plan.values() for i in clip_indices]
        test_rows = heldout.test_rows(target)
        split = {r['file_id']: r for r in pq.read_table(
            ROOT / f'splits/{CONDITIONS[target]}/split_manifest_v001.parquet').to_pylist()}
        context = dict(policy=policy, dataset=dataset, indices=indices, test_rows=test_rows, split=split)

    for run, knockout in jobs:
        config, best = run['config'], run['best']
        direction, out = output_path(run, knockout)
        if (run, knockout) not in pending:
            rows = pq.read_table(out).to_pylist()
        else:
            engine_model = 'full' if config.get('gate_family') in ('gate_lr30', 'gate_open') else config['model']
            payload = torch.load(run['checkpoint'], map_location='cpu', weights_only=True)
            model, knock = load_model(config, knockout)
            model.load_state_dict(payload['model'], strict=True)
            del payload
            changed = knock(model)
            if knockout and changed != 4:
                sys.exit(f'Knockout needs a model with four exchange blocks; {config["run_id"]} has {changed}.')
            model.cuda().eval()
            loader = DataLoader(context['dataset'], batch_size=context['policy']['models'][engine_model]['microbatch'],
                                sampler=context['indices'], num_workers=workers, pin_memory=True, prefetch_factor=2,
                                worker_init_fn=worker_init, multiprocessing_context='spawn')
            by_video = {}
            with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
                for batch in loader:
                    x = normalize_rgb(batch['rgb'].cuda(non_blocking=True))
                    logits = model(x).float().cpu().flatten().tolist()
                    for video_id, logit in zip(batch['video_id'], logits):
                        if not math.isfinite(logit):
                            raise FloatingPointError('nonfinite_test_logit')
                        by_video.setdefault(video_id, []).append(float(logit))
            del loader, model
            torch.cuda.empty_cache()
            rows = []
            for video_id, v in sorted(context['test_rows'].items()):
                logits = by_video.get(video_id, [])
                if len(logits) != 7:
                    raise ValueError('seven_clip_logits_required:' + video_id)
                logit = float(np.mean(logits))
                rows.append(dict(video_id=video_id, label=int(v['label']), video_logit=logit, analysis_status='analyzed',
                                 model_score_uncalibrated=1 / (1 + math.exp(-logit)),
                                 dependency_cluster=v['dependency_cluster'], source_group=v['source_group'],
                                 global_cluster=context['split'][video_id]['global_cross_dataset_dependency_cluster'],
                                 run_id=config['run_id'], knockout=bool(knockout),
                                 checkpoint_sha256=best['checkpoint_sha256']))
            if not verify_against:
                out.parent.mkdir(parents=True, exist_ok=True)
                pq.write_table(pa.Table.from_pylist(rows), out)
        auc = float(roc_auc_score([r['label'] for r in rows], [r['video_logit'] for r in rows]))
        summary = dict(run_id=config['run_id'], knockout=bool(knockout), source=config['condition'], target=target,
                       videos=len(rows), roc_auc=round(auc, 6))
        if verify_against:
            reference = ROOT / verify_against / direction / f'{config["run_id"]}.video_predictions.parquet'
            ref = {r['video_id']: r['video_logit'] for r in pq.read_table(reference).to_pylist()}
            same = set(ref) == {r['video_id'] for r in rows}
            worst = max(abs(r['video_logit'] - ref[r['video_id']]) for r in rows) if same else float('inf')
            summary.update(reference_videos=len(ref), same_video_set=same, max_abs_logit_difference=worst,
                           reproduces_original=same and worst < 1e-3)
        print(json.dumps(summary), flush=True)
        summaries.append(summary)
    if pending:
        heldout.release_test_pool(target)
    return summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--run-dir', action='append', default=[], help='run folder with result.json and config.json (repeatable)')
    parser.add_argument('--all-gate-runs', action='store_true', help='score every finished gate-analysis run')
    parser.add_argument('--knockout-plan', action='store_true',
                        help='knockout scores for the six original default models and the gate_lr30 and gate_open models')
    parser.add_argument('--targets', nargs='+', choices=G.CONDITIONS, default=list(G.CONDITIONS))
    parser.add_argument('--knockout', action='store_true', help='switch the exchange off at test time')
    parser.add_argument('--verify-against', help='folder with original predictions to compare with, e.g. results/raw_predictions_v020')
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--while-training', action='store_true',
                        help='score while a training run is active: keep its data pool and skip the lock check '
                             '(needs spare GPU memory and shared memory; scoring itself is unaffected)')
    args = parser.parse_args()

    if G.training_pid() and not args.while_training:
        sys.exit(f'Training is still running (pid {G.training_pid()}). Scoring frees the training pool, '
                 'so wait until training has finished, or pass --while-training.')
    G.install_reconstructed_data_layer()
    if not args.while_training:
        from scripts import principal_v020 as principal
        for condition in G.CONDITIONS:  # free the training pools; test pools need the shared memory
            principal.release(condition)

    jobs = [(d, args.knockout) for d in args.run_dir]
    if args.all_gate_runs:
        jobs += [(d, False) for d in gate_run_dirs()]
    if args.knockout_plan:
        jobs += [(d, True) for d in ORIGINAL_DEFAULT_RUNS] + [(d, True) for d in gate_run_dirs(['gate_lr30', 'gate_open'])]
    if not jobs:
        parser.error('nothing to score: give --run-dir, --all-gate-runs or --knockout-plan')
    prepared = [(prepare_run(run_dir), knockout) for run_dir, knockout in jobs]
    prepared = [(run, knockout) for run, knockout in prepared if run is not None]
    summaries = []
    for target in args.targets:  # one shared-memory test pool at a time
        summaries += score_target(target, prepared, verify_against=args.verify_against, workers=args.workers)
    log = ROOT / G.OUT_PREDICTIONS / 'eval_summary.jsonl'
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open('a') as output:
        for summary in summaries:
            output.write(json.dumps(summary) + '\n')
    if args.verify_against and summaries and not all(s.get('reproduces_original') for s in summaries):
        print('VERIFICATION FAILED: scores differ from the original predictions. Stop and report this.', flush=True)
        return 2
    print('GATE_EVAL_DONE', flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
