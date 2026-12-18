"""Gate analysis - shared pieces for the gate-analysis runs.

Import this first in every script. It puts the project root and ``src`` on the path,
defines the gate variants, and installs the adapters that let the unmodified original
engine (``swinfusionpp.training.engine``) train them.

Nothing under ``src/`` or ``scripts/`` is edited. Every change is applied at run time,
in the same way ``scripts/tier_b_runner_v020.py`` did for the original component variants.
"""
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent  # this folder must sit inside the project root
if not (ROOT / 'src' / 'swinfusionpp').is_dir() or not (ROOT / 'scripts').is_dir():
    sys.exit(f'"{HERE.name}" must be placed inside the project root (the folder with src/ and scripts/).\n'
             f'Found no src/swinfusionpp next to it at {ROOT}.')
for entry in (str(ROOT), str(ROOT / 'src'), str(HERE)):
    if entry not in sys.path:
        sys.path.insert(0, entry)
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')  # required by torch.use_deterministic_algorithms

CONDITIONS = ('ffpp_c23', 'ffpp_c40', 'celeb_df_v2', 'deeperforensics_1_0')
SEEDS = {1: 260901, 2: 260902, 3: 260903}

# Run families of the gate analysis.
#   engine_model : name the original engine/resource policy knows
#   base_config  : fixed-recipe config family under configs/training/fixed_no_bo/
#   gate_lr_multiplier : learning-rate multiplier for the 16 scalar gates (1 = original default)
FAMILIES = {
    'gate_lr30': dict(engine_model='full', base_config='swinfusionpp', gate_lr_multiplier=30.0,
                      description='SwinFusion++ with a 30x learning rate on the 16 zero-initialized gates'),
    'gate_open': dict(engine_model='full', base_config='swinfusionpp', gate_lr_multiplier=1.0,
                      description='SwinFusion++ with all gates fixed at 1 (original NoGateUpdates definition)'),
    'topology_control': dict(engine_model='topology', base_config='topology_control', gate_lr_multiplier=1.0,
                             description='Original topology control (no exchange blocks), new source dataset'),
    # Optional anchor: the unchanged original model, retrained on this machine, to show that
    # training here reproduces the original run of the same seed.
    'default_replication': dict(engine_model='full', base_config='swinfusionpp', gate_lr_multiplier=1.0,
                                description='Unchanged original SwinFusion++ retrained on this machine (replication anchor)'),
}
OUT_LOGS = 'logs/training_v020/gate_analysis'
OUT_CHECKPOINTS = 'checkpoints/training_v020/gate_analysis'
OUT_PREDICTIONS = 'results/raw_predictions_gate'
RECONSTRUCTED_ACCEPTANCE = 'reports/audit/gate_analysis_acceptance_reconstructed.json'
# Acceptance bindings that cannot be restored because the files were never backed up
# (catalog context, remediation v015 index) or are log files not needed for training.
DROPPABLE_BINDINGS = ('artifacts/preprocessing/phase23_42_remediation_v015/',
                      'artifacts/preprocessing/coverage_catalog_v010/context.json',
                      'logs/hpo/pilots/')


TRAINING_LOCK = 'logs/training_v020/gate_analysis/TRAINING_RUNNING.pid'


def training_pid():
    """PID of a gate-training process that is still alive on this machine, else None."""
    lock = ROOT / TRAINING_LOCK
    try:
        pid = int(lock.read_text().strip())
        os.kill(pid, 0)  # raises if the process is gone
        return pid
    except (FileNotFoundError, ValueError, ProcessLookupError):
        return None
    except PermissionError:
        return pid


@contextmanager
def training_lock():
    """Mark this process as the one gate-training process; scoring refuses to start meanwhile."""
    other = training_pid()
    if other and other != os.getpid():
        sys.exit(f'Another gate-training process is running (pid {other}). Only one may run at a time.')
    lock = ROOT / TRAINING_LOCK
    lock.parent.mkdir(parents=True, exist_ok=True)
    lock.write_text(str(os.getpid()))
    try:
        yield
    finally:
        lock.unlink(missing_ok=True)


def sha256_file(path, chunk=8 * 1024 * 1024):
    digest = hashlib.sha256()
    with open(path, 'rb', buffering=0) as handle:
        while block := handle.read(chunk):
            digest.update(block)
    return digest.hexdigest()


def run_id(family, condition, slot, smoke=False):
    return f'principal_{family}_{condition}_fixed_no_bo_s{slot}_v002' + ('_smoke' if smoke else '')


def run_dirs(family, condition, slot, smoke=False):
    tail = f'{"_smoke/" if smoke else ""}{family}/{condition}/seed_{slot}'
    return f'{OUT_LOGS}/{tail}', f'{OUT_CHECKPOINTS}/{tail}'


# --------------------------------------------------------------------------- models
def build_gate_model(family):
    """Model for a gate-analysis family; weights and state-dict keys equal the full model."""
    from swinfusionpp.models.full_model import SwinFusionModel
    if family in ('gate_lr30', 'default_replication'):
        return SwinFusionModel('full')  # same graph; gate_lr30 differs only in the gates' optimizer group
    if family == 'gate_open':
        from scripts import tier_b_v020
        return tier_b_v020.build_variant('no_gate')
    if family == 'topology_control':
        return SwinFusionModel('topology')
    raise ValueError('unknown_gate_family:' + str(family))


def knock_out_exchange(model):
    """Switch the exchange off at test time: every stage returns its aligned inputs unchanged.

    This is exactly the forward path of the topology control, evaluated with the trained
    weights of the given model. Returns the number of stages changed.
    """
    from scripts.tier_b_v020 import BypassUpdates
    from swinfusionpp.models.gated_updates import GatedStageUpdates
    changed = 0
    for stage in model.stages:
        if isinstance(getattr(stage, 'updates', None), GatedStageUpdates):
            stage.updates.__class__ = BypassUpdates
            changed += 1
    return changed


def gate_optimizer_groups(original):
    """Wrap recipe.optimizer_groups: move the 16 scalar gates into their own group."""
    def groups(model, config):
        base = original(model, config)
        multiplier = float(config.get('gate_lr_multiplier', 1.0))
        if multiplier == 1.0:
            return base
        from swinfusionpp.models.gated_updates import named_gates
        gate_ids = {id(p) for _, p in named_gates(model)}
        if len(gate_ids) != 16:
            raise ValueError('sixteen_scalar_gates_required')
        result, gates = [], []
        for group in base:
            moved = [p for p in group['params'] if id(p) in gate_ids]
            kept = [p for p in group['params'] if id(p) not in gate_ids]
            if moved and group['weight_decay'] != 0.0:
                raise ValueError('gates_expected_in_a_no_decay_group')
            gates.extend(moved)
            if kept:
                result.append(dict(group, params=kept))
        if len(gates) != 16:
            raise ValueError('gate_group_incomplete')
        result.append(dict(params=gates, lr=config['new_lr'] * multiplier, weight_decay=0.0, name='gates_no_decay'))
        return result
    return groups


# --------------------------------------------------------------------- engine adapters
def _local_proof(path, run, **_):
    path = Path(path)
    return dict(local=str(path), remote=None, bytes=path.stat().st_size, sha256=None, remote_verified=False,
                download_restore_verified=False, note='gate analysis: no per-file remote upload')


def _local_retention(checkpointdir, keep, proofs, ledger):
    """Keep only the latest and the best checkpoint on local disk (no remote copy exists)."""
    keep = {str(Path(p).resolve()) for p in keep}
    deleted = []
    for path in sorted(Path(checkpointdir).glob('epoch_*.pt')):
        if str(path.resolve()) in keep:
            continue
        deleted.append(dict(path=str(path), recoverable_from_remote=False))
        with Path(ledger).open('a') as output:
            output.write(json.dumps(deleted[-1]) + '\n')
        path.unlink()
        sidecar = path.with_suffix(path.suffix + '.json')
        if sidecar.exists():
            sidecar.unlink()
    return deleted


@contextmanager
def engine_adapters():
    """Let the unmodified original engine train the gate families, without per-epoch uploads."""
    from swinfusionpp.training import engine
    saved = {name: getattr(engine, name) for name in
             ('build_model', 'validate_config', 'yaml', 'optimizer_groups', 'upload_verified', 'retain_checkpoint_files')}

    def build(name):
        return build_gate_model(name) if name in ('gate_lr30', 'gate_open') else saved['build_model'](name)

    def validate(config):
        family = config.get('gate_family')
        if family in ('gate_lr30', 'gate_open'):
            return saved['validate_config'](dict(config, model='full'))  # same fixed-recipe checks as the full model
        return saved['validate_config'](config)

    class PolicyYaml:
        """Gate families use the full model's frozen resource entry (same graph and memory)."""
        def __getattr__(self, name):
            return getattr(saved['yaml'], name)

        def safe_load(self, text):
            value = saved['yaml'].safe_load(text)
            if isinstance(value, dict) and 'models' in value and 'loader_workers' in value:
                value = dict(value, models=dict(value['models'], gate_lr30=value['models']['full'],
                                                gate_open=value['models']['full']))
            return value

    engine.build_model, engine.validate_config, engine.yaml = build, validate, PolicyYaml()
    engine.optimizer_groups = gate_optimizer_groups(saved['optimizer_groups'])
    engine.upload_verified, engine.retain_checkpoint_files = _local_proof, _local_retention
    try:
        yield
    finally:
        for name, value in saved.items():
            setattr(engine, name, value)


# ------------------------------------------------------------------------ data layer
def install_reconstructed_data_layer(verbose=True):
    """Point the accepted v020 loader at the rebuilt catalog.

    The original loader refuses to start unless an acceptance record lists the exact hash
    of ``coverage_catalog_v010/context.json`` and of the remediation v015 index. Neither
    file was backed up. ``01_rebuild_catalog.py`` rebuilds the catalog and proves that
    ``videos.json`` is byte-identical to the original. This function then writes a
    derived acceptance record that (a) binds the rebuilt context, (b) keeps every original
    binding that still verifies, (c) lists the bindings it had to drop, and points the
    loader at it. Content checks inside the loader (split membership, labels, recipe
    hashes, documented failures, clip identities) stay active.
    """
    import scripts.coverage_indexed_dataset_v020 as v020
    from scripts.coverage_indexed_dataset_v011 import POPULATION
    context_path = POPULATION / 'context.json'
    if not context_path.exists():
        sys.exit('Catalog missing. Run 01_rebuild_catalog.py first.')
    context = json.loads(context_path.read_text())
    if context.get('status') == 'RECONSTRUCTED_FROM_BACKED_UP_V008_RECORDS_FOR_GATE_ANALYSIS':
        if context.get('videos_json_matches_original') is not True:
            sys.exit('The rebuilt videos.json does not match the original hash. Do not train on it.')
    original = json.loads(v020.ACCEPTANCE.read_text())
    if context_path.exists() and sha256_file(context_path) == original['catalog_context_sha256']:
        if verbose:
            print('data layer: original catalog present, nothing to reconstruct', flush=True)
        if not v020.READINESS.exists():
            v020.READINESS = POPULATION / 'videos.json'
        return dict(reconstructed=False)
    kept, dropped = {}, {}
    for name, digest in original['bindings'].items():
        path = ROOT / name
        state = 'missing' if not path.exists() else ('ok' if sha256_file(path) == digest else 'changed')
        if state == 'ok':
            kept[name] = digest
        else:
            dropped[name] = state
    unexpected = [n for n in dropped if not n.startswith(DROPPABLE_BINDINGS)]
    if unexpected:
        sys.exit('These bound files are missing or changed and are needed: ' + ', '.join(unexpected))
    derived = dict(original, catalog_context_sha256=sha256_file(context_path), bindings=kept,
                   gate_analysis_reconstruction=dict(
                       derived_from=str(v020.ACCEPTANCE.relative_to(ROOT)), derived_from_sha256=sha256_file(v020.ACCEPTANCE),
                       dropped_bindings=dropped, catalog_status=context.get('status'),
                       videos_json_sha256=context['files']['videos.json']['sha256'],
                       readiness_source='coverage_catalog_v010/videos.json (identical to remediation v015 for primary rows)'))
    out = ROOT / RECONSTRUCTED_ACCEPTANCE
    out.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(derived, indent=2, sort_keys=False) + '\n'
    if not out.exists() or out.read_text() != text:
        out.write_text(text)
    v020.ACCEPTANCE = out
    v020.READINESS = POPULATION / 'videos.json'
    if verbose:
        print(f'data layer: using rebuilt catalog; kept {len(kept)} bindings, dropped {len(dropped)} '
              f'({", ".join(sorted(dropped)) or "none"})', flush=True)
    return dict(reconstructed=True, kept=len(kept), dropped=dropped)
