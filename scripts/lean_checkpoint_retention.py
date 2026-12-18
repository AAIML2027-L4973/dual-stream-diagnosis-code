"""Explicit orchestration-only retention; scientific trainer sources stay frozen.

Preserve all pilot backups. New HPO trials keep latest+best while active and best
after completion. Only exact, proof-bound future checkpoint objects may be
permanently removed; every prediction/config/log/hash remains retained.
"""
from contextlib import contextmanager
import fcntl
import json
from pathlib import Path
import re
import shutil
import subprocess

import yaml

from scripts.phase_common import ROOT, atomic_write_json, sha256_file, utc_now
from swinfusionpp.training.durability import CONFIG, REMOTE, upload_verified

POLICY = 'latest_best_then_best_v001'
CEILING = 500_000_000_000
CONDITIONS = ('ffpp_c23', 'ffpp_c40', 'celeb_df_v2', 'deeperforensics_1_0')


def inventory():
    """Count physical checkpoint versions, including hidden historical versions."""
    result = subprocess.run(['rclone', '--config', str(CONFIG), 'lsjson', REMOTE,
        '--recursive', '--files-only', '--include', '*.pt', '--b2-versions', '--hash'],
        check=True, capture_output=True, text=True)
    return [r for r in json.loads(result.stdout) if '/checkpoints/hpo/' in r['Path']]


def total_bytes(entries):
    if any(r['Size'] < 0 for r in entries):
        raise RuntimeError('unknown_remote_checkpoint_size')
    return sum(r['Size'] for r in entries)


def validate_target(config, proof):
    condition = config['condition']; number = config['trial_number']
    if condition not in CONDITIONS or type(number) is not int or number < 1 or config['purpose'] != 'hpo':
        raise RuntimeError('pilot_or_non_hpo_checkpoint_is_protected')
    run_id = f'hpo_{condition}_v001_t{number:03d}'
    prefix = f'checkpoints/hpo/{condition}/trial_{number:03d}/'
    local = proof['local']
    if config['run_id'] != run_id or config['checkpoint_dir'] != prefix.rstrip('/'):
        raise RuntimeError('retention_run_identity_mismatch')
    if not local.startswith(prefix) or not re.fullmatch(r'epoch_\d{3}\.pt', local[len(prefix):]):
        raise RuntimeError('checkpoint_deletion_outside_exact_trial_scope')
    expected = REMOTE + run_id + '/' + local
    if proof['remote'] != expected or not proof.get('remote_verified'):
        raise RuntimeError('checkpoint_deletion_proof_mismatch')
    return expected[len(REMOTE):]


def require_matching_object(entry, proof):
    if entry['Size'] != proof['bytes'] or entry.get('Hashes', {}).get('sha1') != proof['sha1']:
        raise RuntimeError('remote_checkpoint_hash_or_size_changed')


def budget(root=ROOT):
    path = root/'configs/experiments/hpo_budget_amendment_v003.yaml'
    value = yaml.safe_load(path.read_text())
    if not value.get('approved') or value.get('retention', {}).get('policy_id') != POLICY:
        raise RuntimeError('lean_retention_requires_explicit_D13_approval')
    ceiling = value['remote_checkpoint_storage_ceiling_bytes']
    if not 0 < ceiling <= CEILING:
        raise RuntimeError('remote_checkpoint_ceiling_exceeds_user_500GB_limit')
    for name, digest in value['retention']['source_sha256'].items():
        if sha256_file(root/name) != digest:
            raise RuntimeError('retention_implementation_changed:' + name)
    return value


def authorize_upload(entries, relative_remote, size, ceiling):
    if size < 0 or not 0 < ceiling <= CEILING:
        raise RuntimeError('invalid_checkpoint_size_or_ceiling')
    existing = [r for r in entries if r['Path'] == relative_remote]
    if len(existing) > 1:
        raise RuntimeError('ambiguous_remote_checkpoint_versions')
    # Existing immutable object needs no extra space; upload_verified still
    # rejects changed content and verifies its digest independently.
    additional = 0 if existing else size
    if existing and existing[0]['Size'] != size:
        raise RuntimeError('immutable_checkpoint_size_changed')
    if total_bytes(entries) + additional > ceiling:
        raise RuntimeError('D13_storage_ceiling_before_checkpoint_upload')


@contextmanager
def guarded_uploads(config, root=ROOT):
    """Inject ONLY a pre-upload storage check into the unchanged trainer.

The config binds the budget/adapter hashes. No model, sampling, gradient,
validation or selection function is replaced. Single-worker process lock.
"""
    value = budget(root)
    from swinfusionpp.training import engine
    original = engine.upload_verified
    lockpath = root/'state/hpo_retention.lock'; lockpath.parent.mkdir(parents=True, exist_ok=True)
    with lockpath.open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        def guarded(path, run_id, *, restore=False):
            path = Path(path)
            if path.suffix == '.pt':
                relative = path.resolve().relative_to(root.resolve()).as_posix()
                proof = dict(local=relative, remote=REMOTE+run_id+'/'+relative, remote_verified=True)
                remote_relative = validate_target(config, proof)
                if shutil.disk_usage(root).free < 50*1024**3:
                    raise RuntimeError('local_disk_floor_50GiB')
                authorize_upload(inventory(), remote_relative, path.stat().st_size,
                    value['remote_checkpoint_storage_ceiling_bytes'])
            elif path == root/config['output_dir']/'result.json':
                # Amend only retention metadata before its first immutable
                # upload: the frozen trainer assumes all epoch backups survive.
                result=json.loads(path.read_text())
                result['released_checkpoints_recoverable_from_remote']=False
                result['retention_policy']=dict(policy_id=POLICY,
                    journal=config['output_dir']+'/remote_retention',
                    best_checkpoint_preserved=True,all_historical_epoch_weights_retained=False,
                    predictions_and_objective_history_retained=True)
                atomic_write_json(path,result)
            return original(path, run_id, restore=restore)
        engine.upload_verified = guarded
        try:
            yield
        finally:
            engine.upload_verified = original
            fcntl.flock(lock, fcntl.LOCK_UN)


def prune(config, *, terminal=False, root=ROOT):
    """Delete only superseded future objects after protected checkpoints verify.

Intent is durable locally AND remotely before deletion. A crash after deletion
can be reconciled only when that exact prior intent exists. Pilot trial000 is
never passed to this routine. This never deletes local files.
"""
    budget(root)
    directory = root/config['output_dir']
    proofs = json.loads((directory/'remote_proofs.json').read_text())
    summaries = [json.loads(p.read_text()) for p in sorted(directory.glob('epoch_*.json'))]
    if not summaries:
        raise RuntimeError('retention_requires_committed_validation')
    from swinfusionpp.training.recipe import rank
    best = max(summaries, key=lambda e: rank(e['metrics'], e['epoch']))
    latest = max(summaries, key=lambda e: e['epoch'])
    keep = {Path(best['checkpoint']).name}
    if not terminal:
        keep.add(Path(latest['checkpoint']).name)
    else:
        result = json.loads((directory/'result.json').read_text())
        if result['state'] not in ('COMPLETED', 'PRUNED') or result['best']['checkpoint_sha256'] != best['checkpoint_sha256']:
            raise RuntimeError('terminal_retention_requires_matching_result')
    entries = inventory(); by_path = {r['Path']: r for r in entries}
    for name in keep:
        proof = proofs[name]; target = validate_target(config, proof)
        if target not in by_path:
            raise RuntimeError('protected_checkpoint_missing_remotely')
        require_matching_object(by_path[target], proof)
        summary = next(e for e in summaries if Path(e['checkpoint']).name == name)
        if proof['sha256'] != summary['checkpoint_sha256'] or sha256_file(root/summary['checkpoint']) != proof['sha256']:
            raise RuntimeError('protected_local_checkpoint_or_summary_changed')
    events = directory/'remote_retention'; events.mkdir(exist_ok=True)
    removed = []
    for name, proof in sorted(proofs.items()):
        target = validate_target(config, proof)
        if name in keep:
            continue
        intentpath = events/(name+'.intent.json'); donepath = events/(name+'.deleted.json')
        if donepath.exists():
            if target in by_path:
                raise RuntimeError('deleted_checkpoint_unexpectedly_reappeared')
            upload_verified(donepath, config['run_id'])
            continue
        if target not in by_path and not intentpath.exists():
            raise RuntimeError('checkpoint_missing_without_deletion_intent')
        if target in by_path:
            require_matching_object(by_path[target], proof)
        intent = dict(policy=POLICY, proof=proof, protected=sorted(keep),
            reason='superseded_epoch_weights_only', permanently_unrecoverable=True)
        if intentpath.exists():
            old = json.loads(intentpath.read_text())
            if old['proof'] != proof or old['policy'] != POLICY:
                raise RuntimeError('deletion_intent_binding_changed')
        else:
            atomic_write_json(intentpath, dict(intent, at=utc_now()))
        upload_verified(intentpath, config['run_id'], restore=True)
        if target in by_path:
            subprocess.run(['rclone', '--config', str(CONFIG), 'deletefile', proof['remote'],
                '--b2-hard-delete'], check=True, capture_output=True, text=True)
        if any(r['Path'] == target for r in inventory()):
            raise RuntimeError('checkpoint_deletion_not_confirmed')
        record = dict(policy=POLICY, at=utc_now(), proof=proof, intent_sha256=sha256_file(intentpath),
            deletion_verified=True, permanently_unrecoverable=True)
        atomic_write_json(donepath, record)
        upload_verified(donepath, config['run_id'], restore=True)
        removed.append(proof['bytes'])
    return dict(deleted_checkpoints=len(removed),deleted_bytes=sum(removed),protected=sorted(keep))


def finish_trial(config, root=ROOT):
    result=prune(config,terminal=True,root=root)
    path=root/config['output_dir']/'retention_terminal_verified.json'
    receipt=dict(at=utc_now(),policy=POLICY,result=result,
        config_sha256=sha256_file(root/config['output_dir']/'config.json'))
    if path.exists():receipt=json.loads(path.read_text())
    else:atomic_write_json(path,receipt)
    upload_verified(path,config['run_id'],restore=True)
    return result
