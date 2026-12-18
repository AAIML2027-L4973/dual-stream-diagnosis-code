"""Lean durable checkpoints for v020 principal runs (same rules as the HPO policy).

While a run is active: upload epoch 1, every CADENCE-th epoch and every new best
(user cadence decision); keep the newest uploaded checkpoint and the best remotely.
After completion: keep only the best remotely (hard-deleting superseded exact objects
after a durable, remotely restored intent), then release all local weights once the
best is verified remotely (M7 evaluation restores it from B2). Pilots and HPO objects
are never candidates. Principal remote checkpoint ceiling: 300 GB (separate from HPO).
"""
from contextlib import contextmanager
import fcntl
import json
from pathlib import Path
import re
import shutil
import subprocess

from scripts.phase_common import ROOT, atomic_write_json, sha256_file, utc_now
from scripts.lean_checkpoint_retention import require_matching_object, authorize_upload
from scripts.lean_checkpoint_retention_v020 import backup_due
from swinfusionpp.training.durability import CONFIG, REMOTE, upload_verified
from swinfusionpp.training.recipe import rank

POLICY = 'principal_latest_best_then_best_v020'
CEILING = 300_000_000_000


def inventory():
    result = subprocess.run(['rclone', '--config', str(CONFIG), 'lsjson', REMOTE, '--recursive', '--files-only',
                             '--include', 'principal_*/**.pt', '--b2-versions', '--hash'], check=True, capture_output=True, text=True)
    return [r for r in json.loads(result.stdout) if '/checkpoints/training_v020/' in r['Path']]


def validate_target(config, proof):
    if config.get('purpose') != 'principal' or config.get('data_protocol') != 'recipe_v020' or not re.fullmatch(r'principal_[a-z0-9_]+_s[123]_v002', config['run_id']):
        raise RuntimeError('non_principal_checkpoint_is_protected')
    prefix = config['checkpoint_dir'].rstrip('/')+'/'
    if not prefix.startswith('checkpoints/training_v020/'):
        raise RuntimeError('principal_checkpoint_scope')
    local = proof['local']
    if not local.startswith(prefix) or not re.fullmatch(r'epoch_\d{3}\.pt', local[len(prefix):]):
        raise RuntimeError('checkpoint_deletion_outside_exact_run_scope')
    expected = REMOTE+config['run_id']+'/'+local
    if proof['remote'] != expected or not proof.get('remote_verified'):
        raise RuntimeError('checkpoint_proof_mismatch')
    return expected[len(REMOTE):]


@contextmanager
def guarded_uploads(config, root=ROOT):
    from swinfusionpp.training import engine
    original = engine.upload_verified
    original_retain = engine.retain_checkpoint_files
    lockpath = root/'state/principal_retention.lock'
    lockpath.parent.mkdir(parents=True, exist_ok=True)
    with lockpath.open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)

        def guarded(path, run_id, *, restore=False):
            path = Path(path)
            if path.suffix == '.pt':
                relative = path.resolve().relative_to(root.resolve()).as_posix()
                remote_relative = validate_target(config, dict(local=relative, remote=REMOTE+run_id+'/'+relative, remote_verified=True))
                if not backup_due(config, path, root):
                    return dict(local=relative, remote=None, remote_verified=False, deferred=True, bytes=path.stat().st_size,
                                sha256=sha256_file(path), at=utc_now(), reason='backup_cadence_v020', download_restore_verified=False)
                if shutil.disk_usage(root).free < 50*1024**3:
                    raise RuntimeError('local_disk_floor_50GiB')
                authorize_upload(inventory(), remote_relative, path.stat().st_size, CEILING)
            elif path == root/config['output_dir']/'result.json':
                result = json.loads(path.read_text())
                result['released_checkpoints_recoverable_from_remote'] = False
                result['retention_policy'] = dict(policy_id=POLICY, best_checkpoint_preserved=True,
                                                  all_historical_epoch_weights_retained=False, predictions_and_objective_history_retained=True)
                atomic_write_json(path, result)
            return original(path, run_id, restore=restore)

        def retain(checkpointdir, keep, proofs, ledger):
            keep_paths = {str(Path(p).resolve()) for p in keep}
            released = []
            for path in sorted(Path(checkpointdir).glob('epoch_*.pt')):
                proof = proofs.get(path.name)
                if str(path.resolve()) in keep_paths or not proof or not proof.get('deferred'):
                    continue
                if sha256_file(path) != proof['sha256']:
                    raise RuntimeError('deferred_local_checkpoint_changed')
                released.append(dict(path=str(path.relative_to(root)), sha256=proof['sha256'], remote=None,
                                     recoverable_from_remote=False, reason='superseded_deferred_backup_cadence_v020', at=utc_now()))
                with Path(ledger).open('a') as output:
                    output.write(json.dumps(released[-1])+'\n')
                path.unlink()
                sidecar = path.with_suffix(path.suffix+'.json')
                if sidecar.exists():
                    sidecar.unlink()
            return released+original_retain(checkpointdir, keep, {k: v for k, v in proofs.items() if not v.get('deferred')}, ledger)
        engine.upload_verified = guarded
        engine.retain_checkpoint_files = retain
        try:
            yield
        finally:
            engine.upload_verified = original
            engine.retain_checkpoint_files = original_retain
            fcntl.flock(lock, fcntl.LOCK_UN)


def prune(config, *, terminal=False, root=ROOT):
    directory = root/config['output_dir']
    proofs = json.loads((directory/'remote_proofs.json').read_text())
    summaries = [json.loads(p.read_text()) for p in sorted(directory.glob('epoch_*.json'))]
    best = max(summaries, key=lambda e: rank(e['metrics'], e['epoch']))
    latest = max(summaries, key=lambda e: e['epoch'])
    keep = {Path(best['checkpoint']).name}
    uploaded = sorted(n for n, pr in proofs.items() if not pr.get('deferred'))
    if not terminal:
        name = Path(latest['checkpoint']).name
        if proofs.get(name, {}).get('deferred'):
            return dict(deleted_checkpoints=0, deleted_bytes=0, deferred_epoch=True)
        keep.add(name)
        if uploaded:
            keep.add(uploaded[-1])
    else:
        result = json.loads((directory/'result.json').read_text())
        if result['state'] != 'COMPLETED' or result['best']['checkpoint_sha256'] != best['checkpoint_sha256']:
            raise RuntimeError('terminal_retention_requires_matching_result')
    by_path = {r['Path']: r for r in inventory()}
    for name in keep:
        proof = proofs[name]
        if proof.get('deferred'):
            raise RuntimeError('protected_checkpoint_was_never_uploaded:'+name)
        target = validate_target(config, proof)
        if target not in by_path:
            raise RuntimeError('protected_checkpoint_missing_remotely')
        require_matching_object(by_path[target], proof)
    events = directory/'remote_retention'
    events.mkdir(exist_ok=True)
    removed = []
    for name, proof in sorted(proofs.items()):
        if proof.get('deferred') or name in keep:
            continue
        target = validate_target(config, proof)
        intentpath, donepath = events/(name+'.intent.json'), events/(name+'.deleted.json')
        if donepath.exists():
            continue
        if target not in by_path and not intentpath.exists():
            raise RuntimeError('checkpoint_missing_without_deletion_intent')
        if target in by_path:
            require_matching_object(by_path[target], proof)
        if not intentpath.exists():
            atomic_write_json(intentpath, dict(policy=POLICY, proof=proof, protected=sorted(keep), at=utc_now(),
                                               reason='superseded_epoch_weights_only', permanently_unrecoverable=True))
        upload_verified(intentpath, config['run_id'], restore=True)
        if target in by_path:
            subprocess.run(['rclone', '--config', str(CONFIG), 'deletefile', proof['remote'], '--b2-hard-delete'],
                           check=True, capture_output=True, text=True)
        if any(r['Path'] == target for r in inventory()):
            raise RuntimeError('checkpoint_deletion_not_confirmed')
        atomic_write_json(donepath, dict(policy=POLICY, at=utc_now(), proof=proof, intent_sha256=sha256_file(intentpath),
                                         deletion_verified=True, permanently_unrecoverable=True))
        upload_verified(donepath, config['run_id'], restore=True)
        removed.append(proof['bytes'])
    return dict(deleted_checkpoints=len(removed), deleted_bytes=sum(removed), protected=sorted(keep))


def finish_run(config, root=ROOT):
    result = prune(config, terminal=True, root=root)
    path = root/config['output_dir']/'retention_terminal_verified.json'
    if not path.exists():
        atomic_write_json(path, dict(at=utc_now(), policy=POLICY, result=result))
    upload_verified(path, config['run_id'], restore=True)
    return result


def release_local_after_completion(config, root=ROOT):
    """Delete local weights once the best is verified remotely; receipts are durable."""
    directory = root/config['output_dir']
    proofs = json.loads((directory/'remote_proofs.json').read_text())
    result = json.loads((directory/'result.json').read_text())
    best = Path(result['best']['checkpoint']).name
    if proofs[best].get('deferred') or not proofs[best].get('remote_verified'):
        raise RuntimeError('best_checkpoint_not_remote')
    target = validate_target(config, proofs[best])
    entries = [r for r in inventory() if r['Path'] == target]
    if len(entries) != 1:
        raise RuntimeError('best_checkpoint_missing_remotely')
    require_matching_object(entries[0], proofs[best])
    released = []
    for path in sorted((root/config['checkpoint_dir']).glob('epoch_*.pt')):
        receipt = directory/'local_release'/(path.name+'.json')
        proof = proofs.get(path.name, {})
        atomic_write_json(receipt, dict(at=utc_now(), local=str(path.relative_to(root)), sha256=sha256_file(path),
                                        best=path.name == best, remote=proof.get('remote') if path.name == best else None,
                                        recoverable_from_remote=path.name == best))
        upload_verified(receipt, config['run_id'])
        released.append(path.name)
        path.unlink()
        sidecar = path.with_suffix(path.suffix+'.json')
        if sidecar.exists():
            sidecar.unlink()
    return released
