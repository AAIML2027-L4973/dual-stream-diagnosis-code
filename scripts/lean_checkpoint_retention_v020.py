"""User-approved lean retention (latest_best_then_best_v001) for fresh v002 studies.

Same rules as scripts/lean_checkpoint_retention.py, re-scoped to the v020 paths:
pilot trial_000 objects are never candidates; later trials keep latest+best while
active and best after the independent terminal audit. Only exact, proof-bound
epoch_NNN.pt objects are hard-deleted after a durable, remotely restored intent.
The 500 GB ceiling counts ALL physical HPO checkpoint versions (v001 and v002).
"""
from contextlib import contextmanager
import fcntl
import json
from pathlib import Path
import re
import shutil
import subprocess

from scripts.phase_common import ROOT, atomic_write_json, sha256_file, utc_now
from scripts.lean_checkpoint_retention import total_bytes, require_matching_object, authorize_upload
from swinfusionpp.training.durability import CONFIG, REMOTE, upload_verified

POLICY = 'latest_best_then_best_v001'
CEILING = 500_000_000_000
CONDITIONS = ('ffpp_c23', 'ffpp_c40', 'celeb_df_v2', 'deeperforensics_1_0')
# Amendment 01 supersedes configs/experiments/hpo_budget_v020.json (same limits) to
# bind the user-approved local release rules (hpo_v020_local_release_decision.json).
# Amendment 06 supersedes 05: per-condition trial counts under the user's
# four-day deadline (A-12); other limits unchanged.
BUDGET = ROOT/'configs/experiments/hpo_budget_v020_amendment06.json'
CADENCE_DECISION = ROOT/'configs/experiments/hpo_v020_backup_cadence_decision.json'
CADENCE = 3
LOCAL_DECISION = ROOT/'configs/experiments/hpo_v020_local_release_decision.json'
TOP_LOCAL = 3


def inventory():
    """Physical HPO checkpoint versions (hidden versions included), v001 and v002."""
    result = subprocess.run(['rclone', '--config', str(CONFIG), 'lsjson', REMOTE,
                             '--recursive', '--files-only', '--include', '*.pt', '--b2-versions', '--hash'],
                            check=True, capture_output=True, text=True)
    return [r for r in json.loads(result.stdout) if '/checkpoints/hpo/' in r['Path'] or '/checkpoints/hpo_v020/' in r['Path']]


def validate_target(config, proof):
    condition = config['condition']
    number = config['trial_number']
    if condition not in CONDITIONS or type(number) is not int or number < 1 or config['purpose'] != 'hpo':
        raise RuntimeError('pilot_or_non_hpo_checkpoint_is_protected')
    run_id = f'hpo_{condition}_v002_t{number:03d}'
    prefix = f'checkpoints/hpo_v020/{condition}/trial_{number:03d}/'
    local = proof['local']
    if config.get('data_protocol') != 'recipe_v020' or config['run_id'] != run_id or config['checkpoint_dir'] != prefix.rstrip('/'):
        raise RuntimeError('retention_run_identity_mismatch')
    if not local.startswith(prefix) or not re.fullmatch(r'epoch_\d{3}\.pt', local[len(prefix):]):
        raise RuntimeError('checkpoint_deletion_outside_exact_trial_scope')
    expected = REMOTE+run_id+'/'+local
    if proof['remote'] != expected or not proof.get('remote_verified'):
        raise RuntimeError('checkpoint_deletion_proof_mismatch')
    return expected[len(REMOTE):]


def budget(root=ROOT):
    value = json.loads(BUDGET.read_text())
    if value.get('status') != 'BOUND_WITHIN_EXISTING_USER_LIMITS' or value['retention']['policy_id'] != POLICY:
        raise RuntimeError('lean_retention_requires_v020_budget_binding')
    if not 0 < value['remote_checkpoint_storage_ceiling_bytes'] <= CEILING:
        raise RuntimeError('remote_checkpoint_ceiling_exceeds_user_500GB_limit')
    for name, digest in value['retention']['source_sha256'].items():
        if sha256_file(root/name) != digest:
            raise RuntimeError('retention_implementation_changed:'+name)
    return value


@contextmanager
def guarded_uploads(config, root=ROOT):
    """Inject only a pre-upload storage check into the trainer's uploader."""
    value = budget(root)
    from swinfusionpp.training import engine
    original = engine.upload_verified
    lockpath = root/'state/hpo_retention.lock'
    lockpath.parent.mkdir(parents=True, exist_ok=True)
    with lockpath.open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)

        def guarded(path, run_id, *, restore=False):
            path = Path(path)
            if path.suffix == '.pt':
                relative = path.resolve().relative_to(root.resolve()).as_posix()
                proof = dict(local=relative, remote=REMOTE+run_id+'/'+relative, remote_verified=True)
                remote_relative = validate_target(config, proof)
                if not backup_due(config, path, root):
                    # User-approved cadence: keep this epoch local only; the local
                    # latest always survives for resume, and every best is uploaded.
                    return dict(local=relative, remote=None, remote_verified=False, deferred=True,
                                bytes=path.stat().st_size, sha256=sha256_file(path), at=utc_now(),
                                reason='backup_cadence_v020', download_restore_verified=False)
                if shutil.disk_usage(root).free < 50*1024**3:
                    raise RuntimeError('local_disk_floor_50GiB')
                authorize_upload(inventory(), remote_relative, path.stat().st_size, value['remote_checkpoint_storage_ceiling_bytes'])
            elif path == root/config['output_dir']/'result.json':
                result = json.loads(path.read_text())
                result['released_checkpoints_recoverable_from_remote'] = False
                result['retention_policy'] = dict(policy_id=POLICY, journal=config['output_dir']+'/remote_retention',
                                                  best_checkpoint_preserved=True, all_historical_epoch_weights_retained=False,
                                                  predictions_and_objective_history_retained=True)
                atomic_write_json(path, result)
            return original(path, run_id, restore=restore)
        original_retain = engine.retain_checkpoint_files

        def retain(checkpointdir, keep, proofs, ledger):
            # Superseded local-only (deferred) weights have no remote copy by design;
            # release them with a durable ledger line, then apply the original rule.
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
                    output.flush()
                    __import__('os').fsync(output.fileno())
                path.unlink()
                sidecar = path.with_suffix(path.suffix+'.json')
                if sidecar.exists():
                    sidecar.unlink()
            remaining = {k: v for k, v in proofs.items() if not v.get('deferred')}
            return released+original_retain(checkpointdir, keep, remaining, ledger)
        engine.upload_verified = guarded
        engine.retain_checkpoint_files = retain
        try:
            yield
        finally:
            engine.upload_verified = original
            engine.retain_checkpoint_files = original_retain
            fcntl.flock(lock, fcntl.LOCK_UN)


def backup_due(config, path, root=ROOT):
    """Upload epoch 1, every CADENCE-th epoch, and any epoch that is the new best."""
    decision = json.loads(CADENCE_DECISION.read_text())
    if decision['cadence']['every_n_epochs'] != CADENCE:
        raise RuntimeError('backup_cadence_binding_changed')
    epoch = int(re.fullmatch(r'epoch_(\d{3})\.pt', path.name).group(1))
    if epoch == 1 or epoch % CADENCE == 0:
        return True
    from swinfusionpp.training.recipe import rank
    summaries = [json.loads(p.read_text()) for p in sorted((root/config['output_dir']).glob('epoch_*.json'))]
    if not summaries:
        return True
    best = max(summaries, key=lambda e: rank(e['metrics'], e['epoch']))
    return best['epoch'] == epoch


def prune(config, *, terminal=False, root=ROOT):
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
    uploaded = sorted(n for n, pr in proofs.items() if not pr.get('deferred'))
    if not terminal:
        latest_name = Path(latest['checkpoint']).name
        if proofs.get(latest_name, {}).get('deferred'):
            # Nothing new reached remote storage this epoch (best is always uploaded).
            return dict(deleted_checkpoints=0, deleted_bytes=0, protected=sorted(keep|{latest_name}), deferred_epoch=True)
        keep.add(latest_name)
        # The newest uploaded checkpoint remains the remote resume point.
        if uploaded:
            keep.add(uploaded[-1])
    else:
        result = json.loads((directory/'result.json').read_text())
        if result['state'] not in ('COMPLETED', 'PRUNED') or result['best']['checkpoint_sha256'] != best['checkpoint_sha256']:
            raise RuntimeError('terminal_retention_requires_matching_result')
    entries = inventory()
    by_path = {r['Path']: r for r in entries}
    for name in keep:
        proof = proofs[name]
        if proof.get('deferred'):
            raise RuntimeError('protected_checkpoint_was_never_uploaded:'+name)
        target = validate_target(config, proof)
        if target not in by_path:
            raise RuntimeError('protected_checkpoint_missing_remotely')
        require_matching_object(by_path[target], proof)
        summary = next(e for e in summaries if Path(e['checkpoint']).name == name)
        if proof['sha256'] != summary['checkpoint_sha256']:
            raise RuntimeError('protected_checkpoint_summary_changed')
        # The older remote resume point may already be released locally.
        if (root/summary['checkpoint']).exists() and sha256_file(root/summary['checkpoint']) != proof['sha256']:
            raise RuntimeError('protected_local_checkpoint_changed')
        if not (root/summary['checkpoint']).exists() and name in (Path(best['checkpoint']).name, Path(latest['checkpoint']).name):
            raise RuntimeError('protected_local_checkpoint_missing')
    events = directory/'remote_retention'
    events.mkdir(exist_ok=True)
    removed = []
    for name, proof in sorted(proofs.items()):
        if proof.get('deferred'):
            continue  # never uploaded under the backup cadence: nothing remote to delete
        target = validate_target(config, proof)
        if name in keep:
            continue
        intentpath = events/(name+'.intent.json')
        donepath = events/(name+'.deleted.json')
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
            subprocess.run(['rclone', '--config', str(CONFIG), 'deletefile', proof['remote'], '--b2-hard-delete'],
                           check=True, capture_output=True, text=True)
        if any(r['Path'] == target for r in inventory()):
            raise RuntimeError('checkpoint_deletion_not_confirmed')
        record = dict(policy=POLICY, at=utc_now(), proof=proof, intent_sha256=sha256_file(intentpath),
                      deletion_verified=True, permanently_unrecoverable=True)
        atomic_write_json(donepath, record)
        upload_verified(donepath, config['run_id'], restore=True)
        removed.append(proof['bytes'])
    return dict(deleted_checkpoints=len(removed), deleted_bytes=sum(removed), protected=sorted(keep))


def finish_trial(config, root=ROOT):
    result = prune(config, terminal=True, root=root)
    path = root/config['output_dir']/'retention_terminal_verified.json'
    receipt = dict(at=utc_now(), policy=POLICY, result=result, config_sha256=sha256_file(root/config['output_dir']/'config.json'))
    if path.exists():
        receipt = json.loads(path.read_text())
    else:
        atomic_write_json(path, receipt)
    upload_verified(path, config['run_id'], restore=True)
    return result


def _terminal_trials(condition, root=ROOT):
    """Terminal v002 trials with their best checkpoint name and ranking metrics."""
    from swinfusionpp.training.recipe import rank
    rows = []
    for directory in sorted((root/'logs/hpo_v020'/condition).glob('trial_[0-9][0-9][0-9]')):
        number = int(directory.name[-3:])
        resultpath = directory/'result.json'
        if not resultpath.exists():
            continue
        if number == 0:
            if not (root/f'logs/hpo_v020/pilots/{condition}_cost.json').exists():
                continue
        elif not (directory/'retention_terminal_verified.json').exists():
            continue
        result = json.loads(resultpath.read_text())
        rows.append(dict(number=number, directory=directory, state=result['state'],
                         best=Path(result['best']['checkpoint']).name, best_sha256=result['best']['checkpoint_sha256'],
                         key=rank(result['best']['metrics'], number)))
    return rows


def release_local(condition, root=ROOT):
    """Free local disk per the user's 2026-09-29 decision; returns released bytes.

    Keeps the best checkpoint of each study's top-3 COMPLETE trials. Releases local
    copies whose B2 object still matches its proof. Discards local-only weights only
    when they are superseded (non-best) epochs of terminal non-pilot trials whose B2
    copy was already discarded under the approved lean policy. Each deletion gets a
    durable receipt that is uploaded and restore-verified before the next one.
    """
    budget(root)
    decision = json.loads(LOCAL_DECISION.read_text())
    if decision.get('user_choice') != 'Auto-clean per policy (Recommended)':
        raise RuntimeError('local_release_requires_user_decision')
    trials = _terminal_trials(condition, root)
    completed = sorted((t for t in trials if t['state'] == 'COMPLETED'), key=lambda t: t['key'], reverse=True)
    keep = {(t['number'], t['best']) for t in completed[:TOP_LOCAL]}
    released = 0
    for trial in trials:
        checkpointdir = root/f'checkpoints/hpo_v020/{condition}/trial_{trial["number"]:03d}'
        proofspath = trial['directory']/'remote_proofs.json'
        proofs = json.loads(proofspath.read_text()) if proofspath.exists() else {}
        receipts = trial['directory']/'local_release'
        for path in sorted(checkpointdir.glob('epoch_*.pt')):
            name = path.name
            if (trial['number'], name) in keep:
                continue
            proof = proofs.get(name)
            if proof is None:
                raise RuntimeError('local_checkpoint_without_upload_proof:'+str(path))
            digest = sha256_file(path)
            if digest != proof['sha256']:
                raise RuntimeError('local_checkpoint_changed:'+str(path))
            discarded = (trial['directory']/'remote_retention'/(name+'.deleted.json')).exists() or bool(proof.get('deferred'))
            if discarded:
                if trial['number'] == 0 or name == trial['best']:
                    raise RuntimeError('refuse_deleting_last_copy_of_pilot_or_best:'+str(path))
                kind = 'discard_local_only_superseded'
            else:
                target = proof['remote'][len(REMOTE):]
                entries = [r for r in inventory() if r['Path'] == target]
                if len(entries) != 1:
                    raise RuntimeError('remote_copy_missing_for_release:'+str(path))
                require_matching_object(entries[0], proof)
                kind = 'release_recoverable_local_copy'
            receipts.mkdir(exist_ok=True)
            receipt = receipts/(name+'.json')
            if not receipt.exists():
                atomic_write_json(receipt, dict(at=utc_now(), policy=POLICY, decision=str(LOCAL_DECISION.relative_to(root)),
                                                kind=kind, local=str(path.relative_to(root)), sha256=digest, bytes=path.stat().st_size,
                                                remote=None if discarded else proof['remote'],
                                                permanently_unrecoverable=discarded, best_of_trial=name == trial['best']))
            upload_verified(receipt, json.loads((trial['directory']/'config.json').read_text())['run_id'], restore=True)
            released += path.stat().st_size
            path.unlink()
            sidecar = path.with_suffix(path.suffix+'.json')
            if sidecar.exists():
                sidecar.unlink()
    return released
