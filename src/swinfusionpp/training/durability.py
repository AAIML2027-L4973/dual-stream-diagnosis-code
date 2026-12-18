"""Remote durability for exact, immutable run artifacts; no remote deletion."""
import json
import os
from pathlib import Path
import subprocess
import tempfile

from swinfusionpp.models.checkpoints import ROOT,file_sha256
from scripts.phase_common import atomic_write_json,utc_now

CONFIG=Path('rclone.conf')
REMOTE='REMOTE:BUCKET/training_runs/'


def upload_verified(path,run_id,*,restore=False):
    path=Path(path)
    relative=path.relative_to(ROOT).as_posix()
    if '/' in run_id or not run_id or '..' in run_id:raise ValueError('invalid_run_id')
    if not CONFIG.exists():raise RuntimeError('remote_backup_configuration_missing')
    base=['rclone','--config',str(CONFIG)]
    remote=REMOTE+run_id+'/'+relative
    subprocess.run(base+['copyto',str(path),remote,'--immutable'],check=True,capture_output=True,text=True)
    # B2 stores SHA1; compare remote metadata to independently hashed local bytes.
    result=subprocess.run(base+['lsjson',remote,'--stat','--hash'],check=True,capture_output=True,text=True)
    entry=json.loads(result.stdout)
    import hashlib
    digest=hashlib.sha1()
    with path.open('rb') as source:
        for block in iter(lambda:source.read(8*1024*1024),b''):digest.update(block)
    if entry['Size']!=path.stat().st_size or entry.get('Hashes',{}).get('sha1')!=digest.hexdigest():
        raise RuntimeError('remote_size_or_sha1_mismatch')
    proof=dict(at=utc_now(),local=relative,remote=remote,bytes=path.stat().st_size,sha256=file_sha256(path),
               sha1=digest.hexdigest(),remote_verified=True,download_restore_verified=False)
    if restore:
        with tempfile.TemporaryDirectory(prefix='original-restore-',dir=ROOT/'artifacts/reproducibility') as temporary:
            restored=Path(temporary)/path.name
            subprocess.run(base+['copyto',remote,str(restored),'--immutable'],check=True,capture_output=True,text=True)
            if file_sha256(restored)!=proof['sha256']:raise RuntimeError('independent_download_restore_mismatch')
        proof['download_restore_verified']=True
    return proof


def retain_checkpoint_files(checkpointdir,keep,proofs,ledger):
    """Release superseded local checkpoints only after verified remote upload."""
    keep={str(Path(p).resolve()) for p in keep}
    deleted=[]
    for path in sorted(Path(checkpointdir).glob('epoch_*.pt')):
        if str(path.resolve()) in keep:continue
        proof=proofs.get(path.name)
        if not proof or not proof['remote_verified'] or file_sha256(path)!=proof['sha256']:
            raise RuntimeError('cannot_release_unverified_local_checkpoint')
        deleted.append(dict(path=str(path.relative_to(ROOT)),sha256=proof['sha256'],remote=proof['remote'],
                            recoverable_from_remote=True,at=utc_now()))
        with Path(ledger).open('a') as output:
            output.write(json.dumps(deleted[-1])+'\n');output.flush();os.fsync(output.fileno())
        path.unlink()
        sidecar=path.with_suffix(path.suffix+'.json')
        if sidecar.exists():sidecar.unlink()
    return deleted
