"""Atomic integrity-bound complete state snapshots, including every RNG and sampler."""
import hashlib
import json
import os
from pathlib import Path
import random

import numpy as np
import torch

from swinfusionpp.models.checkpoints import file_sha256


class StatefulSampler:
    def __init__(self,items,seed):
        self.items=tuple(items)
        if not self.items or len(set(self.items))!=len(self.items):raise ValueError('nonempty_unique_sampler_items_required')
        self.generator=torch.Generator().manual_seed(seed)
        self.order=torch.randperm(len(self.items),generator=self.generator).tolist()
        self.cursor=0;self.epoch=0

    def next(self):
        if self.cursor==len(self.order):
            self.epoch+=1;self.order=torch.randperm(len(self.items),generator=self.generator).tolist();self.cursor=0
        result=self.items[self.order[self.cursor]];self.cursor+=1;return result

    def state_dict(self):return dict(items=self.items,order=self.order[:],cursor=self.cursor,epoch=self.epoch,generator=self.generator.get_state())

    def load_state_dict(self,state):
        if tuple(state['items'])!=self.items or sorted(state['order'])!=list(range(len(self.items))) or not 0<=state['cursor']<=len(self.items):
            raise ValueError('sampler_state_identity_or_permutation_mismatch')
        self.order=list(state['order']);self.cursor=state['cursor'];self.epoch=state['epoch'];self.generator.set_state(state['generator'])


def rng_state():
    numpy=np.random.get_state()
    return dict(python=random.getstate(),numpy=(numpy[0],numpy[1].tolist(),numpy[2],numpy[3],numpy[4]),
                torch_cpu=torch.get_rng_state(),torch_cuda=torch.cuda.get_rng_state_all())


def restore_rng(state):
    random.setstate(state['python'])
    name,keys,position,has_gauss,cached_gaussian=state['numpy']
    np.random.set_state((name,np.asarray(keys,dtype=np.uint32),position,has_gauss,cached_gaussian))
    torch.set_rng_state(state['torch_cpu']);torch.cuda.set_rng_state_all(state['torch_cuda'])


def save_checkpoint(path,model,optimizer,scheduler,scaler,sampler,bindings):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists() or path.with_suffix(path.suffix+'.json').exists():raise FileExistsError('immutable_checkpoint_already_exists')
    payload=dict(schema_version=1,bindings=bindings,model=model.state_dict(),optimizer=optimizer.state_dict(),
                 scheduler=scheduler.state_dict(),scaler=scaler.state_dict(),sampler=sampler.state_dict(),rng=rng_state())
    temporary=path.with_suffix(path.suffix+'.partial')
    with temporary.open('xb') as output:
        torch.save(payload,output);output.flush();os.fsync(output.fileno())
    temporary.rename(path)
    manifest=dict(sha256=file_sha256(path),bytes=path.stat().st_size,schema_version=1)
    with path.with_suffix(path.suffix+'.json').open('x') as output:json.dump(manifest,output)
    return manifest


def load_checkpoint(path,model,optimizer,scheduler,scaler,sampler,expected_bindings):
    path=Path(path);manifest=json.loads(path.with_suffix(path.suffix+'.json').read_text())
    if path.stat().st_size!=manifest['bytes'] or file_sha256(path)!=manifest['sha256']:raise ValueError('checkpoint_integrity_mismatch')
    payload=torch.load(path,map_location='cpu',weights_only=True)
    if payload.get('schema_version')!=1 or payload.get('bindings')!=expected_bindings:raise ValueError('checkpoint_model_split_or_run_binding_mismatch')
    model.load_state_dict(payload['model'],strict=True)
    optimizer.load_state_dict(payload['optimizer']);scheduler.load_state_dict(payload['scheduler']);scaler.load_state_dict(payload['scaler'])
    sampler.load_state_dict(payload['sampler']);restore_rng(payload['rng'])
    return manifest


def state_digest(value):
    """Exact recursive state digest, supporting BF16/scalars without NumPy dtype casts."""
    digest=hashlib.sha256()
    def visit(item):
        if isinstance(item,torch.Tensor):
            digest.update(str((item.dtype,tuple(item.shape))).encode())
            digest.update(item.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
        elif isinstance(item,dict):
            for key in sorted(item,key=repr):visit(key);visit(item[key])
        elif isinstance(item,(list,tuple)):
            digest.update(type(item).__name__.encode())
            for child in item:visit(child)
        else:digest.update(repr(item).encode()+b'\0')
    visit(value);return digest.hexdigest()
