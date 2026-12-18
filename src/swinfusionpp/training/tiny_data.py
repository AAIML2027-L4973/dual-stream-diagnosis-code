"""Frozen, training-only tiny-overfit inputs. No validation/test pixels are read."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
import yaml

from swinfusionpp.models.checkpoints import ROOT, file_sha256
from swinfusionpp.data.materialization import verify_entry


def select_subset(config, root=ROOT):
    if config['purpose'] != 'tiny_overfit' or config['partition'] != 'train':
        raise ValueError('tiny_overfit_requires_train_only')
    condition=config['condition']
    contract=yaml.safe_load((root/'configs/data/preprocessing_cache_v002.yaml').read_text())
    splitpath=root/f'splits/{condition}/split_manifest_v001.parquet'
    split_hash=file_sha256(splitpath)
    if split_hash != contract['input_hashes'][str(splitpath.relative_to(root))]:
        raise ValueError('split_hash_changed')
    splits={r['file_id']:r for r in pq.read_table(splitpath,filters=[('partition','=','train'),('primary_include','=',True)]).to_pylist()}
    clippath=root/'artifacts/preprocessing/indexes_v002/clip_manifest_v002.parquet'
    clips=pq.read_table(clippath,filters=[('dataset','=',condition),('partition','=','train'),('primary_include','=',True)]).to_pylist()
    byvideo={}
    for clip in clips:
        if clip['video_id'] not in splits or clip['contract_sha256'] != contract['contract_sha256']:
            raise ValueError('clip_split_or_contract_mismatch')
        byvideo.setdefault(clip['video_id'],[]).append(clip)
    chosen=[];used=set()
    for label in (0,1):
        count=0
        for video in sorted(byvideo):
            row=splits[video];group=row['dependency_cluster']
            available=sorted(byvideo[video],key=lambda c:(c['start_index'],c['clip_id']))
            if row['label'] != label or group in used or len(available)<config['clips_per_video']:
                continue
            # Evenly span the available starts with no random/performance selection.
            indices=np.linspace(0,len(available)-1,config['clips_per_video'],dtype=int)
            for i in indices:
                chosen.append(dict(available[i],label=label,dependency_cluster=group))
            count+=1;used.add(group)
            if count==config['videos_per_class']:break
        if count!=config['videos_per_class']:raise ValueError('insufficient_valid_balanced_groups')
    return dict(schema_version=1,purpose='tiny_overfit',condition=condition,partition='train',
        split_sha256=split_hash,contract_sha256=contract['contract_sha256'],
        clip_manifest_sha256=file_sha256(clippath),clips=chosen,
        selection='lexicographic_video_id_distinct_dependency_groups_evenly_spaced_valid_starts',
        validation_or_test_pixels_used=False)


def load_subset(manifest, root=ROOT, workers=8):
    if manifest['purpose']!='tiny_overfit' or manifest['partition']!='train':
        raise ValueError('tiny_overfit_requires_train_only')
    split=root/f"splits/{manifest['condition']}/split_manifest_v001.parquet"
    if file_sha256(split)!=manifest['split_sha256']:raise ValueError('split_changed')
    rows={r['file_id']:r for r in pq.read_table(split,filters=[('partition','=','train')]).to_pylist()}
    def load(clip):
        row=rows.get(clip['video_id'])
        if not row or row['label']!=clip['label'] or not row['primary_include']:
            raise ValueError('clip_outside_source_training')
        if clip['partition']!='train' or clip['dataset']!=manifest['condition'] or clip['contract_sha256']!=manifest['contract_sha256']:
            raise ValueError('clip_provenance_mismatch')
        key=clip['cache_key'];directory=root/'artifacts/preprocessing/cache_v002'/key[:2]/key
        verify_entry(directory,key,manifest['contract_sha256'])
        array=np.load(directory/'frames.npy',mmap_mode='r',allow_pickle=False)
        frames=sorted(clip['frames'],key=lambda f:f['position'])
        if [f['position'] for f in frames]!=list(range(16)):raise ValueError('clip_positions')
        indices=[]
        for frame in frames:
            frame_key,index=frame['source_frame_key'].rsplit(':',1)
            if frame_key!=key:raise ValueError('cross_cache_reference')
            indices.append(int(index))
        if array.dtype!=np.uint8 or tuple(array.shape[1:])!=(224,224,3):raise ValueError('neutral_cache_required')
        return torch.from_numpy(np.array(array[indices],copy=True)).permute(0,3,1,2)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        rgb=torch.stack(list(pool.map(load,manifest['clips'])))
    labels=torch.tensor([[c['label']] for c in manifest['clips']],dtype=torch.float32)
    return rgb,labels
