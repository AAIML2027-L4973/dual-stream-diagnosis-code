"""Source-only cached clips, hierarchical sampling and locked validation anchors."""
from collections import defaultdict
import hashlib
import json
import math
import random

import cv2
import numpy as np
import pyarrow.parquet as pq
import torch
from torch.utils.data import Dataset
import yaml

from swinfusionpp.models.checkpoints import ROOT,file_sha256
from swinfusionpp.data.materialization import verify_entry
from swinfusionpp.data.augmentation import TrainingRandAugment
from swinfusionpp.evaluation.video_aggregation import EvaluationRun,plans_from_frozen_rows

CONDITIONS={'ffpp_c23':'ffpp_deepfakes_hq','ffpp_c40':'ffpp_deepfakes_lq',
            'celeb_df_v2':'celeb_df_v2','deeperforensics_1_0':'deeperforensics_1_0'}


def derive_seed(*parts):
    return int(hashlib.sha256(':'.join(map(str,parts)).encode()).hexdigest()[:8],16)%2147483647


class SourceClips(Dataset):
    def __init__(self,condition,partition,*,augmentation=False,root=ROOT):
        if condition not in CONDITIONS or partition not in ('train','validation'):
            raise ValueError('only_declared_source_train_validation_allowed')
        if augmentation and partition!='train':raise ValueError('augmentation_is_training_only')
        self.root=root;self.condition=CONDITIONS[condition];self.partition=partition
        self.contract=yaml.safe_load((root/'configs/data/preprocessing_cache_v002.yaml').read_text())
        self.splitpath=root/f'splits/{self.condition}/split_manifest_v001.parquet'
        self.split_hash=file_sha256(self.splitpath)
        if self.split_hash!=self.contract['input_hashes'][str(self.splitpath.relative_to(root))]:
            raise ValueError('frozen_source_split_changed')
        split_partition='val' if partition=='validation' else 'train'
        self.splits={r['file_id']:r for r in pq.read_table(self.splitpath,filters=[('partition','=',split_partition),('primary_include','=',True)]).to_pylist()}
        index=root/'artifacts/preprocessing/indexes_v002'
        self.clippath=index/'clip_manifest_v002.parquet'
        self.clip_hash=file_sha256(self.clippath)
        self.clips=pq.read_table(self.clippath,filters=[('dataset','=',self.condition),('partition','=',partition),('primary_include','=',True)]).to_pylist()
        self.clips.sort(key=lambda c:(c['video_id'],c['start_index']))
        self.by_id={r['clip_id']:i for i,r in enumerate(self.clips)}
        if len(self.by_id)!=len(self.clips):raise ValueError('duplicate_clip_id')
        self.verified=set();self.augment=TrainingRandAugment(partition='train') if augmentation else None
        for clip in self.clips:
            row=self.splits.get(clip['video_id'])
            if not row or clip['contract_sha256']!=self.contract['contract_sha256'] or clip['class_label']!=row['label_name']:
                raise ValueError('clip_split_contract_or_label_mismatch')
            clip['label']=row['label'];clip['dependency_cluster']=row['dependency_cluster']
        self.outcomes=pq.read_table(index/'analysis_outcomes_v002.parquet',filters=[('dataset_condition','=',self.condition),('partition','=',partition),('primary_include','=',True)]).to_pylist()
        if {r['file_id'] for r in self.outcomes}!=set(self.splits):raise ValueError('source_outcome_coverage_mismatch')
        self.anchors=[];self.anchor_hash=None
        if partition=='validation':
            self.anchorpath=index/'anchor_manifest_validation_v002.parquet'
            self.anchor_hash=file_sha256(self.anchorpath)
            self.anchors=[r for r in pq.read_table(self.anchorpath,filters=[('dataset_condition','=',self.condition),('partition','=','validation')]).to_pylist() if r['video_id'] in self.splits]
        self.binding=dict(condition=self.condition,partition=partition,split_sha256=self.split_hash,
            contract_sha256=self.contract['contract_sha256'],clip_manifest_sha256=self.clip_hash,anchor_manifest_sha256=self.anchor_hash)

    def __len__(self):return len(self.clips)

    def __getitem__(self,key):
        if isinstance(key,tuple):index,seed=key
        else:index,seed=key,0
        clip=self.clips[index]
        # Worker-local first-use integrity checks; never regenerate cached crops.
        cachekey=clip['cache_key'];directory=self.root/'artifacts/preprocessing/cache_v002'/cachekey[:2]/cachekey
        if cachekey not in self.verified:
            verify_entry(directory,cachekey,self.contract['contract_sha256']);self.verified.add(cachekey)
        array=np.load(directory/'frames.npy',mmap_mode='r',allow_pickle=False)
        frames=sorted(clip['frames'],key=lambda f:f['position'])
        if [f['position'] for f in frames]!=list(range(16)):raise ValueError('invalid_frame_positions')
        indices=[]
        for frame in frames:
            key,index=frame['source_frame_key'].rsplit(':',1)
            if key!=cachekey:raise ValueError('cross_cache_frame_reference')
            indices.append(int(index))
        if array.dtype!=np.uint8 or tuple(array.shape[1:])!=(224,224,3):raise ValueError('neutral_rgb_cache_required')
        rgb=np.array(array[indices],copy=True)
        if self.augment:rgb,_=self.augment.apply(rgb,seed=seed)
        return dict(rgb=torch.from_numpy(rgb).permute(0,3,1,2),label=torch.tensor([clip['label']],dtype=torch.float32),
                    clip_id=clip['clip_id'],video_id=clip['video_id'])

    def validation_plans(self,model,checkpoint_sha256,seed):
        if self.partition!='validation':raise ValueError('validation_only')
        decision={r['decision_sha256'] for r in self.anchors}
        if len(decision)!=1:raise ValueError('mixed_anchor_decisions')
        run=EvaluationRun(model,checkpoint_sha256,seed,self.condition,'validation',self.split_hash,
                          self.anchor_hash,self.contract['contract_sha256'],decision.pop())
        plans=plans_from_frozen_rows(run,self.anchors,self.outcomes,self.clips)
        indices=[self.by_id[a.clip_id] for p in plans for a in p.anchors]
        return run,plans,indices


class HierarchicalSampler:
    """Uniform class -> dependency group -> video -> valid clip; replacement."""
    def __init__(self,clips,seed):
        self.seed=seed;self.tree={}
        for index,clip in enumerate(clips):
            self.tree.setdefault(clip['label'],{}).setdefault(clip['dependency_cluster'],{}).setdefault(clip['video_id'],[]).append(index)
        if set(self.tree)!={0,1}:raise ValueError('both_source_training_classes_required')
        self.clips=clips

    def epoch(self,epoch,effective_batch):
        if effective_batch not in (8,16):raise ValueError('declared_effective_batch_required')
        seed=derive_seed(self.seed,'epoch',epoch);rng=random.Random(seed)
        count=len({c['video_id'] for c in self.clips})
        count=math.ceil(count/effective_batch)*effective_batch
        draws=[];evidence=[]
        for position in range(count):
            label=rng.choice((0,1));groups=self.tree[label];group=rng.choice(sorted(groups))
            videos=groups[group];video=rng.choice(sorted(videos));indices=videos[video]
            index=rng.choice(indices);augmentation_seed=derive_seed(seed,position,'augmentation')
            probability=.5/len(groups)/len(videos)/len(indices)
            draws.append((index,augmentation_seed))
            evidence.append(dict(position=position,label=label,group=group,video=video,clip_id=self.clips[index]['clip_id'],
                probability=probability,augmentation_seed=augmentation_seed))
        return draws,dict(epoch=epoch,seed=seed,effective_batch=effective_batch,epoch_samples=count,
            definition='ceil(analyzed_training_videos/effective_batch)*effective_batch replacement draws',samples=evidence)


def worker_init(worker):
    torch.set_num_threads(1);cv2.setNumThreads(1)
