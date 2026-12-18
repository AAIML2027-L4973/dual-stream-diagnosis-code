"""Compact, worker-local recipe loader; production access is acceptance-gated."""
from collections import OrderedDict
import hashlib
import json
import os

import numpy as np
import pyarrow.parquet as pq
import torch
from torch.utils.data import Dataset

from scripts.phase_common import ROOT,sha256_file
from scripts.coverage_recipe_dataset_v008 import clip_pixels
from scripts.coverage_recipe_memory_cache_v006 import RecipeMemoryCache
from scripts.coverage_frame_recipe_v008 import regenerate
from swinfusionpp.data.augmentation import TrainingRandAugment
from swinfusionpp.data.evaluation_anchors import anchor_starts
from swinfusionpp.training.source_data import CONDITIONS
from swinfusionpp.evaluation.video_aggregation import EvaluationRun,VideoPlan,Anchor

DEVELOPMENT=ROOT/'artifacts/pilots/coverage_indexed_source_v011'
POPULATION=ROOT/'artifacts/preprocessing/coverage_catalog_v010'
ACCEPTANCE=ROOT/'reports/audit/coverage_training_acceptance_v011.json'


def authorize_mode(condition,partition,mode,acceptance=None):
    if condition not in CONDITIONS or partition not in ('train','validation'):
        raise ValueError('source_train_validation_only')
    if mode=='source_development':
        if condition!='ffpp_c23' or partition!='train':raise ValueError('development_C23_train_only')
    elif mode=='accepted_production':
        if not acceptance or acceptance.get('status')!='ACCEPTED_FOR_NEW_PROTOCOL_TRAINING':
            raise ValueError('explicit_production_acceptance_required')
        if not all(acceptance.get(k) is True for k in ('full_manifest_coverage_accepted','quality_accepted','evaluation_protocol_accepted','new_budget_accepted')):
            raise ValueError('all_production_acceptance_gates_required')
    else:raise ValueError('explicit_loader_mode_required')


class IndexedRecipeClips(Dataset):
    def __init__(self,condition,partition,*,mode='source_development',augmentation=False,cache_bytes=256_000_000):
        acceptance=json.loads(ACCEPTANCE.read_text()) if mode=='accepted_production' and ACCEPTANCE.exists() else None
        authorize_mode(condition,partition,mode,acceptance)
        if augmentation and partition!='train':raise ValueError('training_augmentation_only')
        RecipeMemoryCache(max_bytes=cache_bytes)
        self.condition=CONDITIONS[condition];self.partition=partition;self.mode=mode
        self.cache_bytes=cache_bytes;self._cache=None;self._pid=None;self._metadata=OrderedDict()
        self.augment=TrainingRandAugment(partition='train') if augmentation else None
        catalog=DEVELOPMENT if mode=='source_development' else POPULATION
        context_path=catalog/'context.json';context=json.loads(context_path.read_text())
        self.context=context;self.record_base=ROOT/('artifacts/pilots/coverage_source_population_v007' if mode=='source_development'
                                                  else 'artifacts/preprocessing/coverage_measurement_v008')
        if mode=='accepted_production':
            if acceptance['catalog_context_sha256']!=sha256_file(context_path):
                raise ValueError('accepted_catalog_changed')
            for field in ('quality_receipt','evaluation_protocol','new_budget'):
                proof=acceptance[field]
                if sha256_file(ROOT/proof['path'])!=proof['sha256']:raise ValueError('production_gate_binding_changed')
            receipt=ROOT/'reports/audit/coverage_population_v008.json'
            audit=json.loads(receipt.read_text())
            if sha256_file(receipt)!=context['input_audit_sha256'] or not audit['all_manifest_model_inputs_structurally_ready']:
                raise ValueError('full_population_audit_required')
        else:
            receipt=ROOT/'reports/audit/coverage_source_population_v007.json'
            gate_path=ROOT/'reports/audit/coverage_strict_development_gate_v006.json'
            if sha256_file(receipt)!=context['input_audit_sha256'] or sha256_file(gate_path)!=context['source_gate_sha256']:
                raise ValueError('development_catalog_binding_changed')
            gate=json.loads(gate_path.read_text())
        for filename,proof in context['files'].items():
            if (catalog/filename).resolve().parent!=catalog.resolve() or sha256_file(catalog/filename)!=proof['sha256']:
                raise ValueError('catalog_file_changed')
        videos=json.loads((catalog/'videos.json').read_text())
        self.videos={v['file_id']:v for v in videos if v['condition']==self.condition and v['partition']==partition and v['primary_include']}
        audited={r['file_id']:r for r in json.loads(receipt.read_text())['rows']}
        split_path=ROOT/f'splits/{self.condition}/split_manifest_v001.parquet';split_hash=sha256_file(split_path)
        splits={r['file_id']:r for r in pq.read_table(split_path).to_pylist() if r['partition']==('val' if partition=='validation' else 'train') and r['primary_include']}
        if mode=='source_development':
            if split_hash!=gate['split_sha256'][str(split_path.relative_to(ROOT))]:raise ValueError('source_split_changed')
            expected=set(gate['allowed_development_ids'])
        else:
            freeze=json.loads((ROOT/'reports/audit/coverage_measurement_freeze_v008.json').read_text())
            if split_hash!=freeze['denominator']['split_sha256'][str(split_path.relative_to(ROOT))]:raise ValueError('accepted_split_changed')
            if context['measurement_context_sha256']!=freeze['context_sha256']:raise ValueError('accepted_measurement_context_changed')
            expected=set(splits)
        if set(self.videos)!=expected or any(not v['candidate_ready'] for v in self.videos.values()):
            raise ValueError('complete_requested_source_population_required')
        for video_id,v in self.videos.items():
            if v['label']!=splits[video_id]['label'] or v['dependency_cluster']!=splits[video_id]['dependency_cluster']:
                raise ValueError('catalog_label_or_sampling_group_changed')
            if v['records']['recipe']['sha256']!=audited[video_id]['recipe_sha256']:
                raise ValueError('independently_audited_recipe_changed')
            for kind,proof in v['records'].items():
                if (ROOT/proof['path']).resolve()!=(self.record_base/'records'/video_id/(kind+'.json')).resolve():
                    raise ValueError('catalog_record_path_mismatch')
        clip_path=catalog/(self.condition+'__'+partition+'__primary.parquet')
        self.clips=pq.read_table(clip_path).to_pylist();self.by_id={}
        for index,clip in enumerate(self.clips):
            v=self.videos.get(clip['video_id'])
            if v is None or (clip['condition'],clip['partition'],clip['label'],clip['dependency_cluster'])!=(self.condition,partition,v['label'],v['dependency_cluster']):
                raise ValueError('compact_clip_manifest_mismatch')
            if clip['clip_id'] in self.by_id:raise ValueError('duplicate_compact_clip_id')
            if clip['clip_offset']<0 or clip['clip_id']!=context['measurement_context_sha256']+':'+clip['video_id']+':'+str(clip['start_index']):
                raise ValueError('compact_clip_identity_changed')
            self.by_id[clip['clip_id']]=index
        if {c['video_id'] for c in self.clips}!=expected:raise ValueError('compact_clip_video_missing')
        self.binding=dict(scope=mode,condition=self.condition,partition=partition,split_sha256=split_hash,
            contract_sha256=context['measurement_context_sha256'],clip_manifest_sha256=sha256_file(clip_path),
            anchor_manifest_sha256=sha256_file(catalog/'videos.json'),catalog_context_sha256=sha256_file(context_path),
            acceptance_sha256=sha256_file(ACCEPTANCE) if acceptance else None)
        self.anchor_decision=hashlib.sha256(json.dumps(dict(k_eval=7,rule='evenly_spaced_valid_starts_round',
            code_sha256=sha256_file(ROOT/'src/swinfusionpp/data/evaluation_anchors.py')),sort_keys=True).encode()).hexdigest()

    def __len__(self):return len(self.clips)

    def __getstate__(self):
        state=dict(self.__dict__);state['_cache']=None;state['_pid']=None;state['_metadata']=OrderedDict()
        return state

    def cache(self):
        if self._cache is None or self._pid!=os.getpid():
            self._cache=RecipeMemoryCache(max_bytes=self.cache_bytes,loader=regenerate)
            self._pid=os.getpid();self._metadata=OrderedDict()
        return self._cache

    def video_clips(self,video_id):
        proof=self.videos[video_id]['records']['clips'];path=ROOT/proof['path']
        if path.resolve()!=(self.record_base/'records'/video_id/'clips.json').resolve() or path.is_symlink():
            raise ValueError('unexpected_video_clip_record_path')
        if sha256_file(path)!=proof['sha256']:raise ValueError('video_clip_records_changed')
        if video_id in self._metadata:
            clips=self._metadata.pop(video_id)
        else:clips=json.loads(path.read_text())
        self._metadata[video_id]=clips
        while len(self._metadata)>16:self._metadata.popitem(last=False)
        return clips

    def __getitem__(self,key):
        index,seed=key if isinstance(key,tuple) else (key,0)
        if type(index) is not int or not 0<=index<len(self.clips):raise IndexError('compact_clip_index')
        flat=self.clips[index];video_id=flat['video_id'];cache=self.cache()
        clips=self.video_clips(video_id)
        if not 0<=flat['clip_offset']<len(clips):raise ValueError('compact_clip_offset_out_of_range')
        clip=clips[flat['clip_offset']]
        if (clip['video_id'],clip['start_index'],clip['partition'])!=(video_id,flat['start_index'],self.partition):
            raise ValueError('compact_clip_offset_mismatch')
        proof=self.videos[video_id]['records']['recipe']
        pixels=cache.get(ROOT/proof['path'],expected_sha256=proof['sha256'])
        rgb=clip_pixels(pixels,clip,flat['cache_key'])
        if self.augment:rgb,_=self.augment.apply(rgb,seed=seed)
        return dict(rgb=torch.from_numpy(rgb).permute(0,3,1,2),label=torch.tensor([flat['label']],dtype=torch.float32),
                    clip_id=flat['clip_id'],video_id=video_id)

    def validation_plans(self,model,checkpoint_sha256,seed):
        if self.partition!='validation' or self.mode!='accepted_production':raise ValueError('accepted_source_validation_only')
        starts={}
        for clip in self.clips:starts.setdefault(clip['video_id'],{})[clip['start_index']]=clip['clip_id']
        run=EvaluationRun(model,checkpoint_sha256,seed,self.condition,'validation',self.binding['split_sha256'],
            self.binding['anchor_manifest_sha256'],self.binding['contract_sha256'],self.anchor_decision)
        plans=[];indices=[]
        for video_id,v in sorted(self.videos.items()):
            expected=list(anchor_starts(sorted(starts[video_id]),7))
            if v['anchor_starts']!=expected:raise ValueError('locked_validation_anchor_changed')
            anchors=tuple(Anchor(i,start,starts[video_id][start]) for i,start in enumerate(expected))
            plans.append(VideoPlan(self.condition,video_id,v['label'],v['source_group'],'analyzed',None,anchors))
            indices.extend(self.by_id[a.clip_id] for a in anchors)
        return run,tuple(plans),indices
