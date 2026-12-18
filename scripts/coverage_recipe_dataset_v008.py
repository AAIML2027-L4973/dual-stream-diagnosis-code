"""Training-compatible recipe dataset for the audited source-development pool.

This is not an HPO data binding. No target/validation/test pixels may be loaded.
The historical loader and scientific protocol remain unchanged.
"""
import json
import os

import numpy as np
import pyarrow.parquet as pq
import torch
from torch.utils.data import Dataset

from scripts.phase_common import ROOT, sha256_file
from scripts.coverage_recipe_memory_cache_v006 import RecipeMemoryCache
from scripts.coverage_frame_recipe_v007 import regenerate
from scripts.audit_coverage_source_v007 import inspect_records
from swinfusionpp.data.augmentation import TrainingRandAugment

RUN = ROOT/'artifacts/pilots/coverage_source_population_v007'


def clip_pixels(array, clip, cache_key):
    if array.dtype != np.uint8 or array.ndim != 4 or array.shape[1:] != (224,224,3):
        raise ValueError('neutral_rgb_frames_required')
    frames = clip['frames']
    if [f['position'] for f in frames] != list(range(16)):
        raise ValueError('sixteen_ordered_positions_required')
    indices=[]
    for frame in frames:
        key,index=frame['source_frame_key'].rsplit(':',1)
        if key != cache_key or not index.isdecimal() or not 0 <= int(index) < len(array):
            raise ValueError('invalid_or_cross_video_frame_reference')
        indices.append(int(index))
    # A writable independent copy is mandatory before augmentation or collation.
    return np.array(array[indices], copy=True)


class SourceRecipeClips(Dataset):
    def __init__(self, *, augmentation=False, cache_bytes=256_000_000):
        RecipeMemoryCache(max_bytes=cache_bytes)  # validate limits before file reads
        self.cache_bytes=cache_bytes;self._cache=None;self._pid=None
        self.augment=TrainingRandAugment(partition='train') if augmentation else None
        context=json.loads((RUN/'context.json').read_text())
        independent=ROOT/'reports/audit/coverage_source_population_v007.json'
        receipt=json.loads(independent.read_text())
        if not receipt['passed_consistency_and_regeneration_audit'] or not receipt['all_source_development_ready']:
            raise ValueError('independently_audited_source_pool_required')
        if receipt['source_context_sha256'] != context['context_sha256'] or receipt['summary_sha256'] != sha256_file(RUN/'summary.json'):
            raise ValueError('source_audit_binding_changed')
        for name,expected in dict(context['base_contract']['scientific_code_sha256'],**context['sources']).items():
            if sha256_file(ROOT/name)!=expected:raise ValueError('source_scientific_code_changed')
        gate_path=ROOT/'reports/audit/coverage_strict_development_gate_v006.json'
        if sha256_file(gate_path)!=context['gate_sha256']:raise ValueError('source_gate_changed')
        gate=json.loads(gate_path.read_text())
        outcome_path=ROOT/'artifacts/preprocessing/indexes_v002/analysis_outcomes_v002.parquet'
        if sha256_file(outcome_path)!=gate['outcomes_sha256']:raise ValueError('legacy_source_metadata_changed')
        allowed=set(context['chosen_ids'])
        if allowed!=set(gate['allowed_development_ids']):raise ValueError('source_membership_changed')
        self.rows={r['file_id']:r for r in pq.read_table(outcome_path).to_pylist() if r['file_id'] in allowed}
        if set(self.rows)!=allowed:raise ValueError('source_rows_missing')
        for name,expected in gate['split_sha256'].items():
            if sha256_file(ROOT/name)!=expected:raise ValueError('source_split_changed')
            for split_row in pq.read_table(ROOT/name).to_pylist():
                if split_row['file_id'] not in allowed:continue
                row=self.rows[split_row['file_id']]
                for field in ('dataset_condition','partition','label','relative_path'):
                    if row[field]!=split_row[field]:raise ValueError('manifest_outcome_mismatch')
                if not split_row.get('dependency_cluster'):raise ValueError('source_sampling_group_missing')
                row['dependency_cluster']=split_row['dependency_cluster']
        self.clips=[];self.recipes={};self.cache_keys={}
        for file_id in sorted(allowed):
            row=self.rows[file_id]
            record=json.loads((RUN/'outcomes'/(file_id+'.json')).read_text())
            if record['context_sha256']!=context['context_sha256'] or not record['candidate_ready']:
                raise ValueError('source_outcome_changed')
            values={}
            for kind in ('recipe','audit','clips'):
                proof=record['records'][kind];path=ROOT/proof['path']
                if path.resolve()!=(RUN/'records'/file_id/(kind+'.json')).resolve() or path.is_symlink():
                    raise ValueError('source_record_path_mismatch')
                if sha256_file(path)!=proof['sha256']:raise ValueError('source_record_hash_changed')
                values[kind]=json.loads(path.read_text())
            inspect_records(row,values['audit'],values['clips'],values['recipe'])
            if values['audit']['policy_sha256']!=context['stage_sha256'][record['tier']]:
                raise ValueError('source_policy_changed')
            self.recipes[file_id]=record['records']['recipe']
            self.cache_keys[file_id]=values['audit']['cache_key']
            for clip in values['clips']:
                self.clips.append(dict(clip,label=row['label'],dependency_cluster=row['dependency_cluster'],
                    clip_id='source_recipe_v008:'+file_id+':'+str(clip['start_index'])))
        self.by_id={c['clip_id']:i for i,c in enumerate(self.clips)}
        if len(self.by_id)!=len(self.clips):raise ValueError('duplicate_recipe_clip_id')
        self.binding=dict(scope='source_development_only_not_HPO',source_context_sha256=context['context_sha256'],
                          independent_audit_sha256=sha256_file(independent),videos=len(allowed),full_dataset_coverage_accepted=False)

    def __len__(self):return len(self.clips)

    def __getstate__(self):
        state=dict(self.__dict__);state['_cache']=None;state['_pid']=None
        return state

    def cache(self):
        if self._cache is None or self._pid!=os.getpid():
            self._cache=RecipeMemoryCache(max_bytes=self.cache_bytes,loader=regenerate)
            self._pid=os.getpid()
        return self._cache

    def __getitem__(self,key):
        index,seed=key if isinstance(key,tuple) else (key,0)
        if not isinstance(index,int) or not 0<=index<len(self.clips):raise IndexError('clip_index_out_of_range')
        clip=self.clips[index];file_id=clip['video_id'];proof=self.recipes[file_id]
        array=self.cache().get(ROOT/proof['path'],expected_sha256=proof['sha256'])
        rgb=clip_pixels(array,clip,self.cache_keys[file_id])
        if self.augment:rgb,_=self.augment.apply(rgb,seed=seed)
        return dict(rgb=torch.from_numpy(rgb).permute(0,3,1,2),label=torch.tensor([clip['label']],dtype=torch.float32),
                    clip_id=clip['clip_id'],video_id=file_id)
