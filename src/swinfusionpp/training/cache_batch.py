"""Tiny source-training-only cache loader and strict batch provenance boundary."""
from dataclasses import dataclass
import numpy as np
import pyarrow.parquet as pq
import torch
import yaml

from swinfusionpp.models.checkpoints import ROOT, file_sha256, normalize_rgb
from swinfusionpp.data.materialization import verify_entry


@dataclass(frozen=True)
class BatchBinding:
    dataset: str
    partition: str
    split_sha256: str
    contract_sha256: str
    clip_manifest_sha256: str


@dataclass
class CachedBatch:
    rgb: torch.Tensor
    labels: torch.Tensor
    binding: BatchBinding
    clip_ids: tuple[str,...]
    cache_keys: tuple[str,...]


def prepare_model_input(batch,expected,device='cuda'):
    if not isinstance(batch,CachedBatch) or batch.binding!=expected:raise ValueError('mixed_split_or_cache_binding')
    if expected.partition!='train':raise ValueError('training_input_requires_source_train_partition')
    if batch.rgb.dtype!=torch.uint8:raise TypeError('shared_cache_must_remain_neutral_uint8')
    if batch.rgb.ndim!=5 or tuple(batch.rgb.shape[1:])!=(16,3,224,224):raise ValueError('exact_training_clip_shape_required')
    if len(batch.clip_ids)!=len(batch.rgb) or len(batch.cache_keys)!=len(batch.rgb):raise ValueError('batch_metadata_count_mismatch')
    if tuple(batch.labels.shape)!=(len(batch.rgb),1) or not torch.all((batch.labels==0)|(batch.labels==1)):
        raise ValueError('one_binary_label_per_clip_required')
    return normalize_rgb(batch.rgb.to(device)),batch.labels.to(device,dtype=torch.float32)


def load_tiny_training_batch(root=ROOT):
    """One deterministic FF++HQ primary-training clip; no validation/test pixels."""
    condition='ffpp_deepfakes_hq'
    contract=yaml.safe_load((root/'configs/data/preprocessing_cache_v002.yaml').read_text())
    split=root/f'splits/{condition}/split_manifest_v001.parquet'
    split_hash=file_sha256(split)
    if split_hash!=contract['input_hashes'][str(split.relative_to(root))]:raise ValueError('frozen_split_hash_changed')
    clips_path=root/'artifacts/preprocessing/indexes_v002/clip_manifest_v002.parquet'
    clips=pq.read_table(clips_path,filters=[('dataset','=',condition),('partition','=','train'),('primary_include','=',True)]).to_pylist()
    clip=min(clips,key=lambda item:item['clip_id'])
    if clip['contract_sha256']!=contract['contract_sha256']:raise ValueError('clip_contract_changed')
    split_rows=pq.read_table(split,filters=[('file_id','=',clip['video_id'])]).to_pylist()
    if len(split_rows)!=1 or split_rows[0]['partition']!='train':raise ValueError('clip_not_in_source_training_split')
    key=clip['cache_key'];directory=root/'artifacts/preprocessing/cache_v002'/key[:2]/key
    verify_entry(directory,key,contract['contract_sha256'])
    array=np.load(directory/'frames.npy',mmap_mode='r',allow_pickle=False)
    if array.dtype!=np.uint8 or array.ndim!=4 or tuple(array.shape[1:])!=(224,224,3):raise ValueError('neutral_cache_representation_changed')
    frames=sorted(clip['frames'],key=lambda item:item['position'])
    if [f['position'] for f in frames]!=list(range(16)):raise ValueError('clip_positions_incomplete')
    indices=[]
    for frame in frames:
        frame_key,index=frame['source_frame_key'].rsplit(':',1)
        if frame_key!=key:raise ValueError('cross_cache_frame_reference')
        indices.append(int(index))
    pixels=torch.from_numpy(np.array(array[indices],copy=True)).permute(0,3,1,2).unsqueeze(0)
    binding=BatchBinding(condition,'train',split_hash,contract['contract_sha256'],file_sha256(clips_path))
    return CachedBatch(pixels,torch.tensor([[split_rows[0]['label']]],dtype=torch.float32),binding,(clip['clip_id'],),(key,))
