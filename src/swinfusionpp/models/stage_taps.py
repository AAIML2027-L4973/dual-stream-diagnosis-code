"""Explicit pinned-version feature traversal; fusion can only observe cloned taps."""
import inspect

import torch
from torch import nn
import torchvision
from torchvision.models import swin_b
from torchvision.models.swin_transformer import PatchMerging, SwinTransformerBlock
from torchvision.models.video import swin3d_b

from .checkpoints import ROOT, file_sha256, load_pretrained, verify_checkpoint, validate_runtime
from .standalone_swin import validate_normalized_clip


CHANNELS=(128,256,512,1024)
SIDES=(56,28,14,7)
DEPTHS=(2,2,18,2)


class BackboneStageTaps(nn.Module):
    """Four differentiable BDCHW readouts, with no fusion-to-backbone edge.

    Spatial D is the original T=16; video D=8. Native final normalization,
    pooling and classifier are intentionally absent: the fourth tap is the
    output of the final transformer block, not the classification readout.
    """
    def __init__(self,kind,root=ROOT):
        super().__init__()
        if kind not in ('swin_b','video_swin_b'):raise ValueError('exact_approved_base_required')
        validate_runtime()
        _,manifest=verify_checkpoint(kind,root)
        constructor=swin_b if kind=='swin_b' else swin3d_b
        source=inspect.getsourcefile(inspect.unwrap(constructor))
        if file_sha256(source)!=manifest['provenance']['torchvision_0_17_2_model_source.py']['sha256']:
            raise RuntimeError('upstream_model_source_changed')
        self.kind=kind
        self.indices=(1,3,5,7) if kind=='swin_b' else (0,2,4,6)
        native=load_pretrained(kind,root)
        self.features=native.features
        if kind=='video_swin_b':
            self.patch_embed=native.patch_embed
            self.pos_drop=native.pos_drop
        self.provenance=dict(checkpoint_sha256=manifest['sha256'],weight_enum=manifest['weight_enum'],
                             excluded_classification_modules=['norm','avgpool','head'],
                             stage_indices=list(self.indices))
        self.validate_layout()

    def validate_layout(self):
        expected_length=8 if self.kind=='swin_b' else 7
        if len(self.features)!=expected_length:raise RuntimeError('upstream_features_layout_changed')
        for stage,(index,depth,channels) in enumerate(zip(self.indices,DEPTHS,CHANNELS)):
            module=self.features[index]
            if not isinstance(module,nn.Sequential) or len(module)!=depth:
                raise RuntimeError('upstream_stage_depth_changed')
            if any(not isinstance(block,SwinTransformerBlock) or tuple(block.norm1.normalized_shape)!=(channels,) for block in module):
                raise RuntimeError('upstream_block_or_width_changed')
            if stage<3 and not isinstance(self.features[index+1],PatchMerging):
                raise RuntimeError('upstream_merge_boundary_changed')

    def forward_with_final(self,x,observer=None,*,capture=True):
        validate_normalized_clip(x)
        self.validate_layout()
        batch=x.shape[0]
        current=x.flatten(0,1) if self.kind=='swin_b' else self.pos_drop(self.patch_embed(x.permute(0,2,1,3,4).contiguous()))
        taps=[]
        for index,module in enumerate(self.features):
            current=module(current)
            if index in self.indices and capture:
                stage=self.indices.index(index)
                if self.kind=='swin_b':
                    tap=current.reshape(batch,16,SIDES[stage],SIDES[stage],CHANNELS[stage]).permute(0,1,4,2,3).clone()
                    expected=(batch,16,CHANNELS[stage],SIDES[stage],SIDES[stage])
                else:
                    tap=current.permute(0,1,4,2,3).clone()
                    expected=(batch,8,CHANNELS[stage],SIDES[stage],SIDES[stage])
                if tuple(tap.shape)!=expected:raise RuntimeError('stage_tensor_shape_mismatch')
                if observer is not None:observer(stage,tap)
                taps.append(tap)
        # Observer only receives clones, never the tensor continuing downstream.
        return tuple(taps),current

    def forward(self,x):
        return self.forward_with_final(x)[0]
