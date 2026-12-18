"""Pure spatial Tier A baseline: shared frame encoder, arithmetic mean clip logit."""
from pathlib import Path

import torch
from torch import nn
import yaml

from .checkpoints import ROOT, SPECS, load_pretrained, verify_checkpoint


def validate_baseline_config(config,kind,root=ROOT):
    expected=dict(architecture=kind,clip_length=16,input_size=[224,224],input_layout='BTCHW',
                  loss='BCEWithLogitsLoss',apply_sigmoid=False,evaluation_unit='video',
                  video_aggregation='arithmetic_mean_clip_logits',shared_cache_dtype='uint8',
                  weight_enum=SPECS[kind].enum)
    for key,value in expected.items():
        if config.get(key)!=value:raise ValueError(f'baseline_config_mismatch:{key}')
    _,manifest=verify_checkpoint(kind,root)
    if config.get('checkpoint_sha256')!=manifest['sha256']:
        raise ValueError('baseline_checkpoint_sha256_mismatch')


def validate_normalized_clip(x):
    if not isinstance(x,torch.Tensor) or not x.is_floating_point():
        raise TypeError('normalized_float_clip_required')
    if x.ndim!=5 or x.shape[0]<1 or tuple(x.shape[1:])!=(16,3,224,224):
        raise ValueError('exact_BT16_C3_H224_W224_required')
    if not torch.isfinite(x).all():raise ValueError('nonfinite_input')


def clip_binary_loss(logits,targets):
    if logits.ndim!=2 or logits.shape[1]!=1 or targets.shape!=logits.shape:
        raise ValueError('one_clip_logit_and_target_per_item_required')
    if not torch.isfinite(logits).all() or not torch.isfinite(targets).all():
        raise ValueError('finite_loss_inputs_required')
    if not torch.all((targets==0)|(targets==1)):raise ValueError('binary_targets_required')
    return nn.functional.binary_cross_entropy_with_logits(logits,targets.to(logits.dtype))


class StandaloneSwinB(nn.Module):
    """No temporal module; 16 frame logits become one clip logit, never frame metrics."""
    kind='swin_b'

    def __init__(self,config=None,root=ROOT):
        super().__init__()
        if config is None:config=yaml.safe_load((Path(root)/'configs/models/standalone_swin_b.yaml').read_text())
        validate_baseline_config(config,self.kind,root)
        if config.get('clip_readout')!='mean_shared_binary_frame_logits':
            raise ValueError('spatial_readout_contract_mismatch')
        self.config=dict(config)
        self.backbone=load_pretrained(self.kind,root)
        self.load_diagnostics=dict(strict_pretrained_load=True,pretrained_state_keys=len(self.backbone.state_dict()),
                                   discarded_keys=['head.weight','head.bias'],
                                   discarded_shapes=[list(self.backbone.head.weight.shape),list(self.backbone.head.bias.shape)],
                                   checkpoint_sha256=config['checkpoint_sha256'])
        # Only the final task head is new. Default nn.Linear reset_parameters policy.
        self.backbone.head=nn.Linear(1024,1)
        self._trainable_groups=set(self.group_modules())

    def group_modules(self):
        f=self.backbone.features
        return {'stem':[f[0]],'stage1':[f[1]],'stage2':[f[2],f[3]],
                'stage3':[f[4],f[5]],'stage4':[f[6],f[7],self.backbone.norm],
                'head':[self.backbone.head]}

    def parameter_groups(self):
        groups=[dict(name=name,params=[p for m in modules for p in m.parameters()])
                for name,modules in self.group_modules().items()]
        ids=[id(p) for group in groups for p in group['params']]
        if len(ids)!=len(set(ids)) or set(ids)!={id(p) for p in self.parameters()}:
            raise RuntimeError('parameter_groups_not_disjoint_and_complete')
        return groups

    def set_trainable_groups(self,names):
        selected=set(names)
        if not selected <= set(self.group_modules()):raise ValueError('unknown_parameter_group')
        self._trainable_groups=selected
        for group in self.parameter_groups():
            for p in group['params']:p.requires_grad_(group['name'] in selected)
        self.train(self.training)

    def train(self,mode=True):
        super().train(mode)
        if hasattr(self,'_trainable_groups'):
            for name,modules in self.group_modules().items():
                for module in modules:module.train(mode and name in self._trainable_groups)
        return self

    def forward(self,x):
        validate_normalized_clip(x)
        frame_logits=self.backbone(x.flatten(0,1))
        return frame_logits.reshape(x.shape[0],16,1).mean(dim=1)
