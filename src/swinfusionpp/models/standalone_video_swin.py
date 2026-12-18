"""Pure Video Swin Base baseline with the approved 16-frame, stride-two path."""
from pathlib import Path

from torch import nn
import yaml

from .checkpoints import ROOT, load_pretrained
from .standalone_swin import validate_baseline_config, validate_normalized_clip


class StandaloneVideoSwinB(nn.Module):
    kind='video_swin_b'

    def __init__(self,config=None,root=ROOT):
        super().__init__()
        if config is None:config=yaml.safe_load((Path(root)/'configs/models/standalone_video_swin_b.yaml').read_text())
        validate_baseline_config(config,self.kind,root)
        if config.get('clip_readout')!='native_video_pool_binary_head':raise ValueError('video_readout_contract_mismatch')
        self.config=dict(config)
        self.backbone=load_pretrained(self.kind,root)
        self.load_diagnostics=dict(strict_pretrained_load=True,pretrained_state_keys=len(self.backbone.state_dict()),
                                   discarded_keys=['head.weight','head.bias'],
                                   discarded_shapes=[list(self.backbone.head.weight.shape),list(self.backbone.head.bias.shape)],
                                   checkpoint_sha256=config['checkpoint_sha256'])
        self.backbone.head=nn.Linear(1024,1)
        self._trainable_groups=set(self.group_modules())

    def group_modules(self):
        f=self.backbone.features
        return {'stem':[self.backbone.patch_embed,self.backbone.pos_drop],'stage1':[f[0]],
                'stage2':[f[1],f[2]],'stage3':[f[3],f[4]],
                'stage4':[f[5],f[6],self.backbone.norm],'head':[self.backbone.head]}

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
        return self.backbone(x.permute(0,2,1,3,4).contiguous())
