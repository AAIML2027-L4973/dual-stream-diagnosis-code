"""Readout-only SwinFusion++ and topology/capacity no-exchange controls."""
from pathlib import Path

import torch
from torch import nn
import yaml

from .checkpoints import ROOT, SPECS, verify_checkpoint
from .gated_updates import PreNormalizedFFN, GATE_NAMES
from .stage_readout import StageFusionReadout
from .stage_taps import BackboneStageTaps
from .temporal_adapters import DIMENSIONS
from .standalone_swin import validate_normalized_clip

CAPACITY_WIDTHS=(177,305,561,561)


class SameStreamProjection(nn.Module):
    def __init__(self,dimension,hidden):
        super().__init__()
        self.norm=nn.LayerNorm(dimension)
        self.expand=nn.Linear(dimension,hidden)
        self.activation=nn.GELU()
        self.hidden_dropout=nn.Dropout(.10)
        self.contract=nn.Linear(hidden,dimension)
        self.output_dropout=nn.Dropout(.10)

    def forward(self,x):
        return self.output_dropout(self.contract(self.hidden_dropout(self.activation(self.expand(self.norm(x))))))


class NoExchangeUpdates(nn.Module):
    """Independent transformations; cross-stream evidence occurs only in shared readout."""
    def __init__(self,dimension,hidden):
        super().__init__()
        self.projection_spatial=SameStreamProjection(dimension,hidden)
        self.projection_video=SameStreamProjection(dimension,hidden)
        self.ffn_spatial=PreNormalizedFFN(dimension)
        self.ffn_video=PreNormalizedFFN(dimension)
        for name in GATE_NAMES:self.register_parameter(name,nn.Parameter(torch.zeros(())))

    def forward(self,spatial,video):
        x=spatial+torch.tanh(self.alpha)*self.projection_spatial(spatial)
        y=video+torch.tanh(self.beta)*self.projection_video(video)
        return x+torch.tanh(self.gamma_spatial)*self.ffn_spatial(x),y+torch.tanh(self.gamma_video)*self.ffn_video(y)


class CapacityStageReadout(StageFusionReadout):
    def __init__(self,stage):
        super().__init__(stage,'topology')
        self.mode='capacity'
        self.updates=NoExchangeUpdates(DIMENSIONS[stage],CAPACITY_WIDTHS[stage])


def validate_full_config(config,mode,root=ROOT):
    expected=dict(mode=mode,clip_length=16,video_depth=8,input_size=[224,224],input_layout='BTCHW',
                  stage_dimensions=list(DIMENSIONS),stage_representation=256,multiscale_dimension=1024,
                  fusion_dropout=.10,classifier_dropout=.30,window_size=7,head_dimension=32,
                  loss='BCEWithLogitsLoss',apply_sigmoid=False,evaluation_unit='video',
                  video_aggregation='arithmetic_mean_clip_logits',shared_cache_dtype='uint8',readout_only=True)
    if mode not in ('full','topology','capacity'):raise ValueError('unknown_fusion_graph')
    for name,value in expected.items():
        if config.get(name)!=value:raise ValueError('full_config_mismatch:'+name)
    for kind in ('swin_b','video_swin_b'):
        item=config['backbones'].get(kind,{})
        if item.get('weight_enum')!=SPECS[kind].enum:raise ValueError('exact_base_weight_enum_required')
        _,manifest=verify_checkpoint(kind,root)
        if item.get('checkpoint_sha256')!=manifest['sha256']:raise ValueError('full_checkpoint_digest_mismatch')
    if mode=='capacity':
        if config.get('capacity_hidden_widths')!=list(CAPACITY_WIDTHS) or config.get('capacity_tolerance')!=.05:
            raise ValueError('approved_capacity_contract_required')
        registry=yaml.safe_load((Path(root)/'docs/decisions/decision_registry.yaml').read_text())
        decision=next(d for d in registry['decisions'] if d['id']=='D-42')
        if decision['status']!='APPROVED':raise ValueError('D42_approval_required')


class SwinFusionModel(nn.Module):
    def __init__(self,mode='full',config=None,root=ROOT):
        super().__init__()
        filenames={'full':'swinfusionpp_full.yaml','topology':'swinfusionpp_topology_control.yaml','capacity':'swinfusionpp_capacity_control.yaml'}
        if mode not in filenames:raise ValueError('unknown_fusion_graph')
        if config is None:config=yaml.safe_load((Path(root)/'configs/models'/filenames[mode]).read_text())
        validate_full_config(config,mode,root)
        self.mode=mode;self.config=dict(config)
        self.spatial=BackboneStageTaps('swin_b',root)
        self.video=BackboneStageTaps('video_swin_b',root)
        self.stages=nn.ModuleList(CapacityStageReadout(i) if mode=='capacity' else StageFusionReadout(i,mode) for i in range(4))
        self.classifier=nn.Sequential(nn.LayerNorm(1024),nn.Linear(1024,512),nn.GELU(),nn.Dropout(.30),nn.Linear(512,1))

    def forward_details(self,x):
        validate_normalized_clip(x)
        # Both backbones finish before fusion. No fused tensor is a backbone input.
        spatial_taps=self.spatial(x);video_taps=self.video(x)
        vectors=tuple(stage(s,v) for stage,s,v in zip(self.stages,spatial_taps,video_taps))
        features=torch.cat(vectors,dim=1)
        return dict(spatial_taps=spatial_taps,video_taps=video_taps,stage_vectors=vectors,
                    features=features,logits=self.classifier(features))

    def forward(self,x):return self.forward_details(x)['logits']

    def parameter_groups(self):
        groups=[dict(name=name,params=list(module.parameters())) for name,module in
                [('spatial_backbone',self.spatial),('video_backbone',self.video),('fusion',self.stages),('classifier',self.classifier)]]
        ids=[id(p) for g in groups for p in g['params']]
        if len(ids)!=len(set(ids)) or set(ids)!={id(p) for p in self.parameters()}:raise RuntimeError('parameter_group_coverage_mismatch')
        return groups
