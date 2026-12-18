"""Shared agreement/disagreement readout and full/topology stage graphs."""
import torch
from torch import nn

from .gated_updates import GatedStageUpdates
from .local_windows import partition_matched_windows, reverse_windows
from .temporal_adapters import StageTemporalAdapter, DIMENSIONS


def agreement_evidence(spatial,video):
    if spatial.ndim!=5 or spatial.shape!=video.shape:raise ValueError('matched_BDCHW_evidence_required')
    return torch.cat((spatial,video,(spatial-video).abs(),spatial*video),dim=2)


class StageEvidenceReadout(nn.Module):
    def __init__(self,dimension):
        super().__init__()
        if dimension not in DIMENSIONS:raise ValueError('locked_stage_dimension_required')
        self.dimension=dimension
        self.norm=nn.LayerNorm(4*dimension)
        self.projection=nn.Linear(8*dimension,256)

    def pooled_evidence(self,spatial,video):
        if spatial.shape[2]!=self.dimension:raise ValueError('evidence_dimension_mismatch')
        evidence=agreement_evidence(spatial,video)
        # LayerNorm on feature axis only, then pool D,H,W separately per sample.
        tokens=evidence.permute(0,1,3,4,2).flatten(1,3)
        tokens=self.norm(tokens)
        return torch.cat((tokens.mean(dim=1),tokens.amax(dim=1)),dim=-1)

    def forward(self,spatial,video):return self.projection(self.pooled_evidence(spatial,video))


class IdentityUpdates(nn.Module):
    def forward(self,spatial,video):return spatial,video


class StageFusionReadout(nn.Module):
    def __init__(self,stage,mode='full'):
        super().__init__()
        if mode not in ('full','topology'):raise ValueError('full_or_topology_stage_required')
        self.stage=stage;self.mode=mode
        self.adapter=StageTemporalAdapter(stage)
        d=DIMENSIONS[stage]
        self.updates=GatedStageUpdates(d,d//32) if mode=='full' else IdentityUpdates()
        self.readout=StageEvidenceReadout(d)

    def read_projected(self,x,y):
        xw,yw,layout=partition_matched_windows(x,y)
        enhanced_x,enhanced_y=self.updates(xw,yw)
        return self.readout(reverse_windows(enhanced_x,layout),reverse_windows(enhanced_y,layout))

    def forward(self,spatial,video):return self.read_projected(*self.adapter(spatial,video))
