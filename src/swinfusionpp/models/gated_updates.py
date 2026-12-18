"""Sixteen independent tanh gates across four local bidirectional fusion stages."""
import torch
from torch import nn

from .cross_attention import BidirectionalLocalAttention
from .temporal_adapters import DIMENSIONS

GATE_NAMES=('alpha','beta','gamma_spatial','gamma_video')


class PreNormalizedFFN(nn.Module):
    def __init__(self,dimension):
        super().__init__()
        self.norm=nn.LayerNorm(dimension)
        self.expand=nn.Linear(dimension,4*dimension)
        self.activation=nn.GELU()
        self.hidden_dropout=nn.Dropout(0.10)
        self.contract=nn.Linear(4*dimension,dimension)
        self.output_dropout=nn.Dropout(0.10)

    def forward(self,x):
        return self.output_dropout(self.contract(self.hidden_dropout(self.activation(self.expand(self.norm(x))))))


class GatedStageUpdates(nn.Module):
    def __init__(self,dimension,heads):
        super().__init__()
        self.attention=BidirectionalLocalAttention(dimension,heads)
        self.ffn_spatial=PreNormalizedFFN(dimension)
        self.ffn_video=PreNormalizedFFN(dimension)
        for name in GATE_NAMES:self.register_parameter(name,nn.Parameter(torch.zeros(())))

    def forward(self,spatial,video):
        a,b=self.attention(spatial,video)
        x=spatial+torch.tanh(self.alpha)*a
        y=video+torch.tanh(self.beta)*b
        return x+torch.tanh(self.gamma_spatial)*self.ffn_spatial(x),y+torch.tanh(self.gamma_video)*self.ffn_video(y)


class FourStageGatedUpdates(nn.Module):
    def __init__(self):
        super().__init__()
        self.stages=nn.ModuleList(GatedStageUpdates(d,d//32) for d in DIMENSIONS)

    def forward(self,window_pairs):
        if len(window_pairs)!=4:raise ValueError('four_matched_stage_window_pairs_required')
        return tuple(stage(x,y) for stage,(x,y) in zip(self.stages,window_pairs))


def named_gates(model):
    return [(name,parameter) for name,parameter in model.named_parameters() if name.rsplit('.',1)[-1] in GATE_NAMES]
