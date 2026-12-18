"""Two independent attention directions on matched 49-token local windows."""
import torch
from torch import nn


class DirectionalAttention(nn.Module):
    def __init__(self,dimension,heads,dropout=0.10):
        super().__init__()
        if dimension not in (64,128,256) or heads*32!=dimension:raise ValueError('locked_dimension_and_32_dimensional_heads_required')
        if dropout!=0.10:raise ValueError('fusion_dropout_locked_at_0_10')
        self.dimension=dimension;self.heads=heads;self.head_dimension=32
        self.query=nn.Linear(dimension,dimension)
        self.key=nn.Linear(dimension,dimension)
        self.value=nn.Linear(dimension,dimension)
        self.output=nn.Linear(dimension,dimension)
        self.attention_dropout=nn.Dropout(dropout)
        self.output_dropout=nn.Dropout(dropout)

    def forward(self,queries,source):
        if queries.shape!=source.shape or queries.ndim<3 or tuple(queries.shape[-2:])!=(49,self.dimension):
            raise ValueError('matched_local_49_token_windows_required')
        shape=queries.shape
        def split(tensor):return tensor.reshape(-1,49,self.heads,32).transpose(1,2)
        q=split(self.query(queries));k=split(self.key(source));v=split(self.value(source))
        # Leading axes index independent windows/time/batch, never attention tokens.
        scores=(q@k.transpose(-1,-2))*(32**-0.5)
        weights=torch.softmax(scores.float(),dim=-1).to(v.dtype)
        values=self.attention_dropout(weights)@v
        values=values.transpose(1,2).reshape(shape)
        return self.output_dropout(self.output(values))


class BidirectionalLocalAttention(nn.Module):
    def __init__(self,dimension,heads,dropout=0.10):
        super().__init__()
        self.norm_spatial=nn.LayerNorm(dimension)
        self.norm_video=nn.LayerNorm(dimension)
        self.spatial_from_video=DirectionalAttention(dimension,heads,dropout)
        self.video_from_spatial=DirectionalAttention(dimension,heads,dropout)

    def forward(self,spatial,video):
        if spatial.shape!=video.shape:raise ValueError('matched_stream_windows_required')
        x=self.norm_spatial(spatial);y=self.norm_video(video)
        return self.spatial_from_video(x,y),self.video_from_spatial(y,x)
