"""Learned spatial tubelet alignment and independent per-stream projections."""
import torch
from torch import nn

from .stage_taps import CHANNELS, SIDES

DIMENSIONS=(64,128,256,256)


class StageTemporalAdapter(nn.Module):
    """BDCHW interface; depthwise temporal convolution is learned, not averaging."""
    def __init__(self,stage):
        super().__init__()
        if type(stage) is not int or stage not in range(4):raise ValueError('stage_index_0_through_3_required')
        self.stage=stage;self.channels=CHANNELS[stage];self.dimension=DIMENSIONS[stage]
        self.depthwise=nn.Conv3d(self.channels,self.channels,kernel_size=(2,1,1),stride=(2,1,1),groups=self.channels,bias=True)
        self.spatial_projection=nn.Conv3d(self.channels,self.dimension,kernel_size=1,bias=True)
        self.video_projection=nn.Conv3d(self.channels,self.dimension,kernel_size=1,bias=True)

    def forward(self,spatial,video):
        c=self.channels;h=SIDES[self.stage]
        if spatial.ndim!=5 or video.ndim!=5 or spatial.shape[0]<1 or spatial.shape[0]!=video.shape[0]:
            raise ValueError('matched_nonempty_BDCHW_inputs_required')
        if tuple(spatial.shape[1:])!=(16,c,h,h) or tuple(video.shape[1:])!=(8,c,h,h):
            raise ValueError('exact_native_stage_shapes_required_no_resizing')
        if not spatial.is_floating_point() or not video.is_floating_point():raise TypeError('floating_stage_tensors_required')
        if spatial.device!=video.device or spatial.dtype!=video.dtype:raise ValueError('matched_dtype_device_required')
        x=self.spatial_projection(self.depthwise(spatial.permute(0,2,1,3,4)))
        y=self.video_projection(video.permute(0,2,1,3,4))
        return x.permute(0,2,1,3,4),y.permute(0,2,1,3,4)


class FourStageAdapters(nn.Module):
    def __init__(self):
        super().__init__();self.stages=nn.ModuleList(StageTemporalAdapter(i) for i in range(4))

    def forward(self,spatial_taps,video_taps):
        if len(spatial_taps)!=4 or len(video_taps)!=4:raise ValueError('four_stages_required')
        return tuple(adapter(x,y) for adapter,x,y in zip(self.stages,spatial_taps,video_taps))
