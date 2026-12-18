"""Lossless local windows, flattened in B,D,window-row,window-column order."""
from dataclasses import dataclass


@dataclass(frozen=True)
class WindowLayout:
    batch: int
    depth: int
    channels: int
    height: int
    width: int

    def __post_init__(self):
        if any(type(v) is not int or v<1 for v in (self.batch,self.depth,self.channels,self.height,self.width)):
            raise ValueError('positive_integer_layout_required')
        if self.depth!=8 or self.height%7 or self.width%7:
            raise ValueError('D8_and_spatial_divisibility_by7_required_no_padding')

    @property
    def rows(self):return self.height//7

    @property
    def columns(self):return self.width//7

    @property
    def count(self):return self.batch*self.depth*self.rows*self.columns

    def coordinate(self,window_index,token_index):
        """Return (batch, aligned time, pixel row, pixel column) for one token."""
        if not 0<=window_index<self.count or not 0<=token_index<49:raise IndexError('window_or_token_out_of_range')
        block,column=divmod(window_index,self.columns)
        block,row=divmod(block,self.rows)
        batch,time=divmod(block,self.depth)
        token_row,token_column=divmod(token_index,7)
        return batch,time,row*7+token_row,column*7+token_column


def partition_windows(tensor):
    if tensor.ndim!=5:raise ValueError('canonical_BDCHW_required')
    layout=WindowLayout(*tensor.shape)
    # B,D,C,wr,tr,wc,tc -> B,D,wr,wc,tr,tc,C -> N,49,C.
    windows=tensor.reshape(layout.batch,8,layout.channels,layout.rows,7,layout.columns,7)
    windows=windows.permute(0,1,3,5,4,6,2).reshape(layout.count,49,layout.channels)
    return windows,layout


def reverse_windows(windows,layout):
    if tuple(windows.shape)!=(layout.count,49,layout.channels):raise ValueError('window_shape_layout_mismatch')
    tensor=windows.reshape(layout.batch,8,layout.rows,layout.columns,7,7,layout.channels)
    return tensor.permute(0,1,6,2,4,3,5).reshape(layout.batch,8,layout.channels,layout.height,layout.width)


def partition_matched_windows(spatial,video):
    if spatial.shape!=video.shape or spatial.device!=video.device or spatial.dtype!=video.dtype:
        raise ValueError('matched_stream_shape_dtype_device_required')
    x,layout=partition_windows(spatial);y,other=partition_windows(video)
    if layout!=other:raise RuntimeError('matched_window_layout_mismatch')
    return x,y,layout
