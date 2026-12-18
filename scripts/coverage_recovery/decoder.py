"""Nearest native PTS with exact rational selection and tolerance comparison.

Development candidate only. Input requests retain the original microsecond
quantization. Native PTS and half-frame tolerances remain exact until rendering
the audit fields. No epsilon, extrapolation, or fabricated RGB is introduced.
"""
from fractions import Fraction
from pathlib import Path
import av
from swinfusionpp.data.decoder import DecodedFrame, round_timestamp, sha256_file


class ExactTimestampDecoder:
    def __init__(self, minimum_tolerance_seconds=.001):
        self.minimum_tolerance=Fraction(str(minimum_tolerance_seconds))
        if self.minimum_tolerance<=0:
            raise ValueError('positive_tolerance_required')

    def decode_many(self,path,timestamps_seconds,*,include_images=True):
        source=Path(path).resolve()
        requested=[Fraction(str(round_timestamp(x))) for x in timestamps_seconds]
        if not requested:return []
        base=dict(input_path=str(source),input_sha256=sha256_file(source) if source.is_file() else None,
                  backend='PyAV_exact_native_pts_candidate_v003',backend_version=av.__version__,color_space='RGB24')
        best=[None]*len(requested);maximum=None;missing=0;tolerance=None
        try:
            with av.open(str(source),mode='r') as container:
                streams=[s for s in container.streams if s.type=='video']
                if not streams:raise ValueError('no_video_stream')
                stream=streams[0];stream.codec_context.thread_count=2
                rate=Fraction(stream.average_rate) if stream.average_rate else None
                tolerance=max(self.minimum_tolerance,Fraction(1,2)/rate) if rate and rate>0 else Fraction(1,20)
                for index,frame in enumerate(container.decode(stream)):
                    if frame.pts is None or frame.time_base is None:
                        missing+=1;continue
                    pts=frame.pts*Fraction(frame.time_base)
                    maximum=pts if maximum is None else max(maximum,pts)
                    for position,target in enumerate(requested):
                        key=(abs(pts-target),pts,index)
                        previous=best[position]
                        if previous is None or key<previous[0]:
                            best[position]=(key,frame if include_images else None)
        except Exception as error:
            return [DecodedFrame(**base,requested_timestamp_seconds=float(t),returned_timestamp_seconds=None,
                returned_frame_index=None,status='decode_failed',tolerance_seconds=None,
                error=f'{type(error).__name__}:{error}') for t in requested]
        if maximum is None:
            return [DecodedFrame(**base,requested_timestamp_seconds=float(t),returned_timestamp_seconds=None,
                returned_frame_index=None,status='missing_timestamp' if missing else 'decode_failed',
                tolerance_seconds=float(tolerance),error='no_timestamped_decoded_frames') for t in requested]
        used=set();results=[]
        for target,candidate in zip(requested,best):
            (distance,pts,index),frame=candidate
            common=dict(base,requested_timestamp_seconds=float(target),returned_timestamp_seconds=round_timestamp(float(pts)),
                returned_frame_index=index,tolerance_seconds=float(tolerance))
            if target>maximum+tolerance or distance>tolerance:
                result=DecodedFrame(**common,status='seek_out_of_range',error='nearest_native_pts_outside_exact_tolerance')
            elif index in used:
                result=DecodedFrame(**common,status='duplicate_frame',error='requested_timestamp_maps_to_previously_returned_frame')
            else:
                used.add(index)
                result=DecodedFrame(**common,status='ok',rgb=frame.to_ndarray(format='rgb24') if include_images else None)
            results.append(result)
        return results
