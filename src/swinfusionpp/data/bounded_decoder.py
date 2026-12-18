"""Exact nearest-PTS decoding retaining at most one candidate per request.

The Phase 15 reference is preserved for independent equivalence tests. Decoding
still visits every frame; only winning requested frames are converted to RGB.
"""
from pathlib import Path

import av

from .decoder import (DecodedFrame, DECODER_BACKEND, DECODER_VERSION,
                      TimestampDecoder, round_timestamp, sha256_file)


class BoundedTimestampDecoder(TimestampDecoder):
    def decode_many(self, path, timestamps_seconds, *, include_images=True):
        source = Path(path).resolve()
        requested = [round_timestamp(x) for x in timestamps_seconds]
        base = dict(input_path=str(source),
                    input_sha256=sha256_file(source) if source.is_file() else None,
                    backend=DECODER_BACKEND, backend_version=DECODER_VERSION,
                    color_space="RGB24")
        if not requested:
            return []
        best = [None] * len(requested)
        missing_pts = 0
        maximum_timestamp = None
        try:
            with av.open(str(source), mode="r") as container:
                streams = [s for s in container.streams if s.type == "video"]
                if not streams:
                    raise ValueError("no_video_stream")
                stream = streams[0]
                stream.codec_context.thread_count = 2
                rate = float(stream.average_rate) if stream.average_rate else None
                tolerance = max(self.minimum_tolerance_seconds, 0.5 / rate) if rate else 0.05
                for index, frame in enumerate(container.decode(stream)):
                    if frame.pts is None or frame.time_base is None:
                        missing_pts += 1
                        continue
                    timestamp = round_timestamp(float(frame.pts * frame.time_base))
                    maximum_timestamp = timestamp  # Reference uses the last decoded PTS.
                    for position, target in enumerate(requested):
                        key = (abs(timestamp - target), timestamp, index)
                        previous = best[position]
                        if previous is None or key < previous[0]:
                            best[position] = (key, frame if include_images else None)
                # Convert after decode, including outside-tolerance candidates only
                # when accepted below. Frame objects retain their native buffers.
        except Exception as error:
            return [DecodedFrame(**base, requested_timestamp_seconds=x,
                                 returned_timestamp_seconds=None, returned_frame_index=None,
                                 status="decode_failed", tolerance_seconds=None,
                                 error=f"{type(error).__name__}:{error}") for x in requested]
        if maximum_timestamp is None:
            return [DecodedFrame(**base, requested_timestamp_seconds=x,
                                 returned_timestamp_seconds=None, returned_frame_index=None,
                                 status="missing_timestamp" if missing_pts else "decode_failed",
                                 tolerance_seconds=tolerance,
                                 error="all_decoded_frames_missing_pts" if missing_pts else "no_decoded_frames")
                    for x in requested]
        results = []
        used = set()
        for target, candidate in zip(requested, best):
            distance, timestamp, index = candidate[0]
            common = dict(base, requested_timestamp_seconds=target,
                          returned_timestamp_seconds=timestamp, returned_frame_index=index,
                          tolerance_seconds=tolerance)
            if target > maximum_timestamp + tolerance:
                common.update(returned_timestamp_seconds=None, returned_frame_index=None)
                result = DecodedFrame(**common, status="seek_out_of_range",
                                      error="requested_timestamp_after_last_decoded_frame")
            elif distance > tolerance:
                result = DecodedFrame(**common, status="seek_out_of_range",
                                      error=f"nearest_frame_outside_tolerance:{distance:.6f}")
            elif index in used:
                result = DecodedFrame(**common, status="duplicate_frame",
                                      error="requested_timestamp_maps_to_previously_returned_frame")
            else:
                used.add(index)
                result = DecodedFrame(**common, status="ok",
                                      rgb=candidate[1].to_ndarray(format="rgb24") if include_images else None)
            results.append(result)
        return results
