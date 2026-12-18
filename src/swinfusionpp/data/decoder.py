"""Deterministic timestamp-based video decoding with auditable outcomes."""

from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass
from decimal import Decimal, ROUND_HALF_UP
from fractions import Fraction
from pathlib import Path
from typing import Iterable

import av
import numpy as np


DECODER_BACKEND = "PyAV"
DECODER_VERSION = av.__version__
TIMESTAMP_QUANTUM_SECONDS = Decimal("0.000001")
VALID_STATUSES = {
    "ok",
    "duplicate_frame",
    "seek_out_of_range",
    "missing_timestamp",
    "decode_failed",
    "metadata_error",
}


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def round_timestamp(seconds: float | Decimal) -> float:
    value = Decimal(str(seconds)).quantize(TIMESTAMP_QUANTUM_SECONDS, rounding=ROUND_HALF_UP)
    return float(value)


@dataclass(frozen=True)
class VideoMetadata:
    path: str
    input_sha256: str | None
    duration_seconds: float | None
    average_rate_fps: float | None
    time_base: str | None
    width: int | None
    height: int | None
    rotation_degrees: int
    status: str
    error: str | None

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class DecodedFrame:
    input_path: str
    input_sha256: str | None
    requested_timestamp_seconds: float
    returned_timestamp_seconds: float | None
    returned_frame_index: int | None
    status: str
    backend: str
    backend_version: str
    color_space: str
    tolerance_seconds: float | None
    error: str | None = None
    rgb: np.ndarray | None = None

    def audit_dict(self) -> dict:
        record = asdict(self)
        record.pop("rgb")
        return record


def _rotation_from_stream(stream: av.video.stream.VideoStream) -> int:
    raw = stream.metadata.get("rotate", "0")
    try:
        value = int(round(float(raw))) % 360
    except (TypeError, ValueError):
        value = 0
    return value if value in {0, 90, 180, 270} else 0


def probe_video(path: str | Path, *, hash_input: bool = True) -> VideoMetadata:
    path = Path(path).resolve()
    input_hash = sha256_file(path) if hash_input and path.is_file() else None
    try:
        with av.open(str(path), mode="r") as container:
            streams = [stream for stream in container.streams if stream.type == "video"]
            if not streams:
                raise ValueError("no_video_stream")
            stream = streams[0]
            duration = None
            if stream.duration is not None and stream.time_base is not None:
                duration = float(stream.duration * stream.time_base)
            elif container.duration is not None:
                duration = float(container.duration / av.time_base)
            rate = float(stream.average_rate) if stream.average_rate else None
            return VideoMetadata(
                path=str(path), input_sha256=input_hash,
                duration_seconds=round_timestamp(duration) if duration is not None else None,
                average_rate_fps=rate, time_base=str(stream.time_base) if stream.time_base else None,
                width=stream.codec_context.width or None, height=stream.codec_context.height or None,
                rotation_degrees=_rotation_from_stream(stream), status="ok", error=None,
            )
    except Exception as error:
        return VideoMetadata(
            path=str(path), input_sha256=input_hash, duration_seconds=None,
            average_rate_fps=None, time_base=None, width=None, height=None,
            rotation_degrees=0, status="metadata_error", error=f"{type(error).__name__}:{error}",
        )


def requested_timestamps(duration_seconds: float, target_rate_fps: float) -> list[float]:
    if duration_seconds <= 0 or target_rate_fps <= 0:
        return []
    interval = Fraction(1, 1) / Fraction(str(target_rate_fps))
    duration = Fraction(str(duration_seconds))
    values: list[float] = []
    index = 0
    while index * interval < duration:
        values.append(round_timestamp(float(index * interval)))
        index += 1
    return values


class TimestampDecoder:
    """Decode nearest timestamp frames sequentially for deterministic prototype behavior."""

    def __init__(self, *, minimum_tolerance_seconds: float = 0.001) -> None:
        self.minimum_tolerance_seconds = minimum_tolerance_seconds

    def decode_many(
        self,
        path: str | Path,
        timestamps_seconds: Iterable[float],
        *,
        include_images: bool = True,
    ) -> list[DecodedFrame]:
        source = Path(path).resolve()
        requested = [round_timestamp(value) for value in timestamps_seconds]
        input_hash = sha256_file(source) if source.is_file() else None
        base = {
            "input_path": str(source), "input_sha256": input_hash,
            "backend": DECODER_BACKEND, "backend_version": DECODER_VERSION,
            "color_space": "RGB24",
        }
        if not requested:
            return []
        try:
            with av.open(str(source), mode="r") as container:
                streams = [stream for stream in container.streams if stream.type == "video"]
                if not streams:
                    raise ValueError("no_video_stream")
                stream = streams[0]
                rate = float(stream.average_rate) if stream.average_rate else None
                tolerance = max(self.minimum_tolerance_seconds, 0.5 / rate) if rate else 0.05
                candidates: list[tuple[int, float, np.ndarray | None]] = []
                missing_pts = 0
                for frame_index, frame in enumerate(container.decode(stream)):
                    if frame.pts is None or frame.time_base is None:
                        missing_pts += 1
                        continue
                    timestamp = round_timestamp(float(frame.pts * frame.time_base))
                    rgb = frame.to_ndarray(format="rgb24") if include_images else None
                    candidates.append((frame_index, timestamp, rgb))
        except Exception as error:
            message = f"{type(error).__name__}:{error}"
            return [
                DecodedFrame(
                    **base, requested_timestamp_seconds=value,
                    returned_timestamp_seconds=None, returned_frame_index=None,
                    status="decode_failed", tolerance_seconds=None, error=message,
                )
                for value in requested
            ]

        if not candidates:
            status = "missing_timestamp" if missing_pts else "decode_failed"
            error = "all_decoded_frames_missing_pts" if missing_pts else "no_decoded_frames"
            return [
                DecodedFrame(
                    **base, requested_timestamp_seconds=value,
                    returned_timestamp_seconds=None, returned_frame_index=None,
                    status=status, tolerance_seconds=tolerance, error=error,
                )
                for value in requested
            ]

        results: list[DecodedFrame] = []
        used_indices: set[int] = set()
        maximum_timestamp = candidates[-1][1]
        for value in requested:
            if value > maximum_timestamp + tolerance:
                results.append(DecodedFrame(
                    **base, requested_timestamp_seconds=value,
                    returned_timestamp_seconds=None, returned_frame_index=None,
                    status="seek_out_of_range", tolerance_seconds=tolerance,
                    error="requested_timestamp_after_last_decoded_frame",
                ))
                continue
            frame_index, timestamp, rgb = min(
                candidates,
                key=lambda item: (abs(item[1] - value), item[1], item[0]),
            )
            distance = abs(timestamp - value)
            if distance > tolerance:
                results.append(DecodedFrame(
                    **base, requested_timestamp_seconds=value,
                    returned_timestamp_seconds=timestamp, returned_frame_index=frame_index,
                    status="seek_out_of_range", tolerance_seconds=tolerance,
                    error=f"nearest_frame_outside_tolerance:{distance:.6f}",
                ))
            elif frame_index in used_indices:
                results.append(DecodedFrame(
                    **base, requested_timestamp_seconds=value,
                    returned_timestamp_seconds=timestamp, returned_frame_index=frame_index,
                    status="duplicate_frame", tolerance_seconds=tolerance,
                    error="requested_timestamp_maps_to_previously_returned_frame",
                ))
            else:
                used_indices.add(frame_index)
                results.append(DecodedFrame(
                    **base, requested_timestamp_seconds=value,
                    returned_timestamp_seconds=timestamp, returned_frame_index=frame_index,
                    status="ok", tolerance_seconds=tolerance, rgb=rgb,
                ))
        return results

    def decode_at_timestamp(self, path: str | Path, timestamp_seconds: float) -> DecodedFrame:
        return self.decode_many(path, [timestamp_seconds], include_images=True)[0]
