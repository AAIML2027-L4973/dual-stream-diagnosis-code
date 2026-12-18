"""Exact 16-position clip construction and hierarchical training sampling."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import random
from typing import Iterable, Mapping, Sequence


CLIP_LENGTH = 16


class ClipConstructionError(ValueError):
    pass


@dataclass(frozen=True)
class TrackedFrame:
    dataset: str
    partition: str
    class_label: str
    source_group: str
    identity_group: str
    video_id: str
    derivative_id: str
    track_id: str
    timestamp_seconds: float
    frame_key: str


@dataclass(frozen=True)
class FrameSlot:
    requested_timestamp_seconds: float
    frame: TrackedFrame | None


@dataclass(frozen=True)
class ClipFrameReference:
    position: int
    requested_timestamp_seconds: float
    source_timestamp_seconds: float
    source_frame_key: str
    is_filled_repeat: bool
    fill_distance_positions: int


@dataclass(frozen=True)
class ClipRecord:
    clip_id: str
    dataset: str
    partition: str
    class_label: str
    source_group: str
    identity_group: str
    video_id: str
    derivative_id: str
    track_id: str
    start_index: int
    evidence_status: str
    original_valid_frame_count: int
    frames: tuple[ClipFrameReference, ...]

    def to_dict(self) -> dict: return asdict(self)


def _maximum_gap(slots: Sequence[FrameSlot]) -> int:
    maximum = current = 0
    for slot in slots:
        current = current + 1 if slot.frame is None else 0
        maximum = max(maximum, current)
    return maximum


def is_valid_clip_window(slots: Sequence[FrameSlot], *, minimum_valid_frames: int = 14,
                         maximum_consecutive_gaps: int = 2) -> bool:
    return (len(slots) == CLIP_LENGTH and sum(slot.frame is not None for slot in slots) >= minimum_valid_frames
            and _maximum_gap(slots) <= maximum_consecutive_gaps)


def valid_clip_starts(slots: Sequence[FrameSlot], *, stride: int = 1, minimum_valid_frames: int = 14,
                      maximum_consecutive_gaps: int = 2) -> tuple[int, ...]:
    if stride <= 0: raise ValueError("stride_must_be_positive")
    return tuple(start for start in range(0, max(len(slots) - CLIP_LENGTH + 1, 0), stride)
                 if is_valid_clip_window(slots[start:start + CLIP_LENGTH], minimum_valid_frames=minimum_valid_frames,
                                         maximum_consecutive_gaps=maximum_consecutive_gaps))


def construct_clip(slots: Sequence[FrameSlot], *, start_index: int = 0, minimum_valid_frames: int = 14,
                   maximum_consecutive_gaps: int = 2) -> ClipRecord:
    if len(slots) != CLIP_LENGTH: raise ClipConstructionError("clip_must_have_exactly_16_positions")
    if any(slots[index].requested_timestamp_seconds >= slots[index + 1].requested_timestamp_seconds for index in range(15)):
        raise ClipConstructionError("requested_timestamps_not_strictly_ordered")
    valid_indices = [index for index, slot in enumerate(slots) if slot.frame is not None]
    if len(valid_indices) < minimum_valid_frames or _maximum_gap(slots) > maximum_consecutive_gaps:
        raise ClipConstructionError("insufficient_valid_frames")
    frames = [slots[index].frame for index in valid_indices]
    invariant_names = ("dataset", "partition", "class_label", "source_group", "identity_group",
                       "video_id", "derivative_id", "track_id")
    for name in invariant_names:
        if len({getattr(frame, name) for frame in frames}) != 1:
            raise ClipConstructionError(f"cross_{name}_contamination")
    keys = [frame.frame_key for frame in frames]
    if len(keys) != len(set(keys)): raise ClipConstructionError("unflagged_duplicate_source_frame")
    references = []
    for position, slot in enumerate(slots):
        if slot.frame is not None:
            source_index = position; frame = slot.frame
        else:
            source_index = min(valid_indices, key=lambda index: (abs(index - position), index))
            frame = slots[source_index].frame
        references.append(ClipFrameReference(position, float(slot.requested_timestamp_seconds),
                                             float(frame.timestamp_seconds), frame.frame_key,
                                             slot.frame is None, abs(source_index - position)))
    metadata = {name: getattr(frames[0], name) for name in invariant_names}
    identifier_material = json.dumps({**metadata, "start_index": start_index,
                                      "requested_timestamps": [slot.requested_timestamp_seconds for slot in slots]},
                                     sort_keys=True, separators=(",", ":"))
    clip_id = "clip-" + hashlib.sha256(identifier_material.encode()).hexdigest()[:20]
    return ClipRecord(clip_id=clip_id, start_index=int(start_index), evidence_status="valid",
                      original_valid_frame_count=len(valid_indices), frames=tuple(references), **metadata)


def construct_all_valid_clips(slots: Sequence[FrameSlot], *, stride: int = 1, **kwargs) -> tuple[ClipRecord, ...]:
    starts = valid_clip_starts(slots, stride=stride, **kwargs)
    return tuple(construct_clip(slots[start:start + CLIP_LENGTH], start_index=start, **kwargs) for start in starts)


def seeded_training_start(valid_starts: Sequence[int], *, seed: int) -> int:
    if not valid_starts: raise ClipConstructionError("no_valid_clip_start")
    return random.Random(int(seed)).choice(tuple(sorted(valid_starts)))


def deterministic_anchor_starts(valid_starts: Sequence[int], count: int) -> tuple[int, ...]:
    starts = tuple(sorted(set(int(value) for value in valid_starts)))
    if count <= 0 or len(starts) < count: raise ClipConstructionError("insufficient_valid_anchor_starts")
    if count == 1: return (starts[(len(starts) - 1) // 2],)
    indices = [round(index * (len(starts) - 1) / (count - 1)) for index in range(count)]
    return tuple(starts[index] for index in indices)


@dataclass(frozen=True)
class SamplingKey:
    class_label: str
    source_or_identity_group: str
    video_id: str
    clip_id: str


class HierarchicalClipSampler:
    """Uniform class -> group -> video -> clip sampling; never flat over clips."""

    def __init__(self, clips: Iterable[ClipRecord], *, seed: int) -> None:
        self.seed = int(seed); self.random = random.Random(self.seed)
        hierarchy: dict[str, dict[str, dict[str, list[ClipRecord]]]] = {}
        for clip in clips:
            if clip.partition != "train": raise ValueError("training_sampler_requires_train_partition")
            group = clip.identity_group or clip.source_group
            hierarchy.setdefault(clip.class_label, {}).setdefault(group, {}).setdefault(clip.video_id, []).append(clip)
        if not hierarchy: raise ValueError("empty_clip_hierarchy")
        self.hierarchy = hierarchy

    def sample(self) -> SamplingKey:
        label = self.random.choice(sorted(self.hierarchy))
        groups = self.hierarchy[label]; group = self.random.choice(sorted(groups))
        videos = groups[group]; video = self.random.choice(sorted(videos))
        clip = self.random.choice(sorted(videos[video], key=lambda row: row.clip_id))
        return SamplingKey(label, group, video, clip.clip_id)

