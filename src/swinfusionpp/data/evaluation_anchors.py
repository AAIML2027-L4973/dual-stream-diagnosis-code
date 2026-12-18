"""Development-only K_eval selection and deterministic temporal anchors."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
from typing import Mapping, Sequence


K_EVAL_CANDIDATES = (1, 3, 5, 7)


@dataclass(frozen=True)
class KEvalDecision:
    candidates: tuple[int, ...]
    candidate_coverage: tuple[tuple[int, int, int, float], ...]
    required_coverage: float
    selected_k_eval: int
    development_video_count: int
    test_or_target_used_for_selection: bool
    resource_ceiling_clips_per_video: int

    def to_dict(self) -> dict: return asdict(self)

    def sha256(self) -> str:
        payload = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":")).encode()
        return hashlib.sha256(payload).hexdigest()


def select_k_eval(development_valid_starts: Mapping[str, Sequence[int]], *, candidates=K_EVAL_CANDIDATES,
                  required_coverage: float = 0.95, resource_ceiling_clips_per_video: int = 7) -> KEvalDecision:
    if not development_valid_starts: raise ValueError("empty_development_anchor_input")
    candidate_tuple = tuple(sorted(set(int(value) for value in candidates)))
    if candidate_tuple != K_EVAL_CANDIDATES: raise ValueError("k_eval_candidates_must_be_1_3_5_7")
    total = len(development_valid_starts); results = []
    for candidate in candidate_tuple:
        eligible = sum(len(set(starts)) >= candidate for starts in development_valid_starts.values())
        results.append((candidate, eligible, total, eligible / total))
    qualifying = [row[0] for row in results if row[3] >= required_coverage and row[0] <= resource_ceiling_clips_per_video]
    if not qualifying: raise ValueError("no_k_eval_candidate_met_coverage_and_resource_gate")
    return KEvalDecision(candidate_tuple, tuple(results), float(required_coverage), max(qualifying), total, False,
                         int(resource_ceiling_clips_per_video))


def normalized_anchor_locations(k_eval: int) -> tuple[float, ...]:
    if k_eval <= 0: raise ValueError("k_eval_must_be_positive")
    if k_eval == 1: return (0.5,)
    return tuple(index / (k_eval - 1) for index in range(k_eval))


def anchor_starts(valid_starts: Sequence[int], k_eval: int) -> tuple[int, ...]:
    starts = tuple(sorted(set(int(value) for value in valid_starts)))
    if len(starts) < k_eval: raise ValueError("insufficient_valid_clips")
    indices = [round(location * (len(starts) - 1)) for location in normalized_anchor_locations(k_eval)]
    selected = tuple(starts[index] for index in indices)
    if len(set(selected)) != k_eval: raise RuntimeError("anchor_rounding_created_duplicate")
    return selected


def map_normalized_anchor_to_native_window(normalized_location: float, *, total_native_frames: int,
                                           native_window_frames: int) -> tuple[int, int]:
    if not 0.0 <= normalized_location <= 1.0: raise ValueError("normalized_location_out_of_range")
    if total_native_frames <= 0 or native_window_frames <= 0 or native_window_frames > total_native_frames:
        raise ValueError("invalid_native_temporal_geometry")
    maximum_start = total_native_frames - native_window_frames
    start = round(float(normalized_location) * maximum_start)
    return int(start), int(start + native_window_frames)


def video_anchor_rows(*, video_id: str, partition: str, valid_starts: Sequence[int], k_eval: int,
                      decision_sha256: str) -> list[dict]:
    if len(set(valid_starts)) < k_eval:
        return [{"video_id": video_id, "partition": partition, "analysis_status": "preprocessing_failed",
                 "reason_code": "insufficient_valid_clips", "k_eval": k_eval, "anchor_index": None,
                 "normalized_location": None, "clip_start_index": None, "decision_sha256": decision_sha256,
                 "prediction_row_allowed": False}]
    starts = anchor_starts(valid_starts, k_eval)
    return [{"video_id": video_id, "partition": partition, "analysis_status": "analyzed", "reason_code": None,
             "k_eval": k_eval, "anchor_index": index, "normalized_location": location,
             "clip_start_index": start, "decision_sha256": decision_sha256, "prediction_row_allowed": True}
            for index, (location, start) in enumerate(zip(normalized_anchor_locations(k_eval), starts))]

