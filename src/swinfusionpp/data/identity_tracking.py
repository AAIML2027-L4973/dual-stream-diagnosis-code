"""FaceNet-style embeddings and deterministic identity-consistent face tracking."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
from pathlib import Path
from typing import Iterable, Sequence

import cv2
import numpy as np


@dataclass(frozen=True)
class FaceCandidate:
    candidate_id: str
    box_xyxy: tuple[float, float, float, float]
    score: float
    embedding: tuple[float, ...]


@dataclass(frozen=True)
class CandidateCost:
    candidate_id: str
    embedding_distance: float
    spatial_distance: float
    combined_cost: float
    allowed: bool
    rejection_reasons: tuple[str, ...]


@dataclass(frozen=True)
class TrackDecision:
    timestamp_seconds: float
    status: str
    track_id: str | None
    selected_candidate_id: str | None
    ambiguity: bool
    gap_count: int
    candidate_costs: tuple[CandidateCost, ...]
    termination_reason: str | None

    def to_dict(self) -> dict:
        return asdict(self)


def normalized_embedding(values: Iterable[float]) -> np.ndarray:
    vector = np.asarray(tuple(values), dtype=np.float64)
    if vector.ndim != 1 or vector.size == 0 or not np.isfinite(vector).all():
        raise ValueError("invalid_embedding")
    norm = float(np.linalg.norm(vector))
    if norm <= 1e-12:
        raise ValueError("zero_embedding")
    return vector / norm


def cosine_distance(left: Iterable[float], right: Iterable[float]) -> float:
    return float(np.clip(1.0 - np.dot(normalized_embedding(left), normalized_embedding(right)), 0.0, 2.0))


def spatial_center_distance(previous: Sequence[float], current: Sequence[float]) -> float:
    px1, py1, px2, py2 = map(float, previous)
    cx1, cy1, cx2, cy2 = map(float, current)
    diagonal = max(float(np.hypot(px2 - px1, py2 - py1)), 1e-9)
    return float(np.hypot((cx1 + cx2 - px1 - px2) / 2.0, (cy1 + cy2 - py1 - py2) / 2.0) / diagonal)


class FaceNetEmbedder:
    """Checkpoint-bound VGGFace2 FaceNet adapter; normalization is not cached."""

    def __init__(self, checkpoint_path: str | Path, *, device: str = "cpu") -> None:
        import torch
        from facenet_pytorch import InceptionResnetV1

        self.checkpoint_path = Path(checkpoint_path).resolve()
        self.checkpoint_sha256 = hashlib.sha256(self.checkpoint_path.read_bytes()).hexdigest()
        self.device = torch.device(device)
        self.model = InceptionResnetV1(pretrained=None).eval().to(self.device)
        state = torch.load(self.checkpoint_path, map_location=self.device)
        # The release checkpoint contains its training classifier. Tracking uses
        # the 512-D embedding trunk only; discard exactly those two classifier keys.
        trunk_state = {key: value for key, value in state.items() if not key.startswith("logits.")}
        incompatible = self.model.load_state_dict(trunk_state, strict=False)
        if incompatible.missing_keys or incompatible.unexpected_keys:
            raise RuntimeError(f"facenet_checkpoint_mismatch:{incompatible}")

    def embed(self, rgb_crops: Sequence[np.ndarray]) -> np.ndarray:
        import torch

        if not rgb_crops:
            return np.empty((0, 512), dtype=np.float32)
        prepared = []
        for crop in rgb_crops:
            array = np.asarray(crop)
            if array.shape != (224, 224, 3) or array.dtype != np.uint8:
                raise ValueError("facenet_requires_neutral_224_rgb_uint8")
            resized = cv2.resize(array, (160, 160), interpolation=cv2.INTER_AREA)
            prepared.append((resized.astype(np.float32) - 127.5) / 128.0)
        batch = torch.from_numpy(np.stack(prepared)).permute(0, 3, 1, 2).to(self.device)
        with torch.inference_mode():
            output = self.model(batch).cpu().numpy().astype(np.float32)
        output /= np.maximum(np.linalg.norm(output, axis=1, keepdims=True), 1e-12)
        return output


class IdentityTracker:
    """One-track state machine using both identity and spatial gates."""

    def __init__(
        self, *, embedding_distance_max: float, spatial_distance_max: float,
        initialization_confidence_min: float = 0.98, ambiguity_cost_delta: float = 0.05,
        maximum_consecutive_gaps: int = 2,
    ) -> None:
        if embedding_distance_max <= 0 or spatial_distance_max <= 0 or maximum_consecutive_gaps < 0:
            raise ValueError("invalid_tracking_configuration")
        self.embedding_distance_max = float(embedding_distance_max)
        self.spatial_distance_max = float(spatial_distance_max)
        self.initialization_confidence_min = float(initialization_confidence_min)
        self.ambiguity_cost_delta = float(ambiguity_cost_delta)
        self.maximum_consecutive_gaps = int(maximum_consecutive_gaps)
        self.track_id = "track-0001"
        self.previous: FaceCandidate | None = None
        self.gap_count = 0
        self.terminated = False

    def update(self, timestamp_seconds: float, candidates: Sequence[FaceCandidate]) -> TrackDecision:
        ordered = sorted(candidates, key=lambda item: item.candidate_id)
        if self.terminated:
            return TrackDecision(timestamp_seconds, "terminated", self.track_id, None, False,
                                 self.gap_count, (), "maximum_consecutive_gaps_exceeded")
        if self.previous is None:
            eligible = [item for item in ordered if item.score >= self.initialization_confidence_min]
            if not eligible:
                return self._missing(timestamp_seconds, (), "no_high_confidence_initialization")
            selected = min(eligible, key=lambda item: (-item.score, item.candidate_id))
            self.previous, self.gap_count = selected, 0
            return TrackDecision(timestamp_seconds, "initialized", self.track_id, selected.candidate_id,
                                 len(eligible) > 1, 0, (), None)

        costs = []
        for item in ordered:
            identity = cosine_distance(self.previous.embedding, item.embedding)
            spatial = spatial_center_distance(self.previous.box_xyxy, item.box_xyxy)
            reasons = []
            if identity > self.embedding_distance_max: reasons.append("embedding_gate_failed")
            if spatial > self.spatial_distance_max: reasons.append("spatial_gate_failed")
            costs.append(CandidateCost(item.candidate_id, identity, spatial,
                                       identity / self.embedding_distance_max + spatial / self.spatial_distance_max,
                                       not reasons, tuple(reasons)))
        allowed = sorted((cost for cost in costs if cost.allowed), key=lambda item: (item.combined_cost, item.candidate_id))
        if not allowed:
            return self._missing(timestamp_seconds, tuple(costs), "no_candidate_satisfied_both_gates")
        if len(allowed) > 1 and allowed[1].combined_cost - allowed[0].combined_cost <= self.ambiguity_cost_delta:
            return self._missing(timestamp_seconds, tuple(costs), "multiple_face_ambiguity", ambiguity=True)
        selected_id = allowed[0].candidate_id
        selected = next(item for item in ordered if item.candidate_id == selected_id)
        self.previous, self.gap_count = selected, 0
        return TrackDecision(timestamp_seconds, "associated", self.track_id, selected_id,
                             len(ordered) > 1, 0, tuple(costs), None)

    def _missing(self, timestamp: float, costs: tuple[CandidateCost, ...], reason: str, ambiguity: bool = False) -> TrackDecision:
        self.gap_count += 1
        if self.gap_count > self.maximum_consecutive_gaps:
            self.terminated = True
            return TrackDecision(timestamp, "terminated", self.track_id if self.previous else None, None,
                                 ambiguity, self.gap_count, costs, "maximum_consecutive_gaps_exceeded")
        return TrackDecision(timestamp, "missing", self.track_id if self.previous else None, None,
                             ambiguity, self.gap_count, costs, reason)


def track_sequence(timestamps: Sequence[float], candidates_per_timestamp: Sequence[Sequence[FaceCandidate]], **kwargs) -> list[TrackDecision]:
    if len(timestamps) != len(candidates_per_timestamp):
        raise ValueError("timestamp_candidate_length_mismatch")
    tracker = IdentityTracker(**kwargs)
    return [tracker.update(float(timestamp), candidates) for timestamp, candidates in zip(timestamps, candidates_per_timestamp)]
