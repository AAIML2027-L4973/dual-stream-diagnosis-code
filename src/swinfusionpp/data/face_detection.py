"""Auditable MTCNN candidate detection under one universal policy."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Protocol

import numpy as np
from PIL import Image


DETECTION_STATUSES = {
    "single_face",
    "multiple_faces",
    "no_face",
    "low_detection_confidence",
    "invalid_landmarks",
    "detector_error",
}


class DetectorBackend(Protocol):
    def detect(self, image: Image.Image, *, landmarks: bool = True): ...


@dataclass(frozen=True)
class FaceCandidate:
    candidate_index: int
    box_xyxy: tuple[float, float, float, float]
    score: float
    landmarks_xy: tuple[tuple[float, float], ...]
    box_width: float
    box_height: float
    accepted: bool
    rejection_reason: str | None


@dataclass(frozen=True)
class DetectionAttempt:
    frame_id: str
    status: str
    confidence_threshold: float
    minimum_box_side_px: float
    candidates: tuple[FaceCandidate, ...]
    selected_candidate_index: int | None
    error: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)


def _finite_landmarks(points: np.ndarray) -> bool:
    return points.shape == (5, 2) and bool(np.isfinite(points).all())


class UniversalMTCNNDetector:
    def __init__(
        self,
        *,
        confidence_threshold: float,
        minimum_box_side_px: float,
        backend: DetectorBackend | None = None,
        device: str = "cpu",
    ) -> None:
        if not 0.0 <= confidence_threshold <= 1.0:
            raise ValueError("confidence_threshold must be in [0,1]")
        if minimum_box_side_px <= 0:
            raise ValueError("minimum_box_side_px must be positive")
        if backend is None:
            from facenet_pytorch import MTCNN
            backend = MTCNN(
                keep_all=True,
                select_largest=False,
                min_face_size=20,
                thresholds=[0.6, 0.7, 0.7],
                factor=0.709,
                post_process=False,
                device=device,
            )
        self.backend = backend
        self.confidence_threshold = float(confidence_threshold)
        self.minimum_box_side_px = float(minimum_box_side_px)

    def detect(self, rgb: np.ndarray, *, frame_id: str) -> DetectionAttempt:
        if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
            raise ValueError("rgb must be uint8 HxWx3")
        try:
            boxes, probabilities, landmarks = self.backend.detect(Image.fromarray(rgb, "RGB"), landmarks=True)
        except Exception as error:
            return DetectionAttempt(
                frame_id=frame_id, status="detector_error",
                confidence_threshold=self.confidence_threshold,
                minimum_box_side_px=self.minimum_box_side_px,
                candidates=(), selected_candidate_index=None,
                error=f"{type(error).__name__}:{error}",
            )
        if boxes is None or probabilities is None:
            return DetectionAttempt(
                frame_id=frame_id, status="no_face",
                confidence_threshold=self.confidence_threshold,
                minimum_box_side_px=self.minimum_box_side_px,
                candidates=(), selected_candidate_index=None,
            )
        boxes = np.asarray(boxes, dtype=np.float64)
        probabilities = np.asarray(probabilities, dtype=np.float64)
        landmarks_array = None if landmarks is None else np.asarray(landmarks, dtype=np.float64)
        records = []
        for index, (box, probability) in enumerate(zip(boxes, probabilities, strict=True)):
            x1, y1, x2, y2 = (float(value) for value in box)
            width, height = max(0.0, x2 - x1), max(0.0, y2 - y1)
            points = landmarks_array[index] if landmarks_array is not None and index < len(landmarks_array) else np.empty((0, 2))
            reason = None
            if not np.isfinite(box).all() or not np.isfinite(probability):
                reason = "nonfinite_detection"
            elif not _finite_landmarks(points):
                reason = "invalid_landmarks"
            elif probability < self.confidence_threshold:
                reason = "below_confidence_threshold"
            elif min(width, height) < self.minimum_box_side_px:
                reason = "below_minimum_box_side"
            records.append(FaceCandidate(
                candidate_index=index, box_xyxy=(x1, y1, x2, y2), score=float(probability),
                landmarks_xy=tuple((float(x), float(y)) for x, y in points) if _finite_landmarks(points) else (),
                box_width=width, box_height=height, accepted=reason is None, rejection_reason=reason,
            ))
        accepted = [record for record in records if record.accepted]
        selected = min(accepted, key=lambda item: (-item.score, -item.box_width * item.box_height, item.candidate_index)) if accepted else None
        if accepted:
            status = "single_face" if len(accepted) == 1 else "multiple_faces"
        elif any(record.rejection_reason == "invalid_landmarks" for record in records):
            status = "invalid_landmarks"
        else:
            status = "low_detection_confidence"
        return DetectionAttempt(
            frame_id=frame_id, status=status,
            confidence_threshold=self.confidence_threshold,
            minimum_box_side_px=self.minimum_box_side_px,
            candidates=tuple(records),
            selected_candidate_index=selected.candidate_index if selected else None,
        )


def mtcnn_weight_paths() -> tuple[Path, Path, Path]:
    import facenet_pytorch
    data = Path(facenet_pytorch.__file__).resolve().parent / "data"
    return data / "pnet.pt", data / "rnet.pt", data / "onet.pt"
