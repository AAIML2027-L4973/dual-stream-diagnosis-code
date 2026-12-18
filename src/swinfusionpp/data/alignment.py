"""Deterministic five-point similarity alignment to neutral 224x224 RGB."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
from typing import Iterable

import cv2
import numpy as np


OUTPUT_SIZE = 224
VALID_ORIENTATIONS = (0, 90, 180, 270)
BASE_TEMPLATE_112 = np.asarray(
    [[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
     [41.5493, 92.3655], [70.7299, 92.2041]], dtype=np.float64
)


class AlignmentError(ValueError):
    """Raised when an alignment input cannot define a valid similarity transform."""


@dataclass(frozen=True)
class AlignmentAudit:
    status: str
    output_size: int
    color_space: str
    dtype: str
    value_range: tuple[int, int]
    orientation_degrees_clockwise: int
    crop_margin_fraction: float
    interpolation: str
    padding: str
    affine_source_to_output: tuple[tuple[float, float, float], tuple[float, float, float]]
    output_sha256: str
    backbone_normalization: None = None

    def to_dict(self) -> dict:
        return asdict(self)


def oriented_rgb_and_landmarks(
    rgb: np.ndarray, landmarks_xy: Iterable[Iterable[float]], orientation_degrees_clockwise: int
) -> tuple[np.ndarray, np.ndarray]:
    """Apply explicit display orientation to pixels and landmark coordinates."""
    image = np.asarray(rgb)
    points = np.asarray(tuple(landmarks_xy), dtype=np.float64)
    if image.ndim != 3 or image.shape[2] != 3:
        raise AlignmentError("input_not_rgb")
    if orientation_degrees_clockwise not in VALID_ORIENTATIONS:
        raise AlignmentError("unsupported_orientation")
    if points.shape != (5, 2) or not np.isfinite(points).all():
        raise AlignmentError("invalid_landmarks")
    height, width = image.shape[:2]
    if orientation_degrees_clockwise == 0:
        return np.ascontiguousarray(image), points.copy()
    if orientation_degrees_clockwise == 90:
        transformed = np.column_stack((height - 1.0 - points[:, 1], points[:, 0]))
        return np.ascontiguousarray(np.rot90(image, k=-1)), transformed
    if orientation_degrees_clockwise == 180:
        transformed = np.column_stack((width - 1.0 - points[:, 0], height - 1.0 - points[:, 1]))
        return np.ascontiguousarray(np.rot90(image, k=2)), transformed
    transformed = np.column_stack((points[:, 1], width - 1.0 - points[:, 0]))
    return np.ascontiguousarray(np.rot90(image, k=1)), transformed


def canonical_template(output_size: int = OUTPUT_SIZE, crop_margin_fraction: float = 0.25) -> np.ndarray:
    if output_size <= 0 or not 0.0 <= crop_margin_fraction <= 1.0:
        raise AlignmentError("invalid_alignment_configuration")
    base = BASE_TEMPLATE_112 * (float(output_size) / 112.0)
    center = np.asarray([(output_size - 1.0) / 2.0, (output_size - 1.0) / 2.0])
    # Larger margins make the face smaller and preserve more surrounding context.
    return center + (base - center) / (1.0 + 2.0 * crop_margin_fraction)


def similarity_transform(source_xy: np.ndarray, target_xy: np.ndarray) -> np.ndarray:
    """Closed-form Umeyama similarity transform mapping source to target."""
    source = np.asarray(source_xy, dtype=np.float64)
    target = np.asarray(target_xy, dtype=np.float64)
    if source.shape != (5, 2) or target.shape != (5, 2) or not np.isfinite(source).all() or not np.isfinite(target).all():
        raise AlignmentError("invalid_landmarks")
    source_centered = source - source.mean(axis=0)
    target_centered = target - target.mean(axis=0)
    source_variance = float(np.sum(source_centered * source_centered) / len(source))
    if source_variance <= 1e-12 or np.linalg.matrix_rank(source_centered) < 2:
        raise AlignmentError("degenerate_landmarks")
    covariance = (target_centered.T @ source_centered) / len(source)
    u, singular, vt = np.linalg.svd(covariance)
    correction = np.eye(2)
    if np.linalg.det(u) * np.linalg.det(vt) < 0:
        correction[-1, -1] = -1.0
    rotation = u @ correction @ vt
    scale = float(np.sum(singular * np.diag(correction)) / source_variance)
    if not np.isfinite(scale) or scale <= 0:
        raise AlignmentError("invalid_similarity_scale")
    translation = target.mean(axis=0) - scale * (rotation @ source.mean(axis=0))
    return np.column_stack((scale * rotation, translation)).astype(np.float64)


def align_face(
    rgb: np.ndarray,
    landmarks_xy: Iterable[Iterable[float]],
    *,
    crop_margin_fraction: float = 0.25,
    orientation_degrees_clockwise: int = 0,
    output_size: int = OUTPUT_SIZE,
) -> tuple[np.ndarray, AlignmentAudit]:
    """Return an aligned, backbone-neutral RGB uint8 crop and complete audit."""
    oriented, points = oriented_rgb_and_landmarks(rgb, landmarks_xy, orientation_degrees_clockwise)
    if oriented.dtype != np.uint8:
        raise AlignmentError("input_dtype_must_be_uint8")
    matrix = similarity_transform(points, canonical_template(output_size, crop_margin_fraction))
    output = cv2.warpAffine(
        oriented,
        matrix,
        (output_size, output_size),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0),
    )
    output = np.ascontiguousarray(output, dtype=np.uint8)
    audit = AlignmentAudit(
        status="ok", output_size=output_size, color_space="RGB", dtype="uint8",
        value_range=(0, 255), orientation_degrees_clockwise=orientation_degrees_clockwise,
        crop_margin_fraction=float(crop_margin_fraction), interpolation="opencv_inter_linear",
        padding="constant_rgb_0", affine_source_to_output=tuple(tuple(float(x) for x in row) for row in matrix),
        output_sha256=hashlib.sha256(output.tobytes()).hexdigest(), backbone_normalization=None,
    )
    return output, audit

