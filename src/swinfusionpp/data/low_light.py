"""Clip-level, equation-locked low-light handling."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class LowLightDecision:
    enabled: bool
    applied: bool
    clip_luminance_mean: float
    trigger: float | None
    exponent: float
    reason: str


def clip_luminance_mean(frames: list[np.ndarray]) -> float:
    if not frames:
        raise ValueError("clip must contain frames")
    stacked = np.stack(frames).astype(np.float32) / 255.0
    if stacked.ndim != 4 or stacked.shape[-1] != 3:
        raise ValueError("frames must be RGB HxWx3")
    luminance = 0.2126 * stacked[..., 0] + 0.7152 * stacked[..., 1] + 0.0722 * stacked[..., 2]
    return float(luminance.mean())


def apply_clip_level_gamma(
    frames: list[np.ndarray],
    *,
    enabled: bool,
    luminance_trigger: float | None = None,
) -> tuple[list[np.ndarray], LowLightDecision]:
    luminance = clip_luminance_mean(frames)
    if not enabled:
        return [frame.copy() for frame in frames], LowLightDecision(
            enabled=False, applied=False, clip_luminance_mean=luminance,
            trigger=None, exponent=0.5, reason="gamma_disabled_by_D-08",
        )
    if luminance_trigger is None or not 0.0 <= luminance_trigger <= 1.0:
        raise ValueError("enabled gamma requires luminance_trigger in [0,1]")
    applied = luminance < luminance_trigger
    if applied:
        transformed = [
            np.clip(np.sqrt(frame.astype(np.float32) / 255.0) * 255.0, 0, 255).round().astype(np.uint8)
            for frame in frames
        ]
    else:
        transformed = [frame.copy() for frame in frames]
    return transformed, LowLightDecision(
        enabled=True, applied=applied, clip_luminance_mean=luminance,
        trigger=luminance_trigger, exponent=0.5,
        reason="clip_luminance_below_trigger" if applied else "clip_luminance_not_below_trigger",
    )
