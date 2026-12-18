"""Training-only, clip-consistent forensic-safe RandAugment."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import random
from typing import Mapping, Sequence

import cv2
import numpy as np


OPERATION_SET = ("brightness", "contrast", "saturation", "gaussian_blur", "gaussian_noise", "jpeg_compression")


@dataclass(frozen=True)
class AugmentationOperation:
    name: str
    parameters: tuple[tuple[str, float | int], ...]

    def parameter_dict(self) -> dict: return dict(self.parameters)


@dataclass(frozen=True)
class AugmentationPlan:
    policy_name: str
    seed: int
    magnitude: int
    num_operations: int
    enabled: bool
    operations: tuple[AugmentationOperation, ...]

    def to_dict(self) -> dict: return asdict(self)

    def sha256(self) -> str:
        return hashlib.sha256(json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def sample_randaugment_plan(*, seed: int, magnitude: int = 5, num_operations: int = 2,
                            enabled: bool = True) -> AugmentationPlan:
    if not 0 <= magnitude <= 10: raise ValueError("magnitude_must_be_0_to_10")
    if not 0 <= num_operations <= len(OPERATION_SET): raise ValueError("invalid_num_operations")
    if not enabled:
        return AugmentationPlan("RandAugment", int(seed), int(magnitude), 0, False, ())
    rng = random.Random(int(seed)); names = rng.sample(OPERATION_SET, num_operations); strength = magnitude / 10.0
    operations = []
    for name in names:
        operation_seed = rng.randrange(0, 2**31)
        sign = -1 if rng.randrange(2) == 0 else 1
        if name == "brightness": params = {"factor": 1.0 + sign * 0.20 * strength}
        elif name == "contrast": params = {"factor": 1.0 + sign * 0.25 * strength}
        elif name == "saturation": params = {"factor": 1.0 + sign * 0.25 * strength}
        elif name == "gaussian_blur": params = {"sigma": 0.10 + 0.90 * strength}
        elif name == "gaussian_noise": params = {"standard_deviation_uint8": 4.0 * strength, "noise_seed": operation_seed}
        elif name == "jpeg_compression": params = {"quality": round(100 - 20 * strength)}
        else: raise AssertionError(name)
        operations.append(AugmentationOperation(name, tuple(sorted(params.items()))))
    return AugmentationPlan("RandAugment", int(seed), int(magnitude), int(num_operations), True, tuple(operations))


def _apply_operation(clip: np.ndarray, operation: AugmentationOperation) -> np.ndarray:
    params = operation.parameter_dict(); value = clip.astype(np.float32)
    if operation.name == "brightness":
        return np.clip(value * params["factor"], 0, 255).round().astype(np.uint8)
    if operation.name == "contrast":
        means = value.mean(axis=(1, 2), keepdims=True)
        return np.clip((value - means) * params["factor"] + means, 0, 255).round().astype(np.uint8)
    if operation.name == "saturation":
        gray = (0.2126 * value[..., 0] + 0.7152 * value[..., 1] + 0.0722 * value[..., 2])[..., None]
        return np.clip((value - gray) * params["factor"] + gray, 0, 255).round().astype(np.uint8)
    if operation.name == "gaussian_blur":
        return np.stack([cv2.GaussianBlur(frame, (3, 3), params["sigma"], borderType=cv2.BORDER_REFLECT_101) for frame in clip])
    if operation.name == "gaussian_noise":
        rng = np.random.default_rng(int(params["noise_seed"]))
        # One noise realization is reused at every time step: no synthetic flicker.
        noise = rng.normal(0.0, params["standard_deviation_uint8"], size=clip.shape[1:]).astype(np.float32)
        return np.clip(value + noise[None], 0, 255).round().astype(np.uint8)
    if operation.name == "jpeg_compression":
        encoded = []
        for frame in clip:
            bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
            ok, buffer = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, int(params["quality"])])
            if not ok: raise RuntimeError("jpeg_encode_failed")
            decoded_bgr = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
            if decoded_bgr is None: raise RuntimeError("jpeg_decode_failed")
            encoded.append(cv2.cvtColor(decoded_bgr, cv2.COLOR_BGR2RGB))
        return np.stack(encoded)
    raise ValueError(f"unknown_augmentation_operation:{operation.name}")


def apply_randaugment_plan(rgb_clip: np.ndarray, plan: AugmentationPlan) -> np.ndarray:
    clip = np.asarray(rgb_clip)
    if clip.shape[0] != 16 or clip.ndim != 4 or clip.shape[-1] != 3 or clip.dtype != np.uint8:
        raise ValueError("augmentation_requires_16_frame_rgb_uint8_clip")
    output = np.ascontiguousarray(clip.copy())
    if not plan.enabled:
        return output
    if plan.policy_name != "RandAugment" or len(plan.operations) != plan.num_operations:
        raise ValueError("invalid_randaugment_plan")
    for operation in plan.operations: output = _apply_operation(output, operation)
    return np.ascontiguousarray(output, dtype=np.uint8)


class TrainingRandAugment:
    """The constructor deliberately has no label input and rejects non-training use."""

    def __init__(self, *, partition: str, magnitude: int = 5, num_operations: int = 2,
                 enabled: bool = True) -> None:
        if partition != "train": raise ValueError("randaugment_is_training_only")
        self.partition = partition; self.magnitude = magnitude
        self.num_operations = num_operations; self.enabled = enabled

    def apply(self, rgb_clip: np.ndarray, *, seed: int) -> tuple[np.ndarray, AugmentationPlan]:
        plan = sample_randaugment_plan(seed=seed, magnitude=self.magnitude,
                                      num_operations=self.num_operations, enabled=self.enabled)
        return apply_randaugment_plan(rgb_clip, plan), plan
