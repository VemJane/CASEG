"""Face-channel projection and optional paired-data calibration."""

from __future__ import annotations

from typing import Iterable

import numpy as np

from .constants import ARKIT_FACE_CHANNELS
from .math3d import quaternion_to_axis_angle
from .profile import ExpressionRule, RetargetProfile


def project_face_frames(
    expressions: np.ndarray,
    jaw_rotation: np.ndarray,
    left_eye_rotation: np.ndarray,
    right_eye_rotation: np.ndarray,
    profile: RetargetProfile,
) -> tuple[list[dict[str, float]], np.ndarray, list[str]]:
    expressions = np.asarray(expressions, dtype=np.float64)
    coefficients: list[dict[str, float]] = [dict() for _ in range(expressions.shape[0])]
    warnings: list[str] = []

    for target, rule in profile.expression_map.items():
        values = expressions @ np.asarray(rule.weights) + rule.bias
        values = np.clip(values, rule.minimum, rule.maximum)
        for frame, value in zip(coefficients, values):
            frame[target] = float(value)
        if target not in ARKIT_FACE_CHANNELS:
            warnings.append(
                f"expression target {target!r} is not consumed by the ARKit mapper"
            )

    jaw_vectors = quaternion_to_axis_angle(jaw_rotation)
    jaw_axis = np.asarray(profile.jaw_open_axis, dtype=np.float64)
    jaw_axis /= np.linalg.norm(jaw_axis)
    mouth_open = np.clip(
        (jaw_vectors @ jaw_axis) / profile.jaw_open_radians, 0.0, 1.0
    )
    _append_eye_channels(
        coefficients,
        quaternion_to_axis_angle(left_eye_rotation),
        "Left",
        profile,
    )
    _append_eye_channels(
        coefficients,
        quaternion_to_axis_angle(right_eye_rotation),
        "Right",
        profile,
    )
    return coefficients, mouth_open, warnings


def _append_eye_channels(
    frames: list[dict[str, float]],
    rotation_vectors: np.ndarray,
    side: str,
    profile: RetargetProfile,
) -> None:
    pitch = rotation_vectors[:, 0] * profile.eye_pitch_sign
    yaw = rotation_vectors[:, 1] * profile.eye_yaw_sign
    scale = profile.eye_range_radians
    for frame, one_pitch, one_yaw in zip(frames, pitch, yaw):
        frame[f"eyeLookUp{side}"] = float(np.clip(one_pitch / scale, 0.0, 1.0))
        frame[f"eyeLookDown{side}"] = float(np.clip(-one_pitch / scale, 0.0, 1.0))
        # Positive yaw is treated as outward for the left eye and inward for the right.
        outward = one_yaw if side == "Left" else -one_yaw
        frame[f"eyeLookOut{side}"] = float(np.clip(outward / scale, 0.0, 1.0))
        frame[f"eyeLookIn{side}"] = float(np.clip(-outward / scale, 0.0, 1.0))


def fit_expression_rules(
    smplx_expressions: np.ndarray,
    target_coefficients: np.ndarray,
    target_names: Iterable[str],
    ridge: float = 1e-3,
) -> dict[str, ExpressionRule]:
    """Fit a 100D SMPL-X-expression to named face-channel linear map."""
    source = np.asarray(smplx_expressions, dtype=np.float64)
    target = np.asarray(target_coefficients, dtype=np.float64)
    names = tuple(str(name) for name in target_names)
    if source.ndim != 2 or source.shape[1] != 100:
        raise ValueError("smplx_expressions must have shape (T, 100)")
    if target.shape != (source.shape[0], len(names)):
        raise ValueError(
            f"target_coefficients must have shape ({source.shape[0]}, {len(names)})"
        )
    if source.shape[0] < 2:
        raise ValueError("face calibration needs at least two paired frames")
    if not np.isfinite(source).all() or not np.isfinite(target).all():
        raise ValueError("face calibration arrays must be finite")
    if ridge < 0 or not np.isfinite(ridge):
        raise ValueError("ridge must be finite and non-negative")

    design = np.concatenate((source, np.ones((source.shape[0], 1))), axis=1)
    regularizer = np.eye(design.shape[1]) * ridge
    regularizer[-1, -1] = 0.0
    solution = np.linalg.solve(design.T @ design + regularizer, design.T @ target)
    return {
        name: ExpressionRule(
            weights=tuple(float(item) for item in solution[:-1, index]),
            bias=float(solution[-1, index]),
        )
        for index, name in enumerate(names)
    }
