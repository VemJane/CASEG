"""Retarget profile and expression calibration configuration."""

from __future__ import annotations

import json
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np

from .constants import VRM_FULL_BONES
from .vrm_inspect import VrmCapabilities


# Quaternion layout is [x, y, z, w].  This is the coordinate conversion used
# for VRM humanoid rotations.
DEFAULT_SMPLX_TO_VRM_BASIS: tuple[float, float, float, float] = (
    0.0,
    1.0,
    0.0,
    0.0,
)


@dataclass(frozen=True)
class ExpressionRule:
    weights: tuple[float, ...]
    bias: float = 0.0
    minimum: float = 0.0
    maximum: float = 1.0

    def __post_init__(self) -> None:
        if len(self.weights) != 100:
            raise ValueError("an expression rule must contain exactly 100 weights")
        if not np.isfinite(self.weights).all() or not np.isfinite(self.bias):
            raise ValueError("expression rule values must be finite")
        if self.minimum >= self.maximum:
            raise ValueError("expression rule minimum must be below maximum")

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "ExpressionRule":
        if "weights" in value:
            weights = tuple(float(item) for item in value["weights"])
        else:
            dense = [0.0] * 100
            indices = value.get("indices", [])
            sparse_weights = value.get("sparseWeights", value.get("values", []))
            if len(indices) != len(sparse_weights):
                raise ValueError("expression rule indices and sparse weights differ")
            for index, weight in zip(indices, sparse_weights):
                index = int(index)
                if not 0 <= index < 100:
                    raise ValueError(f"expression index is outside [0, 99]: {index}")
                dense[index] = float(weight)
            weights = tuple(dense)
        return cls(
            weights=weights,
            bias=float(value.get("bias", 0.0)),
            minimum=float(value.get("minimum", 0.0)),
            maximum=float(value.get("maximum", 1.0)),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "weights": list(self.weights),
            "bias": self.bias,
            "minimum": self.minimum,
            "maximum": self.maximum,
        }


@dataclass(frozen=True)
class RetargetProfile:
    name: str = "smplx-vrm-balanced-v1"
    available_bones: frozenset[str] = VRM_FULL_BONES
    available_expressions: frozenset[str] = frozenset()
    # SMPL-X uses +X for the character's left and +Z for the rear-facing
    # direction, while VRM humanoid space uses the mirrored
    # lateral/depth basis.  A 180-degree Y rotation maps the two spaces:
    #   (+X, +Y, +Z)_SMPL-X -> (-X, +Y, -Z)_VRM
    # Keeping this in the default profile is important: the realtime server
    # can be launched without an explicit JSON profile.
    basis_quaternion: tuple[float, float, float, float] = DEFAULT_SMPLX_TO_VRM_BASIS
    translation_scale: float = 1.0
    root_origin: str = "first-frame"
    rotation_gain: float = 1.0
    hand_rotation_gain: float = 1.0
    face_rotation_gain: float = 1.0
    root_rotation_gain: float = 1.0
    joint_rotation_gains: dict[str, float] = field(default_factory=dict)
    joint_basis_offsets: dict[str, tuple[float, float, float, float]] = field(
        default_factory=dict
    )
    smoothing_alpha: float = 1.0
    translation_smoothing_alpha: float = 1.0
    max_angular_speed_rad_s: float | None = None
    expression_map: dict[str, ExpressionRule] = field(default_factory=dict)
    jaw_open_radians: float = 0.45
    jaw_open_axis: tuple[float, float, float] = (1.0, 0.0, 0.0)
    eye_range_radians: float = 0.35
    eye_pitch_sign: float = -1.0
    eye_yaw_sign: float = 1.0

    def __post_init__(self) -> None:
        if self.root_origin not in {"first-frame", "absolute"}:
            raise ValueError("root_origin must be 'first-frame' or 'absolute'")
        if not np.isfinite(self.translation_scale) or self.translation_scale <= 0:
            raise ValueError("translation_scale must be finite and positive")
        for label, value in (
            ("smoothing_alpha", self.smoothing_alpha),
            ("translation_smoothing_alpha", self.translation_smoothing_alpha),
        ):
            if not 0.0 < value <= 1.0:
                raise ValueError(f"{label} must be in (0, 1]")
        for label, value in (
            ("rotation_gain", self.rotation_gain),
            ("hand_rotation_gain", self.hand_rotation_gain),
            ("face_rotation_gain", self.face_rotation_gain),
            ("root_rotation_gain", self.root_rotation_gain),
            ("jaw_open_radians", self.jaw_open_radians),
            ("eye_range_radians", self.eye_range_radians),
        ):
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f"{label} must be finite and positive")
        if self.max_angular_speed_rad_s is not None and (
            not np.isfinite(self.max_angular_speed_rad_s)
            or self.max_angular_speed_rad_s <= 0
        ):
            raise ValueError("max_angular_speed_rad_s must be positive or null")
        basis = np.asarray(self.basis_quaternion, dtype=np.float64)
        if basis.shape != (4,) or np.linalg.norm(basis) <= 1e-8:
            raise ValueError("basis_quaternion must be a non-zero quaternion")
        jaw_axis = np.asarray(self.jaw_open_axis, dtype=np.float64)
        if jaw_axis.shape != (3,) or np.linalg.norm(jaw_axis) <= 1e-8:
            raise ValueError("jaw_open_axis must be a non-zero 3D direction")
        for name, quaternion in self.joint_basis_offsets.items():
            item = np.asarray(quaternion, dtype=np.float64)
            if item.shape != (4,) or np.linalg.norm(item) <= 1e-8:
                raise ValueError(f"joint offset for {name} is not a non-zero quaternion")

    @classmethod
    def from_json(
        cls,
        path: str | Path,
        capabilities: VrmCapabilities | None = None,
    ) -> "RetargetProfile":
        value = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(value, dict):
            raise ValueError("retarget profile JSON root must be an object")
        return cls.from_dict(value, capabilities)

    @classmethod
    def from_dict(
        cls,
        value: dict[str, Any],
        capabilities: VrmCapabilities | None = None,
    ) -> "RetargetProfile":
        smoothing = value.get("smoothing", {})
        face = value.get("face", {})
        rotations = value.get("rotations", {})
        expressions = face.get("expressionMap", value.get("expressionMap", {}))
        bones = (
            capabilities.bones
            if capabilities is not None
            else frozenset(value.get("availableBones", VRM_FULL_BONES))
        )
        available_expressions = (
            capabilities.expressions
            if capabilities is not None
            else frozenset(value.get("availableExpressions", []))
        )
        return cls(
            name=str(value.get("name", "smplx-vrm-balanced-v1")),
            available_bones=frozenset(str(item) for item in bones),
            available_expressions=frozenset(
                str(item) for item in available_expressions
            ),
            basis_quaternion=tuple(
                float(item)
                for item in value.get("basisQuaternion", DEFAULT_SMPLX_TO_VRM_BASIS)
            ),
            translation_scale=float(value.get("translationScale", 1.0)),
            root_origin=str(value.get("rootOrigin", "first-frame")),
            rotation_gain=float(rotations.get("bodyGain", 1.0)),
            hand_rotation_gain=float(rotations.get("handGain", 1.0)),
            face_rotation_gain=float(rotations.get("faceGain", 1.0)),
            root_rotation_gain=float(rotations.get("rootGain", 1.0)),
            joint_rotation_gains={
                str(name): float(gain)
                for name, gain in rotations.get("jointGains", {}).items()
            },
            joint_basis_offsets={
                str(name): tuple(float(item) for item in quaternion)
                for name, quaternion in rotations.get("jointBasisOffsets", {}).items()
            },
            smoothing_alpha=float(smoothing.get("rotationAlpha", 1.0)),
            translation_smoothing_alpha=float(
                smoothing.get("translationAlpha", 1.0)
            ),
            max_angular_speed_rad_s=(
                None
                if smoothing.get("maxAngularSpeedRadS") is None
                else float(smoothing["maxAngularSpeedRadS"])
            ),
            expression_map={
                str(name): ExpressionRule.from_dict(rule)
                for name, rule in expressions.items()
            },
            jaw_open_radians=float(face.get("jawOpenRadians", 0.45)),
            jaw_open_axis=tuple(
                float(item) for item in face.get("jawOpenAxis", (1.0, 0.0, 0.0))
            ),
            eye_range_radians=float(face.get("eyeRangeRadians", 0.35)),
            eye_pitch_sign=float(face.get("eyePitchSign", -1.0)),
            eye_yaw_sign=float(face.get("eyeYawSign", 1.0)),
        )

    def with_capabilities(self, capabilities: VrmCapabilities) -> "RetargetProfile":
        return replace(
            self,
            available_bones=capabilities.bones,
            available_expressions=capabilities.expressions,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "availableBones": sorted(self.available_bones),
            "availableExpressions": sorted(self.available_expressions),
            "basisQuaternion": list(self.basis_quaternion),
            "translationScale": self.translation_scale,
            "rootOrigin": self.root_origin,
            "rotations": {
                "bodyGain": self.rotation_gain,
                "handGain": self.hand_rotation_gain,
                "faceGain": self.face_rotation_gain,
                "rootGain": self.root_rotation_gain,
                "jointGains": self.joint_rotation_gains,
                "jointBasisOffsets": {
                    name: list(value)
                    for name, value in self.joint_basis_offsets.items()
                },
            },
            "smoothing": {
                "rotationAlpha": self.smoothing_alpha,
                "translationAlpha": self.translation_smoothing_alpha,
                "maxAngularSpeedRadS": self.max_angular_speed_rad_s,
            },
            "face": {
                "jawOpenRadians": self.jaw_open_radians,
                "jawOpenAxis": list(self.jaw_open_axis),
                "eyeRangeRadians": self.eye_range_radians,
                "eyePitchSign": self.eye_pitch_sign,
                "eyeYawSign": self.eye_yaw_sign,
                "expressionMap": {
                    name: rule.to_dict()
                    for name, rule in self.expression_map.items()
                },
            },
        }
