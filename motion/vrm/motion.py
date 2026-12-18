"""Input adapters for MIBURI SMPL-X motion arrays and files."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class SmplxMotion:
    poses: np.ndarray
    expressions: np.ndarray
    translations: np.ndarray
    frame_rate: float = 25.0
    warnings: tuple[str, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        poses = np.asarray(self.poses, dtype=np.float64)
        expressions = np.asarray(self.expressions, dtype=np.float64)
        translations = np.asarray(self.translations, dtype=np.float64)
        if poses.ndim == 2 and poses.shape[1] == 165:
            poses = poses.reshape(-1, 55, 3)
        if poses.ndim != 3 or poses.shape[1:] != (55, 3):
            raise ValueError(f"poses must have shape (T, 55, 3) or (T, 165), got {poses.shape}")
        frame_count = poses.shape[0]
        if expressions.shape != (frame_count, 100):
            raise ValueError(
                f"expressions must have shape ({frame_count}, 100), got {expressions.shape}"
            )
        if translations.shape != (frame_count, 3):
            raise ValueError(
                f"translations must have shape ({frame_count}, 3), got {translations.shape}"
            )
        if frame_count == 0:
            raise ValueError("motion must contain at least one frame")
        if not np.isfinite(poses).all():
            raise ValueError("poses contain NaN or infinity")
        if not np.isfinite(expressions).all():
            raise ValueError("expressions contain NaN or infinity")
        if not np.isfinite(translations).all():
            raise ValueError("translations contain NaN or infinity")
        if not np.isfinite(self.frame_rate) or self.frame_rate <= 0:
            raise ValueError("frame_rate must be finite and positive")
        object.__setattr__(self, "poses", poses)
        object.__setattr__(self, "expressions", expressions)
        object.__setattr__(self, "translations", translations)

    @property
    def frame_count(self) -> int:
        return int(self.poses.shape[0])

    @classmethod
    def from_miburi_frames(
        cls, frames: np.ndarray, frame_rate: float = 25.0
    ) -> "SmplxMotion":
        frames = np.asarray(frames, dtype=np.float64)
        if frames.ndim != 2 or frames.shape[1] != 268:
            raise ValueError(
                "MIBURI decoded frames must have shape (T, 268): 165 pose + "
                f"100 expression + 3 translation, got {frames.shape}"
            )
        return cls(
            poses=frames[:, :165],
            expressions=frames[:, 165:265],
            translations=frames[:, 265:268],
            frame_rate=frame_rate,
        )

    @classmethod
    def from_npz(
        cls,
        path: str | Path,
        frame_rate: float = 25.0,
        respect_npz_frame_rate: bool = False,
    ) -> "SmplxMotion":
        path = Path(path)
        warnings: list[str] = []
        with np.load(path, allow_pickle=False) as data:
            poses = _load_poses(data)
            frame_count = poses.shape[0]
            expressions = _first_array(data, ("expressions", "expression"))
            if expressions is None:
                expressions = np.zeros((frame_count, 100), dtype=np.float64)
                warnings.append("input has no expression array; inserted zeros")
            translations = _first_array(data, ("trans", "transl", "translations"))
            if translations is None:
                translations = np.zeros((frame_count, 3), dtype=np.float64)
                warnings.append("input has no translation array; inserted zeros")
            metadata_rate = _read_frame_rate(data)
            if metadata_rate is not None:
                if respect_npz_frame_rate:
                    frame_rate = metadata_rate
                elif abs(metadata_rate - frame_rate) > 1e-6:
                    warnings.append(
                        f"ignored NPZ frame rate {metadata_rate:g}; using {frame_rate:g} FPS. "
                        "MIBURI writes Blender-compatible 30 FPS metadata for 25 FPS motion"
                    )
        return cls(poses, expressions, translations, frame_rate, tuple(warnings))


def _load_poses(data: np.lib.npyio.NpzFile) -> np.ndarray:
    if "poses" in data.files:
        poses = np.asarray(data["poses"], dtype=np.float64)
        if poses.ndim == 2 and poses.shape[1] == 165:
            return poses.reshape(-1, 55, 3)
        if poses.ndim == 3 and poses.shape[1:] == (55, 3):
            return poses
        raise ValueError(f"NPZ poses has unsupported shape {poses.shape}")

    global_orient = _required_array(data, "global_orient")
    frame_count = global_orient.shape[0]
    poses = np.zeros((frame_count, 55, 3), dtype=np.float64)
    poses[:, 0] = global_orient.reshape(frame_count, 3)
    poses[:, 1:22] = _required_array(data, "body_pose").reshape(frame_count, 21, 3)
    poses[:, 22] = _optional_pose(data, "jaw_pose", frame_count)
    poses[:, 23] = _optional_pose(data, "leye_pose", frame_count)
    poses[:, 24] = _optional_pose(data, "reye_pose", frame_count)
    poses[:, 25:40] = _required_array(data, "left_hand_pose").reshape(
        frame_count, 15, 3
    )
    poses[:, 40:55] = _required_array(data, "right_hand_pose").reshape(
        frame_count, 15, 3
    )
    return poses


def _required_array(data: np.lib.npyio.NpzFile, name: str) -> np.ndarray:
    if name not in data.files:
        raise ValueError(f"NPZ is missing required pose field {name!r}")
    return np.asarray(data[name], dtype=np.float64)


def _optional_pose(
    data: np.lib.npyio.NpzFile, name: str, frame_count: int
) -> np.ndarray:
    if name not in data.files:
        return np.zeros((frame_count, 3), dtype=np.float64)
    return np.asarray(data[name], dtype=np.float64).reshape(frame_count, 3)


def _first_array(
    data: np.lib.npyio.NpzFile, names: tuple[str, ...]
) -> np.ndarray | None:
    for name in names:
        if name in data.files:
            return np.asarray(data[name], dtype=np.float64)
    return None


def _read_frame_rate(data: np.lib.npyio.NpzFile) -> float | None:
    for name in ("mocap_frame_rate", "frame_rate", "fps"):
        if name not in data.files:
            continue
        value = np.asarray(data[name]).reshape(-1)
        if value.size:
            rate = float(value[0])
            if np.isfinite(rate) and rate > 0:
                return rate
    return None
