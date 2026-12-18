"""Direct Gesture Codec output to VRM mapping.

This adapter intentionally stays separate from the legacy ``(T, 268)``
MIBURI/SMPL-X adapter. It consumes the three continuous tensors returned by
``GestureMimiCodec.decode`` and preserves only the SMPL-X joint semantics
needed to address the target VRM bones; no full axis-angle clip is assembled.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import torch

from .constants import SMPLX_JOINT_NAMES
from .converter import ConversionResult, SmplxVrmConverter
from .profile import RetargetProfile


class GestureCodecVrmMapper:
    """Map upper/lower/face Gesture Codec outputs directly to VRM frames.

    The mapper is stateful: root translation integration, output frame indices,
    and retarget smoothing continue across successive ``convert`` calls. Create
    one mapper per stream and call ``reset`` when a conversation starts over.
    """

    def __init__(
        self,
        profile: RetargetProfile | None = None,
        sequence_id: str | None = None,
        *,
        motion_masks: Sequence[Any] | None = None,
        frame_rate: float = 25.0,
        initial_position: Sequence[float] = (0.0, 1.3, 0.0),
    ) -> None:
        if not np.isfinite(frame_rate) or frame_rate <= 0:
            raise ValueError("frame_rate must be finite and positive")
        initial = np.asarray(initial_position, dtype=np.float64)
        if initial.shape != (3,) or not np.isfinite(initial).all():
            raise ValueError("initial_position must contain three finite values")

        masks = motion_masks if motion_masks is not None else _default_motion_masks()
        if len(masks) != 3:
            raise ValueError("motion_masks must contain upper, lower and face masks")
        self._joint_indices = tuple(_joint_indices(mask) for mask in masks)
        used = [index for group in self._joint_indices for index in group]
        if len(used) != len(set(used)):
            raise ValueError("upper, lower and face motion masks must not overlap")

        self.frame_rate = float(frame_rate)
        self._initial_position = initial.copy()
        self._position = initial.copy()
        self.converter = SmplxVrmConverter(profile, sequence_id)

    @property
    def sequence_id(self) -> str:
        return self.converter.sequence_id

    @property
    def current_position(self) -> np.ndarray:
        return self._position.copy()

    def reset(
        self,
        sequence_id: str | None = None,
        *,
        initial_position: Sequence[float] | None = None,
    ) -> None:
        if initial_position is None:
            initial = self._initial_position
        else:
            initial = np.asarray(initial_position, dtype=np.float64)
            if initial.shape != (3,) or not np.isfinite(initial).all():
                raise ValueError("initial_position must contain three finite values")
        self._position = initial.copy()
        self.converter.reset(sequence_id)

    def convert(
        self,
        upper_motion: Any,
        lower_translation_motion: Any,
        face_expression_motion: Any,
    ) -> ConversionResult:
        """Convert one decoded chunk from the three MIBURI gesture codecs.

        Inputs may be NumPy arrays or torch tensors with shape ``(1, T, F)``
        (the native codec shape) or ``(T, F)``. Only one avatar stream is
        accepted by each mapper instance.
        """
        upper = _single_stream(upper_motion, "upper_motion")
        lower = _single_stream(lower_translation_motion, "lower_translation_motion")
        face = _single_stream(face_expression_motion, "face_expression_motion")
        frame_count = upper.shape[0]
        if lower.shape[0] != frame_count or face.shape[0] != frame_count:
            raise ValueError(
                "upper, lower and face codec chunks must have equal frame counts"
            )
        if frame_count == 0:
            raise ValueError("codec chunks must contain at least one frame")

        upper_indices, lower_indices, face_indices = self._joint_indices
        _expect_width(upper, len(upper_indices) * 6, "upper_motion")
        lower_motion_width = len(lower_indices) * 6
        lower_required_width = lower_motion_width + 3
        _expect_min_width(lower, lower_required_width, "lower_translation_motion")
        _expect_width(face, len(face_indices) * 6 + 100, "face_expression_motion")

        source_rotations = np.zeros(
            (frame_count, len(SMPLX_JOINT_NAMES), 4), dtype=np.float64
        )
        source_rotations[..., 3] = 1.0
        source_rotations[:, upper_indices] = _six_dimensional_to_quaternion(
            upper[:, : len(upper_indices) * 6], len(upper_indices)
        )
        source_rotations[:, lower_indices] = _six_dimensional_to_quaternion(
            lower[:, : len(lower_indices) * 6], len(lower_indices)
        )
        source_rotations[:, face_indices] = _six_dimensional_to_quaternion(
            face[:, : len(face_indices) * 6], len(face_indices)
        )

        # Released lower codecs use 61 channels:
        # 9 joints * 6D rotation + XYZ root velocity + four foot contacts.
        velocity = lower[:, lower_motion_width:lower_required_width]
        auxiliary_width = lower.shape[1] - lower_required_width
        warnings: tuple[str, ...] = ()
        if auxiliary_width == 4:
            warnings = (
                "ignored 4 lower-codec foot-contact channels; "
                "the VRM stream has no contact modality",
            )
        elif auxiliary_width:
            warnings = (
                f"ignored {auxiliary_width} unrecognized lower-codec "
                "auxiliary channels",
            )
        translations, next_position = _integrate_mixed_difference(
            velocity, 1.0 / self.frame_rate, self._position
        )
        expressions = face[:, len(face_indices) * 6 :]
        result = self.converter.convert_quaternions(
            source_rotations,
            expressions,
            translations,
            frame_rate=self.frame_rate,
            warnings=warnings,
        )
        self._position = next_position
        return result


def _default_motion_masks() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    # Imported lazily so importing the bridge itself does not pull in the
    # training/inference utility module unless the default MIBURI layout is used.
    from miburi.utils.motion_utils import get_smplx_bodypart_masks

    upper = get_smplx_bodypart_masks("upper") + get_smplx_bodypart_masks("hands")
    lower = get_smplx_bodypart_masks("lower")
    face = get_smplx_bodypart_masks("face")
    return upper, lower, face


def _joint_indices(mask: Any) -> tuple[int, ...]:
    values = _as_numpy(mask).reshape(-1)
    expected = len(SMPLX_JOINT_NAMES) * 3
    if values.shape != (expected,):
        raise ValueError(f"each motion mask must contain {expected} values")
    selected = values.reshape(len(SMPLX_JOINT_NAMES), 3) != 0
    partial = np.flatnonzero(np.any(selected, axis=1) != np.all(selected, axis=1))
    if partial.size:
        names = ", ".join(SMPLX_JOINT_NAMES[index] for index in partial)
        raise ValueError(
            f"motion masks must select complete XYZ joints; partial: {names}"
        )
    return tuple(int(index) for index in np.flatnonzero(np.all(selected, axis=1)))


def _single_stream(value: Any, name: str) -> np.ndarray:
    array = _as_numpy(value)
    if array.ndim == 3:
        if array.shape[0] != 1:
            raise ValueError(f"{name} must contain exactly one avatar stream")
        array = array[0]
    if array.ndim != 2:
        raise ValueError(
            f"{name} must have shape (1, T, F) or (T, F), got {array.shape}"
        )
    if not np.isfinite(array).all():
        raise ValueError(f"{name} contains NaN or infinity")
    return np.asarray(array, dtype=np.float64)


def _as_numpy(value: Any) -> np.ndarray:
    if isinstance(value, torch.Tensor):
        return value.detach().to(device="cpu", dtype=torch.float32).numpy()
    return np.asarray(value)


def _expect_width(array: np.ndarray, expected: int, name: str) -> None:
    if array.shape[1] != expected:
        raise ValueError(f"{name} must have {expected} features, got {array.shape[1]}")


def _expect_min_width(array: np.ndarray, minimum: int, name: str) -> None:
    if array.shape[1] < minimum:
        raise ValueError(
            f"{name} must have at least {minimum} features, got {array.shape[1]}"
        )


def _six_dimensional_to_quaternion(values: np.ndarray, joint_count: int) -> np.ndarray:
    from miburi.utils import rotation_conversions as rc
    tensor = torch.from_numpy(values).reshape(values.shape[0], joint_count, 6)
    matrices = rc.rotation_6d_to_matrix(tensor)
    # MIBURI's helper returns scalar-first [w, x, y, z]; VRM uses xyzw.
    scalar_first = rc.matrix_to_quaternion(matrices).numpy()
    return np.concatenate((scalar_first[..., 1:], scalar_first[..., :1]), axis=-1)


def _integrate_mixed_difference(
    velocity: np.ndarray, dt: float, initial_position: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Match MIBURI's velocity2position_mixeddiff without a torch round-trip."""
    frame_count = velocity.shape[0]
    positions = np.zeros_like(velocity, dtype=np.float64)
    positions[0] = initial_position
    if frame_count > 1:
        positions[1] = positions[0] + velocity[0] * dt
        for index in range(1, frame_count - 1):
            positions[index + 1] = positions[index - 1] + velocity[index] * (2.0 * dt)
    final_position = positions[-1] + velocity[-1] * dt
    return positions, final_position


__all__ = ["GestureCodecVrmMapper"]


@torch.inference_mode()
def decode_step(codes, gen, codecs, lower_mask, device, *, lock_root_translation=False):
    """Decode one aligned Mimi step with a caller-supplied streaming GestureLM."""
    if tuple(codes.shape)!=(1,8,1):raise ValueError(f'Expected aligned [1,8,1] IDs, got {codes.shape}')
    # FLM-only PAD/EMPTY IDs are not Mimi entries. Keep their timestamp,
    # using MIBURI's established null audio embedding (-1).
    audio=torch.where((codes>=0)&(codes<2048),codes,-1).to(device)
    condition=torch.cat([torch.full((1,1,1),3,dtype=torch.long,device=device),audio],dim=1)
    tokens=gen.step(condition,ca_query_padding_mask=lower_mask)
    n0,n1=[codec.num_codebooks for codec in codecs[:2]]
    upper=codecs[0].decode(tokens[:,:n0])
    lower=codecs[1].decode(tokens[:,n0:n0+n1])
    face=codecs[2].decode(tokens[:,n0+n1:])
    if lock_root_translation:
        lower = lower.clone()
        lower[:, :, 54:57] = 0
    return upper, lower, face
