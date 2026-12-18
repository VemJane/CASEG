"""Stateful SMPL-X to VRM retargeter."""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import Any

import numpy as np

from .constants import (
    BODY_CHAINS,
    HAND_CHAINS,
    SMPLX_EXPRESSION_NAMES,
    SMPLX_INDEX,
    SMPLX_JOINT_NAMES,
    VRM_REQUIRED_BONES,
)
from .face import project_face_frames
from .math3d import (
    angular_distance,
    axis_angle_to_quaternion,
    conjugate_rotation,
    identity_quaternions,
    normalize_quaternion,
    quaternion_multiply,
    quaternion_slerp,
    rotate_vectors,
    scale_rotation,
)
from .motion import SmplxMotion
from .profile import RetargetProfile


@dataclass(frozen=True)
class ConversionResult:
    sequence_id: str
    frame_rate: float
    body_frames: list[dict[str, Any]]
    face_frames: list[dict[str, Any]]
    diagnostics: dict[str, Any]

    @property
    def duration_ms(self) -> float:
        if not self.body_frames:
            return 0.0
        return float(self.body_frames[-1]["atMs"] + 1000.0 / self.frame_rate)

    def to_external_playback(
        self,
        *,
        playback_mode: str = "hold",
        face_mode: str = "exclusive",
        source_label: str = "MIBURI SMPL-X to VRM",
    ) -> dict[str, Any]:
        if playback_mode not in {"hold", "loop", "mirror"}:
            raise ValueError("playback_mode must be hold, loop, or mirror")
        if face_mode not in {"overlay", "exclusive"}:
            raise ValueError("face_mode must be overlay or exclusive")
        return {
            "sequenceId": self.sequence_id,
            "durationMs": self.duration_ms,
            "frameRate": self.frame_rate,
            "bodyFrames": self.body_frames,
            "faceFrames": self.face_frames,
            "faceMode": face_mode,
            "playbackMode": playback_mode,
            "sourceLabel": source_label,
        }

class SmplxVrmConverter:
    """Convert complete clips or successive real-time MIBURI chunks.

    Session state keeps the root origin, frame index and temporal smoothing
    continuous across chunks. Call ``reset`` when a new utterance starts.
    """

    def __init__(
        self,
        profile: RetargetProfile | None = None,
        sequence_id: str | None = None,
    ) -> None:
        self.profile = profile or RetargetProfile()
        self.sequence_id = sequence_id or f"miburi-{uuid.uuid4().hex[:12]}"
        self._next_frame_index = 0
        self._root_origin: np.ndarray | None = None
        self._previous_rotations: dict[str, np.ndarray] = {}
        self._previous_translation: np.ndarray | None = None

    def reset(self, sequence_id: str | None = None) -> None:
        self.sequence_id = sequence_id or f"miburi-{uuid.uuid4().hex[:12]}"
        self._next_frame_index = 0
        self._root_origin = None
        self._previous_rotations.clear()
        self._previous_translation = None

    def convert(self, motion: SmplxMotion) -> ConversionResult:
        # Keep the source-space rotations for face projection.  Face channels
        # are scalar semantic outputs, so applying the body coordinate basis
        # before extracting jaw/eye signs would silently invert mouth and gaze
        # controls when the SMPL-X -> VRM basis is mirrored.
        source_rotations = axis_angle_to_quaternion(motion.poses)
        return self.convert_quaternions(
            source_rotations,
            motion.expressions,
            motion.translations,
            frame_rate=motion.frame_rate,
            warnings=motion.warnings,
        )

    def convert_quaternions(
        self,
        source_rotations: np.ndarray,
        expressions: np.ndarray,
        translations: np.ndarray,
        *,
        frame_rate: float = 25.0,
        warnings: tuple[str, ...] = (),
    ) -> ConversionResult:
        """Retarget SMPL-X-semantic local quaternions without an axis-angle clip.

        This is the shared entry point used by both the legacy ``(T, 268)``
        adapter and the direct Gesture Codec adapter. Quaternion layout is
        ``[x, y, z, w]`` and joint order is ``SMPLX_JOINT_NAMES``.
        """
        source_rotations, expressions, translations = _validate_quaternion_motion(
            source_rotations, expressions, translations, frame_rate
        )
        frame_count = int(source_rotations.shape[0])
        target_rotations = conjugate_rotation(
            source_rotations,
            np.asarray(self.profile.basis_quaternion, dtype=np.float64),
        )

        root_rotation = self._prepare_root_rotation(target_rotations[:, 0], frame_rate)
        body_tracks, hand_tracks, mapping = self._retarget_tracks(
            target_rotations, frame_rate
        )
        root_positions = self._prepare_root_positions(translations)

        jaw = source_rotations[:, SMPLX_INDEX["jaw"]]
        left_eye = source_rotations[:, SMPLX_INDEX["left_eye_smplhf"]]
        right_eye = source_rotations[:, SMPLX_INDEX["right_eye_smplhf"]]
        face_coefficients, mouth_open, face_warnings = project_face_frames(
            expressions, jaw, left_eye, right_eye, self.profile
        )

        body_order = list(body_tracks)
        left_hand_order = [name for name in hand_tracks if name.startswith("left")]
        right_hand_order = [name for name in hand_tracks if name.startswith("right")]
        metadata = _metadata(
            frame_rate, body_order, left_hand_order, right_hand_order
        )
        degraded = bool(mapping["omittedSourceJoints"] or mapping["collapsedMappings"])
        calibrated = bool(
            self.profile.joint_basis_offsets or self.profile.expression_map
        )
        body_frames: list[dict[str, Any]] = []
        external_face_frames: list[dict[str, Any]] = []

        for local_index in range(frame_count):
            frame_index = self._next_frame_index + local_index
            at_ms = frame_index * 1000.0 / frame_rate
            body = {
                "jointOrder": body_order,
                "representation": "quaternion",
                "values": _flatten_tracks(body_tracks, body_order, local_index),
            }
            hands: dict[str, Any] = {}
            if left_hand_order:
                hands["left"] = {
                    "jointOrder": left_hand_order,
                    "representation": "quaternion",
                    "values": _flatten_tracks(
                        hand_tracks, left_hand_order, local_index
                    ),
                }
            if right_hand_order:
                hands["right"] = {
                    "jointOrder": right_hand_order,
                    "representation": "quaternion",
                    "values": _flatten_tracks(
                        hand_tracks, right_hand_order, local_index
                    ),
                }
            frame: dict[str, Any] = {
                "apiVersion": 1,
                "atMs": at_ms,
                "frameIndex": frame_index,
                "metadata": metadata,
                "modalityMask": {
                    "root": True,
                    "body": bool(body_order),
                    "hands": bool(hands),
                    "face": True,
                    "contact": False,
                },
                "root": {
                    "position": root_positions[local_index].tolist(),
                    "rotation": root_rotation[local_index].tolist(),
                },
                "body": body,
                "face": {
                    "coefficientNames": list(SMPLX_EXPRESSION_NAMES),
                    "coefficients": expressions[local_index].tolist(),
                },
                "quality": {
                    "calibrated": calibrated,
                    "lowConfidence": degraded or not bool(self.profile.expression_map),
                },
            }
            if hands:
                frame["hands"] = hands
            body_frames.append(frame)
            external_face_frames.append(
                {
                    "atMs": at_ms,
                    "coefficients": face_coefficients[local_index],
                    "mouthOpen": float(mouth_open[local_index]),
                }
            )

        diagnostics = self._build_diagnostics(
            frame_count,
            frame_rate,
            warnings,
            body_tracks,
            hand_tracks,
            root_positions,
            mapping,
            face_warnings,
        )
        self._next_frame_index += frame_count
        return ConversionResult(
            self.sequence_id,
            frame_rate,
            body_frames,
            external_face_frames,
            diagnostics,
        )

    def convert_miburi_frames(
        self, frames: np.ndarray, frame_rate: float = 25.0
    ) -> ConversionResult:
        return self.convert(SmplxMotion.from_miburi_frames(frames, frame_rate))

    def _prepare_root_rotation(
        self, rotations: np.ndarray, frame_rate: float
    ) -> np.ndarray:
        result = np.stack(
            [scale_rotation(item, self.profile.root_rotation_gain) for item in rotations]
        )
        return self._filter_track("__root__", result, frame_rate)

    def _prepare_root_positions(self, translations: np.ndarray) -> np.ndarray:
        result = rotate_vectors(
            np.asarray(self.profile.basis_quaternion, dtype=np.float64),
            translations,
        ) * self.profile.translation_scale
        if self.profile.root_origin == "first-frame":
            if self._root_origin is None:
                self._root_origin = result[0].copy()
            result = result - self._root_origin
        alpha = self.profile.translation_smoothing_alpha
        filtered = np.empty_like(result)
        previous = self._previous_translation
        for index, value in enumerate(result):
            if previous is None or alpha >= 1.0:
                current = value
            else:
                current = previous + alpha * (value - previous)
            filtered[index] = current
            previous = current
        self._previous_translation = filtered[-1].copy()
        return filtered

    def _retarget_tracks(
        self, source: np.ndarray, frame_rate: float
    ) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, Any]]:
        body: dict[str, np.ndarray] = {}
        hands: dict[str, np.ndarray] = {}
        contributors: dict[str, list[str]] = {}
        omitted: list[str] = []

        if "hips" in self.profile.available_bones:
            body["hips"] = identity_quaternions(source.shape[0])
            contributors["hips"] = ["pelvis(root)"]

        for chain_name, chain in BODY_CHAINS.items():
            gain = (
                self.profile.face_rotation_gain
                if chain_name in {"jaw", "left_eye", "right_eye"}
                else self.profile.rotation_gain
            )
            emitted, used, missing = self._collapse_chain(source, chain, gain)
            body.update(emitted)
            contributors.update(used)
            omitted.extend(missing)

        for chain in HAND_CHAINS.values():
            emitted, used, missing = self._collapse_chain(
                source, chain, self.profile.hand_rotation_gain
            )
            hands.update(emitted)
            contributors.update(used)
            omitted.extend(missing)

        for target, track in list(body.items()) + list(hands.items()):
            target_gain = self.profile.joint_rotation_gains.get(target, 1.0)
            if abs(target_gain - 1.0) > 1e-8:
                track = np.stack([scale_rotation(item, target_gain) for item in track])
            offset = self.profile.joint_basis_offsets.get(target)
            if offset is not None:
                track = conjugate_rotation(track, np.asarray(offset, dtype=np.float64))
            filtered = self._filter_track(target, track, frame_rate)
            if target in body:
                body[target] = filtered
            else:
                hands[target] = filtered

        collapsed = {
            target: sources
            for target, sources in contributors.items()
            if len(sources) > 1
        }
        return body, hands, {
            "targetContributors": contributors,
            "collapsedMappings": collapsed,
            "omittedSourceJoints": sorted(set(omitted)),
        }

    def _collapse_chain(
        self,
        source: np.ndarray,
        chain: tuple[tuple[str, str], ...],
        gain: float,
    ) -> tuple[dict[str, np.ndarray], dict[str, list[str]], list[str]]:
        frame_count = source.shape[0]
        accumulator = identity_quaternions(frame_count)
        pending: list[str] = []
        emitted: dict[str, np.ndarray] = {}
        contributors: dict[str, list[str]] = {}
        last_target: str | None = None

        for source_name, target_name in chain:
            rotation = source[:, SMPLX_INDEX[source_name]]
            if abs(gain - 1.0) > 1e-8:
                rotation = np.stack([scale_rotation(item, gain) for item in rotation])
            accumulator = quaternion_multiply(accumulator, rotation)
            pending.append(source_name)
            if target_name not in self.profile.available_bones:
                continue
            emitted[target_name] = accumulator
            contributors[target_name] = pending.copy()
            last_target = target_name
            accumulator = identity_quaternions(frame_count)
            pending.clear()

        if pending and last_target is not None:
            emitted[last_target] = quaternion_multiply(
                emitted[last_target], accumulator
            )
            contributors[last_target].extend(pending)
            pending.clear()
        return emitted, contributors, pending

    def _filter_track(
        self, name: str, values: np.ndarray, frame_rate: float
    ) -> np.ndarray:
        alpha = self.profile.smoothing_alpha
        max_speed = self.profile.max_angular_speed_rad_s
        output = np.empty_like(values)
        previous = self._previous_rotations.get(name)
        for index, value in enumerate(values):
            current = normalize_quaternion(value)
            if previous is not None and alpha < 1.0:
                current = quaternion_slerp(previous, current, alpha)
            if previous is not None and max_speed is not None:
                distance = angular_distance(previous, current)
                limit = max_speed / frame_rate
                if distance > limit:
                    current = quaternion_slerp(previous, current, limit / distance)
            output[index] = current
            previous = current
        self._previous_rotations[name] = output[-1].copy()
        return output

    def _build_diagnostics(
        self,
        frame_count: int,
        frame_rate: float,
        input_warnings: tuple[str, ...],
        body: dict[str, np.ndarray],
        hands: dict[str, np.ndarray],
        root_positions: np.ndarray,
        mapping: dict[str, Any],
        face_warnings: list[str],
    ) -> dict[str, Any]:
        tracks = {**body, **hands}
        mapped_sources = {
            source.replace("(root)", "")
            for values in mapping["targetContributors"].values()
            for source in values
        }
        mapped_sources.add("pelvis")
        max_speed = _max_track_speed(tracks, frame_rate)
        root_speed = _max_root_speed(root_positions, frame_rate)
        quaternion_error = max(
            (
                float(np.max(np.abs(np.linalg.norm(track, axis=1) - 1.0)))
                for track in tracks.values()
            ),
            default=0.0,
        )
        warnings = list(input_warnings)
        warnings.extend(face_warnings)
        missing_required = sorted(VRM_REQUIRED_BONES - self.profile.available_bones)
        if missing_required:
            warnings.append(
                "target VRM is missing required humanoid bones: "
                + ", ".join(missing_required)
            )
        if not self.profile.expression_map:
            warnings.append(
                "SMPL-X 100D expressions are preserved as raw coefficients, but no "
                "semantic expression map is calibrated; jaw and eye pose are still projected"
            )
        if max_speed > 20.0:
            warnings.append(
                f"output angular speed peaks at {max_speed:.2f} rad/s; inspect for pose spikes"
            )
        return {
            "profile": self.profile.name,
            "sequenceId": self.sequence_id,
            "input": {
                "frameCount": frame_count,
                "frameRate": frame_rate,
                "poseDimensions": 165,
                "expressionDimensions": 100,
                "translationDimensions": 3,
            },
            "target": {
                "availableBoneCount": len(self.profile.available_bones),
                "outputBodyBoneCount": len(body),
                "outputHandBoneCount": len(hands),
                "availableExpressions": sorted(self.profile.available_expressions),
            },
            "mapping": {
                **mapping,
                "mappedSourceJointCount": len(mapped_sources),
                "sourceJointCount": len(SMPLX_JOINT_NAMES),
                "sourceCoverage": len(mapped_sources) / len(SMPLX_JOINT_NAMES),
                "lossy": bool(
                    mapping["collapsedMappings"] or mapping["omittedSourceJoints"]
                ),
            },
            "face": {
                "rawCoefficientCount": 100,
                "calibratedChannels": sorted(self.profile.expression_map),
                "jawPoseProjected": True,
                "eyePoseProjected": True,
            },
            "numeric": {
                "maxOutputAngularSpeedRadS": max_speed,
                "maxRootSpeedMetersS": root_speed,
                "maxQuaternionNormError": quaternion_error,
                "finite": True,
            },
            "warnings": warnings,
        }


def _metadata(
    frame_rate: float,
    body_order: list[str],
    left_hand_order: list[str],
    right_hand_order: list[str],
) -> dict[str, Any]:
    return {
        "coordinate": {
            "bodyModel": "smplx-compatible",
            "coordinateFrame": "avatar-local-y-up",
            "handedness": "right",
            "rootOrigin": "pelvis",
            "rotationRepresentation": "quaternion",
            "translationUnit": "meter",
            "upAxis": "y",
        },
        "frameRate": frame_rate,
        "jointOrder": {
            "body": body_order,
            "face": list(SMPLX_EXPRESSION_NAMES),
            "leftHand": left_hand_order,
            "rightHand": right_hand_order,
        },
    }


def _validate_quaternion_motion(
    source_rotations: np.ndarray,
    expressions: np.ndarray,
    translations: np.ndarray,
    frame_rate: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rotations = np.asarray(source_rotations, dtype=np.float64)
    expressions = np.asarray(expressions, dtype=np.float64)
    translations = np.asarray(translations, dtype=np.float64)
    if rotations.ndim != 3 or rotations.shape[1:] != (55, 4):
        raise ValueError(
            "source_rotations must have shape (T, 55, 4) in [x, y, z, w] "
            f"layout, got {rotations.shape}"
        )
    frame_count = rotations.shape[0]
    if frame_count == 0:
        raise ValueError("motion must contain at least one frame")
    if expressions.shape != (frame_count, 100):
        raise ValueError(
            f"expressions must have shape ({frame_count}, 100), got {expressions.shape}"
        )
    if translations.shape != (frame_count, 3):
        raise ValueError(
            f"translations must have shape ({frame_count}, 3), got {translations.shape}"
        )
    if not np.isfinite(rotations).all():
        raise ValueError("source_rotations contain NaN or infinity")
    if not np.isfinite(expressions).all():
        raise ValueError("expressions contain NaN or infinity")
    if not np.isfinite(translations).all():
        raise ValueError("translations contain NaN or infinity")
    if not np.isfinite(frame_rate) or frame_rate <= 0:
        raise ValueError("frame_rate must be finite and positive")
    return normalize_quaternion(rotations), expressions, translations


def _flatten_tracks(
    tracks: dict[str, np.ndarray], order: list[str], frame_index: int
) -> list[float]:
    return [
        float(component)
        for name in order
        for component in tracks[name][frame_index]
    ]


def _max_track_speed(tracks: dict[str, np.ndarray], frame_rate: float) -> float:
    maximum = 0.0
    for track in tracks.values():
        for left, right in zip(track, track[1:]):
            maximum = max(maximum, angular_distance(left, right) * frame_rate)
    return float(maximum)


def _max_root_speed(positions: np.ndarray, frame_rate: float) -> float:
    if len(positions) < 2:
        return 0.0
    return float(np.max(np.linalg.norm(np.diff(positions, axis=0), axis=1)) * frame_rate)
