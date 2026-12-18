"""Small NumPy-only quaternion helpers for retargeting."""

from __future__ import annotations

import numpy as np

EPSILON = 1e-8


def normalize_quaternion(value: np.ndarray) -> np.ndarray:
    value = np.asarray(value, dtype=np.float64)
    norm = np.linalg.norm(value, axis=-1, keepdims=True)
    identity = np.zeros_like(value)
    identity[..., 3] = 1.0
    return np.where(norm > EPSILON, value / np.maximum(norm, EPSILON), identity)


def axis_angle_to_quaternion(value: np.ndarray) -> np.ndarray:
    value = np.asarray(value, dtype=np.float64)
    angle = np.linalg.norm(value, axis=-1, keepdims=True)
    half = angle * 0.5
    scale = np.where(angle > EPSILON, np.sin(half) / np.maximum(angle, EPSILON), 0.5)
    quaternion = np.concatenate((value * scale, np.cos(half)), axis=-1)
    return normalize_quaternion(quaternion)


def quaternion_to_axis_angle(value: np.ndarray) -> np.ndarray:
    quaternion = normalize_quaternion(value)
    quaternion = np.where(quaternion[..., 3:4] < 0.0, -quaternion, quaternion)
    vector = quaternion[..., :3]
    sin_half = np.linalg.norm(vector, axis=-1, keepdims=True)
    angle = 2.0 * np.arctan2(sin_half, np.clip(quaternion[..., 3:4], -1.0, 1.0))
    scale = np.where(sin_half > EPSILON, angle / np.maximum(sin_half, EPSILON), 2.0)
    return vector * scale


def quaternion_multiply(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    left = np.asarray(left, dtype=np.float64)
    right = np.asarray(right, dtype=np.float64)
    lx, ly, lz, lw = np.moveaxis(left, -1, 0)
    rx, ry, rz, rw = np.moveaxis(right, -1, 0)
    result = np.stack(
        (
            lw * rx + lx * rw + ly * rz - lz * ry,
            lw * ry - lx * rz + ly * rw + lz * rx,
            lw * rz + lx * ry - ly * rx + lz * rw,
            lw * rw - lx * rx - ly * ry - lz * rz,
        ),
        axis=-1,
    )
    return normalize_quaternion(result)


def quaternion_conjugate(value: np.ndarray) -> np.ndarray:
    result = np.asarray(value, dtype=np.float64).copy()
    result[..., :3] *= -1.0
    return result


def rotate_vectors(rotation: np.ndarray, vectors: np.ndarray) -> np.ndarray:
    rotation = normalize_quaternion(rotation)
    vectors = np.asarray(vectors, dtype=np.float64)
    q_xyz = rotation[..., :3]
    q_w = rotation[..., 3:4]
    cross1 = np.cross(q_xyz, vectors)
    cross2 = np.cross(q_xyz, cross1 + q_w * vectors)
    return vectors + 2.0 * cross2


def conjugate_rotation(rotation: np.ndarray, basis: np.ndarray) -> np.ndarray:
    basis = normalize_quaternion(np.asarray(basis, dtype=np.float64))
    return quaternion_multiply(
        quaternion_multiply(basis, rotation), quaternion_conjugate(basis)
    )


def scale_rotation(rotation: np.ndarray, gain: float) -> np.ndarray:
    if abs(gain - 1.0) < EPSILON:
        return normalize_quaternion(rotation)
    return axis_angle_to_quaternion(quaternion_to_axis_angle(rotation) * gain)


def quaternion_slerp(left: np.ndarray, right: np.ndarray, alpha: float) -> np.ndarray:
    left = normalize_quaternion(left)
    right = normalize_quaternion(right)
    dot = float(np.dot(left, right))
    if dot < 0.0:
        right = -right
        dot = -dot
    dot = float(np.clip(dot, -1.0, 1.0))
    if dot > 0.9995:
        return normalize_quaternion(left + alpha * (right - left))
    theta = np.arccos(dot)
    sin_theta = np.sin(theta)
    return normalize_quaternion(
        np.sin((1.0 - alpha) * theta) / sin_theta * left
        + np.sin(alpha * theta) / sin_theta * right
    )


def angular_distance(left: np.ndarray, right: np.ndarray) -> float:
    left = normalize_quaternion(left)
    right = normalize_quaternion(right)
    dot = abs(float(np.dot(left, right)))
    return float(2.0 * np.arccos(np.clip(dot, -1.0, 1.0)))


def identity_quaternions(frame_count: int = 1) -> np.ndarray:
    result = np.zeros((frame_count, 4), dtype=np.float64)
    result[:, 3] = 1.0
    return result
