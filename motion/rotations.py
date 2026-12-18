"""Canonical motion adapters; shared production SMPL-X -> VRM retargeter."""
from __future__ import annotations

from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation, Slerp



def first(data, names, default=None):
    return next((np.asarray(data[n]) for n in names if n in data), default)


def sixd_to_rotvec(value):
    value = np.asarray(value).reshape(-1, 6)
    a = value[:, :3]
    a /= np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-10)
    b = value[:, 3:] - (a * value[:, 3:]).sum(-1, keepdims=True) * a
    b /= np.maximum(np.linalg.norm(b, axis=-1, keepdims=True), 1e-10)
    matrix = np.stack([a, b, np.cross(a, b)], axis=1)
    if np.any(np.abs(np.linalg.det(matrix) - 1) > 1e-4):
        raise ValueError('Degenerate rotation-6D input')
    return Rotation.from_matrix(matrix).as_rotvec()


def load_motion(path, fps=None):
    path = Path(path)
    raw = np.load(path, allow_pickle=False)
    if isinstance(raw, np.ndarray):
        data = {'poses': raw}
    else:
        data = {n: raw[n] for n in raw.files}
        raw.close()
    rate = float(fps or np.asarray(first(data, ['mocap_frame_rate', 'frame_rate', 'fps'], 30)).reshape(-1)[0])
    poses = first(data, ['poses', 'pose', 'motion'])
    if poses is not None:
        poses = np.asarray(poses, dtype=np.float64)
        if poses.ndim == 3 and poses.shape[0] == 1 and poses.shape[-1] in [156, 165, 268, 330]:
            poses = poses[0]
        n = len(poses)
        if poses.shape == (n, 268):
            data.setdefault('expressions', poses[:, 165:265])
            data.setdefault('trans', poses[:, 265:268])
            poses = poses[:, :165]
        if poses.shape in [(n, 330), (n, 55, 6)]:
            poses = sixd_to_rotvec(poses.copy()).reshape(n, 55, 3)
        else:
            poses = poses.reshape(n, -1, 3)
        if poses.shape[1] == 52:
            expanded = np.zeros((n, 55, 3))
            expanded[:, :22] = poses[:, :22]
            expanded[:, 25:] = poses[:, 22:]
            poses = expanded
        if poses.shape != (n, 55, 3):
            raise ValueError(f'Unsupported motion shape {poses.shape}; expected SMPL-H52/SMPL-X55 or rotation6D55')
    else:
        body = first(data, ['body_pose', 'smplh:body_pose', 'smplx:body_pose'])
        if body is None:
            raise ValueError('No supported pose fields; convert positions/BVH explicitly instead of guessing joint order')
        n = len(body)
        poses = np.zeros((n, 55, 3))
        poses[:, 1:22] = body.reshape(n, 21, 3)
        for names, region in [(['global_orient', 'smplh:global_orient'], slice(0, 1)),
                              (['left_hand_pose', 'smplh:left_hand_pose'], slice(25, 40)),
                              (['right_hand_pose', 'smplh:right_hand_pose'], slice(40, 55)),
                              (['jaw_pose'], slice(22, 23))]:
            x = first(data, names)
            if x is not None:
                poses[:, region] = x.reshape(n, -1, 3)
    trans = np.asarray(first(data, ['trans', 'transl', 'translation', 'translations', 'smplh:translation'], np.zeros((n, 3))), dtype=float).reshape(n, 3)
    expression = np.asarray(first(data, ['expressions', 'expression'], np.zeros((n, 100))), dtype=float).reshape(n, -1)
    if expression.shape[1] < 100:
        expression = np.pad(expression, ((0, 0), (0, 100 - expression.shape[1])))
    expression = expression[:, :100]
    if rate <= 0 or n < 2 or not all(np.isfinite(x).all() for x in [poses, trans, expression]):
        raise ValueError('Invalid motion length, rate or nonfinite values')
    return {'poses': poses, 'trans': trans, 'expressions': expression, 'fps': rate}


def resample(motion, fps=30, duration=None):
    old_fps = motion['fps']
    n = len(motion['poses'])
    duration = n / old_fps if duration is None else duration
    if n / old_fps + 1e-6 < duration:
        raise ValueError(f'Incomplete motion: {n / old_fps:.3f}s, expected {duration:.3f}s; refusing to stretch')
    old = np.arange(n) / old_fps
    new = np.minimum(np.arange(round(duration * fps)) / fps, old[-1])
    poses = np.stack([Slerp(old, Rotation.from_rotvec(motion['poses'][:, j]))(new).as_rotvec() for j in range(55)], axis=1)
    interpolate = lambda a: np.stack([np.interp(new, old, a[:, j]) for j in range(a.shape[1])], -1)
    return {'poses': poses, 'trans': interpolate(motion['trans']), 'expressions': interpolate(motion['expressions']), 'fps': float(fps)}


def save_motion(path, motion):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    p = motion['poses'].reshape(-1, 55, 3)
    np.savez_compressed(path, poses=p.reshape(-1, 165).astype(np.float32),
                        body_pose=p[:, 1:22].reshape(-1, 63).astype(np.float32),
                        global_orient=p[:, 0].astype(np.float32),
                        left_hand_pose=p[:, 25:40].reshape(-1, 45).astype(np.float32),
                        right_hand_pose=p[:, 40:55].reshape(-1, 45).astype(np.float32),
                        trans=motion['trans'].astype(np.float32), expressions=motion['expressions'].astype(np.float32),
                        mocap_frame_rate=np.asarray(motion['fps']))


def retarget(motion, avatar, profile_path=None):
    """Return VRM playback tracks for the caller's own asset."""
    from .vrm.converter import SmplxVrmConverter
    from .vrm.motion import SmplxMotion
    from .vrm.profile import RetargetProfile
    from .vrm.vrm_inspect import inspect_vrm
    capabilities = inspect_vrm(avatar)
    profile = RetargetProfile.from_json(profile_path, capabilities) if profile_path else RetargetProfile().with_capabilities(capabilities)
    source = SmplxMotion(motion['poses'], motion['expressions'], motion['trans'], motion['fps'])
    return SmplxVrmConverter(profile, 'caseg').convert(source).to_external_playback(source_label='Case-G')


def pose_from_frame(frame):
    result = {}
    for part in [frame.get('body'), *frame.get('hands', {}).values()]:
        if part:
            values = np.asarray(part['values']).reshape(-1, 4)
            result.update(zip(part['jointOrder'], values.tolist()))
    return result


def write_back(motion, playback, displayed):
    """Write only the displayed upper-body rotation differences onto a copy."""
    base = {**motion, 'poses': motion['poses'].copy()}
    frames = playback['bodyFrames']
    fps = base['fps']
    if not frames or len(frames) != len(base['poses']):
        raise ValueError('Playback and input must use the same timeline')
    if len(displayed) < 2:
        raise ValueError('No displayed-pose evidence')
    times = np.array([f['t_ms'] / 1000 for f in displayed])
    if np.any(np.diff(times) < 0): raise ValueError("Unordered timestamps")
    unique = np.r_[True, np.diff(times) > 1e-8]
    times = times[unique]
    displayed = [r for r, keep in zip(displayed, unique) if keep]
    if len(times)<2 or not np.isfinite(times).all() or times[-1] < len(frames)/fps - 0.2:
        raise ValueError('Incomplete displayed timeline; refusing to fill a truncated recording')
    grid = np.clip(np.arange(len(frames)) / fps, times[0], times[-1])
    basis = Rotation.from_quat([0, 1, 0, 0])
    # Only channels that production DiP/procedural overlays can change. All
    # other source DOFs retain the actual Miburi output, including fingers.
    mapping = {'spine': 3, 'chest': 6, 'upperChest': 9, 'neck': 12, 'head': 15, 'leftShoulder': 13, 'rightShoulder': 14,
               'leftUpperArm': 16, 'rightUpperArm': 17, 'leftLowerArm': 18, 'rightLowerArm': 19,
               'leftHand': 20, 'rightHand': 21}
    for name, index in mapping.items():
        if any(name not in f['bones'] for f in displayed):
            continue
        # Reconstruct the control delta at capture timestamps, then interpolate
        # only the delta. Interpolating the entire displayed pose would wrongly
        # low-pass the unchanged base motion when rendering is slower than 30Hz.
        indices = np.clip(np.floor(times * fps + .5).astype(int), 0, len(frames) - 1)
        baseline_samples = Rotation.from_quat([pose_from_frame(frames[i])[name] for i in indices])
        final_samples = Rotation.from_quat([r['bones'][name] for r in displayed])
        delta = Slerp(times, baseline_samples.inv() * final_samples)(grid)
        source = Rotation.from_rotvec(base['poses'][:, index])
        base['poses'][:, index] = (source * basis.inv() * delta * basis).as_rotvec()
    return base


def gesturelsm_motion(decoded, mean, std, frames):
    """Restore 6D body parts with the model statistics, leaving jaw and eyes neutral."""
    mean, std = np.asarray(mean).reshape(-1), np.asarray(std).reshape(-1)
    joints = {'upper': [3, 6, 9, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21],
              'hands': list(range(25, 55)), 'lower': [0, 1, 2, 4, 5, 7, 8, 10, 11]}
    rotations = np.zeros((frames, 55, 3), dtype=float)
    for part, indices in joints.items():
        dimensions = np.array([j * 6 + k for j in indices for k in range(6)])
        value = decoded[part][:frames, :len(dimensions)]
        value = value * std[dimensions] + mean[dimensions]
        rotations[:, indices] = sixd_to_rotvec(value.copy()).reshape(frames, len(indices), 3)
    return dict(poses=rotations, trans=np.zeros((frames, 3)),
                expressions=np.zeros((frames, 100)), fps=30.0)


def fixed_render_pose(playback, at_ms):
    """Sample the shared base. Apply these local rotations at a fixed origin with neutral expressions."""
    frames = playback["bodyFrames"]
    index = int(np.floor(at_ms * playback["frameRate"] / 1000 + .5))
    bones = pose_from_frame(frames[min(max(0, index), len(frames) - 1)])
    for name in ("hips", "leftUpperLeg", "leftLowerLeg", "leftFoot", "leftToes",
                 "rightUpperLeg", "rightLowerLeg", "rightFoot", "rightToes"):
        bones[name] = [0, 0, 0, 1]
    return bones
