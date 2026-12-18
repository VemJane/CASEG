"""Recover approximate SMPL-X local rotations from decoded ConvoFusion XYZ in metres."""
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation

DEFAULT_FPS = 25.0
EPSILON = 1e-8
HEAD_CENTRE_FRACTION = 0.6
# dataset.py:160 reorders BEAT [3,0,1,2,4,...], then :528 drops duplicate hands.
# Names below apply after that reorder and after 67 -> 63 joint selection.
SOURCE_NAMES = (
    "Spine", "HeadEnd", "Neck1", "LeftShoulder", "Spine1",
    "LeftArm", "LeftForeArm", "LeftHand", "LeftHandMid",
    "RightArm", "RightForeArm", "RightHand", "RightHandMid",
    "LeftUpLeg", "LeftLeg", "LeftFoot", "LeftToeBase", "LeftToeBaseEnd",
    "RightUpLeg", "RightLeg", "RightFoot", "RightToeBase", "RightToeBaseEnd",
) + tuple(side + "Hand" + finger + str(k)
          for side in ("Left", "Right")
          for finger in ("Thumb", "Index", "Middle", "Ring", "Pinky")
          for k in range(1, 5))
SOURCE_CHAINS = (
    (0, 4, 3, 2, 1), (0, 13, 14, 15, 16, 17), (0, 18, 19, 20, 21, 22),
    (3, 5, 6, 7), (3, 9, 10, 11),
) + tuple((wrist, *range(start + 4*k, start + 4*k + 4))
          for wrist, start in ((7, 23), (11, 43)) for k in range(5))
# Source block -> SMPL-X finger root. SMPL-X hand order is index,middle,pinky,ring,thumb.
FINGERS = (
    (23, 37), (27, 25), (31, 28), (35, 34), (39, 31),
    (43, 52), (47, 40), (51, 43), (55, 49), (59, 46),
)
# Verified against installed official smplx/vertex_ids.py, dictionary "smplx".
TIP_VERTICES = {
    37: 5361, 25: 4933, 28: 5058, 34: 5169, 31: 5286,
    52: 8079, 40: 7669, 43: 7794, 49: 7905, 46: 8022,
}
BODY_SOURCE = {1: 13, 2: 18, 3: 0, 4: 14, 5: 19, 6: 4,
               7: 15, 8: 20, 9: 3, 10: 16, 11: 21, 12: 2,
               16: 5, 17: 9, 18: 6, 19: 10, 20: 7, 21: 11}
BODY_CHILD = {1: 4, 2: 5, 3: 6, 4: 7, 5: 8, 6: 9,
              7: 10, 8: 11, 9: 12, 12: 15, 13: 16, 14: 17,
              16: 18, 17: 19, 18: 20, 19: 21}
SMPLX_PARENTS = np.array(
    [-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14,
     16, 17, 18, 19, 15, 15, 15, 20, 25, 26, 20, 28, 29, 20, 31,
     32, 20, 34, 35, 20, 37, 38, 21, 40, 41, 21, 43, 44, 21, 46,
     47, 21, 49, 50, 21, 52, 53], dtype=int)


def load_rest(model):
    model = Path(model)
    if not model.is_absolute():
        raise ValueError("SMPL-X model path must be absolute")
    with np.load(model, allow_pickle=False) as data:
        rest = np.asarray(data["J_regressor"] @ data["v_template"], float)[:55]
        vertices = np.asarray(data["v_template"], float)
        parents = np.asarray(data["kintree_table"][0], dtype=np.int64)[:55]
    parents[0] = -1
    if rest.shape != (55, 3) or not np.array_equal(parents, SMPLX_PARENTS):
        raise ValueError("Expected the configured neutral SMPL-X55 skeleton")
    tips = {root: vertices[vertex].copy() for root, vertex in TIP_VERTICES.items()}
    return rest, parents, tips


def unit(vector):
    length = float(np.linalg.norm(vector))
    return vector / length if length > EPSILON else None


def frame(primary, secondary):
    x = unit(primary)
    if x is None:
        return None
    y = unit(secondary - x * np.dot(x, secondary))
    if y is None:
        return None
    return np.stack([x, y, np.cross(x, y)], axis=1)


def swing(first, second):
    """Same shortest-direction rotation used by the existing HumanML -> VRM code."""
    first, second = unit(first), unit(second)
    if first is None or second is None:
        return Rotation.identity()
    dot = float(np.clip(first @ second, -1, 1))
    if dot < -0.999999:
        axis = unit(np.cross(first, [1, 0, 0] if abs(first[0]) < .8 else [0, 1, 0]))
        return Rotation.from_rotvec(axis * np.pi)
    q = np.r_[np.cross(first, second), 1 + dot]
    return Rotation.from_quat(q / np.linalg.norm(q))


def fit_orientation(rest_primary, target_primary, rest_secondary, target_secondary,
                    previous, ambiguous_secondary=False):
    """Fit a bone direction plus an anatomical plane; transport twist if degenerate."""
    if unit(target_primary) is None:
        return previous, True
    old = frame(rest_primary, rest_secondary)
    new = frame(target_primary, target_secondary)
    if old is None or new is None:
        return swing(previous.apply(rest_primary), target_primary) * previous, True
    if ambiguous_secondary:
        # An almost straight elbow/knee has an unoriented bend plane: do not
        # introduce a 180-degree axial flip when it crosses numerical zero.
        transported = swing(previous.apply(rest_primary), target_primary) * previous
        candidate = new @ old.T
        alternate = new @ np.diag([1, -1, -1]) @ old.T
        distance = (Rotation.from_matrix([candidate, alternate]) * transported.inv()).magnitude()
        return Rotation.from_matrix([candidate, alternate][int(np.argmin(distance))]), False
    return Rotation.from_matrix(new @ old.T), False


def target_positions(points, rest):
    """Observed body/finger centres plus explicit virtual pelvis/collars/head centre."""
    targets = np.empty((55, 3), float)
    for joint, source in BODY_SOURCE.items():
        targets[joint] = points[source]
    hip_mid = (points[13] + points[18]) / 2
    rest_hip_mid = (rest[1] + rest[2]) / 2
    hip_frame = frame(points[4] - hip_mid, points[13] - points[18])
    rest_hip_frame = frame(rest[6] - rest_hip_mid, rest[1] - rest[2])
    hip_basis = hip_frame @ rest_hip_frame.T if hip_frame is not None else np.eye(3)
    hip_scale = np.linalg.norm(points[13] - points[18]) / max(
        np.linalg.norm(rest[1] - rest[2]), EPSILON)
    targets[0] = hip_mid + hip_basis @ (rest[0] - rest_hip_mid) * hip_scale

    body_frame = frame(points[2] - points[0], points[5] - points[9])
    rest_body_frame = frame(rest[12] - rest[3], rest[16] - rest[17])
    body_basis = body_frame @ rest_body_frame.T if body_frame is not None else hip_basis
    body_scale = np.linalg.norm(points[5] - points[9]) / max(
        np.linalg.norm(rest[16] - rest[17]), EPSILON)
    # Anchor each virtual collar to its observed shoulder, not BVH Spine3.
    # The source shoulder branch is higher than SMPL-X spine3; adding the
    # SMPL collar height there folds the collar down and pulls the arms inward.
    for joint, shoulder, source in ((13, 16, 5), (14, 17, 9)):
        targets[joint] = points[source] + body_basis @ (rest[joint] - rest[shoulder]) * body_scale
    targets[15] = points[2] + HEAD_CENTRE_FRACTION * (points[1] - points[2])
    for joint in (22, 23, 24):
        targets[joint] = targets[15] + body_basis @ (rest[joint] - rest[15]) * body_scale
    for source, root in FINGERS:
        targets[root:root+3] = points[source:source+3]
    return targets


def unwrap_rotvecs(matrices):
    """Equivalent axis-angle representatives nearest the preceding frame."""
    values = Rotation.from_matrix(matrices.reshape(-1, 3, 3)).as_rotvec().reshape(
        len(matrices), 55, 3)
    for t in range(1, len(values)):
        for joint in range(55):
            vector = values[t, joint]
            angle = np.linalg.norm(vector)
            if angle > EPSILON:
                axis = vector / angle
                choices = vector + np.arange(-2, 3)[:, None] * (2*np.pi*axis)
            else:
                old = values[t-1, joint]
                axis = unit(old)
                choices = np.zeros((1, 3)) if axis is None else np.arange(-2, 3)[:, None] * 2*np.pi*axis
            values[t, joint] = choices[np.argmin(np.linalg.norm(
                choices - values[t-1, joint], axis=1))]
    return values


def forward_kinematics(rotations, rest, parents=SMPLX_PARENTS):
    count = len(rotations)
    world = np.zeros((count, 55, 3, 3), float)
    xyz = np.zeros((count, 55, 3), float)
    for joint, parent in enumerate(parents):
        if parent < 0:
            world[:, joint] = rotations[:, joint]
        else:
            world[:, joint] = world[:, parent] @ rotations[:, joint]
            xyz[:, joint] = xyz[:, parent] + np.einsum(
                "tij,j->ti", world[:, parent], rest[joint] - rest[parent])
    return xyz, world


def convert_xyz(xyz, rest, parents=SMPLX_PARENTS, tips=None, fps=DEFAULT_FPS):
    """Return canonical arrays and diagnostics; no smoothing or model inference."""
    xyz = np.asarray(xyz, float)
    if xyz.ndim == 2 and xyz.shape[1] == 189:
        xyz = xyz.reshape(-1, 63, 3)
    if xyz.ndim != 3 or xyz.shape[1:] != (63, 3) or len(xyz) < 1:
        raise ValueError("Expected decoded global XYZ with shape (T,63,3) or (T,189)")
    if not np.isfinite(xyz).all() or not np.isfinite(fps) or fps <= 0:
        raise ValueError("Motion and fps must be finite, fps > 0")
    if np.median(np.linalg.norm(xyz[:, 6] - xyz[:, 5], axis=1)) < 1e-5:
        raise ValueError("Collapsed shoulder/elbow geometry; verify decoded XYZ input")
    rest = np.asarray(rest, float)
    if rest.shape != (55, 3) or not np.isfinite(rest).all():
        raise ValueError("Expected finite neutral SMPL-X55 rest joints")
    tips = tips or {root: rest[root+2] + (rest[root+2]-rest[root+1])*.7
                    for _, root in FINGERS}
    if not np.array_equal(parents, SMPLX_PARENTS):
        raise ValueError("SMPL-X parent order mismatch")
    local = np.tile(np.eye(3), (len(xyz), 55, 1, 1))
    previous = [Rotation.identity() for _ in range(55)]
    failures = np.zeros(55, int)
    direction_errors = []
    targets_all = []
    across_rest = rest[16] - rest[17]

    for t, points in enumerate(xyz):
        targets = target_positions(points, rest)
        targets_all.append(targets)
        across = points[5] - points[9]
        body_up = points[2] - points[0]
        torso_normal = np.cross(body_up, across)
        rest_torso_normal = np.cross(rest[12]-rest[3], across_rest)
        world = [Rotation.identity() for _ in range(55)]
        # Each arm has one oriented bend plane.  Choosing its sign separately
        # for upper/lower arm can preserve joint positions but twist the elbow
        # by 180 degrees and collapse the skinned mesh.
        arm_planes = {}
        # Root is fixed; jaw and eyes are neutral. Independent head orientation
        # cannot be observed from a single HeadEnd point and is inherited.
        for joint in range(1, 55):
            parent = int(parents[joint])
            target_primary = rest_primary = rest_secondary = target_secondary = None
            ambiguous = False
            if joint in BODY_CHILD:
                child = BODY_CHILD[joint]
                rest_primary = rest[child] - rest[joint]
                target_primary = targets[child] - targets[joint]
                rest_secondary, target_secondary = across_rest, across
                if joint in (13, 14):
                    rest_secondary, target_secondary = rest_torso_normal, torso_normal
                if joint in (16, 17, 18, 19):
                    shoulder, elbow, wrist = (16, 18, 20) if joint in (16, 18) else (17, 19, 21)
                    rest_secondary = np.cross(rest[elbow]-rest[shoulder], rest[wrist]-rest[elbow])
                    target_secondary = np.cross(targets[elbow]-targets[shoulder], targets[wrist]-targets[elbow])
                    if joint == shoulder:
                        # Select the arm's plane sign once.  For a straight
                        # arm, transport its previous orientation instead.
                        if np.linalg.norm(target_secondary) < .03 * np.linalg.norm(
                                targets[elbow]-targets[shoulder]) * np.linalg.norm(targets[wrist]-targets[elbow]):
                            target_secondary = np.zeros(3)
                        ambiguous = True
                    else:
                        # The elbow uses the upper arm's already selected
                        # plane, so its local motion is a hinge around the
                        # reference bend normal, not an independent axial flip.
                        target_secondary = arm_planes[joint]
                        ambiguous = False
                if joint in (1, 2, 4, 5):
                    hip, knee, ankle = (1, 4, 7) if joint in (1, 4) else (2, 5, 8)
                    rest_secondary = np.cross(rest[knee]-rest[hip], rest[ankle]-rest[knee])
                    target_secondary = np.cross(targets[knee]-targets[hip], targets[ankle]-targets[knee])
                    ambiguous = True
            elif joint in (10, 11):
                ankle, source_toe, source_tip = (7, 16, 17) if joint == 10 else (8, 21, 22)
                rest_primary = rest[joint] - rest[ankle]
                target_primary = points[source_tip] - points[source_toe]
                rest_secondary, target_secondary = across_rest, across
            elif joint in (20, 21):
                middle, index, pinky = (28, 25, 31) if joint == 20 else (43, 40, 46)
                s_wrist, s_middle, s_index, s_pinky = (7, 31, 27, 39) if joint == 20 else (11, 51, 47, 59)
                rest_primary = rest[middle] - rest[joint]
                target_primary = points[s_middle] - points[s_wrist]
                rest_secondary = rest[index] - rest[pinky]
                target_secondary = points[s_index] - points[s_pinky]
            elif joint >= 25:
                source, root = next((s, r) for s, r in FINGERS if r <= joint < r+3)
                offset = joint - root
                rest_end = rest[joint+1] if offset < 2 else tips[root]
                rest_primary = rest_end - rest[joint]
                target_primary = points[source+offset+1] - points[source+offset]
                index, pinky = (25, 31) if joint < 40 else (40, 46)
                s_index, s_pinky = (27, 39) if joint < 40 else (47, 59)
                rest_secondary = rest[index] - rest[pinky]
                target_secondary = points[s_index] - points[s_pinky]
            if rest_primary is None:
                world[joint] = world[parent]
                continue
            orientation, fallback = fit_orientation(
                rest_primary, target_primary, rest_secondary, target_secondary,
                previous[joint], ambiguous_secondary=ambiguous)
            failures[joint] += int(fallback)
            world[joint] = orientation
            previous[joint] = orientation
            if joint in (16, 17):
                # Store the selected oriented plane for this arm's elbow.
                elbow = 18 if joint == 16 else 19
                arm_planes[elbow] = orientation.apply(rest_secondary)
            local[t, joint] = (world[parent].inv() * orientation).as_matrix()
            one, two = unit(orientation.apply(rest_primary)), unit(target_primary)
            if one is not None and two is not None:
                direction_errors.append(float(np.degrees(np.arccos(np.clip(one @ two, -1, 1)))))

    rotvec = unwrap_rotvecs(local)
    canonical_xyz, global_rotations = forward_kinematics(local, rest, parents)
    step = (Rotation.from_matrix(local[1:].reshape(-1, 3, 3)) *
            Rotation.from_matrix(local[:-1].reshape(-1, 3, 3)).inv()).magnitude()
    step = np.degrees(step).reshape(-1, 55)
    elbow_twist = {}
    for label, elbow, wrist in (("left", 18, 20), ("right", 19, 21)):
        q = Rotation.from_matrix(local[:, elbow]).as_quat()
        axis = unit(rest[wrist] - rest[elbow])
        angle = np.degrees(2*np.arctan2(np.abs(q[:, :3] @ axis), np.abs(q[:, 3])))
        elbow_twist[label] = {"median": float(np.median(angle)), "max": float(np.max(angle))}
    result = {
        "poses": rotvec.reshape(len(xyz), 165).astype(np.float32),
        "global_orient": rotvec[:, 0].astype(np.float32),
        "body_pose": rotvec[:, 1:22].reshape(len(xyz), 63).astype(np.float32),
        "left_hand_pose": rotvec[:, 25:40].reshape(len(xyz), 45).astype(np.float32),
        "right_hand_pose": rotvec[:, 40:55].reshape(len(xyz), 45).astype(np.float32),
        "trans": np.zeros((len(xyz), 3), np.float32),
        "expressions": np.zeros((len(xyz), 100), np.float32),
        "mocap_frame_rate": np.asarray(float(fps)),
        "joints_xyz": canonical_xyz.astype(np.float32),
    }
    diagnostics = {
        "conversion": "ConvoFusion63 global XYZ -> direction/palm-constrained SMPL-X55",
        "input_shape": list(xyz.shape), "fps": float(fps),
        "root_fixed": True, "temporal_smoothing": False,
        "source_joint_names": list(SOURCE_NAMES),
        "source_mapping": {"body": BODY_SOURCE, "finger_blocks": list(FINGERS)},
        "virtual_joints": ["pelvis", "left_collar", "right_collar", "head_centre"],
        "collar_anchor": "observed shoulder plus scaled neutral SMPL-X collar offset",
        "neutral_outputs": ["independent_head_rotation", "jaw", "eyes", "facial_expressions"],
        "unobservable_twist": "shared oriented plane per arm; wrist palm fit; previous swing when degenerate",
        "arm_plane_selection": "one branch for shoulder-elbow-wrist; elbow cannot flip independently",
        "elbow_axial_twist_deg": elbow_twist,
        "fallback_count_by_smplx_joint": failures.tolist(),
        "bone_direction_error_deg": {
            "mean": float(np.mean(direction_errors)), "max": float(np.max(direction_errors))},
        "local_rotation_step_deg": {
            "median": float(np.median(step)) if step.size else None,
            "p95": float(np.quantile(step, .95)) if step.size else None,
            "max": float(np.max(step)) if step.size else None,
            "max_by_joint": np.max(step, axis=0).tolist() if step.size else []},
        "limitations": [

            "XYZ does not uniquely determine axial bone twist.",
            "HeadEnd supplies head/neck direction, not independent gaze.",
            "Direction fitting preserves limb directions, not source bone lengths.",
        ],
    }
    return result, diagnostics


def canonical(xyz, rest, parents=SMPLX_PARENTS, tips=None, duration=None):
    """Recover local rotations at 25 Hz and unwrap after resampling to 30 Hz."""
    from .rotations import resample
    arrays, diagnostics = convert_xyz(xyz, rest, parents, tips, fps=25)
    native = dict(poses=arrays["poses"].astype(float).reshape(-1, 55, 3),
                  trans=arrays["trans"], expressions=arrays["expressions"], fps=25.0)
    motion = resample(native, fps=30, duration=duration)
    matrices = Rotation.from_rotvec(motion["poses"].reshape(-1, 3)).as_matrix().reshape(-1, 55, 3, 3)
    motion["poses"] = unwrap_rotvecs(matrices)
    return motion, diagnostics
