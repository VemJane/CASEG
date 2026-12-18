"""SMPL-X and VRM humanoid topology constants used by the bridge."""

from __future__ import annotations

SMPLX_JOINT_NAMES: tuple[str, ...] = (
    "pelvis",
    "left_hip",
    "right_hip",
    "spine1",
    "left_knee",
    "right_knee",
    "spine2",
    "left_ankle",
    "right_ankle",
    "spine3",
    "left_foot",
    "right_foot",
    "neck",
    "left_collar",
    "right_collar",
    "head",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "jaw",
    "left_eye_smplhf",
    "right_eye_smplhf",
    "left_index1",
    "left_index2",
    "left_index3",
    "left_middle1",
    "left_middle2",
    "left_middle3",
    "left_pinky1",
    "left_pinky2",
    "left_pinky3",
    "left_ring1",
    "left_ring2",
    "left_ring3",
    "left_thumb1",
    "left_thumb2",
    "left_thumb3",
    "right_index1",
    "right_index2",
    "right_index3",
    "right_middle1",
    "right_middle2",
    "right_middle3",
    "right_pinky1",
    "right_pinky2",
    "right_pinky3",
    "right_ring1",
    "right_ring2",
    "right_ring3",
    "right_thumb1",
    "right_thumb2",
    "right_thumb3",
)

SMPLX_INDEX = {name: index for index, name in enumerate(SMPLX_JOINT_NAMES)}

# Each source/target pair occupies the same anatomical slot. If a target slot is
# absent, its source rotation is accumulated into the next available target (or
# into the last available target at the end of a chain).
BODY_CHAINS: dict[str, tuple[tuple[str, str], ...]] = {
    "spine": (
        ("spine1", "spine"),
        ("spine2", "chest"),
        ("spine3", "upperChest"),
    ),
    "neck_head": (("neck", "neck"), ("head", "head")),
    "left_arm": (
        ("left_collar", "leftShoulder"),
        ("left_shoulder", "leftUpperArm"),
        ("left_elbow", "leftLowerArm"),
        ("left_wrist", "leftHand"),
    ),
    "right_arm": (
        ("right_collar", "rightShoulder"),
        ("right_shoulder", "rightUpperArm"),
        ("right_elbow", "rightLowerArm"),
        ("right_wrist", "rightHand"),
    ),
    "left_leg": (
        ("left_hip", "leftUpperLeg"),
        ("left_knee", "leftLowerLeg"),
        ("left_ankle", "leftFoot"),
        ("left_foot", "leftToes"),
    ),
    "right_leg": (
        ("right_hip", "rightUpperLeg"),
        ("right_knee", "rightLowerLeg"),
        ("right_ankle", "rightFoot"),
        ("right_foot", "rightToes"),
    ),
    "jaw": (("jaw", "jaw"),),
    "left_eye": (("left_eye_smplhf", "leftEye"),),
    "right_eye": (("right_eye_smplhf", "rightEye"),),
}

FINGER_NAMES = ("thumb", "index", "middle", "ring", "pinky")


def _finger_chain(side: str, finger: str) -> tuple[tuple[str, str], ...]:
    source_prefix = f"{side}_{finger}"
    target_side = side
    target_finger = "Little" if finger == "pinky" else finger.capitalize()
    if finger == "thumb":
        target_parts = ("Metacarpal", "Proximal", "Distal")
    else:
        target_parts = ("Proximal", "Intermediate", "Distal")
    return tuple(
        (f"{source_prefix}{index}", f"{target_side}{target_finger}{part}")
        for index, part in zip((1, 2, 3), target_parts)
    )


HAND_CHAINS: dict[str, tuple[tuple[str, str], ...]] = {
    f"{side}_{finger}": _finger_chain(side, finger)
    for side in ("left", "right")
    for finger in FINGER_NAMES
}

VRM_REQUIRED_BONES: frozenset[str] = frozenset(
    {
        "hips",
        "spine",
        "head",
        "leftUpperLeg",
        "leftLowerLeg",
        "leftFoot",
        "rightUpperLeg",
        "rightLowerLeg",
        "rightFoot",
        "leftUpperArm",
        "leftLowerArm",
        "leftHand",
        "rightUpperArm",
        "rightLowerArm",
        "rightHand",
    }
)

VRM_FULL_BONES: frozenset[str] = frozenset(
    {"hips"}
    | {target for chain in BODY_CHAINS.values() for _, target in chain}
    | {target for chain in HAND_CHAINS.values() for _, target in chain}
)

SMPLX_EXPRESSION_NAMES: tuple[str, ...] = tuple(
    f"smplx_expr_{index:03d}" for index in range(100)
)

ARKIT_FACE_CHANNELS: frozenset[str] = frozenset(
    {
        "browDownLeft",
        "browDownRight",
        "browInnerUp",
        "browOuterUpLeft",
        "browOuterUpRight",
        "eyeBlinkLeft",
        "eyeBlinkRight",
        "eyeLookDownLeft",
        "eyeLookDownRight",
        "eyeLookInLeft",
        "eyeLookInRight",
        "eyeLookOutLeft",
        "eyeLookOutRight",
        "eyeLookUpLeft",
        "eyeLookUpRight",
        "eyeSquintLeft",
        "eyeSquintRight",
        "eyeWideLeft",
        "eyeWideRight",
        "mouthFrownLeft",
        "mouthFrownRight",
        "mouthFunnel",
        "mouthPucker",
        "mouthSmileLeft",
        "mouthSmileRight",
        "noseSneerLeft",
        "noseSneerRight",
    }
)

# three-vrm exposes VRM 0.x thumb bones using the VRM 1.0 naming convention.
VRM0_THUMB_TO_VRM1 = {
    "leftThumbProximal": "leftThumbMetacarpal",
    "leftThumbIntermediate": "leftThumbProximal",
    "leftThumbDistal": "leftThumbDistal",
    "rightThumbProximal": "rightThumbMetacarpal",
    "rightThumbIntermediate": "rightThumbProximal",
    "rightThumbDistal": "rightThumbDistal",
}
