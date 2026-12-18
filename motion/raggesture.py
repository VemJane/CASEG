"""RAG-Gesture window stitching. Pass a PyTorch3D-compatible rotation module as rc."""


def window_plan(duration=20.0, fps=15, length=150, overlap=15):
    """Return each window start and its valid frame count, including the short tail."""
    if duration <= 0 or fps <= 0 or not 0 <= overlap < length:
        raise ValueError("Invalid duration, rate or overlap")
    total = round(duration * fps)
    if total < 1:
        raise ValueError("Duration shorter than one frame")
    result, start = [], 0
    while True:
        result.append((start, min(length, total - start)))
        if start + length >= total:
            return result
        start += length - overlap


def blend(previous, current, overlap, rc):
    import torch
    old_pose, old_face, old_trans = previous
    pose, face, trans = current
    size = pose.shape[1]
    if not 0 < overlap <= min(size,old_pose.shape[1]): raise ValueError("Invalid window overlap")
    pose6 = rc.matrix_to_rotation_6d(rc.axis_angle_to_matrix(pose.reshape(1, size, 55, 3)))
    old6 = rc.matrix_to_rotation_6d(rc.axis_angle_to_matrix(old_pose[:, -overlap:].reshape(1, overlap, 55, 3)))
    weight = torch.linspace(0, 1, overlap, device=pose.device).reshape(1, overlap, 1, 1)
    pose6[:, :overlap] = old6 * (1 - weight) + pose6[:, :overlap] * weight
    pose = rc.matrix_to_axis_angle(rc.rotation_6d_to_matrix(pose6)).reshape(1, size, 165)
    flat_weight = weight[..., 0]
    face[:, :overlap] = old_face[:, -overlap:] * (1 - flat_weight) + face[:, :overlap] * flat_weight
    trans[:, :overlap] = old_trans[:, -overlap:] * (1 - flat_weight) + trans[:, :overlap] * flat_weight
    return tuple(torch.cat([old[:, :-overlap], new], dim=1)
                 for old, new in zip(previous, (pose, face, trans)))


def canonical(native, frames, rc):
    import torch.nn.functional as F
    poses, face, trans = native
    count = poses.shape[1]
    poses6 = rc.matrix_to_rotation_6d(rc.axis_angle_to_matrix(poses.reshape(1, count, 55, 3))).reshape(1, count, 330)
    poses6 = F.interpolate(poses6.permute(0, 2, 1), scale_factor=2, mode="linear", align_corners=False).permute(0, 2, 1)
    poses = rc.matrix_to_axis_angle(rc.rotation_6d_to_matrix(poses6.reshape(1, count * 2, 55, 6))).reshape(1, count * 2, 165)
    face, trans = (F.interpolate(item.permute(0, 2, 1), scale_factor=2, mode="linear", align_corners=False).permute(0, 2, 1)
                   for item in (face, trans))
    return tuple(item[0, :frames].detach().cpu().numpy().astype("float32") for item in (poses, face, trans))
