"""Bounded local bundle adjustment for markerless camera tracking."""

import numpy as np


def optimize_map(frames, points, camera):
    import pycolmap as colmap

    # The initial stereo pair fixes the table reference and metric baseline.
    observations = {}
    for i, frame in enumerate(frames):
        for keypoint, identifier in frame.landmarks.items():
            observations.setdefault(identifier, []).append((i, keypoint))
    tracks = {k: track for k, track in observations.items() if len(track) >= 2}
    if sum(len(track) >= 3 for track in tracks.values()) < 15:
        return None
    rec = colmap.Reconstruction()
    optical = colmap.Camera(camera.todict())
    optical.camera_id = 1
    rec.add_camera(optical)
    rig = colmap.Rig(rig_id=1)
    rig.add_ref_sensor(optical.sensor_id)
    rec.add_rig(rig)
    config = colmap.BundleAdjustmentConfig()
    for i, observation in enumerate(frames):
        uid = i + 1
        image = colmap.Image(name=str(uid), keypoints=observation.pixels, camera_id=1, image_id=uid)
        image.frame_id = uid
        frame = colmap.Frame(frame_id=uid, rig_id=1)
        frame.add_data_id(image.data_id)
        frame.rig_from_world = colmap.Rigid3d(observation.pose)
        rec.add_frame(frame)
        rec.add_image(image)
        rec.register_frame(uid)
        config.add_image(uid)
        if i < 2:
            config.set_constant_rig_from_world_pose(uid)
    point_ids = {}
    for identifier, obs in tracks.items():
        track = colmap.Track([colmap.TrackElement(i + 1, idx) for i, idx in obs])
        point_ids[identifier] = rec.add_point3D(points[identifier], track)
    options = colmap.BundleAdjustmentOptions()
    options.refine_focal_length = options.refine_principal_point = options.refine_extra_params = False
    options.refine_sensor_from_rig = options.print_summary = False
    ceres = getattr(options, "ceres", options)
    ceres.loss_function_type = colmap.LossFunctionType.SOFT_L1
    ceres.solver_options.num_threads = 1
    ceres.solver_options.max_num_iterations = 12
    colmap.create_default_bundle_adjuster(options, config, rec).solve()
    poses = [rec.image(i + 1).cam_from_world().matrix() for i in range(len(frames))]
    cloud = {key: rec.point3D(idx).xyz.copy() for key, idx in point_ids.items()}

    errors = []
    for i, keyframe in enumerate(frames):
        pairs = [(idx, k) for idx, k in keyframe.landmarks.items() if k in cloud]
        if len(pairs) < 12:
            return None
        idx, keys = zip(*pairs)
        xyz = np.array([cloud[k] for k in keys])
        p = optical.calibration_matrix() @ poses[i]
        q = xyz @ p[:, :3].T + p[:, 3]
        if np.any(q[:, 2] <= 0):
            return None
        errors.append(np.median(np.linalg.norm(q[:, :2] / q[:, 2:] - keyframe.pixels[list(idx)], axis=1)))
        delta = poses[i][:, :3] @ keyframe.pose[:, :3].T
        eye = -poses[i][:, :3].T @ poses[i][:, 3]
        old_eye = -keyframe.pose[:, :3].T @ keyframe.pose[:, 3]
        if np.trace(delta) < 1 + 2 * np.cos(np.deg2rad(6)) or np.linalg.norm(eye - old_eye) > 0.08:
            return None
    return (poses, cloud) if np.isfinite(errors).all() and max(errors) < 1.4 else None


def tracked_table(reference, points, k, tap):
    """Fit the tapped desktop to triangulated landmarks in the original camera."""
    geometry = reference.geometry
    if geometry is None or len(points) < 60:
        return None
    cloud = np.array(list(points.values()))
    p = k @ reference.pose
    q = cloud @ p[:, :3].T + p[:, 3]
    h, w = geometry.depth.shape
    pixels = np.rint(q[:, :2] / np.maximum(q[:, 2:], 1e-7)).astype(int)
    x, y = pixels.T
    ok = (q[:, 2] > 0.12) & (x >= 0) & (x < w) & (y >= 0) & (y < h)
    x, y = x.clip(0, w - 1), y.clip(0, h - 1)
    depth = geometry.depth[y, x] * reference.scale
    distance = np.linalg.norm(pixels - np.array(tap) * [w, h], axis=1) / min(w, h)
    ok &= geometry.valid[y, x] & (abs(depth - q[:, 2]) < 0.14 * depth)
    ok &= (abs(geometry.normals[y, x] @ reference.pose[:, 2]) > 0.80) & (distance < 0.83)
    near = cloud[ok]
    if len(near) < 32:
        return None
    weight = np.exp(-((distance[ok] / 0.39) ** 2))
    rng = np.random.default_rng(81)
    a, b, c = near[rng.choice(len(near), size=(3, 280), p=weight / weight.sum())]
    normals = np.cross(b - a, c - a)
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-10)
    normals *= np.where(normals[:, 2:] >= 0, 1, -1)
    offsets = (normals * a).sum(axis=1)
    plausible = (normals[:, 2] > 0.89) & (abs(offsets) < np.median(depth[ok]) * 0.12)
    if not plausible.any():
        return None
    normals, offsets = normals[plausible], offsets[plausible]
    tolerance = np.clip(np.median(depth[ok]) * 0.009, 0.003, 0.009)
    residual = abs(near @ normals.T - offsets)
    inliers = residual < tolerance
    idx = np.argmax(weight @ inliers)
    keep = inliers[:, idx]
    if keep.sum() < 24 or weight[keep].sum() < weight.sum() * 0.43 or min(distance[ok][keep]) > 0.20:
        return None
    patch = near[keep]
    centroid = np.average(patch, weights=weight[keep], axis=0)
    _, spread, axes = np.linalg.svd((patch - centroid) * np.sqrt(weight[keep, None]), full_matrices=False)
    if spread[1] / np.sqrt(weight[keep].sum()) < 0.025:
        return None
    normal = axes[-1] * np.sign(axes[-1, 2])
    return normal, normal @ centroid
