import cv2
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import numpy as np
from scipy.ndimage import distance_transform_edt, find_objects, gaussian_filter, map_coordinates, maximum_filter
try:
    from edt import sdf as signed_distance
except ImportError:
    signed_distance = None
from scipy.spatial import cKDTree
from skimage.measure import marching_cubes

from .calibration import camera_center, project
from .photometric_depth import refine_depth
from .reconstruct import largest_component, mesh_format
from .surface_registration import (
    close_surface, closed_edges, contour_planes, live_translation, rasterize, refine_rims, register_surface,
    refined_display_pose
)
from .pose_refinement import consistent_up, depth_support_frame, estimate_up, map_rig_improves, refine_rig, support_frame

try:
    from numba import njit
except ImportError:
    njit = None


def _accumulate_outline(grid, p, signed, focal, camera, occluder, lowest, visible):
    # Sample both resolutions inside one compiled loop. This avoids building
    # several full voxel-sized projection arrays per camera.
    for k in range(len(grid)):
        x, y, w = grid[k]
        z = p[2, 0] * x + p[2, 1] * y + p[2, 2] * w + p[2, 3]
        distance = -1e4
        if z > 0:
            u = round((p[0, 0] * x + p[0, 1] * y + p[0, 2] * w + p[0, 3]) / z)
            v = round((p[1, 0] * x + p[1, 1] * y + p[1, 2] * w + p[1, 3]) / z)
            if 0 <= u < signed.shape[1] and 0 <= v < signed.shape[0]:
                distance = signed[v, u]
        if distance < 0:
            dz = camera[2, 0] * x + camera[2, 1] * y + camera[2, 2] * w + camera[2, 3]
            if dz > 0:
                u = round((camera[0, 0] * x + camera[0, 1] * y + camera[0, 2] * w + camera[0, 3]) / dz)
                v = round((camera[1, 0] * x + camera[1, 1] * y + camera[1, 2] * w + camera[1, 3]) / dz)
                if 0 <= u < occluder.shape[1] and 0 <= v < occluder.shape[0]:
                    measured = occluder[v, u]
                    if measured > 0 and measured + max(0.006, z * 0.022) < z:
                        continue
        visible[k] += 1
        lowest[k] = min(lowest[k], (distance + 0.5) * z / focal)


_compiled_outline = njit(cache=True, nogil=True)(_accumulate_outline) if njit else None


def _mls_values(queries, distances, indices, points, normals, step):
    # Weighted first and second moments give the same local curvature fit
    # without allocating a query-by-neighbor-by-coordinate tensor.
    result = np.full(len(queries), np.inf, dtype=np.float32)
    for i in range(len(queries)):
        offset = np.zeros(3)
        normal = np.zeros(3)
        total = radius2 = cross = 0.0
        for j in range(indices.shape[1]):
            index = indices[i, j]
            distance2 = distances[i, j] ** 2
            weight = 1.0 / (distance2 + (4 * step) ** 2)
            total += weight
            radius2 += weight * distance2
            for axis in range(3):
                delta = points[index, axis] - queries[i, axis]
                direction = normals[index, axis]
                offset[axis] += weight * delta
                normal[axis] += weight * direction
                cross += weight * delta * direction
        offset /= total
        normal /= total
        variance = max(0.0, radius2 / total - np.dot(offset, offset))
        covariance = cross / total - np.dot(offset, normal)
        curvature = covariance / max(1e-10, variance)
        error = max(0.0, 1.0 - np.dot(normal, normal) - 2 * curvature * covariance + curvature**2 * variance)
        if np.dot(normal, normal) > 0.75**2 and error < 0.09:
            signed = -np.dot(offset, normal) + 0.5 * curvature * (np.dot(offset, offset) - variance)
            result[i] = 1.5 * step + np.sqrt(error) * distances[i, 0] - signed
    return result


_compiled_mls = njit(cache=True, nogil=True)(_mls_values) if njit else None


def _sample_rays(p, xyz, image):
    depth = np.empty(len(xyz), np.float64)
    values = np.zeros(len(xyz), dtype=image.dtype)
    for i in range(len(xyz)):
        x, y, z = xyz[i]
        camera_z = p[2, 0]*x + p[2, 1]*y + p[2, 2]*z + p[2, 3]
        depth[i] = camera_z
        if camera_z > 0:
            divisor = max(camera_z, 1e-6)
            u = round((p[0, 0]*x + p[0, 1]*y + p[0, 2]*z + p[0, 3])/divisor)
            v = round((p[1, 0]*x + p[1, 1]*y + p[1, 2]*z + p[1, 3])/divisor)
            if 0 <= u < image.shape[1] and 0 <= v < image.shape[0]:
                values[i] = image[v, u]
    return values, depth


_compiled_sample = njit(cache=True, nogil=True)(_sample_rays) if njit else None


def warmup_outline():
    rasterize((2, 2), np.zeros((1, 3, 2), dtype=np.int32))
    if _compiled_outline is not None:
        p = np.eye(3, 4)
        image = np.zeros((2, 2), dtype=np.float32)
        silhouette_field([(p, image, 1.0, p, image)], np.ones((2, 3)))
        xyz = np.ones((2, 3))
        _compiled_mls(xyz, np.ones((2, 2)), np.zeros((2, 2), np.int64), xyz, xyz, 0.002)
        for dtype in (np.uint8, np.float32, np.float64):
            _compiled_sample(p, xyz, np.zeros((2, 2), dtype=dtype))


def pixel_rays(x, y, intrinsic, pose):
    # The camera ray is affine in image coordinates, including for a skewed K.
    basis = np.linalg.inv(intrinsic).T @ pose[:, :3]
    rays = x[..., None] * basis[0] + y[..., None] * basis[1] + basis[2]
    center = -pose[:, :3].T @ pose[:, 3]
    return rays, center


def depth_coordinates(depth, intrinsic, pose):
    y, x = np.ogrid[:depth.shape[0], :depth.shape[1]]
    return pixel_rays(x, y, intrinsic, pose)


def table_scale(maps, masks, intrinsics, poses, center, size):
    ratios = np.full(len(maps), np.nan)
    errors = np.full(len(maps), 0.012)
    for index, (depth, mask, intrinsic, pose) in enumerate(zip(maps, masks, intrinsics, poses)):
        rays, eye = depth_coordinates(depth, intrinsic, pose)
        floor = -eye[2] / np.minimum(rays[..., 2], -0.001)
        points = eye[:2] + rays[..., :2] * floor[..., None]
        distance = np.linalg.norm(points - center, axis=-1)
        background = cv2.dilate(mask, np.ones((9, 9), np.uint8)) == 0
        valid = (
            (distance > size * 0.35)
            & (distance < max(0.16, size * 1.65))
            & background
            & (rays[..., 2] < -0.08)
            & (depth > 0)
            & np.isfinite(depth)
        )
        if valid.sum() < 100:
            continue
        # For a horizontal patch the predicted 3-D height is constant, even
        # before metric scale is known. Reject upright and sloping background.
        vertical = depth * rays[..., 2]
        smooth = cv2.GaussianBlur(vertical, (5, 5), 1)
        dy, dx = np.gradient(smooth)
        length = np.maximum(depth, 0.001) / min(intrinsic[0, 0], intrinsic[1, 1])
        flat = valid & (np.hypot(dx, dy) < 0.50 * length)
        if flat.sum() < 100:
            continue
        samples = floor[flat] / depth[flat]
        ordered = np.sort(np.log(samples))
        ends = np.searchsorted(ordered, ordered + np.log(1.07))
        first = np.argmax(ends - np.arange(len(ordered)))
        scale = np.exp(np.median(ordered[first : ends[first]]))
        inliers = abs(samples / scale - 1.0) < 0.065
        if 0.15 < scale < 6.0 and inliers.mean() >= 0.45:
            ratios[index] = np.median(samples[inliers])
            errors[index] = np.median(abs(floor[flat][inliers] - depth[flat][inliers] * ratios[index]))
    usable = np.flatnonzero(np.isfinite(ratios))
    if len(usable) >= 2:
        distances = abs(np.log(ratios[usable, None] / ratios[usable]))
        nearby = distances <= 0.18
        best = np.argmax(nearby.sum(axis=1) - errors[usable])
        agreed = usable[nearby[best]]
        if len(agreed) >= 2:
            scales = np.full(len(maps), np.median(ratios[agreed]))
            scales[agreed] = ratios[agreed]
            return scales, errors
    raise ValueError("多视角深度无法对齐桌面尺度。请从能看到物体旁边桌面的角度取景")


def sample(projection, points, image, outside=0):
    if _compiled_sample is not None and outside == 0 and len(points) >= 1024 and points.dtype == np.float64:
        return _compiled_sample(np.ascontiguousarray(projection, dtype=np.float64),
                                np.ascontiguousarray(points), np.ascontiguousarray(image))
    camera = points @ projection[:, :3].T + projection[:, 3]
    pixels = np.rint(camera[:, :2] / np.maximum(camera[:, 2:], 1e-6)).astype(np.int32)
    x, y = pixels.T
    h, w = image.shape
    visible = (camera[:, 2] > 0) & (x >= 0) & (x < w) & (y >= 0) & (y < h)
    values = np.full(len(points), outside, dtype=image.dtype)
    values[visible] = image[y[visible], x[visible]]
    return values, camera[:, 2]


def silhouette_field(outlines, grid):
    if _compiled_outline is not None and len(grid) >= 160_000:
        # Independent voxel slabs write disjoint results with the original
        # camera order. Keep the small rim and correspondence queries serial.
        with ThreadPoolExecutor(max_workers=4) as pool:
            return np.concatenate(list(pool.map(
                lambda slab: _silhouette_slab(outlines, slab), np.array_split(grid, 4)
            )))
    return _silhouette_slab(outlines, grid)


def _silhouette_slab(outlines, grid):
    lowest = np.full(len(grid), np.inf, dtype=np.float32)
    visible = np.zeros(len(grid), dtype=np.uint8)
    if _compiled_outline is not None:
        grid = np.ascontiguousarray(grid, dtype=np.float64)
    for projection, signed, focal, camera, occluder in outlines:
        if _compiled_outline is not None:
            _compiled_outline(
                grid,
                np.ascontiguousarray(projection, dtype=np.float64),
                signed,
                float(focal),
                np.ascontiguousarray(camera, dtype=np.float64),
                np.ascontiguousarray(occluder, dtype=np.float32),
                lowest,
                visible,
            )
            continue
        distance, z = sample(projection, grid, signed, outside=-1e4)
        measured, _ = sample(camera, grid, occluder)
        hidden = (distance < 0) & (measured > 0) & (measured + np.maximum(0.006, z * 0.022) < z)
        visible += ~hidden
        constraint = (distance + 0.5) * z / focal
        np.minimum(lowest, np.where(hidden, np.inf, constraint), out=lowest)
    lowest[visible < 2] = -np.inf
    return lowest


def depth_agreement(projection, points, image, uncertainty):
    camera = points @ projection[:, :3].T + projection[:, 3]
    expected = camera[:, 2]
    x, y = np.rint(camera[:, :2] / np.maximum(expected[:, None], 1e-6)).astype(np.int32).T
    tolerance = np.clip(expected * 0.025 + uncertainty, 0.006, 0.022)
    support = np.zeros(len(points), dtype=bool)
    seen = np.zeros(len(points), dtype=bool)
    nearer = np.zeros(len(points), dtype=bool)
    h, w = image.shape
    for dx, dy in ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)):
        col, row = x + dx, y + dy
        visible = (expected > 0) & (col >= 0) & (col < w) & (row >= 0) & (row < h)
        reference = image[row[visible], col[visible]]
        difference = reference - expected[visible]
        valid = reference > 0
        allowed = tolerance[visible]
        seen[visible] |= valid
        support[visible] |= valid & (abs(difference) <= allowed)
        nearer[visible] |= valid & (difference < -allowed)
    return support, seen & ~support & ~nearer, seen


def consistent_depth(maps, confidence, masks, intrinsics, poses, center, size, height, errors):
    depths = []
    diagnostics = []
    projections = intrinsics @ poses
    eyes = -(poses[:, :3, :3].transpose(0, 2, 1) @ poses[:, :3, 3:]).squeeze(-1)
    interiors = [cv2.erode(mask, np.ones((3, 3), np.uint8)).astype(bool) for mask in masks]
    references = [np.where(mask & np.isfinite(depth), depth, 0.0) for mask, depth in zip(interiors, maps)]
    for i, (depth, conf, intrinsic, pose) in enumerate(zip(maps, confidence, intrinsics, poses)):
        foreground = interiors[i]
        usable = foreground & np.isfinite(depth) & (depth > 0) & np.isfinite(conf)
        if usable.sum() >= 70:
            usable &= conf >= np.quantile(conf[usable], 0.15)
        y, x = np.nonzero(usable)
        rays, eye = pixel_rays(x, y, intrinsic, pose)
        world = eye + rays * depth[y, x, None]
        # A tap is a point on the visible surface, not the geometric center.
        bounded = (abs(world[:, :2] - center) < size + 0.006).all(axis=1)
        bounded &= (world[:, 2] > -0.005) & (world[:, 2] < height + 0.006)
        support = np.zeros(len(world), dtype=np.uint8)
        conflict = np.zeros_like(support)
        visible = np.zeros(len(world), dtype=bool)
        for j, projection in enumerate(projections):
            if i == j or np.linalg.norm(eye - eyes[j]) < 0.027:
                continue
            uncertainty = min(0.008, float(np.hypot(errors[i], errors[j])))
            matches, mismatches, seen = depth_agreement(projection, world, references[j], uncertainty)
            support += matches
            conflict += mismatches
            visible |= seen
        good = bounded & (support >= 1) & (conflict < support)
        diagnostics.append(
            (int(foreground.sum()), int(bounded.sum()), int((bounded & visible).sum()), int(good.sum()))
        )
        if good.sum() >= max(60, foreground.sum() * 0.30):
            filtered = np.zeros_like(depth)
            filtered[y[good], x[good]] = depth[y[good], x[good]]
            depths.append((projections[i], filtered, world[good]))
    return depths, diagnostics


def silhouette_iou(vertices, faces, view):
    pixels = np.rint(project(view.projection, vertices)).astype(np.int32)
    rendered = rasterize(view.mask.shape, pixels[faces])
    expected = view.mask.astype(bool)
    return float(np.count_nonzero(rendered & expected) / max(1, np.count_nonzero(rendered | expected)))


def measured_area(vertices, faces, depths, step):
    triangles = vertices[faces]
    centers = triangles.mean(axis=1)
    normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    areas = np.linalg.norm(normals, axis=1)
    orientation = np.sign(np.sum((centers - vertices.mean(axis=0)) * normals))
    observed = np.zeros(len(faces), dtype=bool)
    for projection, depth, _ in depths:
        measured, z = sample(projection, centers, depth)
        front = ((camera_center(projection) - centers) * normals).sum(axis=1) * orientation > 0
        observed |= front & (measured > 0) & (np.abs(measured - z) < np.maximum(2 * step, 0.018 * z))
    return round(float(areas[observed].sum() / max(1e-12, areas.sum())), 3)


def depth_inputs(views):
    boxes = [cv2.boundingRect(view.mask) for view in views]
    limit_h = min(view.mask.shape[0] for view in views)
    limit_w = min(view.mask.shape[1] for view in views)
    w = min(limit_w, max(144, 3 * max(box[2] for box in boxes)))
    h = min(limit_h, max(144, 3 * max(box[3] for box in boxes)))
    images, masks, cameras = [], [], []
    for view, (x, y, width, height) in zip(views, boxes):
        left = max(0, min(x + (width - w) // 2, view.mask.shape[1] - w))
        top = max(0, min(y + (height - h) // 2, view.mask.shape[0] - h))
        images.append(view.image[top : top + h, left : left + w])
        masks.append(view.mask[top : top + h, left : left + w])
        shift = np.array([[1.0, 0.0, -left], [0.0, 1.0, -top], [0.0, 0.0, 1.0]])
        cameras.append(shift @ view.projection)
    return images, masks, cameras


def foreground_pairs(images, masks):
    detector = cv2.SIFT_create(nfeatures=320, contrastThreshold=0.015)
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    features, correspondences = [], []
    for image, mask in zip(images, masks):
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        keypoints, desc = detector.detectAndCompute(gray, cv2.erode(mask, np.ones((3, 3), np.uint8)))
        pixels = np.array([kp.pt for kp in keypoints], dtype=float).reshape(-1, 2)
        features.append((pixels, desc))
    for i, (pixels, desc) in enumerate(features):
        if len(pixels) < 4:
            continue
        for j in range(i):
            other, target = features[j]
            if len(other) < 4:
                continue
            matches = matcher.knnMatch(desc, target, k=2)
            reverse = {
                a.queryIdx: a.trainIdx
                for a, b in matcher.knnMatch(target, desc, k=2)
                if a.distance < 0.80 * b.distance
            }
            pairs = [
                (a.queryIdx, a.trainIdx)
                for a, b in matches
                if a.distance < 0.80 * b.distance and reverse.get(a.trainIdx) == a.queryIdx
            ]
            if len(pairs) < 3:
                continue
            ia, ib = np.array(pairs).T
            correspondences.append((i, j, pixels[ia], other[ib]))
    return correspondences


def foreground_scales(images, masks, projections, intrinsics, poses, maps, correspondences):
    """Use only reciprocal foreground feature tracks with calibrated parallax."""
    transforms = []
    for projection, intrinsic in zip(projections, intrinsics):
        original = cv2.decomposeProjectionMatrix(projection)[0]
        transforms.append(intrinsic @ np.linalg.inv(original / original[2, 2]))
    anchors = [[] for _ in images]
    interiors = [cv2.erode(mask, np.ones((3, 3), np.uint8)) for mask in masks]
    for i, j, first, second in correspondences:
        if len(first) < 3:
            continue
        h = cv2.triangulatePoints(
            projections[i], projections[j], first.T.astype(float), second.T.astype(float)
        ).T
        valid = np.abs(h[:, 3]) > 1e-8
        xyz = h[:, :3] / np.where(valid, h[:, 3], 1.0)[:, None]
        a, b = xyz - camera_center(projections[i]), xyz - camera_center(projections[j])
        valid &= (a * b).sum(axis=1) < 0.9975 * np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
        for idx, xy in ((i, first), (j, second)):
            x, y = np.rint(xy).astype(int).T
            height, width = masks[idx].shape
            valid &= (x >= 0) & (y >= 0) & (x < width) & (y < height)
            valid &= interiors[idx][y.clip(0, height - 1), x.clip(0, width - 1)] > 0
            p = projections[idx]
            projected = xyz @ p[:, :3].T + p[:, 3]
            valid &= projected[:, 2] > 0.05
            valid &= np.linalg.norm(projected[:, :2] / np.maximum(projected[:, 2:], 0.001) - xy, axis=1) < 1.3
        for idx, pixels in ((i, first), (j, second)):
            uv = np.column_stack((pixels, np.ones(len(pixels)))) @ transforms[idx].T
            xy = np.rint(uv[:, :2] / uv[:, 2:]).astype(int)
            height, width = maps[idx].shape
            used = valid & (xy[:, 0] >= 0) & (xy[:, 0] < width) & (xy[:, 1] >= 0) & (xy[:, 1] < height)
            x, y = xy[used].T
            z = xyz[used] @ poses[idx, 2, :3] + poses[idx, 2, 3]
            estimates = maps[idx, y, x]
            for col, row, depth, estimated, point in zip(x, y, z, estimates, xyz[used]):
                if estimated > 0:
                    anchors[idx].append((col, row, depth / estimated, *point))
    scales = np.full(len(images), np.nan)
    landmarks = []
    for i, samples in enumerate(anchors):
        if len(samples) < 5:
            continue
        sample = np.asarray(samples)
        # Repeated matches of one corner cannot establish a depth scale.
        _, ids = np.unique(np.floor(sample[:, :2] / 5), axis=0, return_index=True)
        ratios = sample[ids, 2]
        median = np.median(ratios)
        inliers = np.abs(ratios / median - 1.0) < 0.028
        if inliers.sum() >= 5 and inliers.mean() > 0.65:
            scales[i] = np.median(ratios[inliers])
            landmarks.extend(sample[ids[inliers], 3:])
    return scales, np.array(landmarks).reshape(-1, 3)


def refine_tracked_depth(metric, masks, cameras, landmarks):
    if len(landmarks) < 8:
        return metric
    points = np.unique(np.round(landmarks, 5), axis=0)
    for i, (cam, mask, depth) in enumerate(zip(cameras, masks, metric)):
        measured, z = sample(cam, points, depth)
        inside, _ = sample(cam, points, mask)
        radius = max(2.0, min(cv2.boundingRect(mask)[2:]) * 0.17)
        residual = z - measured
        allowed = np.maximum(0.006, z * 0.025)
        valid = (inside > 0) & (measured > 0) & (abs(residual) < allowed)
        if valid.sum() < 6:
            continue
        xy = project(cam, points[valid])
        _, ids = np.unique(np.rint(xy / 2), axis=0, return_index=True)
        if len(ids) < 5:
            continue
        # Bilateral interpolation limits corrections across foreground depth
        # discontinuities. Isolated tracks cannot shift an entire surface.
        features = np.column_stack((xy[ids] / radius, measured[valid][ids] / 0.012))
        y, x = np.where((mask > 0) & np.isfinite(depth) & (depth > 0))
        query = np.column_stack((x / radius, y / radius, depth[y, x] / 0.012))
        dist, nearest = cKDTree(features).query(query, k=min(8, len(ids)))
        weight = np.exp(-0.5 * dist**2)
        correction = (weight * residual[valid][ids][nearest]).sum(axis=1) / (weight.sum(axis=1) + 0.8)
        metric[i, y, x] += correction
    return metric


def align_with_silhouettes(metric, masks, intrinsics, poses, height, anchored):
    """Bound depth corrections by ray intervals inside the other silhouettes."""
    projections = intrinsics @ poses
    expanded = [cv2.dilate(mask, np.ones((3, 3), np.uint8)) for mask in masks]
    offsets = np.linspace(-0.045, 0.045, 25)
    corrected = metric.copy()
    for i, (depth, mask) in enumerate(zip(metric, masks)):
        interior = cv2.erode(mask, np.ones((3, 3), np.uint8))
        ys, xs = np.where((interior > 0) & np.isfinite(depth) & (depth > 0))
        if len(xs) < 60:
            continue
        select = np.linspace(0, len(xs) - 1, min(420, len(xs)), dtype=int)
        ys, xs = ys[select], xs[select]
        rays, eye = pixel_rays(xs, ys, intrinsics[i], poses[i])
        estimates = depth[ys, xs, None] * (1 + offsets)
        world = eye + rays[:, None, :] * estimates[:, :, None]
        admissible = (world[:, :, 2] >= -0.003) & (world[:, :, 2] <= height + 0.003)
        agreement = np.zeros_like(estimates)
        for j, projection in enumerate(projections):
            if i == j:
                continue
            xyz = world.reshape(-1, 3)
            inside, expected = sample(projection, xyz, expanded[j])
            measured, _ = sample(projection, xyz, metric[j])
            observed = (measured > 0) & np.isfinite(measured)
            hidden = observed & (measured + 0.012 < expected)
            admissible &= ((inside > 0) | hidden).reshape(estimates.shape)
            residual = (measured - expected) / np.maximum(0.003, expected * 0.012)
            agreement += np.where(observed & (inside > 0), np.exp(-0.5 * residual**2), 0.0).reshape(
                estimates.shape
            )
        # Vote with each ray's whole feasible interval. Rays with no agreement
        # (e.g. a partial occlusion) do not vote for any correction.
        eligible = admissible.any(axis=1)
        if eligible.sum() < len(xs) * 0.5:
            continue
        score = admissible[eligible].mean(axis=0)
        consistency = agreement[eligible].mean(axis=0) / (len(masks) - 1)
        regularizer = 2.0 if anchored[i] else 0.6
        choice = np.argmax(score + consistency - regularizer * np.abs(offsets))
        mid = len(offsets) // 2
        if score[choice] > score[mid] + 0.025 and consistency[choice] >= consistency[mid]:
            corrected[i, mask > 0] *= 1 + offsets[choice]
    return corrected


def extrapolate_surface(depths, queries, step):
    """Approximate a signed field beyond observed surfaces using oriented MLS.

    Each moving neighborhood estimates curvature from the variation in its
    normals. Flat patches yield tangent planes. A residual and angular check
    prevents extrapolating across corners or inconsistent depth gradients.
    """
    clouds, directions = [], []
    for projection, _, world in depths:
        # Average nearby samples before estimating normals on this view.
        cell, inv = np.unique(np.floor(world / (2 * step)).astype(int), axis=0, return_inverse=True)
        count = np.bincount(inv)
        points = np.stack([np.bincount(inv, weights=col) / count for col in world.T], axis=1)
        if len(cell) < 16:
            continue
        tree = cKDTree(points)
        _, ids = tree.query(points, k=16)
        local = points[ids]
        delta = local - local.mean(axis=1, keepdims=True)
        eigen, vectors = np.linalg.eigh(delta.transpose(0, 2, 1) @ delta)
        normals = vectors[:, :, 0]
        toward = camera_center(projection) - points
        normals *= np.where(np.sum(normals * toward, axis=1) >= 0, 1.0, -1.0)[:, None]
        valid = (eigen[:, 0] < 0.14 * eigen[:, 1]) & (eigen[:, 1] > 0.05 * eigen[:, 2])
        clouds.append(points[valid])
        directions.append(normals[valid])
    if not clouds or sum(map(len, clouds)) < 30:
        return np.full(len(queries), np.inf)
    points = np.concatenate(clouds)
    normals = np.concatenate(directions)
    # At the far rim a visible horizontal patch can end in a sharp edge.
    # Its tangent plane alone cannot constrain the unseen space underneath.
    # Continue supported footprint edges downwards only as far as the table.
    footprint = cv2.convexHull(points[:, :2].astype(np.float32)).reshape(-1, 2)
    planes = []
    for a, b in zip(footprint, np.roll(footprint, -1, axis=0)):
        edge = b - a
        length = np.linalg.norm(edge)
        if length < 2 * step:
            continue
        outward = np.array([edge[1], -edge[0]]) / length
        distance = (points[:, :2] - a) @ outward
        along = (points[:, :2] - a) @ (edge / length)
        rim = (distance > -4 * step) & (along > -3 * step) & (along < length + 3 * step)
        if rim.sum() >= 5 and (normals[rim, 2] > 0.94).mean() > 0.65:
            planes.append((outward, a @ outward + 3 * step))
    tree = cKDTree(points)
    field = np.full(len(queries), np.inf, dtype=np.float32)
    batch = 16384 if _compiled_mls is not None else 4096
    for start in range(0, len(queries), batch):
        q = queries[start : start + batch]
        dist, indices = tree.query(q, k=min(len(points), 40), workers=4 if len(q) >= 1024 else 1)
        if _compiled_mls is not None:
            field[start : start + len(q)] = _compiled_mls(
                np.ascontiguousarray(q), dist, indices, points, normals, step
            )
            continue
        p, n = points[indices], normals[indices]
        weights = 1.0 / (dist**2 + (4 * step) ** 2)
        weights /= weights.sum(axis=1, keepdims=True)
        w = weights[:, :, None]
        mean_p = (p * w).sum(axis=1)
        mean_n = (n * w).sum(axis=1)
        dp, dn = p - mean_p[:, None], n - mean_n[:, None]
        variance = (w * dp**2).sum(axis=(1, 2))
        curvature = (w * dp * dn).sum(axis=(1, 2)) / np.maximum(variance, 1e-10)
        error = (w * (dn - curvature[:, None, None] * dp) ** 2).sum(axis=(1, 2))
        offset = q - mean_p
        signed = (mean_n * offset).sum(axis=1) + 0.5 * curvature * ((offset**2).sum(axis=1) - variance)
        # Sparse extrapolation grows uncertain with distance; carve only
        # outside a confidence band, while direct depths control the front.
        uncertainty = 1.5 * step + np.sqrt(error) * dist[:, 0]
        good = (np.linalg.norm(mean_n, axis=1) > 0.75) & (error < 0.09)
        field[start : start + len(q)][good] = (uncertainty - signed)[good]
    for outward, intercept in planes:
        np.minimum(field, intercept - queries[:, :2] @ outward, out=field)
    return field


def supported_reflections(depths, outlines, step):
    """Estimate optional bilateral symmetries from unseen-space and surface tests.

    Test every plane against the same measured rays. Returning an empty list
    leaves asymmetric objects on the unconstrained fusion path.
    """
    world = np.concatenate(
        [points[np.linspace(0, len(points) - 1, min(len(points), 90), dtype=int)] for _, _, points in depths]
    )
    width = np.linalg.norm(np.ptp(world[:, :2], axis=0))
    if width < step * 10:
        return []
    trials = []
    for angle in np.arange(0, np.pi, np.pi / 16):
        normal = np.array([np.cos(angle), np.sin(angle), 0.0])
        distance = world @ normal
        lo, hi = np.quantile(distance, [0.01, 0.99])
        # Partial views can place the symmetry plane away from the median
        # of observed points. Evaluate translations throughout the footprint.
        offsets = np.linspace(lo + 0.2 * (hi - lo), hi - 0.10 * (hi - lo), 13)
        mirrors = world[None, :, :] - 2 * (distance[None, :, None] - offsets[:, None, None]) * normal
        vertices = mirrors.reshape(-1, 3)
        inside = silhouette_field(outlines, vertices).reshape(mirrors.shape[:2]) >= -1.75 * step
        match = np.zeros(len(vertices), dtype=bool)
        conflict = np.zeros_like(match)
        for p, depth, _ in depths:
            z, expected = sample(p, vertices, depth)
            tolerance = np.maximum(2.5 * step, 0.012 * expected)
            match |= (z > 0) & (np.abs(z - expected) <= tolerance)
            conflict |= (z > 0) & (z - expected > 1.6 * tolerance)
        distant = abs(distance[None, :] - offsets[:, None]) > 0.07 * width
        count = np.maximum(1, distant.sum(axis=1))
        supported = (distant & match.reshape(inside.shape)).sum(axis=1) / count
        violated = (distant & (~inside | conflict.reshape(inside.shape))).sum(axis=1) / count
        hidden = (distant & inside & ~match.reshape(inside.shape)).sum(axis=1) / count
        valid = (count > len(world) * 0.35) & (supported > 0.27) & (hidden > 0.12) & (violated < 0.10)
        quality = supported - 3 * violated + 0.25 * hidden
        for idx in np.flatnonzero(valid):
            alternatives = offsets[valid & (quality >= quality[idx] - 0.08)]
            uncertainty = np.ptp(alternatives) + (offsets[1] - offsets[0])
            trials.append((quality[idx], normal, offsets[idx], uncertainty))
    selected = []
    for _, normal, offset, uncertainty in sorted(trials, key=lambda trial: trial[0], reverse=True):
        if any(abs(normal @ old) > 0.25 for old, _, _ in selected):
            continue
        selected.append((normal, offset, uncertainty))
        if len(selected) == 2:
            break
    return selected


def rim_envelope(depths, masks, intrinsics, poses, outlines, reflections, height, lattice, step):
    """Bound unseen geometry by measured points and feasible silhouette rims."""
    measured = np.concatenate([cloud[:: max(1, len(cloud) // 400)] for _, _, cloud in depths])
    samples = [measured]
    for normal, offset, _ in reflections:
        mirror = measured - 2 * (measured @ normal - offset)[:, None] * normal
        samples.append(mirror[silhouette_field(outlines, mirror) >= -step])
    levels = np.linspace(0.0, height, 75)
    for mask, intrinsic, pose in zip(masks, intrinsics, poses):
        contour = max(
            cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=cv2.contourArea
        ).reshape(-1, 2)
        x, y = contour[np.linspace(0, len(contour) - 1, min(90, len(contour)), dtype=int)].T
        ray, center = pixel_rays(x, y, intrinsic, pose)
        depth = (levels - center[2]) / np.minimum(-0.001, ray[:, 2:])
        world = center + ray[:, None, :] * depth[:, :, None]
        valid = (silhouette_field(outlines, world.reshape(-1, 3)).reshape(depth.shape) >= -1.5 * step) & (
            depth > 0
        )
        reliable = valid.any(axis=1)
        if reliable.any():
            lower = np.where(valid, depth, np.inf).min(axis=1)[reliable]
            upper = np.where(valid, depth, -np.inf).max(axis=1)[reliable]
            rim = center + ray[reliable] * ((lower + upper) / 2)[:, None]
            samples.append(rim)
    points = np.concatenate(samples)
    # Allow an unsupported rim to extend straight down to its support plane.
    # This is an outer bound only. Cavities and slopes retain the measured field.
    footprint = points.copy()
    footprint[:, 2] = 0
    points = np.vstack((points, footprint))
    angles = np.arange(24) * np.pi / 12
    directions = np.array(
        [[np.cos(a) * np.cos(e), np.sin(a) * np.cos(e), np.sin(e)] for e in (0, 0.5, 1.0) for a in angles]
    )
    limits = (points @ directions.T).max(axis=0) + 2.5 * step
    return (limits - lattice @ directions.T).min(axis=1)


def smooth_support(views, observed, lattice, step):
    """Extend the convex support function in directions without observations.

    Calibrated silhouette tangent planes measure directional extents. A smooth
    spherical interpolation bounds the exterior; measured concavities are
    still represented separately by the projective signed-distance field.
    """
    planes = contour_planes(views)
    normals, supports = planes[:, :3], -planes[:, 3]
    # Occluded or undersegmented outlines can cut through measured 3-D points.
    samples = observed[:: max(1, len(observed) // 1500)]
    visible_bounds = np.quantile(samples @ normals.T, 0.99, axis=0)
    keep = supports >= visible_bounds - 2 * step
    normals, supports = normals[keep], supports[keep]
    if len(supports) < 20:
        return np.full(len(lattice), np.inf)
    high = np.quantile(samples[:, 2], 0.997)
    normals = np.vstack((normals, [0, 0, -1], [0, 0, 1]))
    supports = np.r_[supports, 0.0, high + step]
    # Constant and first degree terms are unpenalized so translations and
    # overall scale are independent of interpolation on the sphere.
    linear = np.column_stack((np.ones(len(normals)), normals))
    trend = np.linalg.lstsq(linear, supports, rcond=None)[0]
    residual = supports - linear @ trend

    def kernel(a, b):
        return np.exp(4 * (np.clip(a @ b.T, -1, 1) - 1))

    coeff = np.linalg.solve(kernel(normals, normals) + 0.045 * np.eye(len(normals)), residual)
    count = 100
    z = 1 - 2 * (np.arange(count) + 0.5) / count
    angle = np.arange(count) * (np.pi * (3 - np.sqrt(5)))
    rho = np.sqrt(1 - z * z)
    axes = np.column_stack((rho * np.cos(angle), rho * np.sin(angle), z))
    inferred = trend[0] + axes @ trend[1:] + kernel(axes, normals) @ coeff
    distance = 1 - np.max(axes @ normals.T, axis=1)
    observed_limit = (samples @ axes.T).max(axis=0)
    size = np.linalg.norm(np.ptp(samples, axis=0))
    limits = np.maximum(observed_limit, inferred + size * 0.10 * distance) + 2 * step
    return (limits - lattice @ axes.T).min(axis=1)


def reconstruct_joint(
    views, center, size, height, model, mode, local_support=False, tracked_table=None, world_up=None,
    up_source=None, *, before_fusion=None, align_display=False, capture_surface=None, array_geometry=False
):
    eyes = np.array([camera_center(view.projection) for view in views])
    separation = np.linalg.norm(eyes[:, None, :] - eyes[None, :, :], axis=-1)
    # Prefer separated camera centers when the stream supplies more frames than needed.
    first, last = np.unravel_index(separation.argmax(), separation.shape)
    order = [first, last]
    for _ in range(min(len(views), {"live": 2, "few": 4, "full": 6}[mode]) - 2):
        distance = separation[:, order].min(axis=1)
        distance[order] = -1.0
        order.append(int(distance.argmax()))
    chosen = [views[i] for i in order]
    live_views = [
        replace(v, projection=v.tracking_projection) if v.tracking_projection is not None else v
        for v in chosen
    ]
    held = 2 if len(chosen) > 2 else None
    images, crops, cameras = depth_inputs(chosen)
    learned = model.match_features(images) if getattr(model, "matcher", None) is not None else []
    refined_poses = False
    map_rig_accepted = None
    if local_support:
        # Use the room around the subject to register the cameras. A tight
        # crop of a flat or glossy item can admit several plausible motions.
        scene_pairs = []
        if learned:
            h, w = chosen[0].image.shape[:2]
            factor = min(1.0, 544 / max(h, w))
            dims = (round(w * factor), round(h * factor))
            scene = [cv2.resize(v.image, dims, interpolation=cv2.INTER_AREA) for v in chosen]
            scale = np.array([w / dims[0], h / dims[1]])
            offsets = []
            for view, camera in zip(chosen, cameras):
                shift = camera[:, :3] @ np.linalg.inv(view.projection[:, :3])
                offsets.append(shift[:2, 2])
            for i, j, a, b in model.match_features(scene):
                scene_pairs.append((i, j, a * scale + offsets[i], b * scale + offsets[j]))
        pairs = scene_pairs + learned
        if pairs and any(v.tracking_projection is not None for v in chosen):
            raw_cameras = [
                (crop[:, :3] @ np.linalg.inv(v.projection[:, :3])) @ live.projection
                for v, crop, live in zip(chosen, cameras, live_views)
            ]
            map_rig_accepted = map_rig_improves(raw_cameras, cameras, pairs)
            if not map_rig_accepted:
                chosen, cameras = list(live_views), raw_cameras
        chosen, cameras, refined_poses = refine_rig(chosen, cameras, pairs)
    if world_up is not None and up_source is None:
        up_source = "imu"
    if local_support and world_up is None and len(chosen) >= 3:
        world_up = estimate_up([v.image for v in chosen], [v.projection for v in chosen])
        if world_up is not None:
            up_source = "vanishing_lines"
    table = support_frame(cameras, crops, learned, center, size, world_up) if local_support else None
    map_plane_used = False
    if tracked_table is not None:
        n, offset = tracked_table
        z = (offset - n[:2] @ center) / n[2]
        if consistent_up(n, world_up) and abs(z) < size and (table is None or abs(n @ table[1] - offset) < 0.035):
            x = np.array([1.0, 0.0, 0.0]) - n * n[0]
            x /= np.linalg.norm(x)
            table = np.column_stack((x, np.cross(n, x), n)), np.r_[center, z]
            map_plane_used = True
    if table is not None:
        axes, origin = table

        def local_camera(p):
            return np.column_stack((p[:, :3] @ axes, p[:, :3] @ origin + p[:, 3]))

        cameras = [local_camera(p) for p in cameras]
        chosen = [replace(v, projection=local_camera(v.projection)) for v in chosen]
        center = np.zeros(2)
    # CPU feature extraction uses only the RGB crops and their masks.
    # Run it while the GPU estimates joint depth from the same exposures.
    with ThreadPoolExecutor(max_workers=1) as pool:
        sift_pairs = pool.submit(foreground_pairs, images, crops)
        maps, confidence, intrinsics, poses = model.infer(images, cameras)
        correspondences = learned + sift_pairs.result()
    h, w = maps.shape[1:]
    masks = [cv2.resize(crop, (w, h), interpolation=cv2.INTER_NEAREST) for crop in crops]
    tracks, landmarks = foreground_scales(images, crops, cameras, intrinsics, poses, maps, correspondences)
    depth_table = (
        depth_support_frame(maps, masks, intrinsics, poses, tracks, center, size, world_up)
        if local_support and table is None
        else None
    )
    if depth_table is not None:
        axes, shift = depth_table
        transform = np.eye(4)
        transform[:3, :3], transform[:3, 3] = axes, shift
        chosen = [replace(v, projection=v.projection @ transform) for v in chosen]
        poses = poses @ transform
        landmarks = (landmarks - shift) @ axes if len(landmarks) else landmarks
        center = np.zeros(2)
        table = depth_table
    anchored = np.isfinite(tracks)
    try:
        scales, errors = table_scale(maps, masks, intrinsics, poses, center, size)
    except ValueError:
        if anchored.sum() < 2:
            raise
        scales = np.full(len(maps), np.median(tracks[anchored]))
        errors = np.full(len(maps), 0.006)
    metric = maps * scales[:, None, None]
    for i in np.flatnonzero(anchored):
        metric[i, masks[i] > 0] *= tracks[i] / scales[i]
    metric = align_with_silhouettes(metric, masks, intrinsics, poses, height, anchored)
    metric = refine_tracked_depth(metric, masks, intrinsics @ poses, landmarks)
    metric, stereo_pixels = refine_depth(images, cameras, intrinsics, poses, masks, metric)
    depths, diagnostics = consistent_depth(
        metric, confidence, masks, intrinsics, poses, center, size, height, errors
    )
    fit_ids = [i for i in range(len(chosen)) if i != held or mode == "few"]
    if len(depths) < max(2, len(fit_ids) - 2):
        print(
            f"Scan depth rejected ({mode}): foreground/inside/overlap/matched={diagnostics}, "
            f"table_error_mm={np.round(errors * 1e3, 1).tolist()}",
            flush=True,
        )
        if sum(inside >= max(60, total * 0.30) for total, inside, _, _ in diagnostics) < 2:
            raise ValueError("物体深度与定位的桌面或扫描范围不符。请检查桌面定位和宽高设置")
        raise ValueError("相机角度间的深度仍不一致。请保持物体静止，让侧面和顶部轮廓清晰入镜")

    # Bound the search by measured surfaces and intersect the calibrated
    # silhouette cones at two resolutions. The selected point only seeds
    # tracking. It imposes no symmetry on the finished object.
    points = np.concatenate([world for _, _, world in depths])
    low, high = np.quantile(points[:, :2], [0.015, 0.985], axis=0)
    anchor = (high + low) / 2
    origin = np.r_[anchor - size, 0.0]
    extent = np.array([size * 2, size * 2, height])
    coarse_step = max(size, height) / 30
    coarse = (
        np.indices(np.ceil(extent / coarse_step).astype(int) + 1, dtype=np.float32).reshape(3, -1).T
        * coarse_step
        + origin
    )
    outlines = []
    for i, view in enumerate(chosen):
        if mode == "full" and i == held:
            continue
        mask = np.ascontiguousarray(view.mask, dtype=np.uint8)
        inside = cv2.distanceTransform(mask, cv2.DIST_L2, 3)
        outside = cv2.distanceTransform(1 - mask, cv2.DIST_L2, 3)
        signed = inside - outside
        intrinsic = cv2.decomposeProjectionMatrix(view.projection)[0]
        focal = np.sqrt(intrinsic[0, 0] * intrinsic[1, 1]) / intrinsic[2, 2]
        # Silhouette absence is only evidence of free space if the depth map
        # actually sees that far. Exclude the table and uncertain boundaries.
        background = cv2.dilate(masks[i], np.ones((3, 3), np.uint8)) == 0
        # Only an interruption *at the tracked contour* can hide part of
        # this subject. Unrelated distant clutter must still bound the hull.
        x, y, mw, mh = cv2.boundingRect(masks[i])
        radius = max(4, min(mw, mh) * .4)
        # OpenCV's 3x3 chamfer distances can be slightly smaller than
        # Euclidean distances. Include that margin before cropping the work.
        pad = int(np.ceil(radius * 1.1)) + 2
        top, left = max(0, y-pad), max(0, x-pad)
        region = np.s_[top:y+mh+pad, left:x+mw+pad]
        patch = metric[i][region]
        fg = masks[i][region].astype(bool) & np.isfinite(patch) & (patch > 0)
        nearest = distance_transform_edt(~fg, return_distances=False, return_indices=True)
        near_depth = patch[tuple(nearest)]
        distance = cv2.distanceTransform((~fg).astype(np.uint8), cv2.DIST_L2, 3)
        interrupted = (distance < radius) & (patch + 0.016 < near_depth)
        slope = poses[i][:, 2] @ np.linalg.inv(intrinsics[i])
        yy, xx = np.ogrid[top:top+patch.shape[0], left:left+patch.shape[1]]
        above_table = (slope[0]*xx + slope[1]*yy + slope[2])*patch - poses[i][:, 2] @ poses[i][:, 3]
        occluder = np.zeros_like(metric[i])
        occluder[region] = np.where(background[region] & interrupted & (above_table > .012), patch, 0.)
        if np.any(occluder):
            # A closer object can interrupt a silhouette. Such an edge cannot
            # determine a tangent plane or pull the reconstructed rim towards it.
            blocked = cv2.dilate((occluder > 0).astype(np.uint8), np.ones((7, 7), np.uint8))
            to_depth = intrinsics[i] @ poses[i][:, :3] @ np.linalg.inv(view.projection[:, :3])
            untrusted = cv2.warpPerspective(blocked, to_depth, mask.shape[::-1],
                                            flags=cv2.WARP_INVERSE_MAP | cv2.INTER_NEAREST)
            chosen[i] = replace(view, occluded_edges=untrusted)
            live_views[i] = replace(live_views[i], occluded_edges=untrusted)
        outlines.append((view.projection, signed, focal, intrinsics[i] @ poses[i], occluder))
    fit = [chosen[i] for i in fit_ids]
    if before_fusion is not None:
        before_fusion()
    near = silhouette_field(outlines, coarse) >= -2 * coarse_step
    if near.sum() < 8:
        raise ValueError("多个视角没有形成共同体积，请确认跟踪的是同一物体")
    base = np.maximum(origin, coarse[near].min(axis=0) - coarse_step)
    end = np.minimum(origin + extent, coarse[near].max(axis=0) + coarse_step)
    step = max(0.0014, max(size, height) / 96)
    counts = np.ceil((end - base) / step).astype(int) + 1
    grid = np.indices(counts, dtype=np.float32).reshape(3, -1).T * step + base
    hull = silhouette_field(outlines, grid)
    keep = np.flatnonzero(hull >= -2 * step)
    field = np.full(len(grid), -2 * step, dtype=np.float32)
    candidates = grid[keep]
    # A projective truncated signed distance behind the first surface is
    # unknown. Never average hidden voxels into another view's free space.
    weighted = np.zeros(len(keep), dtype=np.float32)
    weights = np.zeros_like(weighted)
    hits = np.zeros(len(keep), dtype=np.uint8)
    for projection, depth, _ in depths:
        observed, expected = sample(projection, candidates, depth)
        trunc = np.maximum(3 * step, expected * 0.018)
        sdf = expected - observed
        seen = (observed > 0) & (sdf < trunc)
        weight = np.clip(1 - np.maximum(sdf, 0) / trunc, 0, 1) * seen
        weighted += np.clip(sdf, -trunc, trunc) * weight
        weights += weight
        hits += (observed > 0) & (np.abs(sdf) <= trunc)
    support = float(np.count_nonzero(hits) / max(1, len(keep)))
    if support < 0.07:
        raise ValueError("物体表面深度与多个视角的轮廓不一致")
    tsdf = np.divide(weighted, weights, out=np.full_like(weighted, np.inf), where=weights > 0)
    field[keep] = np.minimum(hull[keep], tsdf + step * 0.5)
    unknown = (weights == 0) & (hull[keep] > -step)
    # Evaluate a coarser implicit field, then interpolate onto the fine grid.
    # Tight visual/depth bounds and observed detail remain at full resolution.
    stride = 3
    coarse_shape = (counts + stride - 1) // stride + 1
    coords = np.array(np.unravel_index(keep[unknown], counts)) / stride
    needed = np.zeros(coarse_shape, dtype=bool)
    needed[tuple(np.rint(coords).astype(int))] = True
    needed = maximum_filter(needed, size=7)
    lattice = np.argwhere(needed)
    implicit = np.full(coarse_shape, np.inf, dtype=np.float32)
    coordinates = lattice * (stride * step) + base
    limit = stride * step * 3
    envelope = np.full(coarse_shape, limit, dtype=np.float32)
    # Surface normals and silhouette envelopes read the same evidence and
    # estimate independent bounds. Join them only at the field intersection.
    with ThreadPoolExecutor(max_workers=1) as pool:
        surface = pool.submit(extrapolate_surface, depths, coordinates, step)
        mirrors = supported_reflections(depths, outlines, step)
        envelope[needed] = rim_envelope(
            depths, masks, intrinsics, poses, outlines, mirrors, height, coordinates, step
        )
        envelope[needed] = np.minimum(envelope[needed], smooth_support(fit, points, coordinates, step))
        implicit[needed] = surface.result()
    valid = np.isfinite(implicit)
    values = np.clip(implicit.reshape(coarse_shape), -limit, limit)
    evidence = gaussian_filter(valid.astype(np.float32), 1.25)
    implicit = gaussian_filter(np.where(valid, values, 0.0), 1.25)
    implicit = np.divide(implicit, evidence, out=np.full_like(implicit, limit), where=evidence > 0.18)
    completion = map_coordinates(implicit, coords, order=1, mode="nearest")
    completion = np.minimum(completion, map_coordinates(envelope, coords, order=1, mode="nearest"))
    for normal, offset, uncertainty in mirrors:
        hidden = candidates[unknown]
        reflected = hidden - 2 * (hidden @ normal - offset)[:, None] * normal
        # Reflected silhouettes constrain the far side even where depth is
        # absent (the reflected ray passes through visible background).
        reflected_hull = silhouette_field(outlines, reflected)
        completion = np.minimum(completion, reflected_hull + 2.5 * step + uncertainty)
        # Only the unobserved side is affected. Require two consistent
        # virtual rays before using evidence of empty space behind the object.
        free_views = np.zeros(len(reflected), dtype=np.uint8)
        margins = np.zeros(len(reflected), dtype=np.float32)
        for p, depth, _ in depths:
            observed, z = sample(p, reflected, depth)
            free = observed - z - np.maximum(2 * step, 0.012 * z) - uncertainty
            free_views += (observed > 0) & (free > 0)
            margins = np.maximum(margins, free)
        carved = free_views >= 2
        completion[carved] = np.minimum(completion[carved], -margins[carved])
    field[keep[unknown]] = np.minimum(field[keep[unknown]], completion)
    field = np.clip(field.reshape(counts) / step, -2, 2)
    # Reduce the area of unsupported, needle-like completions by curvature
    # smoothing. Preserve surfaces observed at mutually consistent depths.
    occupancy = field > 0
    occupied_bounds = find_objects(occupancy, max_label=1)[0]
    if occupied_bounds is None:
        raise ValueError("没有取得完整物体表面，请补拍侧面")
    # The signed-distance blur has a seven-voxel kernel radius and the
    # final isosurface blur needs two more. Keep the full positive set and
    # a halo for both filters, preserving reflection at actual grid edges.
    offset = np.maximum(0, [s.start - 12 for s in occupied_bounds])
    region = tuple(slice(lo, s.stop + 12) for lo, s in zip(offset, occupied_bounds))
    field = np.ascontiguousarray(field[region])
    occupancy = np.ascontiguousarray(occupancy[region])
    original_counts = counts
    counts = np.array(occupancy.shape)
    if unknown.any() and occupancy.any():
        signed = (signed_distance(occupancy, parallel=2) if signed_distance is not None and not occupancy.all()
                  else distance_transform_edt(occupancy) - distance_transform_edt(~occupancy))
        # Reflect across the contacting desk to avoid lifting the flat base.
        rounded = gaussian_filter(signed.astype(np.float32), 1.8, mode="reflect")
        confidence = np.zeros(original_counts, np.float32)
        confidence.ravel()[keep] = np.minimum(hits.astype(np.float32) * 0.5, 1.0)
        confidence = gaussian_filter(confidence[region], 0.8)
        # Erosion is confined to weakly supported convexities. Leave holes,
        # measured creases and the original silhouette bounds intact.
        field = np.minimum(field, confidence * field + (1 - confidence) * np.clip(rounded, -2.0, 2.0))
    occupied = largest_component(field > 0)
    bounds = np.array(np.where(occupied))
    if bounds.shape[1] < 100:
        raise ValueError("没有取得完整物体表面，请补拍侧面")
    if np.any(np.ptp(bounds, axis=1) * step > np.array([size, size, height]) + step):
        raise ValueError("重建尺寸超过扫描范围，请检查宽高上限")
    if np.any(bounds[:2].min(axis=1) == 0) or np.any(bounds.max(axis=1) >= counts - 1):
        raise ValueError("模型碰到扫描范围边缘，请检查宽高上限和桌面定位")
    if base[2] + (bounds[2].min() + offset[2]) * step > 0.010:
        raise ValueError("模型底部与桌面对不上，请检查桌面标定")
    field[(field > 0) & ~occupied] = -1.0
    field = gaussian_filter(np.pad(field, 1, constant_values=-2), 0.55)
    verts, faces, _, _ = marching_cubes(
        field, 0.0, spacing=(step,) * 3, allow_degenerate=False, gradient_direction="ascent"
    )
    verts += base + (offset - 1) * step
    evidence = points
    if len(landmarks) >= 10:
        evidence = np.vstack(
            (points[np.linspace(0, len(points) - 1, min(220, len(points)), dtype=int)], landmarks)
        )
    verts = register_surface(verts, fit, evidence)
    actual_center = (verts.max(axis=0) + verts.min(axis=0)) / 2
    mesh = mesh_format(
        verts, faces, np.median([view.color for view in fit], axis=0), actual_center[:2], fit[0].label,
        array_geometry=True
    )
    exported = np.asarray(mesh["vertices"]) + actual_center
    triangles = np.asarray(mesh["faces"])
    exported = refine_rims(exported, triangles, fit)
    exported, triangles, closed = close_surface(exported, triangles, step)
    if not closed:
        # A quadric edge collapse can pinch a thin rim into crossing sheets.
        # Recover from the original isosurface without asking for another image.
        exported, triangles, closed = close_surface(verts, faces, step, max_faces=5200)
        if closed:
            corrected = refine_rims(exported, triangles, fit)
            if closed_edges(corrected, triangles):
                exported = corrected
    if not closed:
        raise ValueError("网格未形成封闭的实体，当前扫描已保留。可调整侧视角后重新生成")
    # close_surface checks coincident vertices on the world-coordinate export
    # grid. Use that same grid for the origin so recentering cannot round
    # adjacent vertices onto one another at opposite half-grid ties.
    exported = np.round(exported, 7)
    refined_center = np.round((exported.max(axis=0) + exported.min(axis=0)) / 2, 7)
    mesh = mesh_format(exported, triangles, mesh["color"], refined_center[:2], fit[0].label,
                       precision=7, origin=refined_center, array_geometry=array_geometry)
    if not closed_edges(np.asarray(mesh["vertices"]), np.asarray(mesh["faces"])):
        raise ValueError("导出后的网格没有形成闭合实体，当前视角已保留")
    fit_iou = [silhouette_iou(exported, triangles, view) for view in fit]
    held_iou = silhouette_iou(exported, triangles, chosen[held]) if mode == "full" else None
    if (held_iou is not None and held_iou < 0.69) or np.median(fit_iou) < 0.76 or min(fit_iou) < 0.59:
        raise ValueError("模型与实拍轮廓不符，暂未通过验证。请补拍物体边缘清楚的侧视或斜俯视")
    quality = {
        "method": "da3_joint_depth",
        "views": len(chosen),
        "depth_views": len(depths),
        "fusion": "projective_tsdf",
        "closed_surface": bool(closed),
        "feature_aligned_views": int(anchored.sum()),
        "photometric_pixels": stereo_pixels,
        "supported_reflections": len(mirrors),
        "triangulated_observations": len(landmarks),
        "poses_refined": refined_poses,
        "depth_supported_area": measured_area(exported, triangles, depths, step),
        "surface_support": round(support, 3),
        "outline_iou": round(held_iou if held_iou is not None else min(fit_iou), 3),
    }
    if up_source is not None:
        quality["up_source"] = up_source
    if map_rig_accepted is not None:
        quality["map_rig_accepted"] = bool(map_rig_accepted)
    mesh["reconstruction"] = quality
    if all(v.seq is not None for v in chosen):
        quality["frame_seq"] = [v.seq for v in chosen]
    if table is not None:
        axes, origin = table
        xy = np.array(mesh["center_uv_m"])
        contact = origin + axes @ np.r_[xy, 0.0]
        mesh["center_uv_m"] = contact[:2].round(5).tolist()
        # Preserve the measured support for the AR overlay. Physics uses
        # the same upright local mesh on its own level simulated table.
        visual_center = origin + axes @ np.r_[xy, refined_center[2]]
        matrix = np.eye(4)
        matrix[:3, :3], matrix[:3, 3] = axes, visual_center
        mesh["ar_model_matrix"] = matrix.T.flatten().round(7).tolist()
        quality["support_plane_refined"] = True
        quality["support_plane_source"] = (
            "map" if map_plane_used else ("depth" if depth_table is not None else "features")
        )
    if local_support:
        matrix = np.asarray(mesh.get("ar_model_matrix", np.eye(4).T.ravel())).reshape(4, 4).T.copy()
        if table is None:
            matrix[:3, 3] = refined_center
        raw = np.asarray(mesh["vertices"]) @ matrix[:3, :3].T + matrix[:3, 3]
        delta = live_translation(raw, live_views)
        correction = None
        if align_display and (refined_poses or map_rig_accepted):
            correction = refined_display_pose(raw, exported, chosen, live_views, delta)
        if correction is not None:
            # Apply the same coordinate transform to the visual center and
            # the tabletop contact used as the default manipulation target.
            contact = matrix[:3, 3] - matrix[:3, 2] * refined_center[2]
            contact = correction[:3, :3] @ contact + correction[:3, 3]
            mesh["center_uv_m"] = contact[:2].round(5).tolist()
            updated = correction @ matrix
            mesh["ar_model_matrix"] = updated.T.flatten().round(7).tolist()
            quality["live_registration_m"] = round(float(np.linalg.norm(updated[:3, 3] - matrix[:3, 3])), 4)
            quality["live_rig_aligned"] = True
        elif np.any(delta):
            mesh["center_uv_m"] = (np.asarray(mesh["center_uv_m"]) + delta[:2]).round(5).tolist()
            matrix[:3, 3] += delta
            mesh["ar_model_matrix"] = matrix.T.flatten().round(7).tolist()
            quality["live_registration_m"] = round(float(np.linalg.norm(delta)), 4)
    if capture_surface is not None:
        capture_surface(points, refined_center, live_views)
    return mesh
