"""Refine a short calibrated camera sequence using held-out epipolar checks."""

from dataclasses import replace
from itertools import combinations

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation


def foreground_view_hint(views):
    """Return the acquisition instruction for the failed parallax check, or None when ready."""
    sideways = "保持物体居中，沿桌边向有空间的一侧平移手机"
    eyes, rays, diameters = [], [], []
    for view in views:
        contours = cv2.findContours(view.mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
        if not contours:
            return "让整个物体轮廓回到画面内"
        hull = cv2.convexHull(max(contours, key=cv2.contourArea)).reshape(-1, 2)
        if len(hull) < 3:
            return "靠近一些，让物体边缘清楚入镜"
        inverse = np.linalg.inv(view.projection[:, :3])
        center = cv2.minAreaRect(hull)[0]
        ray = inverse @ np.r_[center, 1.]
        ray /= np.linalg.norm(ray)
        boundary = np.c_[hull, np.ones(len(hull))] @ inverse.T
        boundary /= np.linalg.norm(boundary, axis=1, keepdims=True)
        diameters.append(2 * np.quantile(np.arccos(np.clip(boundary @ ray, -1, 1)), .9))
        rays.append(ray)
        eyes.append(-inverse @ view.projection[:, 3])
    rays, eyes = np.asarray(rays), np.asarray(eyes)
    transverse = np.eye(3) - rays[:, :, None] * rays[:, None, :]
    target = np.linalg.lstsq(transverse.sum(axis=0),
                             np.einsum("nij,nj->i", transverse, eyes), rcond=None)[0]
    bearings = target - eyes
    if np.any(np.einsum("ij,ij->i", bearings, rays) <= 0):
        return sideways
    bearings /= np.linalg.norm(bearings, axis=1, keepdims=True)
    angles = np.arccos(np.clip(bearings @ bearings.T, -1, 1))
    diameter = np.median(diameters)
    spread = angles.max()
    if spread < max(np.deg2rad(15), diameter):
        return sideways
    distinct = False
    for i, j, k in combinations(range(len(views)), 3):
        if min(angles[i,j], angles[i,k], angles[j,k]) < max(np.deg2rad(4), diameter / 4):
            continue
        distinct = True
        # A wide lateral sweep can resolve the depth even from one side.
        # For a shorter sweep, check the third camera's distance from the
        # line of the other two on the unit sphere, relative to object size.
        a, b, c = bearings[[i, j, k]]
        longest = max(np.linalg.norm(a-b), np.linalg.norm(b-c), np.linalg.norm(a-c))
        altitude = np.linalg.norm(np.cross(b-a, c-a)) / longest
        if altitude >= diameter / 4 or spread >= 3 * diameter:
            return None
    if not distinct:
        return sideways
    # Bearings point from each camera to the object. A nearly overhead
    # capture needs an oblique side view; a low sweep needs height.
    if np.median(-bearings[:,2]) > np.sin(np.deg2rad(50)):
        return "沿桌边把手机降低一些，让物体侧壁进入画面"
    return "已取得侧向视角，稍微抬高手机，让顶面和侧面一起入镜"


def vertical_lines(frame, camera):
    """Return world-frame line constraints without retaining the camera image."""
    detector = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD)
    h, w = frame.shape[:2]
    s = min(1.0, 448 / max(h, w))
    gray = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    detected = detector.detect(gray)[0]
    if detected is None:
        return None
    seg = detected.reshape(-1, 2, 2) / s
    length = np.linalg.norm(seg[:, 1] - seg[:, 0], axis=1)
    keep = length > np.hypot(h, w) * 0.045
    seg, length = seg[keep], length[keep]
    endpoints = np.concatenate((seg, np.ones((*seg.shape[:2], 1))), axis=2)
    n = np.cross(endpoints[:, 0], endpoints[:, 1]) @ camera[:, :3]
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    ray = endpoints.mean(axis=1) @ np.linalg.inv(camera[:, :3]).T
    ray /= np.maximum(np.linalg.norm(ray, axis=1, keepdims=True), 1e-12)
    # Weak normal from the initial desktop limits the search to upright lines.
    useful = abs(n[:, 2]) < 0.5
    if not useful.any():
        return None
    return n[useful], ray[useful], np.sqrt(length[useful])


def estimate_up(images, cameras):
    return common_vertical([vertical_lines(image, camera) for image, camera in zip(images, cameras)])


def common_vertical(observations):
    lines, rays, weights, camera_ids = [], [], [], []
    for i, sample in enumerate(observations):
        if sample is None:
            continue
        n, ray, weight = sample
        lines.extend(n)
        rays.extend(ray)
        weights.extend(weight)
        camera_ids.extend([i] * len(n))
    if len(lines) < 14 or len(set(camera_ids)) < 2:
        return None
    n, r, weight, frames = map(np.array, (lines, rays, weights, camera_ids))
    rng = np.random.default_rng(198)
    a, b = n[rng.integers(len(n), size=(2, 700))]
    normals = np.cross(a, b)
    norms = np.linalg.norm(normals, axis=1)
    normals /= np.maximum(norms[:, None], 1e-10)
    normals *= np.where(normals[:, 2:] >= 0, 1, -1)
    normals = normals[(norms > 0.20) & (normals[:, 2] > 0.89)]
    if not len(normals):
        return None

    def aligned(axes):
        tangent = np.sqrt(np.maximum(0.0, 1 - (r @ axes.T) ** 2))
        return abs(n @ axes.T) < np.sin(np.deg2rad(2.5)) * tangent

    scores = aligned(normals)
    votes = np.array(
        [weight[frames == j] @ scores[frames == j] / weight[frames == j].sum() for j in np.unique(frames)]
    )
    idx = np.argmax(votes.mean(axis=0))
    keep = scores[:, idx]
    if keep.sum() < 10 or np.count_nonzero(votes[:, idx] > 0.16) < max(2, len(votes) - 1):
        return None
    _, spread, basis = np.linalg.svd(n[keep] * np.sqrt(weight[keep, None]), full_matrices=False)
    if spread[1] < 0.10 * spread[0]:
        return None
    axis = basis[-1] * np.sign(basis[-1, 2])
    return axis


def consistent_up(normals, up):
    """A horizontal support must agree with the independently observed vertical."""
    if up is None:
        return np.ones(np.shape(normals)[:-1], dtype=bool)
    return normals @ up >= np.cos(np.deg2rad(9.0))


def horizontal_support(cloud, target, ids, normal, center, size):
    """Estimate just the offset once gravity or room lines constrain orientation."""
    heights = cloud @ normal
    candidates = np.quantile(heights, np.linspace(0.02, 0.98, 50))
    inliers = abs(heights[:, None] - candidates) < 0.006
    votes = np.array([inliers[ids == i].mean(axis=0) for i in np.unique(ids)])
    eligible = (votes > 0.26).sum(axis=0) >= max(1, len(votes) - 1)
    if len(target) >= 12:
        bottom = np.quantile(target @ normal, 0.07) - candidates
        eligible &= (bottom >= -0.010) & (bottom < size * 0.45)
    if not eligible.any():
        return None
    best = np.argmax(np.where(eligible, votes.mean(axis=0), -1.0))
    patch = cloud[inliers[:, best]]
    if len(patch) < 18 or votes[:, best].mean() < 0.36:
        return None
    spread = np.linalg.svd(patch - patch.mean(axis=0), compute_uv=False)
    if spread[1] / np.sqrt(len(patch)) < 0.018:
        return None
    offset = np.median(patch @ normal)
    z = (offset - normal[:2] @ center) / normal[2]
    if abs(z) > size:
        return None
    axis = np.array([1.0, 0.0, 0.0]) - normal * normal[0]
    axis /= np.linalg.norm(axis)
    return np.column_stack((axis, np.cross(normal, axis), normal)), np.r_[center, z]


def support_frame(cameras, masks, matches, center, size, up=None):
    """Recover a local support plane from static features outside the target."""
    background, foreground = [], []
    kernel = np.ones((5, 5), np.uint8)
    inside = [cv2.erode(mask, kernel).astype(bool) for mask in masks]
    outside = [cv2.dilate(mask, kernel) == 0 for mask in masks]
    eyes = [cv2.decomposeProjectionMatrix(p)[2].ravel() for p in cameras]
    eyes = [eye[:3] / eye[3] for eye in eyes]
    for i, j, a, b in matches:
        if len(a) < 4:
            continue
        homogeneous = cv2.triangulatePoints(cameras[i], cameras[j], a.T.astype(float), b.T.astype(float)).T
        ok = abs(homogeneous[:, 3]) > 1e-9
        points = homogeneous[:, :3] / np.where(ok, homogeneous[:, 3], 1.0)[:, None]
        rays_a, rays_b = points - eyes[i], points - eyes[j]
        ok &= (rays_a * rays_b).sum(axis=1) < np.cos(np.deg2rad(3)) * np.linalg.norm(
            rays_a, axis=1
        ) * np.linalg.norm(rays_b, axis=1)
        bg, fg = ok.copy(), ok.copy()
        for idx, pixels in ((i, a), (j, b)):
            x, y = np.rint(pixels).astype(int).T
            h, w = masks[idx].shape
            q = points @ cameras[idx][:, :3].T + cameras[idx][:, 3]
            ok &= (q[:, 2] > 0.10) & (
                np.linalg.norm(q[:, :2] / np.maximum(q[:, 2:], 1e-8) - pixels, axis=1) < 1.5
            )
            ok &= (x >= 0) & (y >= 0) & (x < w) & (y < h)
            xy = (np.clip(y, 0, h - 1), np.clip(x, 0, w - 1))
            bg &= outside[idx][xy]
            fg &= inside[idx][xy]
        if (ok & bg).any():
            background.append(points[ok & bg])
        if (ok & fg).any():
            foreground.append(points[ok & fg])
    if len(background) < 2:
        return None
    target = np.concatenate(foreground) if foreground else np.empty((0, 3))
    target = target[np.linalg.norm(target[:, :2] - center, axis=1) < 1.5 * size]
    if len(target) >= 12:
        center = np.median(target[:, :2], axis=0)
    cloud = np.concatenate(background)
    cloud = cloud[(np.linalg.norm(cloud[:, :2] - center, axis=1) < size * 1.55) & (abs(cloud[:, 2]) < size)]
    _, idx = np.unique(np.floor(cloud / 0.005), axis=0, return_index=True)
    cloud = cloud[idx]
    if len(cloud) < 20:
        return None
    if up is not None:
        result = horizontal_support(cloud, target, np.zeros(len(cloud), int), up, center, size)
        if result is not None:
            return result
    rng = np.random.default_rng(194)
    a, b, c = cloud[rng.integers(len(cloud), size=(3, 400))]
    normals = np.cross(b - a, c - a)
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-8)
    normals *= np.where(normals[:, 2:] >= 0, 1, -1)
    valid = (normals[:, 2] > 0.90) & consistent_up(normals, up)
    if not valid.any():
        return None
    normals = normals[valid]
    d = (normals * a[valid]).sum(axis=1)
    scores = abs(cloud @ normals.T - d) < 0.005
    votes = scores.sum(axis=0)
    if len(target) >= 12:
        # A nearby shelf or the top of another item can have many more
        # features than the desk. A support must lie below the selected surface.
        lower = np.quantile(target @ normals.T - d, 0.08, axis=0)
        votes = np.where((lower >= -0.012) & (lower < size * 0.65), votes, 0)
    if not votes.any():
        return None
    chosen = scores[:, votes.argmax()]
    if chosen.sum() < max(18, 0.32 * len(cloud)):
        return None
    patch = cloud[chosen]
    centroid = patch.mean(axis=0)
    _, spread, directions = np.linalg.svd(patch - centroid, full_matrices=False)
    if spread[1] / np.sqrt(len(patch)) < 0.015 or np.linalg.norm(centroid[:2] - center) > size:
        return None
    n = directions[-1] * np.sign(directions[-1, 2])
    z = (n @ centroid - n[:2] @ center) / n[2]
    if not consistent_up(n, up) or n[2] < 0.90 or abs(z) > size or (n[2] > 0.999 and abs(z) < 0.003):
        return None
    x = np.array([1.0, 0.0, 0.0]) - n * n[0]
    x /= np.linalg.norm(x)
    return np.column_stack((x, np.cross(n, x), n)), np.r_[center, z]


def depth_support_frame(maps, masks, intrinsics, poses, scales, center, size, up=None):
    """Find a common physical support in depth patches bordering the subject."""
    background, foreground, view_ids = [], [], []
    for i in np.flatnonzero(np.isfinite(scales)):
        left, top, width, height = cv2.boundingRect(masks[i])
        if width == 0 or height == 0:
            continue
        radius = max(width, height) * 0.85
        # OpenCV's 3x3 chamfer axis cost is ~0.955 pixels. Retain
        # the entire eligible ring plus neighbors for the depth gradient.
        pad = int(np.ceil(radius / 0.95)) + 2
        x0, y0 = max(0, left - pad), max(0, top - pad)
        region = np.s_[y0:top+height+pad, x0:left+width+pad]
        mask = masks[i][region]
        depth = maps[i][region] * scales[i]
        y, x = np.indices(depth.shape)
        y += y0
        x += x0
        rays = np.stack((x, y, np.ones_like(x)), axis=-1) @ np.linalg.inv(intrinsics[i]).T
        world = (rays * depth[..., None] - poses[i][:, 3]) @ poses[i][:, :3]
        valid = np.isfinite(world).all(axis=2) & (depth > 0)
        fg = valid & cv2.erode(mask, np.ones((3, 3), np.uint8)).astype(bool)
        if fg.sum() < 40:
            continue
        target = world[fg]
        xy = np.median(target[:, :2], axis=0)
        if np.linalg.norm(xy - center) > size * 1.5:
            continue
        dy, dx = np.gradient(world, axis=(0, 1))
        n = np.cross(dy, dx)
        flat = abs(n[..., 2]) > np.linalg.norm(n, axis=2) * 0.84
        distance = cv2.distanceTransform((mask == 0).astype(np.uint8), cv2.DIST_L2, 3)
        valid &= flat & (distance > 3) & (distance < radius)
        valid &= (np.linalg.norm(world[..., :2] - xy, axis=2) < size) & (abs(world[..., 2]) < size)
        patch = world[valid]
        if len(patch) < 45:
            continue
        patch = patch[np.linspace(0, len(patch) - 1, min(240, len(patch)), dtype=int)]
        background.append(patch)
        view_ids.extend([i] * len(patch))
        foreground.append(target[np.linspace(0, len(target) - 1, 100, dtype=int)])
    if len(background) < 2:
        return None
    xyz, target, view_ids = np.concatenate(background), np.concatenate(foreground), np.array(view_ids)
    if up is not None:
        result = horizontal_support(xyz, target, view_ids, up, np.median(target[:, :2], axis=0), size)
        if result is not None:
            return result
    rng = np.random.default_rng(71)
    a, b, c = xyz[rng.integers(len(xyz), size=(3, 200))]
    n = np.cross(b - a, c - a)
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    n *= np.where(n[:, 2:] >= 0, 1, -1)
    keep = (n[:, 2] > 0.85) & consistent_up(n, up)
    if not keep.any():
        return None
    n = n[keep]
    offset = (a[keep] * n).sum(axis=1)
    base = np.quantile(target @ n.T - offset, 0.06, axis=0)
    inliers = abs(xyz @ n.T - offset) < 0.006
    fractions = np.array([inliers[view_ids == idx].mean(axis=0) for idx in np.unique(view_ids)])
    votes = fractions.mean(axis=0)
    eligible = (fractions > 0.28).sum(axis=0) >= max(2, len(background) - 1)
    eligible &= (base > -0.009) & (base < size * 0.38)
    if not eligible.any():
        return None
    best = np.argmax(np.where(eligible, votes, -1))
    if votes[best] < 0.45:
        return None
    patch = xyz[inliers[:, best]]
    centroid = patch.mean(axis=0)
    _, spread, directions = np.linalg.svd(patch - centroid, full_matrices=False)
    if spread[1] / np.sqrt(len(patch)) < 0.015:
        return None
    normal = directions[-1] * np.sign(directions[-1, 2])
    xy = np.median(target[:, :2], axis=0)
    z = (normal @ centroid - normal[:2] @ xy) / normal[2]
    if (
        not consistent_up(normal, up)
        or normal[2] < 0.85
        or abs(z) > size * 0.65
        or (normal[2] > 0.999 and abs(z) < 0.003)
    ):
        return None
    xaxis = np.array([1.0, 0.0, 0.0]) - normal * normal[0]
    xaxis /= np.linalg.norm(xaxis)
    return np.column_stack((xaxis, np.cross(normal, xaxis), normal)), np.r_[xy, z]


def map_rig_improves(original, updated, pairs):
    """Validate a group of independently resected cameras on measured image pairs."""
    def sampson(first, second, xy, uv):
        eye = np.r_[-np.linalg.solve(first[:, :3], first[:, 3]), 1.0]
        e = second @ eye
        if np.linalg.norm(e) < 1e-8:
            return np.full(len(xy), np.inf)
        cross = np.array([[0, -e[2], e[1]], [e[2], 0, -e[0]], [-e[1], e[0], 0]])
        f = cross @ second @ np.linalg.pinv(first)
        a = np.column_stack((xy, np.ones(len(xy))))
        b = np.column_stack((uv, np.ones(len(uv))))
        fb, fa = b @ f, a @ f.T
        return abs((b * fa).sum(axis=1)) / np.maximum(1e-12, np.sqrt(
            (fb[:, :2]**2 + fa[:, :2]**2).sum(axis=1)))

    scores = {}
    for i, j, xy, uv in pairs:
        if len(xy) < 18:
            continue
        old, new = [sampson(c[i], c[j], xy, uv) for c in (original, updated)]
        valid = np.minimum(old, new) < 3.0
        if valid.sum() >= 18:
            scores.setdefault((i, j), []).append([np.median(old[valid]), np.median(new[valid])])
    if len(scores) < 2:
        return False
    old, new = np.array([np.mean(group, axis=0) for group in scores.values()]).T
    return np.median(old-new) > max(0.08, 0.12*np.median(old)) and (new < old).sum() > len(old)/2


def refine_rig(views, cameras, matches):
    if len(views) < 3 or not matches:
        return views, cameras, False
    intrinsics, full, rotations, centers = [], [], [], []
    for view, camera in zip(views, cameras):
        k, r, h = cv2.decomposeProjectionMatrix(camera)[:3]
        intrinsics.append(k / k[2, 2])
        k = cv2.decomposeProjectionMatrix(view.projection)[0]
        full.append(k / k[2, 2])
        rotations.append(r)
        centers.append(h[:3, 0] / h[3, 0])
    centers = np.asarray(centers)
    tracks = []
    pairs = []
    for i, j, a, b in matches:
        if len(a) < 18:
            continue
        _, inliers = cv2.findFundamentalMat(a, b, cv2.USAC_MAGSAC, 1.4, 0.999, 1200)
        if inliers is None:
            continue
        keep = np.flatnonzero(inliers.ravel())
        if len(keep) < 18:
            continue
        keep = keep[np.linspace(0, len(keep) - 1, min(120, len(keep)), dtype=int)]

        def rays(p, k):
            return np.column_stack((p, np.ones(len(p)))) @ np.linalg.inv(k).T

        tracks.append(
            (
                i,
                j,
                rays(a[keep], intrinsics[i]),
                rays(b[keep], intrinsics[j]),
                np.sqrt(intrinsics[i][0, 0] * intrinsics[j][0, 0]),
            )
        )
        pairs.append((i, j))
    if len(set(x for pair in pairs for x in pair)) < len(views) or len(pairs) < len(views) - 1:
        return views, cameras, False
    baseline = np.linalg.norm(centers[:, None] - centers[None, :], axis=2).max()

    if baseline < 1e-6:
        return views, cameras, False
    source, destination = np.array(pairs).T
    selected = {verify: [] for verify in (True, False)}
    for i, j, x, y, focal in tracks:
        held = np.arange(len(x)) % 4 == 0
        for verify in selected:
            mask = held if verify else ~held
            selected[verify].append((x[mask], y[mask], focal))

    def transforms(params):
        batch = np.asarray(params).reshape(-1, len(views) - 1, 6)
        changes = np.pad(batch, ((0, 0), (1, 0), (0, 0)))
        delta = Rotation.from_rotvec(changes[..., :3].reshape(-1, 3)).as_matrix()
        rr = delta.reshape(len(batch), len(views), 3, 3) @ rotations
        return rr, centers + changes[..., 3:] * baseline

    def residual_batch(params, verify=False):
        rr, cc = transforms(params)
        r = rr[:, destination] @ rr[:, source].swapaxes(-1, -2)
        t = (rr[:, destination] @ (cc[:, source] - cc[:, destination])[..., None])[..., 0]
        # Columns of E are t cross the columns of the relative rotation.
        essential = np.cross(t[..., None, :], r.swapaxes(-1, -2)).swapaxes(-1, -2)
        errors = []
        for pair, (x, y, focal) in enumerate(selected[verify]):
            e = essential[:, pair]
            forward = x @ e.swapaxes(-1, -2)
            backward = y @ e
            denominator = np.sqrt((forward[..., :2] ** 2 + backward[..., :2] ** 2).sum(axis=-1))
            errors.append(focal * (y * forward).sum(axis=-1) / np.maximum(denominator, 1e-8))
        if not verify:
            prior = np.tile([60, 60, 60, 18, 18, 18], len(views) - 1)
            errors.append(params * prior)
            initial_length = np.linalg.norm(centers[0] - centers[1])
            errors.append(
                ((np.linalg.norm(cc[:, 0] - cc[:, 1], axis=1) - initial_length) * 60 / baseline)[:, None]
            )
        return np.concatenate(errors, axis=1)

    def residual(params, verify=False):
        return residual_batch(params[None], verify)[0]

    def jacobian(params):
        step = 1e-7
        values = residual_batch(params + np.vstack((np.zeros_like(params), np.eye(len(params)) * step)))
        return ((values[1:] - values[0]) / step).T

    initial = np.zeros(6 * (len(views) - 1))
    before = np.median(abs(residual(initial, True)))
    if before < 0.85:
        return views, cameras, False
    limits = np.tile([0.10, 0.10, 0.10, 0.18, 0.18, 0.18], len(views) - 1)
    solution = least_squares(
        residual, initial, jac=jacobian, bounds=(-limits, limits), loss="soft_l1", f_scale=1.3, max_nfev=16
    )
    after = np.median(abs(residual(solution.x, True)))
    if after > min(1.7, 0.78 * before):
        return views, cameras, False
    rr, cc = transforms(solution.x)
    rr, cc = rr[0], cc[0]
    # Epipolar constraints have a free similarity transform. Align the
    # refined rig to the complete live trajectory before projecting it in AR.
    original = np.asarray(rotations)
    alignment = Rotation.from_matrix(original.transpose(0, 2, 1) @ rr).mean().as_matrix()
    lengths = np.linalg.norm(centers[:, None] - centers[None, :], axis=2)
    good = np.triu(lengths > baseline * 0.25, 1)
    adjusted = np.linalg.norm(cc[:, None] - cc[None, :], axis=2)
    scale = np.median(lengths[good] / np.maximum(adjusted[good], 1e-8))
    cc = centers.mean(axis=0) + (cc - cc.mean(axis=0)) @ alignment.T * scale
    rr = rr @ alignment.T
    poses = [np.column_stack((r, -r @ c)) for r, c in zip(rr, cc)]
    return (
        [replace(v, projection=k @ p) for v, k, p in zip(views, full, poses)],
        [k @ p for k, p in zip(intrinsics, poses)],
        True,
    )
