"""Register an object mesh to calibrated silhouettes and measured surface points."""

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

try:
    from manifold3d import Manifold, Mesh64
except ImportError:
    Manifold = Mesh64 = None
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix

try:
    from numba import njit
except ImportError:
    njit = None


def _fill_interiors(image, triangles):
    """Fill a union, including intersecting triangles and both face windings."""
    height, width = image.shape
    for tri in triangles:
        ymin = max(0, min(tri[0, 1], tri[1, 1], tri[2, 1]))
        ymax = min(height - 1, max(tri[0, 1], tri[1, 1], tri[2, 1]))
        for y in range(ymin, ymax + 1):
            left, right = np.inf, -np.inf
            for j in range(3):
                x0, y0 = tri[j]
                x1, y1 = tri[(j + 1) % 3]
                if y0 == y1 or y < min(y0, y1) or y > max(y0, y1):
                    continue
                x = x0 + (y - y0) * (x1 - x0) / (y1 - y0)
                left = min(left, x)
                right = max(right, x)
            if left <= right:
                lo = max(0, int(np.ceil(left)))
                hi = min(width - 1, int(np.floor(right)))
                if lo <= hi:
                    image[y, lo : hi + 1] = 1


_compiled_fill = njit(cache=True, nogil=True)(_fill_interiors) if njit else None


def rasterize(shape, triangles):
    image = np.zeros(shape, np.uint8)
    triangles = np.ascontiguousarray(triangles, dtype=np.int32)
    if _compiled_fill is None:
        for tri in triangles:
            cv2.fillConvexPoly(image, tri, 1)
    else:
        _compiled_fill(image, triangles)
        # Retain OpenCV's integer line convention on subpixel-width faces.
        cv2.polylines(image, triangles, True, 1)
    return image


def closed_edges(vertices, faces):
    """Check the indexed surface after coincident exported vertices are welded."""
    _, index = np.unique(np.round(vertices, 7), axis=0, return_inverse=True)
    triangles = index[faces]
    a = triangles.ravel()
    b = triangles[:, [1, 2, 0]].ravel()
    order = len(vertices)
    directed = np.sort(a * order + b)
    if (np.any(a == b) or np.any(directed[1:] == directed[:-1])
            or not np.array_equal(directed, np.sort(b * order + a))):
        return False
    tri = (vertices - vertices.mean(axis=0))[faces]
    return np.einsum("ij,ij->", tri[:, 0], np.cross(tri[:, 1], tri[:, 2])) > 0


def close_surface(vertices, faces, step, max_faces=None):
    """Resolve coincident sheets left by decimation without filling genuine holes."""
    limit = len(faces) if max_faces is None else max_faces
    if len(faces) <= limit and closed_edges(vertices, faces):
        return vertices, faces, True
    if Manifold is None:
        raise ValueError("当前网格需要拓扑修复。请在感知服务安装 manifold3d 后重新生成")
    solid = Manifold(Mesh64(np.ascontiguousarray(vertices, dtype=np.float64),
                            np.ascontiguousarray(faces, dtype=np.uint64)))
    if solid.is_empty():
        return vertices, faces, False
    parts = solid.decompose()
    largest = max(parts, key=lambda part: part.volume())
    # Keep real cavities. Discard only detached components below one voxel.
    if sum(abs(part.volume()) for part in parts) - abs(largest.volume()) < step**3:
        solid = largest
    tolerances = (0., .04, .12, .25) if len(faces) <= limit else (.20, .35, .55, .8, 1.)
    for factor in tolerances:
        cleaned = solid.simplify(factor * step).to_mesh64()
        v, f = np.asarray(cleaned.vert_properties[:, :3]), np.asarray(cleaned.tri_verts, dtype=int)
        if not 12 <= len(f) <= limit:
            continue
        if closed_edges(v, f):
            return v, f, True
        # Manifold can represent two separate vertex fans touching at one
        # coordinate. A consumer welding those coordinates would reopen the
        # singular edge. Separate each fan towards its own one-ring centroid.
        _, index, counts = np.unique(v.round(7), axis=0, return_inverse=True, return_counts=True)
        touching = counts[index] > 1
        if not touching.any():
            continue
        ids = f.ravel()
        centers = v[f].mean(axis=1)
        accumulated = np.column_stack([
            np.bincount(ids, weights=np.repeat(c, 3), minlength=len(v)) for c in centers.T])
        inward = accumulated[touching] / np.maximum(1, np.bincount(ids, minlength=len(v))[touching, None]) - v[touching]
        distance = np.linalg.norm(inward, axis=1, keepdims=True)
        moved = v.copy()
        moved[touching] += inward * np.minimum(.02, .01 * step / np.maximum(distance, 1e-12))
        if closed_edges(moved, f):
            return moved, f, True
    return vertices, faces, False


def contour_planes(views, return_ids=False):
    angles = np.arange(24) * np.pi / 12
    directions = np.column_stack((np.cos(angles), np.sin(angles)))
    planes = []
    ids = []
    for i, view in enumerate(views):
        outline = cv2.findContours(view.mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
        polygon = max(outline, key=cv2.contourArea).reshape(-1, 2)
        projected = polygon @ directions.T
        support = projected.max(axis=0)
        visible = np.ones(len(directions), dtype=bool)
        if view.occluded_edges is not None:
            clear = view.occluded_edges[polygon[:, 1], polygon[:, 0]] == 0
            visible = ((projected >= support - 1.0) & clear[:, None]).any(axis=0)
        constraint = directions[visible] @ view.projection[:2] - support[visible, None] * view.projection[2]
        planes.extend(constraint / np.linalg.norm(constraint[:, :3], axis=1, keepdims=True))
        ids.extend([i] * len(constraint))
    planes = np.asarray(planes).reshape(-1, 4)
    return (planes, np.asarray(ids, dtype=int)) if return_ids else planes


def live_translation(vertices, views):
    """Register a finished shape to the poses actually used by the AR display."""
    planes, ids = contour_planes(views, return_ids=True)
    usable = [i for i in range(len(views)) if np.count_nonzero(ids == i) >= 8]
    if len(usable) < 2:
        return np.zeros(3)
    n = planes[:, :3]
    # For a rigid translation the change in each supporting plane distance
    # is exactly n·delta, independent of which vertex touches the contour.
    target = -(vertices @ n.T).max(axis=0) - planes[:, 3]
    diagonal = np.linalg.norm(np.ptp(vertices, axis=0))
    # Stabilize poorly constrained directions without damping a translation
    # already observed from several independent contour normals.
    _, singular, basis = np.linalg.svd(n, full_matrices=False)
    prior = np.sqrt(np.maximum(0.0, 1.0 - singular**2))[:, None] * basis
    delta = np.zeros(3)
    for _ in range(5):
        residual = target - n @ delta
        weight = np.sqrt(np.minimum(1.0, 0.025 * diagonal / np.maximum(abs(residual), 1e-9)))
        delta = np.linalg.lstsq(
            np.vstack((weight[:, None] * n, prior)), np.r_[weight * target, np.zeros(3)], rcond=None
        )[0]
    if np.linalg.norm(delta) > 0.4 * diagonal:
        return np.zeros(3)
    before = np.array([np.median(abs(target[ids == i])) for i in usable])
    residual = target - n @ delta
    after = np.array([np.median(abs(residual[ids == i])) for i in usable])
    if np.median(after) > 0.88 * np.median(before) or np.count_nonzero(after < before) < 2:
        return np.zeros(3)
    return delta


def refined_display_pose(world, fitted, fitted_views, live_views, initial_translation):
    """Transfer a refined camera rig's object pose to the live tracking cameras."""
    span = np.linalg.norm(np.ptp(world, axis=0))
    if span < 1e-6 or len(fitted_views) < 3:
        return None
    pivot = (world.min(axis=0) + world.max(axis=0)) / 2
    ids = np.linspace(0, len(world) - 1, min(320, len(world)), dtype=int)
    points = world[ids] - pivot
    cameras = np.stack([view.projection for view in live_views])
    targets = []
    sizes = []
    for source, live in zip(fitted_views, live_views):
        q = fitted[ids] @ source.projection[:, :3].T + source.projection[:, 3]
        if not np.isfinite(q).all() or (q[:, 2] <= .01).any():
            return None
        targets.append(q[:, :2] / q[:, 2:])
        sizes.append(max(1, *cv2.boundingRect(live.mask)[2:]))
    targets = np.asarray(targets)
    sizes = np.asarray(sizes)[:, None, None]
    start = np.r_[initial_translation / span, np.zeros(3)]

    def residual(params):
        rotation = Rotation.from_rotvec(params[3:]).as_matrix()
        moved = points @ rotation.T + pivot + params[:3] * span
        projected = moved @ cameras[:, :, :3].transpose(0, 2, 1) + cameras[:, None, :, 3]
        differences = (projected[:, :, :2] / np.maximum(projected[:, :, 2:], .01) - targets) / sizes
        return np.r_[differences.ravel(), .12 * np.sqrt(len(ids)) * (params - start)]

    fit = least_squares(residual, start, loss="soft_l1", f_scale=.012, max_nfev=15)
    if (not np.isfinite(fit.x).all() or np.linalg.norm(fit.x[:3] - start[:3]) > .16 or
            np.linalg.norm(fit.x[3:]) > .16):
        return None
    before = np.linalg.norm(residual(start)[:-6].reshape(len(cameras), -1, 2), axis=2).mean(axis=1)
    after = np.linalg.norm(fit.fun[:-6].reshape(len(cameras), -1, 2), axis=2).mean(axis=1)
    if np.count_nonzero(after < before) <= len(cameras) // 2 or after.mean() >= before.mean():
        return None
    pose = np.eye(4)
    pose[:3, :3] = Rotation.from_rotvec(fit.x[3:]).as_matrix()
    pose[:3, 3] = pivot - pose[:3, :3] @ pivot + fit.x[:3] * span
    return pose


def register_surface(vertices, views, evidence, allow_deformation=0.12):
    """Iteratively solve contact with observed contour planes and depth points."""
    origin = (vertices.min(axis=0) + vertices.max(axis=0)) / 2
    diameter = np.linalg.norm(np.ptp(vertices, axis=0))
    local = (vertices - origin) / diameter
    selected = np.linspace(0, len(local) - 1, min(1500, len(local)), dtype=int)
    points = local[selected]
    homogeneous = np.column_stack((points, np.ones(len(points))))
    measured = (evidence - origin) / diameter
    measured = measured[np.linspace(0, len(measured) - 1, min(220, len(measured)), dtype=int)]
    planes = contour_planes(views)
    if len(planes) < 12:
        return vertices
    normals = planes[:, :3]
    targets = -(planes[:, 3] + normals @ origin) / diameter
    transform = np.eye(4)[:3].copy()
    identity = transform.copy()
    eyes = []
    for view in views:
        center = cv2.decomposeProjectionMatrix(view.projection)[2].ravel()
        direction = center[:3] / center[3] - origin
        eyes.append(direction / np.linalg.norm(direction))
    eigen, axes = np.linalg.eigh(np.eye(3) - np.asarray(eyes).T @ eyes / len(eyes))
    # Contour shifts poorly constrain deformation along a common viewing ray.
    # Stiffen that dimension as the capture baseline narrows.
    penalty = np.sqrt(np.maximum(0.03, 0.65 / np.maximum(eigen, 0.025) - 1))
    nullspace = np.kron((axes * penalty).T, np.eye(4))
    for _ in range(6):
        world = homogeneous @ transform.T
        indices = (world @ normals.T).argmax(axis=0)
        matrix = (normals[:, :, None] * homogeneous[indices, None, :]).reshape(-1, 12)
        residual = targets - matrix @ transform.ravel()
        robust = np.sqrt(np.minimum(1.0, 0.025 / np.maximum(abs(residual), 1e-8)))
        matrix = matrix * robust[:, None]
        rhs = residual * robust
        distances, nearest = cKDTree(world).query(measured)
        usable = distances < 0.085
        if usable.any():
            basis = homogeneous[nearest[usable]]
            rows = np.einsum("ij,nk->nijk", np.eye(3), basis).reshape(-1, 12)
            matrix = np.vstack((matrix, 0.30 * rows))
            rhs = np.r_[rhs, 0.30 * (measured[usable] - world[nearest[usable]]).ravel()]
        weight = 0.12 / allow_deformation
        # Penalize an affine warp, and enforce contact with the known table.
        floor = np.zeros((1, 12))
        floor[0, 8:] = homogeneous[world[:, 2].argmin()]
        matrix = np.vstack((matrix, weight * np.eye(12), nullspace, 5 * floor))
        rhs = np.r_[
            rhs,
            weight * (identity - transform).ravel(),
            nullspace @ (identity - transform).ravel(),
            5 * (-origin[2] / diameter - world[:, 2].min()),
        ]
        # Preserve the calibrated support plane during every iteration. In a
        # same-side scan a free affine fit trades height for horizontal shear.
        columns = [0, 1, 2, 3, 4, 5, 6, 7, 10, 11]
        delta = np.zeros(12)
        delta[columns] = np.linalg.lstsq(matrix[:, columns], rhs, rcond=None)[0]
        delta = delta.reshape(3, 4)
        transform += 0.75 * delta
        if np.linalg.norm(delta) < 0.001:
            break
    singular = np.linalg.svd(transform[:, :3], compute_uv=False)
    if (
        np.max(abs(singular - 1)) > 2.5 * allow_deformation
        or np.linalg.norm(transform[:, 3]) > allow_deformation
        or np.linalg.det(transform[:, :3]) <= 0
    ):
        return vertices
    fitted = (local @ transform[:, :3].T + transform[:, 3]) * diameter + origin
    fitted[:, 2] -= fitted[:, 2].min()
    return fitted


def refine_rims(vertices, faces, views):
    """Distribute calibrated silhouette corrections across adjacent vertices."""
    origins = vertices.copy()
    extent = np.linalg.norm(np.ptp(vertices, axis=0))
    edges = np.concatenate((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]))
    adjacency = coo_matrix((np.ones(len(edges)), edges.T), shape=(len(vertices), len(vertices))).tocsr()
    adjacency = adjacency + adjacency.T
    degree = np.maximum(1, np.asarray(adjacency.sum(axis=1)))
    references = []
    for view in views:
        boundary = max(
            cv2.findContours(view.mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=cv2.contourArea
        ).reshape(-1, 2)
        if view.occluded_edges is not None:
            boundary = boundary[view.occluded_edges[boundary[:, 1], boundary[:, 0]] == 0]
        references.append(cKDTree(boundary))
    # Vertices on the outline of a convex projection are guaranteed visible.
    # For concavities also use points on the rasterized projected contour.
    for _ in range(2):
        target = np.zeros_like(vertices)
        weights = np.zeros((len(vertices), 1))
        for view, tree in zip(views, references):
            p = view.projection
            h = vertices @ p[:, :3].T + p[:, 3]
            xy = h[:, :2] / h[:, 2:]
            low = np.floor(xy.min(axis=0)).astype(int) - 3
            dims = np.ceil(xy.max(axis=0)).astype(int) - low + 4
            if (dims > np.array(view.mask.shape[::-1]) * 2).any():
                continue
            position = np.rint(xy - low).astype(np.int32)
            raster = rasterize(tuple(dims[::-1]), position[faces])
            inside = cv2.distanceTransform(raster, cv2.DIST_L2, 3)
            indices = np.flatnonzero(inside[position[:, 1], position[:, 0]] <= 1.5)
            if view.occluded_edges is not None:
                hh, ww = view.occluded_edges.shape
                pix = np.rint(xy[indices]).astype(int)
                indices = indices[
                    view.occluded_edges[pix[:, 1].clip(0, hh - 1), pix[:, 0].clip(0, ww - 1)] == 0
                ]
            if not len(indices):
                continue
            distance, nearest = tree.query(xy[indices])
            usable = distance <= max(3.0, min(dims) * 0.13)
            ids = indices[usable]
            pixels = xy[ids]
            residual = tree.data[nearest[usable]] - pixels
            jac = (p[None, :2, :3] - pixels[:, :, None] * p[2, :3]) / h[ids, 2, None, None]
            normal = np.einsum("nij,ni->nj", jac, residual)
            length = np.linalg.norm(normal, axis=1)
            normal /= np.maximum(length[:, None], 1e-8)
            gain = np.linalg.norm(np.einsum("nij,nj->ni", jac, normal), axis=1)
            target[ids] += normal * (distance[usable] / np.maximum(gain, 1.0))[:, None]
            weights[ids] += 1
        correction = target / (weights + 0.2)
        # Diffuse displacements, not vertex positions, preserving measured
        # creases, holes and detail away from the corrected contours.
        for _ in range(9):
            correction = (target + 1.8 * (adjacency @ correction) / degree) / (weights + 2.0)
        vertices = vertices + 0.8 * correction
        offset = vertices - origins
        vertices = (
            origins
            + offset
            * np.minimum(1.0, 0.05 * extent / np.maximum(1e-8, np.linalg.norm(offset, axis=1)))[:, None]
        )
        vertices[:, 2] = np.maximum(0.0, vertices[:, 2])
    return vertices
