"""Fit a category-independent generated mesh to the retained silhouettes and scan depths."""

import itertools
import cv2
import numpy as np
import open3d as o3d
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation


def unit(vector):
    return vector / max(1e-12, np.linalg.norm(vector))


def model_transform(mesh):
    if "ar_model_matrix" in mesh:
        return np.array(mesh["ar_model_matrix"]).reshape(4, 4).T.copy()
    matrix = np.eye(4)
    matrix[:3, 3] = [*mesh["center_uv_m"], mesh["dimensions_m"][2] / 2]
    return matrix


def mask_planes(camera, mask, occlusion):
    directions = np.column_stack(
        (np.cos(np.arange(32) * np.pi / 16), np.sin(np.arange(32) * np.pi / 16))
    )
    contours = cv2.findContours(
        mask.astype("uint8"), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
    )[0]
    xy = max(contours, key=cv2.contourArea).reshape(-1, 2)
    projection = xy @ directions.T
    limits = projection.max(axis=0)
    x, y = xy.T
    clear = (
        (occlusion[y, x] == 0)
        & (x > 1)
        & (x < mask.shape[1] - 2)
        & (y > 1)
        & (y < mask.shape[0] - 2)
    )
    active = ((projection > limits - 1.5) & clear[:, None]).any(axis=0)
    planes = directions @ camera[:2] - limits[:, None] * camera[2]
    planes = planes[active]
    return planes / np.linalg.norm(planes[:, :3], axis=1)[:, None]


def initial_rotations(camera, baseline):
    _, cam_rotation = cv2.decomposeProjectionMatrix(camera)[:2]
    right = cam_rotation[0].copy()
    right[2] = 0
    right = unit(right)
    up = np.array([0.0, 0.0, 1.0])
    flat = np.stack([right, np.cross(up, right), up])
    _, pca = np.linalg.eigh(np.cov(baseline[:, :2].T))
    major = np.r_[pca[:, -1], 0.0]
    dominant = np.stack([major, np.cross(up, major), up])
    for basis in (cam_rotation, flat, dominant):
        for perm in itertools.permutations(range(3)):
            for sign in itertools.product((-1, 1), repeat=3):
                candidate = np.array(sign)[:, None] * basis[list(perm)]
                if np.linalg.det(candidate) > 0:
                    yield candidate


def fit_shape(source, base, cameras, masks, occlusion):
    planes = np.concatenate(
        [mask_planes(p, m, o) for p, m, o in zip(cameras, masks, occlusion)]
    )
    center = (np.min(base, axis=0) + np.max(base, axis=0)) / 2
    span = np.linalg.norm(np.ptp(base, axis=0))
    # Work in scan diagonals. The final row anchors the lowest vertex at the support plane.
    offsets = (planes[:, 3] + planes[:, :3] @ center) / span
    offsets = np.r_[offsets, (base[:, 2].min() - center[2]) / span]
    normals = np.vstack([planes[:, :3], [0, 0, -1]])
    weights = np.ones(len(normals))
    weights[-1] = np.sqrt(len(planes) * 0.22)
    verts = np.asarray(source.vertices)
    verts = (verts - (verts.min(0) + verts.max(0)) / 2) / np.linalg.norm(
        np.ptp(verts, axis=0)
    )
    extremal = verts[ConvexHull(verts).vertices]
    # Uniform directional support retains far more silhouette information than random vertex sampling.
    ids = np.arange(240)
    z = (ids + 0.5) * 2 / len(ids) - 1
    phi = ids * np.pi * (3 - np.sqrt(5))
    sphere = np.c_[
        np.sqrt(1 - z * z) * np.cos(phi), np.sqrt(1 - z * z) * np.sin(phi), z
    ]
    sites = extremal[np.unique(np.argmax(extremal @ sphere.T, axis=0))]

    def refine(basis, iterations, fine):
        rotation, translation, stretch = basis
        points = extremal if fine else sites
        for _ in range(iterations):
            scaled = points * np.exp(stretch)
            oriented = scaled @ rotation
            support = oriented @ normals.T
            ix = support.argmax(axis=0)
            residual = support[ix, np.arange(len(ix))] + normals @ translation + offsets
            robust = weights * np.sqrt(
                np.minimum(1, 0.02 / np.maximum(np.abs(residual), 1e-10))
            )
            gradients = np.c_[
                np.cross(oriented[ix], normals),
                normals,
                scaled[ix] * (normals @ rotation.T),
            ]
            regularizer = np.diag([0.07] * 3 + [0.03] * 3 + [0.09] * 3)
            axis_prior = 0.37 * (np.eye(3) - np.ones((3, 3)) / 3)
            matrix = np.vstack(
                [
                    gradients * robust[:, None],
                    regularizer,
                    np.c_[np.zeros((3, 6)), axis_prior],
                ]
            )
            target = np.r_[-residual * robust, np.zeros(9), -axis_prior @ stretch]
            step = np.linalg.lstsq(matrix, target, rcond=None)[0]
            rotation = (
                rotation
                @ Rotation.from_rotvec(np.clip(step[:3], -0.18, 0.18)).as_matrix().T
            )
            translation = np.clip(
                translation + np.clip(step[3:6], -0.12, 0.12), -0.8, 0.8
            )
            stretch = np.clip(stretch + np.clip(step[6:], -0.16, 0.16), -0.9, 0.9)
            if np.linalg.norm(step) < 0.0005:
                break
        values = (
            (points * np.exp(stretch) @ rotation @ normals.T).max(0)
            + normals @ translation
            + offsets
        )
        score = np.mean(
            weights**2
            * np.where(abs(values) < 0.02, values**2, 0.04 * abs(values) - 0.0004)
        )
        score += 0.37**2 * np.sum((stretch - stretch.mean()) ** 2) / len(normals)
        return score, (rotation, translation, stretch)

    initial = [
        (r, np.zeros(3), np.zeros(3)) for r in initial_rotations(cameras[0], base)
    ]
    coarse = sorted([refine(x, 3, False) for x in initial], key=lambda v: v[0])
    refined = sorted([refine(x, 12, False) for _, x in coarse[:5]], key=lambda v: v[0])
    score, (r, shift, stretch) = refine(refined[0][1], 6, True)
    return (verts * np.exp(stretch) @ r + shift) * span + center, float(score)


def scene(v, f):
    out = o3d.t.geometry.RaycastingScene(nthreads=2)
    out.add_triangles(
        np.ascontiguousarray(v, dtype="f"), np.ascontiguousarray(f, dtype="uint32")
    )
    return out


def acquire_rays(base, faces, cams, masks):
    data = []
    target = scene(base, faces)
    for p, m in zip(cams, masks):
        y, x = np.where(cv2.erode(m.astype("uint8"), np.ones((3, 3), np.uint8)) > 0)
        i = np.linspace(0, len(x) - 1, min(350, len(x)), dtype=int)
        eye = -np.linalg.solve(p[:, :3], p[:, 3])
        unit = np.c_[x[i], y[i], np.ones(len(i))] @ np.linalg.inv(p[:, :3]).T
        unit /= np.linalg.norm(unit, axis=1)[:, None]
        rays = np.c_[np.broadcast_to(eye, unit.shape), unit].astype("f")
        hit = target.cast_rays(rays, nthreads=2)["t_hit"].numpy()
        data.append((rays[np.isfinite(hit)], hit[np.isfinite(hit)]))
    return (np.concatenate(x) for x in zip(*data))


def refine(v, f, base, faces, cams, masks, occ):
    rays, observed = acquire_rays(base, faces, cams, masks)
    scale = np.linalg.norm(np.ptp(base, axis=0))
    center = (v.max(0) + v.min(0)) / 2
    axes = np.eye(3)
    axes[:2, :2] = np.linalg.eigh(np.cov(v[:, :2].T))[1]
    rows = (v - center) @ axes / scale
    plane = np.vstack([mask_planes(p, m, o) for p, m, o in zip(cams, masks, occ)])
    rotation = np.eye(3)
    stretch, shift = np.zeros(3), np.zeros(3)
    for _ in range(10):
        basis = axes.T @ rotation
        oriented = (rows * np.exp(stretch)) @ basis
        v = (oriented + shift) * scale + center
        pred = scene(v, f).cast_rays(rays, nthreads=2)
        t = pred["t_hit"].numpy()
        normals = pred["primitive_normals"].numpy()
        keep = np.isfinite(t) & (np.abs((normals * rays[:, 3:]).sum(axis=1)) > 0.2)
        if keep.sum() < 32:
            break
        normals = normals[keep]
        samples = (
            rays[keep, :3] + t[keep, None] * rays[keep, 3:] - center
        ) / scale - shift
        residual = (
            (observed[keep] - t[keep]) / scale * (rays[keep, 3:] * normals).sum(1)
        )
        jac = np.c_[
            np.cross(samples, normals),
            normals,
            (samples @ basis.T) * (normals @ basis.T),
        ]
        w = np.sqrt(
            np.minimum(1, 0.025 / np.maximum(abs(residual), 1e-9)) / len(samples)
        )
        proj = v @ plane[:, :3].T + plane[:, 3]
        ix = proj.argmax(0)
        contour = -proj[ix, np.arange(len(ix))] / scale
        side = np.c_[
            np.cross(oriented[ix], plane[:, :3]),
            plane[:, :3],
            rows[ix] * np.exp(stretch) * (plane[:, :3] @ basis.T),
        ]
        sw = np.sqrt(
            0.8 * np.minimum(1, 0.02 / np.maximum(abs(contour), 1e-9)) / len(plane)
        )
        floor = np.argmin(v[:, 2])
        up = np.array([0.0, 0.0, 1.0])
        fj = np.r_[
            np.cross(oriented[floor], up),
            up,
            rows[floor] * np.exp(stretch) * (up @ basis.T),
        ]
        prior = np.diag([0.055] * 3 + [0.12] * 3 + [0.075] * 3)
        step = np.linalg.lstsq(
            np.vstack([jac * w[:, None], side * sw[:, None], 0.6 * fj, prior]),
            np.r_[
                residual * w,
                contour * sw,
                -0.6 * v[floor, 2] / scale,
                -prior
                @ np.r_[Rotation.from_matrix(rotation.T).as_rotvec(), shift, stretch],
            ],
            rcond=None,
        )[0]
        rotation = (
            rotation
            @ Rotation.from_rotvec(np.clip(step[:3], -0.12, 0.12)).as_matrix().T
        )
        shift = np.clip(shift + step[3:6], -0.24, 0.24)
        stretch = np.clip(stretch + step[6:], -0.36, 0.36)
        if np.linalg.norm(step) < 0.001:
            break
    return ((rows * np.exp(stretch)) @ axes.T @ rotation + shift) * scale + center
