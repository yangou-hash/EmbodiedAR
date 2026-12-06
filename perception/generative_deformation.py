"""Fit a smooth control lattice to measured first-hit depths and foreground outlines."""

from itertools import product
import numpy as np
from scipy.spatial import ConvexHull
import trimesh
from .generative_registration import acquire_rays, mask_planes, scene


def weights(points, lower, upper, dim):
    local = np.clip((points - lower) / (upper - lower) * (dim - 1), 0, dim - 1 - 1e-9)
    cell = local.astype(int)
    frac = local - cell
    basis = np.zeros((len(points), dim**3))
    for bits in product((0, 1), repeat=3):
        indices = np.ravel_multi_index((cell + bits).T, (dim,) * 3)
        basis[np.arange(len(points)), indices] = np.where(bits, frac, 1 - frac).prod(1)
    return basis


def deform(v, f, ref, rf, cameras, masks, occlusion):
    scale = np.linalg.norm(np.ptp(ref, axis=0))
    lower, upper = v.min(0) - 0.035 * scale, v.max(0) + 0.035 * scale
    dim = 4
    grid = np.arange(dim**3).reshape((dim,) * 3)
    basis = weights(v, lower, upper, dim)
    rays, depth = acquire_rays(ref, rf, cameras, masks)
    planes = np.vstack(
        [mask_planes(p, m, o) for p, m, o in zip(cameras, masks, occlusion)]
    )
    normals = planes[:, :3]
    # Both the observed masks and the registered depth mesh constrain visible boundaries.
    observed = 0.55 * (ref @ normals.T + planes[:, 3]).max(0)
    edges = np.concatenate(
        [
            np.stack((a[:-1].ravel(), a[1:].ravel()), axis=1)
            for a in [np.moveaxis(grid, axis, 0) for axis in range(3)]
        ]
    )
    smooth = np.eye(dim**3)[edges[:, 0]] - np.eye(dim**3)[edges[:, 1]]
    eye = np.eye(dim**3)
    reg = np.kron(
        np.vstack(
            (0.13 * eye / np.sqrt(len(eye)), 0.50 * smooth / np.sqrt(len(smooth)))
        ),
        np.eye(3),
    )
    nodes = np.zeros((dim**3, 3))
    base_normal = trimesh.Trimesh(v, f, process=False).face_normals
    hull = np.unique(ConvexHull(v).simplices)
    for _ in range(5):
        moved = v + basis @ nodes * scale
        trace = scene(moved, f).cast_rays(rays, nthreads=2)
        t = trace["t_hit"].numpy()
        keep = np.isfinite(t)
        ns = trace["primitive_normals"].numpy()[keep]
        direction = (ns * rays[keep, 3:]).sum(1)
        ids = trace["primitive_ids"].numpy()[keep]
        uv = trace["primitive_uvs"].numpy()[keep]
        triangle_basis = basis[f[ids]]
        hit_basis = (triangle_basis * np.c_[1 - uv.sum(1), uv][:, :, None]).sum(1)
        err = (depth[keep] - t[keep]) * direction / scale
        weight = np.sqrt(
            np.minimum(1, 0.035 / np.maximum(abs(err), 1e-10))
            * np.minimum(1, abs(direction) * 2)
            / max(len(err), 1)
        )
        ray_j = (hit_basis[:, :, None] * ns[:, None, :]).reshape(len(ns), -1)
        scores = moved[hull] @ normals.T + planes[:, 3]
        idx = hull[scores.argmax(0)]
        contour_error = (observed - scores.max(0)) / scale
        contour_j = (basis[idx, :, None] * normals[:, None, :]).reshape(len(idx), -1)
        contour_w = np.sqrt(
            0.70
            * np.minimum(1, 0.02 / np.maximum(abs(contour_error), 1e-10))
            / len(idx)
        )
        bottom = moved[:, 2].argmin()
        table_j = (basis[bottom, :, None] * np.array([0.0, 0.0, 1.0])).ravel()
        design = np.vstack(
            [
                ray_j * weight[:, None],
                contour_j * contour_w[:, None],
                0.4 * table_j,
                reg,
            ]
        )
        residual = np.r_[
            err * weight,
            contour_error * contour_w,
            0.4 * (ref[:, 2].min() - moved[bottom, 2]) / scale,
            -reg @ nodes.ravel(),
        ]
        step = np.linalg.solve(
            design.T @ design + np.eye(design.shape[1]) * 1e-5, design.T @ residual
        ).reshape(-1, 3)
        trial = np.clip(nodes + step, -0.12, 0.12)
        for factor in (1.0, 0.5, 0.25, 0.125):
            next_nodes = nodes + (trial - nodes) * factor
            trial_v = v + basis @ next_nodes * scale
            tri = trial_v[f]
            areas = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
            if np.all(
                (areas * base_normal).sum(1) >= 0.2 * np.linalg.norm(areas, axis=1)
            ):
                nodes = next_nodes
                break
        else:
            break
    return v + basis @ nodes * scale
