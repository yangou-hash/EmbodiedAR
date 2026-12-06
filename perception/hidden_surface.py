"""Constrain a shape prior to faces behind the first visible surface in every capture."""

import numpy as np
import open3d as o3d
import trimesh
from numba import njit
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra


@njit(cache=True)
def _trace_faces(xy, z, faces, depth, identifiers, verify, tolerance):
    """Rasterize perspective-correct depth or reject a face in front of a saved layer."""
    height, width = depth.shape
    for index, triangle in enumerate(faces):
        ia, ib, ic = triangle
        a, b, c = xy[ia], xy[ib], xy[ic]
        bx, by = b - a
        cx, cy = c - a
        determinant = bx * cy - by * cx
        if abs(determinant) < 1e-10:
            continue
        y0 = max(0, int(np.ceil(min(a[1], b[1], c[1]))))
        y1 = min(height, int(np.floor(max(a[1], b[1], c[1]))) + 1)
        x0 = max(0, int(np.ceil(min(a[0], b[0], c[0]))))
        x1 = min(width, int(np.floor(max(a[0], b[0], c[0]))) + 1)
        for y in range(y0, y1):
            for x in range(x0, x1):
                u = ((x - a[0]) * cy - (y - a[1]) * cx) / determinant
                v = (bx * (y - a[1]) - by * (x - a[0])) / determinant
                if min(u, v, 1 - u - v) < 0:
                    continue
                distance = 1 / ((1 - u - v) / z[ia] + u / z[ib] + v / z[ic])
                if verify:
                    if distance < depth[y, x] - tolerance:
                        return False
                elif distance < depth[y, x]:
                    depth[y, x] = distance
                    identifiers[y, x] = index
    return True


def raster(xy, z, faces, height, width):
    depth = np.full((height, width), np.inf)
    identifiers = np.full((height, width), -1, np.int32)
    _trace_faces(xy, z, faces, depth, identifiers, False, 0.0)
    return depth, identifiers


def hidden_faces_fit(xy, z, faces, reference, tolerance):
    # Every originally visible triangle has its vertices pinned. Only a
    # changed face reaching a nearer pixel could change the first layer.
    return _trace_faces(
        xy, z, faces, reference, np.empty((0, 0), np.int32), True, tolerance
    )


def layers(vertices, faces, cameras):
    data = []
    for camera in cameras:
        q = vertices @ camera[:, :3].T + camera[:, 3]
        xy = q[:, :2] / q[:, 2:] * 2
        origin = np.floor(xy.min(axis=0)).astype(int) - 3
        w, h = np.ceil(xy.max(axis=0)).astype(int) - origin + 4
        depth, ids = raster(xy - origin, q[:, 2], faces, h, w)
        data.append((origin, depth, ids))
    return data


def displacement(prior_vertices, prior_faces, vertices, base, span, taper, graph):
    scene = o3d.t.geometry.RaycastingScene(nthreads=2)
    scene.add_triangles(np.float32(prior_vertices), np.uint32(prior_faces))
    near = scene.compute_closest_points(np.float32(vertices), nthreads=2)
    offset = near["points"].numpy() - vertices
    normals = base.vertex_normals
    agreement = np.abs((normals * near["primitive_normals"].numpy()).sum(axis=1))
    step = np.clip((normals * offset).sum(axis=1), -0.085 * span, 0.085 * span)
    step *= taper * np.clip((agreement - 0.25) / 0.5, 0, 1)
    adjacency = graph.copy()
    adjacency.data[:] = 1
    degree = np.maximum(1, adjacency.sum(axis=1).A1)
    for _ in range(3):
        step = 0.5 * step + 0.5 * taper * (adjacency @ step) / degree
    delta = normals * step[:, None]
    for _ in range(3):
        delta = (
            0.5 * delta + 0.5 * taper[:, None] * (adjacency @ delta) / degree[:, None]
        )
    return delta


def limit_face_displacement(vertices, faces, delta, base, valid_faces, *, limit_angle):
    """Back off locally where a displacement collapses or turns a triangle."""
    delta = delta.copy()
    for _ in range(18):
        trial = (vertices + delta)[faces]
        cross = np.cross(trial[:, 1] - trial[:, 0], trial[:, 2] - trial[:, 0])
        minimum = 0.4 * base.area_faces
        if limit_angle:
            minimum = np.maximum(minimum, 0.25 * np.linalg.norm(cross, axis=1))
        bad = valid_faces & (np.einsum("ij,ij->i", cross, base.face_normals) < minimum)
        if not bad.any():
            break
        delta[np.unique(faces[bad])] *= 0.5
    return delta


def complete_hidden_surface(
    vertices, faces, cameras, span, prior_vertices, prior_faces
):
    reference = layers(vertices, faces, cameras)
    visible = np.unique(np.concatenate([ids[ids >= 0] for _, _, ids in reference]))
    pinned = np.unique(faces[visible])
    base = trimesh.Trimesh(vertices, faces, process=False)
    edges = base.edges_unique
    edges = np.vstack((edges, edges[:, ::-1]))
    graph = csr_matrix(
        (
            np.linalg.norm(vertices[edges[:, 0]] - vertices[edges[:, 1]], axis=1),
            edges.T,
        ),
        shape=(len(vertices),) * 2,
    )
    away = dijkstra(graph, indices=pinned, min_only=True)
    taper = np.clip((away / span - 0.018) / 0.09, 0, 1)
    taper *= np.clip((vertices[:, 2] / span - 0.012) / 0.04, 0, 1)
    delta = displacement(
        prior_vertices, prior_faces, vertices, base, span, taper, graph
    )
    valid_faces = base.area_faces > span**2 * 1e-12
    changed = np.any(delta != 0, axis=1)
    if changed[pinned].any():
        raise ValueError("Surface completion moved a visible vertex")
    changed_faces = faces[changed[faces].any(axis=1)]
    if np.linalg.norm(delta, axis=1).max() < span * 0.001:
        return None, 0
    for limit_angle in (False, True):
        limited = limit_face_displacement(
            vertices, faces, delta, base, valid_faces, limit_angle=limit_angle
        )
        result = validate_displacement(
            vertices,
            faces,
            limited,
            base,
            valid_faces,
            changed_faces,
            cameras,
            reference,
            span,
        )
        if result[0] is not None:
            return result
    return None, 0


def validate_displacement(
    vertices, faces, delta, base, valid_faces, changed_faces, cameras, reference, span
):
    for strength in (1.0, 0.5, 0.25, 0.125):
        if np.linalg.norm(delta, axis=1).max() * strength < span * 0.001:
            break
        moved = vertices + delta * strength
        surface = trimesh.Trimesh(moved, faces, process=False)
        if np.any(
            (surface.face_normals[valid_faces] * base.face_normals[valid_faces]).sum(
                axis=1
            )
            < 0.25
        ):
            continue
        clean = trimesh.Trimesh(moved, faces, process=True)
        if not clean.is_volume:
            continue
        verified_views = 0
        for camera, (origin, depth, _) in zip(cameras, reference):
            q = moved @ camera[:, :3].T + camera[:, 3]
            xy = q[:, :2] / q[:, 2:] * 2 - origin
            if (xy.min(axis=0) < 0).any() or (
                xy.max(axis=0) >= depth.shape[::-1]
            ).any():
                break
            if not hidden_faces_fit(xy, q[:, 2], changed_faces, depth, span * 1.0e-6):
                break
            verified_views += 1
        if verified_views != len(cameras):
            continue
        changed_count = int(
            (np.linalg.norm(delta, axis=1) * strength > span * 0.001).sum()
        )
        return vertices + strength * delta, changed_count
    return None, 0
