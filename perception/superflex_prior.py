"""Partial point-cloud completion using the official SuperFlex model and parameters."""

from pathlib import Path
import sys
from time import perf_counter
from types import ModuleType
import numpy as np
import torch
import trimesh
from omegaconf import OmegaConf
from manifold3d import Manifold, Mesh64, OpType
from .hidden_surface import complete_hidden_surface, hidden_faces_fit, raster
from .surface_registration import closed_edges


def voxelize(features, coords, r):
    x, y, z = coords.long().unbind(1)
    b, c, n = features.shape
    batch_offset = torch.arange(b, device=features.device)[:, None] * r**3
    ids = (batch_offset + x * r * r + y * r + z).flatten()
    # Keep the reduction order fixed within each voxel. Small changes from
    # atomic sums can flip a later mesh visibility decision on repeated scans.
    order = torch.argsort(ids, stable=True)
    occupied, counts = torch.unique_consecutive(ids[order], return_counts=True)
    values = features.transpose(1, 2).reshape(b * n, c)[order]
    means = torch.segment_reduce(values, "mean", lengths=counts)
    dense = features.new_zeros((b * r**3, c))
    dense.index_copy_(0, occupied, means)
    return dense.reshape(b, r, r, r, c).permute(0, 4, 1, 2, 3).contiguous()


def devoxelize(features, coords, r, training):
    grid = (coords.flip(1).transpose(1, 2) * (2 / (r - 1)) - 1)[:, :, None, None, :]
    return torch.nn.functional.grid_sample(
        features, grid, align_corners=True, padding_mode="border"
    )[:, :, :, 0, 0]


def mesh_union(handler):
    # Upstream's visualization grid repeats its seam and both poles. Build
    # each closed component from one ring per latitude and one vertex per pole.
    r = 29
    solids = []
    for idx in np.flatnonzero(handler.exist[0].reshape(-1) > 0.5):
        vertices, _ = handler._superquadric_mesh(
            handler.scale[0, idx],
            handler.exponents[0, idx],
            handler.rotation[0, idx],
            handler.translation[0, idx],
            handler.tapering[0, idx],
            handler.bending[0, idx],
            r,
        )
        grid = vertices.reshape(r, r, 3)
        unique = np.vstack(
            (
                grid[0].mean(axis=0),
                grid[1:-1, :-1].reshape(-1, 3),
                grid[-1].mean(axis=0),
            )
        )
        ring = np.arange(1, len(unique) - 1).reshape(r - 2, r - 1)
        nxt = np.roll(ring, -1, axis=1)
        a, b = ring[:-1].ravel(), nxt[:-1].ravel()
        c, d = ring[1:].ravel(), nxt[1:].ravel()
        faces = np.vstack(
            (
                np.c_[a, b, c],
                np.c_[c, b, d],
                np.c_[np.zeros(r - 1, int), nxt[0], ring[0]],
                np.c_[np.full(r - 1, len(unique) - 1), ring[-1], nxt[-1]],
            )
        )
        surface = trimesh.Trimesh(unique, faces, process=False)
        if surface.volume < 0:
            surface.invert()
        if not surface.is_volume:
            raise ValueError("Invalid primitive surface")
        solids.append(
            Manifold(
                Mesh64(
                    np.array(surface.vertices),
                    np.asarray(surface.faces, dtype=np.uint64),
                )
            )
        )
    union = Manifold.batch_boolean(solids, OpType.Add)
    if union.is_empty():
        raise ValueError("Empty predicted union")
    merged = union.simplify(0.0004).to_mesh64()
    result = trimesh.Trimesh(
        np.array(merged.vert_properties[:, :3]),
        np.array(merged.tri_verts),
        process=True,
    )
    if not result.is_volume:
        raise ValueError("Open predicted union")
    return result


def predict(model, handler_class, device, cloud, vertices):
    span = np.linalg.norm(np.ptp(vertices, axis=0))
    lo, hi = vertices.min(axis=0) - span * 0.04, vertices.max(axis=0) + span * 0.04
    cloud = cloud[((cloud >= lo) & (cloud <= hi)).all(axis=1)]
    # Spatial subsampling stops a large face from being repeated once per source view.
    _, sites = np.unique(np.floor(cloud / (span / 150)), axis=0, return_index=True)
    if len(sites) < 16:
        raise ValueError("Too few distinct measured points")
    rng = np.random.default_rng(42)
    points = cloud[rng.choice(sites, 4096, replace=len(sites) < 4096)]
    shift = points.mean(axis=0)
    scale = 2 * np.max(abs(points - shift))
    z_to_y = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]])
    points = (points - shift) @ z_to_y.T / scale
    X = torch.tensor(points, dtype=torch.float32, device=device)[None]
    with torch.inference_mode():
        data = model(X)
        data = {k: v.cpu() if torch.is_tensor(v) else v for k, v in data.items()}
        handler = handler_class.from_outdict(data, X.cpu(), ["scan"])
        pred = mesh_union(handler)
    verts = np.asarray(pred.vertices) @ z_to_y * scale + shift
    return verts, np.asarray(pred.faces), int((handler.exist[0] > 0.5).sum())


class HiddenPrior:
    """Use the official SuperFlex robust checkpoint to complete an existing scan."""

    def __init__(self, folder, device):
        root = Path(folder).resolve()
        self.device = torch.device(device)
        sys.path.insert(0, str(root / "superflex-main"))
        # Upstream's default PVCNN layer JIT-compiles CUDA on import. Its
        # inference API only needs voxel averaging and trilinear sampling.
        ops = ModuleType("superflex.functional")
        ops.avg_voxelize = voxelize
        ops.trilinear_devoxelize = devoxelize
        sys.modules.setdefault(ops.__name__, ops)
        from superflex.superflex import SuperFlex
        from superflex.utils.predictions_handler import PredictionHandler

        self.handler_class = PredictionHandler
        self.model = (
            SuperFlex(OmegaConf.load(root / "weights/config.yaml").superflex)
            .to(self.device)
            .eval()
        )
        state = torch.load(
            root / "weights/ckpt.pt", map_location="cpu", weights_only=True
        )["model_state_dict"]
        if set(self.model.state_dict()) != set(state):
            raise ValueError(
                "SuperFlex checkpoint is incompatible with the loaded model"
            )
        self.model.load_state_dict(state)
        # Warm both contiguous and strided depth/matrix operands used by projection.
        xy = np.array([[0.0, 0.0], [2.0, 0.0], [0.0, 2.0]])
        q = np.ones((3, 3))
        f = np.array([[0, 1, 2]], np.int64)
        for depth in [np.ones(3), q[:, 2]]:
            z, _ = raster(xy, depth, f, 3, 3)
            hidden_faces_fit(xy, depth, f, z, 1e-9)
        warm = trimesh.creation.icosphere(subdivisions=2, radius=0.05)
        predict(
            self.model,
            self.handler_class,
            self.device,
            np.asarray(warm.vertices),
            np.asarray(warm.vertices),
        )

    def apply(self, mesh, points, center, views, *, size, height):
        start = perf_counter()
        raw = np.asarray(mesh["vertices"], dtype=float)
        bottom = raw[:, 2].min()
        vertices = raw.copy()
        vertices[:, 2] -= bottom
        cloud = points - center
        cloud[:, 2] -= bottom
        mat = np.eye(4)
        mat[:3, 3] = [*mesh["center_uv_m"], mesh["dimensions_m"][2] / 2]
        if "ar_model_matrix" in mesh:
            mat = np.asarray(mesh["ar_model_matrix"]).reshape(4, 4).T.copy()
        support = mat.copy()
        support[:3, 3] += mat[:3, 2] * bottom
        cameras = np.stack([v.projection @ support for v in views])
        faces = np.asarray(mesh["faces"], dtype=np.int64)
        span = np.linalg.norm(np.ptp(vertices, axis=0))
        for p in cameras:
            q = vertices @ p[:, :3].T + p[:, 3]
            if not np.isfinite(q).all() or np.min(q[:, 2]) <= 0.01:
                return mesh
            extent = np.ptp(q[:, :2] / q[:, 2:], axis=0) * 2
            if extent.max() > 4096 or np.prod(extent) > 3000000:
                return mesh
        vp, fp, count = predict(
            self.model, self.handler_class, self.device, cloud, vertices
        )
        moved, changed_count = complete_hidden_surface(
            vertices, faces, cameras, span, vp, fp
        )
        if moved is not None:
            local = moved + [0.0, 0.0, bottom]
            mid = np.round((local.min(axis=0) + local.max(axis=0)) / 2, 7)
            centered = np.round(local - mid, 7)
            if not closed_edges(centered, faces):
                return mesh
            mat[:3, 3] += mat[:3, :3] @ mid
            dim = np.ptp(local, axis=0)
            original = np.asarray(mesh["dimensions_m"])
            if np.any(dim < 0.014) or np.any(
                dim
                > np.minimum(0.22, np.maximum(original, [size, size, height])) + 5e-6
            ):
                return mesh
            mesh.update(
                vertices=centered if isinstance(mesh["vertices"], np.ndarray) else centered.tolist(),
                dimensions_m=dim.round(5).tolist(),
                center_uv_m=(mat[:2, 3] - mat[:2, 2] * dim[2] / 2).round(5).tolist(),
                ar_model_matrix=mat.T.ravel().round(7).tolist(),
            )
        mesh["reconstruction"]["hidden_prior"] = {
            "model": "SuperFlex robust",
            "primitives": count,
            "changed_vertices": changed_count,
            "elapsed_ms": round((perf_counter() - start) * 1000, 1),
        }
        return mesh
