"""Generate one canonical shape during a four-exposure scan and fit it at completion."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Lock
from time import perf_counter
import cv2
import numpy as np
import open3d as o3d
from PIL import Image
from scipy.ndimage import gaussian_filter
from skimage.measure import marching_cubes
import torch
import trimesh
from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline
from .generative_deformation import deform
from .generative_registration import fit_shape, model_transform, refine, scene
from .surface_registration import close_surface, closed_edges


def collision_surface(full):
    simplified = full.simplify_quadric_decimation(face_count=min(len(full.faces), 5400))
    if simplified.is_volume:
        return simplified
    # A coarse unsigned distance plus multisampled parity preserves open passages.
    # Re-extract at a fixed relative resolution with a two-voxel outside margin.
    v, f = simplified.vertices, simplified.faces
    step = np.ptp(v, axis=0).max() / 105
    low = v.min(0) - 2 * step
    dims = np.ceil((v.max(0) - low) / step).astype(int) + 3
    points = np.moveaxis(np.indices(dims, dtype="f"), 0, -1) * step + low
    surface = scene(v, f)
    grid = o3d.core.Tensor(np.ascontiguousarray(points, dtype="f"))
    sdf = surface.compute_signed_distance(grid, nthreads=2, nsamples=3).numpy()
    vv, ff, _, _ = marching_cubes(
        gaussian_filter(sdf, 0.55), 0.01 * step, allow_degenerate=False
    )
    solid = trimesh.Trimesh(vv * step + low, ff, process=True)
    if solid.volume < 0:
        solid.invert()
    coarse = solid.simplify_quadric_decimation(face_count=min(5400, len(solid.faces)))
    if coarse.is_volume:
        return coarse
    vv, ff, valid = close_surface(
        solid.vertices, solid.faces, 2 * step, max_faces=11000
    )
    if valid:
        return trimesh.Trimesh(vv, ff, process=False)
    # Open the boundary around the volume explicitly. A ray through a defect in
    # the input triangle soup can otherwise put an interior voxel on the border.
    field = gaussian_filter(sdf, 0.55)
    for stride in (1, 2, 3):
        coarse = field[::stride, ::stride, ::stride].copy()
        for axis in range(3):
            boundary = np.moveaxis(coarse, axis, 0)
            boundary[[0, -1]] = 2 * step
        vv, ff, _, _ = marching_cubes(coarse, 0.01 * step, allow_degenerate=False)
        solid = trimesh.Trimesh(vv * step * stride + low, ff, process=True)
        if solid.volume < 0:
            solid.invert()
        if solid.is_volume and len(solid.faces) < 35000 and len(solid.vertices) < 18000:
            return solid
    raise ValueError("Unable to close prior surface")


class LiveShape:
    def __init__(self, folder, device="cuda:0"):
        folder = Path(folder).resolve()
        self.device = torch.device(device)
        self.pipe = Hunyuan3DDiTFlowMatchingPipeline.from_single_file(
            str(folder / "model.fp16.safetensors"),
            str(folder / "config.yaml"),
            device=self.device,
            use_safetensors=True,
        )
        self.pipe.vae.enable_flashvdm_decoder(adaptive_kv_selection=False, mc_algo="mc")
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="scan-shape")
        self.slot = Lock()

    def generate(self, view):
        try:
            first = perf_counter()
            image = view.image
            if view.detail_jpeg:
                image = cv2.imdecode(
                    np.frombuffer(view.detail_jpeg, np.uint8), cv2.IMREAD_COLOR
                )
            mask = cv2.resize(
                view.mask.astype("uint8"),
                image.shape[1::-1],
                interpolation=cv2.INTER_NEAREST,
            )
            rgba = cv2.cvtColor(image, cv2.COLOR_BGR2RGBA)
            rgba[..., 3] = (mask > 0) * 255
            with torch.inference_mode():
                mesh = self.pipe(
                    image=Image.fromarray(rgba),
                    num_inference_steps=5,
                    octree_resolution=192,
                    num_chunks=4096,
                    enable_pbar=False,
                    generator=torch.Generator(device=self.device).manual_seed(12345),
                )[0]
            solid = collision_surface(mesh)
            return solid, perf_counter() - first
        finally:
            self.slot.release()

    def observe(self, scan):
        if (
            not getattr(scan, "use_generated_mesh", False)
            or scan.mode != "few"
            or len(scan.views) < 2
        ):
            return
        if getattr(scan, "shape_job", None) is not None:
            return
        # The few-view selector preserves the first viewing bin. Once used as
        # conditioning, also freeze its exposure within that bin.
        anchor = next(iter(scan.views.values()))
        if self.slot.acquire(blocking=False):
            try:
                scan.shape_job = (anchor.seq, self.pool.submit(self.generate, anchor))
                scan.shape_anchor_seq = anchor.seq
            except RuntimeError:
                self.slot.release()
                raise

    def apply(self, scan, mesh, source_views=None):
        provenance = mesh["reconstruction"]
        job = getattr(scan, "shape_job", None)
        used = provenance.get("frame_seq", [])
        if not job or job[0] not in used or not job[1].done():
            provenance["generative_prior"] = dict(status="unavailable_at_finish")
            return mesh
        started = perf_counter()
        solid, elapsed = job[1].result()
        lookup = {
            v.seq: v
            for v in (source_views if source_views is not None else scan.views.values())
        }
        views = [lookup[s] for s in sorted(used)]
        masks = np.stack([v.mask for v in views])
        occ = np.stack(
            [
                np.zeros_like(v.mask) if v.occluded_edges is None else v.occluded_edges
                for v in views
            ]
        )
        cameras = np.stack(
            [
                v.projection if v.tracking_projection is None else v.tracking_projection
                for v in views
            ]
        )
        base = np.asarray(mesh["vertices"], dtype=float).copy()
        faces = np.asarray(mesh["faces"], dtype=int)
        floor = base[:, 2].min()
        base[:, 2] -= floor
        support = model_transform(mesh)
        support[:3, 3] += support[:3, 2] * floor
        cameras = cameras @ support
        vertices, _ = fit_shape(solid, base, cameras, masks, occ)
        vertices = refine(vertices, solid.faces, base, faces, cameras, masks, occ)
        vertices = deform(vertices, solid.faces, base, faces, cameras, masks, occ)
        faces = np.asarray(solid.faces)
        mid = (vertices.max(0) + vertices.min(0)) / 2
        local = np.round(vertices - mid, 7)
        if len(faces) > 6000 or not closed_edges(local, faces):
            repaired, repaired_faces, ok = close_surface(
                vertices - mid, faces, np.ptp(vertices, axis=0).max() / 80, 6000
            )
            if not ok:
                provenance["generative_prior"] = dict(
                    status="closed_mesh_check_failed", seq=job[0]
                )
                return mesh
            vertices, faces = repaired + mid, repaired_faces
            mid = (vertices.max(0) + vertices.min(0)) / 2
            local = np.round(vertices - mid, 7)
            if not closed_edges(local, faces):
                provenance["generative_prior"] = dict(
                    status="rounding_check_failed", seq=job[0]
                )
                return mesh
        dim = np.ptp(vertices, axis=0)
        support[:3, 3] += support[:3, :3] @ mid
        provenance["generative_prior"] = dict(
            status="applied",
            model="Hunyuan3D-2mini-Turbo",
            seq=job[0],
            generated_exposures=[job[0]],
            encoder_edge=1022,
            octree=192,
            speculative_s=round(elapsed, 4),
            final_fit_s=round(perf_counter() - started, 4),
        )
        provenance["depth_reference"] = {
            k: provenance.pop(k)
            for k in (
                "method",
                "fusion",
                "outline_iou",
                "surface_support",
                "depth_supported_area",
                "hidden_prior",
            )
            if k in provenance
        }
        provenance["method"] = "hunyuan_four_view_registration"
        provenance["fusion"] = "visible_depth_and_silhouette_deformation"
        array_response = isinstance(mesh["vertices"], np.ndarray)
        mesh.update(
            vertices=np.ascontiguousarray(local) if array_response else local.tolist(),
            faces=np.ascontiguousarray(faces, dtype=np.int32)
            if array_response
            else faces.tolist(),
            dimensions_m=dim.tolist(),
            ar_model_matrix=support.T.ravel().tolist(),
            center_uv_m=(support[:2, 3] - support[:2, 2] * dim[2] / 2).tolist(),
        )
        return mesh
