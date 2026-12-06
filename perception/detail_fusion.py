"""Evaluate native camera detail and a wider-context depth model on the same exposures."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from threading import Event, Lock

import cv2
import numpy as np

from .joint_mesh import reconstruct_joint


def detailed_view(view):
    image = cv2.imdecode(
        np.frombuffer(view.detail_jpeg, dtype=np.uint8), cv2.IMREAD_COLOR
    )
    if image is None:
        raise ValueError("无法读取同帧细节图")
    h, w = view.mask.shape
    height, width = image.shape[:2]
    sx, sy = width / w, height / h
    if max(width, height) > 1280 or min(sx, sy) <= 1 or abs(sx / sy - 1) > 0.005:
        raise ValueError("细节图尺寸与选中的曝光不一致")
    transform = np.array([[sx, 0, (sx - 1) / 2], [0, sy, (sy - 1) / 2], [0, 0, 1.0]])
    mask = (
        cv2.resize(
            view.mask.astype(np.float32),
            (width, height),
            interpolation=cv2.INTER_LINEAR,
        )
        > 0.5
    )
    tracking = (
        None
        if view.tracking_projection is None
        else transform @ view.tracking_projection
    )
    return replace(
        view,
        image=image,
        mask=mask.astype(np.uint8),
        projection=transform @ view.projection,
        tracking_projection=tracking,
        detail_jpeg=None,
    )


class DetailFusion:
    def __init__(self, context_model, hidden_prior=None, *, array_geometry=False, generative_shape=None):
        self.context_model = context_model
        self.hidden_prior = hidden_prior
        self.generative_shape = generative_shape
        self.array_geometry = array_geometry
        self.lock = Lock()
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="scan-context")

    def reconstruct(self, views, center, size, height, model, mode, *geometry, generated_scan=None):
        surfaces = {}

        def generate(frames, estimator, before_fusion=None, align_display=False):
            def remember_surface(points, origin, projections):
                surfaces[estimator is self.context_model] = points, origin, projections

            return reconstruct_joint(
                frames,
                center,
                size,
                height,
                estimator,
                mode,
                *geometry,
                before_fusion=before_fusion,
                align_display=align_display,
                array_geometry=align_display and self.array_geometry,
                capture_surface=remember_surface if align_display and (
                    self.hidden_prior is not None or generated_scan is not None
                ) else None,
            )

        if (
            mode != "few"
            or not all(v.detail_jpeg for v in views)
            or not self.lock.acquire(False)
        ):
            return generate(views, model)
        wider = None
        decision = Event()
        use_context = False

        def wait_for_detail():
            # Give the primary mesh a head start on CPU volume integration,
            # while bounding the extra wait if its final contour test fails.
            if decision.wait(timeout=0.045) and not use_context:
                raise ValueError("同帧细节模型已就绪")

        try:
            wider = self.pool.submit(
                generate, views, self.context_model, wait_for_detail, True
            )
            try:
                detailed = [detailed_view(view) for view in views]
            except ValueError:
                return generate(views, model)
            try:
                mesh = generate(detailed, model, align_display=True)
                source = "native"
                decision.set()
            except (ValueError, RuntimeError):
                use_context = True
                decision.set()
                try:
                    mesh = wider.result()
                    source = "context"
                except (ValueError, RuntimeError):
                    mesh = generate(views, model)
                    source = "standard"
            mesh["reconstruction"]["same_exposure_detail"] = source
            surface = surfaces.get(source == "context")
            if surface is not None and source != "standard":
                if generated_scan is not None and self.generative_shape is not None:
                    try:
                        self.generative_shape.apply(generated_scan, mesh, surface[2])
                        if mesh["reconstruction"]["generative_prior"]["status"] == "applied":
                            return mesh
                    except (ValueError, RuntimeError, np.linalg.LinAlgError) as error:
                        mesh["reconstruction"]["generative_prior"] = {"status": "fallback", "reason": str(error)[:180]}
                if self.hidden_prior is not None:
                    try:
                        mesh = self.hidden_prior.apply(mesh, *surface, size=size, height=height)
                    except (ValueError, RuntimeError, np.linalg.LinAlgError) as error:
                        print(f"Hidden surface prior skipped: {error}", flush=True)
            return mesh
        finally:
            decision.set()
            if wider is None:
                self.lock.release()
            else:
                # The alternative uses independent view snapshots and its own
                # GPU. Return a successful native mesh as soon as it is ready.
                wider.add_done_callback(lambda _future: self.lock.release())
