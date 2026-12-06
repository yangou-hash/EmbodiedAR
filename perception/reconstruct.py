import io
import math
from dataclasses import dataclass

import cv2
import numpy as np
from scipy.ndimage import label

from .calibration import camera_center, project


def largest_component(mask):
    components, count = label(mask)
    if not count:
        return mask
    counts = np.bincount(components.ravel())
    counts[0] = 0
    return components == counts.argmax()


def mesh_format(vertices, faces, color, center_uv, name, precision=5, *, origin=None, array_geometry=False):
    dimensions = np.ptp(vertices.astype(float), axis=0)
    if np.any(dimensions < .014) or np.any(dimensions > .22):
        raise ValueError("估计尺寸超限，请检查扫描范围或模型缩放")
    center = (vertices.max(axis=0) + vertices.min(axis=0)) / 2 if origin is None else origin
    local = vertices - center
    if len(faces) > 5200:
        import fast_simplification
        local, faces = fast_simplification.simplify(local, faces, target_count=5200)
    local = np.ascontiguousarray(local, dtype=float).round(precision)
    faces = np.ascontiguousarray(faces, dtype=int)
    return {"vertices": local if array_geometry else local.tolist(), "faces": faces if array_geometry else faces.tolist(),
            "dimensions_m": dimensions.round(5).tolist(),
            "center_uv_m": np.asarray(center_uv).round(5).tolist(), "label": name,
            "color": np.asarray(color).round(3).tolist()}


def import_glb(binary, center_uv, longest_m):
    import trimesh

    if not binary.startswith(b"glTF"):
        raise ValueError("请选择 GLB（二进制 glTF）模型")
    scene = trimesh.load_scene(io.BytesIO(binary), file_type="glb", allow_remote=False)
    mesh = scene.to_mesh()
    if len(mesh.vertices) < 8 or len(mesh.vertices) > 500000:
        raise ValueError("GLB 顶点数量超出导入范围")
    vertices = np.asarray(mesh.vertices)[:, [0, 2, 1]].copy()
    vertices[:, 1] *= -1
    extent = np.ptp(vertices, axis=0).max()
    if not np.isfinite(extent) or extent <= 0:
        raise ValueError("GLB 模型没有有效尺寸")
    if longest_m:
        vertices *= longest_m / extent
    color = [.32, .66, .56]
    if mesh.visual.kind in ("vertex", "face"):
        color = np.asarray(mesh.visual.main_color[:3], dtype=float) / 255
    return mesh_format(vertices, mesh.faces, color, center_uv, "导入的 GLB")


class Segmenter:
    def __init__(self, weights=None, device="cpu", prompt_weights=None):
        self.model = None
        self.prompt_model = None
        self.device = device
        if weights:
            import torch
            from ultralytics import YOLO
            if device == "cpu":
                torch.set_num_threads(2)
            self.model = YOLO(weights)
            self.model.predict(np.zeros((192, 192, 3), dtype=np.uint8), imgsz=384,
                               device=device, verbose=False)
        if prompt_weights:
            from ultralytics import SAM
            from ultralytics.models.sam.predict import SAM2Predictor

            class PointProposals(SAM2Predictor):
                def prompt_inference(self, im, bboxes=None, points=None, labels=None, masks=None,
                                     multimask_output=False):
                    return super().prompt_inference(im, bboxes, points, labels, masks, multimask_output=True)

            self.prompt_model = SAM(prompt_weights)
            self.prompt_predictor = PointProposals

    def proposals(self, roi, seed, box=None):
        result = self.prompt_model.predict(roi, points=[list(seed)], labels=[1], bboxes=box,
                                           imgsz=512, conf=.07, predictor=self.prompt_predictor,
                                           device=self.device, verbose=False)[0]
        candidates = []
        if result.masks is not None:
            for raw, score in zip(result.masks.data.cpu().numpy(), result.boxes.conf.cpu().numpy()):
                mask = cv2.resize(raw.astype(np.uint8), roi.shape[:2][::-1], interpolation=cv2.INTER_NEAREST)
                components, labels = cv2.connectedComponents(mask)
                index = labels[seed[1], seed[0]]
                if components > 1 and index:
                    selected = labels == index
                    if selected.sum() >= 80 and selected.mean() < .80:
                        candidates.append((float(score), selected))
        return candidates

    def refine(self, frame, prior):
        # Refine a distinct keyframe against its own pixels. Cutie's temporal
        # identity supplies the box and a point safely inside the same target.
        x, y, w, h = cv2.boundingRect(prior)
        pad = max(12, round(max(w, h)*.4))
        left, top = max(0, x-pad), max(0, y-pad)
        crop = frame[top:y+h+pad, left:x+w+pad]
        previous = prior[top:top+crop.shape[0], left:left+crop.shape[1]].astype(bool)
        distance = cv2.distanceTransform(previous.astype(np.uint8), cv2.DIST_L2, 3)
        seed = cv2.minMaxLoc(distance)[3]
        expand = max(3, round(max(w, h)*.12))
        box = [[max(0, x-left-expand), max(0, y-top-expand),
                min(crop.shape[1]-1, x-left+w+expand), min(crop.shape[0]-1, y-top+h+expand)]]
        ranked = []
        for quality, mask in self.proposals(crop, seed, box):
            overlap = np.count_nonzero(mask & previous)
            iou = overlap / max(1, np.count_nonzero(mask | previous))
            if iou >= .60:
                ranked.append((quality + .35*iou, mask))
        if not ranked:
            return prior
        result = np.zeros_like(prior)
        refined = max(ranked, key=lambda item: item[0])[1]
        radius = max(2, round(min(w, h)*.04))
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*radius+1, 2*radius+1))
        trimap = previous.astype(np.uint8)
        interior = cv2.erode(trimap, kernel)
        exterior = cv2.dilate(trimap, kernel)
        result[top:top+crop.shape[0], left:left+crop.shape[1]] = interior | (exterior & refined)
        return result

    def mask(self, roi, seed, prefer_prompt=False):
        prompted = None
        if prefer_prompt and self.prompt_model is not None:
            candidates = self.proposals(roi, seed)
            if candidates and max(score for score, _ in candidates) >= .25:
                top = max(score for score, _ in candidates)
                prompted = max((mask for score, mask in candidates if score >= top-.06), key=np.count_nonzero)
                # A click can land on a logo, lid or another part. SAM may
                # also propose its enclosing instance with a lower score.
                # Verify that instance with a second point in the same JPEG.
                for _, parent in sorted(candidates, key=lambda item: item[1].sum(), reverse=True):
                    if (parent.sum() < 1.25*prompted.sum() or (parent & prompted).sum() < .96*prompted.sum()
                            or parent[0].any() or parent[-1].any() or parent[:,0].any() or parent[:,-1].any()):
                        continue
                    interior = cv2.distanceTransform((parent & ~prompted).astype(np.uint8), cv2.DIST_L2, 3)
                    _, radius, _, second = cv2.minMaxLoc(interior)
                    if radius < 3:
                        continue
                    corroborated = self.proposals(roi, second)
                    if any(score >= .65 and np.count_nonzero(other & parent) > .74*np.count_nonzero(other | parent)
                           for score, other in corroborated):
                        prompted = parent
                        break
                    x, y, w, h = cv2.boundingRect(parent.astype(np.uint8))
                    pad = max(3, round(min(w,h)*.12))
                    left, top = max(1,x-pad), max(1,y-pad)
                    right, bottom = min(roi.shape[1]-1,x+w+pad), min(roi.shape[0]-1,y+h+pad)
                    labels = np.zeros(parent.shape,np.uint8)
                    cv2.grabCut(roi, labels, (left,top,right-left,bottom-top),
                                np.zeros((1,65)),np.zeros((1,65)),3,cv2.GC_INIT_WITH_RECT)
                    independent = labels % 2 == 1
                    if (independent[seed[1], seed[0]] and
                            (independent & parent).sum() > .8*(independent | parent).sum()):
                        prompted = parent
                        break
        if self.model is not None:
            result = self.model.predict(roi, imgsz=384, conf=.38, max_det=6, retina_masks=True,
                                        device=self.device, verbose=False)[0]
            if result.masks is not None:
                for i, mask in enumerate(result.masks.data.cpu().numpy()):
                    shape = cv2.resize(mask.astype(np.uint8), roi.shape[:2][::-1], interpolation=cv2.INTER_NEAREST)
                    if shape[seed[1], seed[0]]:
                        category = result.names[int(result.boxes.cls[i].item())]
                        certainty = float(result.boxes.conf[i].item())
                        if prompted is None:
                            return shape > 0, category, "YOLO", certainty
                        if np.count_nonzero(shape & prompted) >= .55 * np.count_nonzero(shape | prompted):
                            return prompted, category, "SAM 2.1", certainty
        if prompted is not None:
            return prompted, "扫描物体", "SAM 2.1", None
        mask = np.full(roi.shape[:2], cv2.GC_PR_BGD, dtype=np.uint8)
        margin = max(2, min(roi.shape[:2]) // 13)
        mask[:margin] = mask[-margin:] = cv2.GC_BGD
        mask[:, :margin] = mask[:, -margin:] = cv2.GC_BGD
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2Lab).astype(np.float32)
        x, y = seed
        selected = gray[max(0, y - 2):y + 3, max(0, x - 2):x + 3]
        similar = np.linalg.norm(gray - np.median(selected, axis=(0, 1)), axis=2) < 35
        mask[similar & (mask != cv2.GC_BGD)] = cv2.GC_PR_FGD
        radius = max(2, min(roi.shape[:2]) // 21)
        cv2.circle(mask, seed, radius, cv2.GC_FGD, -1)
        cv2.grabCut(roi, mask, None, np.zeros((1, 65)), np.zeros((1, 65)), 2, cv2.GC_INIT_WITH_MASK)
        return largest_component(mask % 2 == 1), "扫描物体", "GrabCut", None


@dataclass
class View:
    projection: np.ndarray
    mask: np.ndarray
    color: np.ndarray
    label: str
    image: np.ndarray | None = None
    sharpness: float = 0.
    seq: int | None = None
    tracking_projection: np.ndarray | None = None
    occluded_edges: np.ndarray | None = None
    detail_jpeg: bytes | None = None


class ObjectScan:
    def __init__(self, center, size, height, segmenter, joint_depth, identity, mode, local_support=False):
        self.center = np.asarray(center)
        self.size = size
        self.height = height
        self.segmenter = segmenter
        self.identity = identity
        self.joint_depth = joint_depth
        self.local_support = local_support
        self.tracked_table = None
        self.world_up = None
        self.up_source = None
        self.mode = mode
        self.memory = None
        self.previous = None
        self.display_name = None
        self.views = {}
        self.view_revision = 0
        self.parallax_views = None
        self.parallax_ok = False
        self.parallax_hint = None
        self.status = "保持目标清晰入镜"
        self.detection = None
        self.reference_area = None
        self.tracking_shape = None
        self.needs_tap = False
        self.use_generated_mesh = False

    def _region(self, projection, size, height, dims):
        radius = size / 2.
        cx, cy = self.center
        cube = np.array([[cx + x, cy + y, z] for x in (-radius, radius) for y in (-radius, radius)
                         for z in (0., height)])
        if np.any(cube @ projection[2, :3] + projection[2, 3] <= .025):
            return np.zeros(2, dtype=int), dims.copy()
        projected = project(projection, cube)
        start = np.maximum(0, np.floor(projected.min(axis=0)).astype(int) - 10)
        end = np.minimum(dims, np.ceil(projected.max(axis=0)).astype(int) + 10)
        return start, end

    def _initial_mask(self, frame, projection, start, end, seed):
        left, top = start
        right, bottom = end
        roi = frame[top:bottom, left:right]
        if self.size <= .12 and self.height <= .10:
            return self.segmenter.mask(roi, tuple(seed), prefer_prompt=True)

        # The bounds are only maximum dimensions. Give the point-prompt model a
        # closer view of a small object, and expand when the mask reaches its edge.
        origin, extent = self._region(projection, min(self.size, .12), min(self.height, .10),
                                      np.array(frame.shape[:2][::-1]))
        offset = origin - start
        small_seed = seed - offset
        if np.all(extent - origin >= 28) and np.all((small_seed >= 4) & (small_seed < extent - origin - 4)):
            x0, y0 = origin
            x1, y1 = extent
            mask, name, backend, certainty = self.segmenter.mask(frame[y0:y1, x0:x1], tuple(small_seed),
                                                                 prefer_prompt=True)
            if (mask is not None and mask.sum() >= 90 and mask.mean() < .78 and
                    not (mask[:3].any() or mask[-3:].any() or mask[:, :3].any() or mask[:, -3:].any())):
                selected = np.zeros(roi.shape[:2], dtype=bool)
                x, y = offset
                h, w = mask.shape
                selected[y:y + h, x:x + w] = mask
                return selected, name, backend, certainty
        return self.segmenter.mask(roi, tuple(seed), prefer_prompt=True)

    def _follow(self, frame, projection, start, end, seed, propagated):
        left, top = start
        right, bottom = end
        if propagated is not None:
            local = propagated[top:bottom, left:right]
            if local.sum() < max(65, propagated.sum() * .65):
                return None, "Cutie", None
            return local, "Cutie", None
        local, label_name, backend, certainty = self._initial_mask(frame, projection, start, end, seed)
        if self.display_name is None:
            self.display_name = label_name if certainty is not None and certainty >= .65 and label_name in {
                "apple", "bottle", "bowl", "cup", "mouse", "remote", "orange", "banana",
                "book", "cell phone", "sports ball",
            } else "扫描物体"
        if self.previous is not None and self.identity is None and self.mode != "full":
            prev_projection, prev_mask = self.previous
            useful = [0, 1, 3]
            previous_plane = prev_projection[:, useful].copy()
            previous_plane[:, 2] += prev_projection[:, 2] * self.height * .4
            current_plane = projection[:, useful].copy()
            current_plane[:, 2] += projection[:, 2] * self.height * .4
            warp = current_plane @ np.linalg.inv(previous_plane)
            previous = cv2.warpPerspective(prev_mask, warp, frame.shape[1::-1], flags=cv2.INTER_NEAREST)
            overlap = (previous[top:bottom, left:right] & local).sum()
            overlap /= max(1, min(previous.sum(), local.sum()))
            if overlap < .24:
                return None, backend, certainty
        return local, backend, certainty

    def _outline(self, mask, source, confidence):
        contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return None
        contour = max(contours, key=cv2.contourArea)
        if cv2.contourArea(contour) < max(35, .55 * np.count_nonzero(mask)):
            return None
        polygon = cv2.approxPolyDP(contour, 1.35, True).reshape(-1, 2)
        if len(polygon) < 3:
            return None
        dims = np.array(mask.shape[::-1])
        contact = polygon[polygon[:, 1] >= polygon[:, 1].max() - 3]
        return {"polygon": (polygon / dims).round(4).tolist(), "label": self.display_name,
                "source": source, "confidence": confidence,
                "contact": (np.median(contact, axis=0) / dims).round(4).tolist()}

    def consume(self, frame, projection, _gravity, tap=None, seq=None, detail_jpeg=None):
        self.detection = None
        propagated = None
        dims = np.array(frame.shape[:2][::-1])
        if self.needs_tap and tap is None:
            self.status = "上次选点没有取得可靠轮廓，请重新点选物体"
            return
        if tap is not None and self.memory is None and not self.views:
            self.needs_tap = True
            seed = np.clip(np.rint(tap * dims).astype(int), 0, dims-1)
            # Crop around the actual touched image point, without assuming a
            # fixed height or clipping a long item to an inner 12 cm volume.
            margin = max(75, round(max(dims)*.24))
            a, b = np.maximum(0, seed-margin), np.minimum(dims,seed+margin+1)
            mask, name, backend, confidence = self.segmenter.mask(
                frame[a[1]:b[1], a[0]:b[0]], tuple(seed-a), prefer_prompt=True)
            if mask is not None and (mask[0].any() or mask[-1].any() or mask[:, 0].any() or mask[:, -1].any()):
                a = np.zeros(2, dtype=int)
                b = dims
                mask, name, backend, confidence = self.segmenter.mask(frame, tuple(seed), prefer_prompt=True)
            if mask is not None and mask.sum() >= 80 and mask.mean() < .75:
                propagated = np.zeros(frame.shape[:2],dtype=bool)
                propagated[a[1]:b[1],a[0]:b[0]] = mask
                self.display_name = name
                self.detection = self._outline(propagated,backend,confidence)
                self.reference_area = int(mask.sum())
                if self.identity is not None:
                    self.memory = self.identity.new()
                    self.identity.step(self.memory,frame,propagated)
                    self.tracking_shape = frame.shape[:2]
            self.needs_tap = self.detection is None
            if self.needs_tap:
                self.status = "上次选点没有取得可靠轮廓，请重新点选物体"
                return
        elif self.memory is not None:
            if self.tracking_shape != frame.shape[:2]:
                self.status = "画面尺寸变化，请恢复原方向或重新点选物体"
                return
            propagated = self.identity.step(self.memory, frame)
            area = np.count_nonzero(propagated)
            if max(60, self.reference_area * .14) <= area <= min(propagated.size * .75, self.reference_area * 6):
                self.detection = self._outline(propagated, "Cutie", None)
        if projection is None:
            self.status = ("物体跟踪中，恢复桌面定位后继续采集视角" if self.detection else
                           "请让已选物体和已定位的桌面重新入镜")
            return
        if propagated is not None and self.detection and not self.views:
            # The bottom central part of the silhouette lies near its support.
            # Back-project it once to recenter the search for subsequent views.
            ys,xs = np.nonzero(propagated)
            foot = ys >= np.percentile(ys, 95)
            homogeneous = np.linalg.solve(projection[:,[0,1,3]], [np.median(xs[foot]),np.median(ys[foot]),1.])
            if homogeneous[2] > 0:
                observed = homogeneous[:2]/homogeneous[2]
                if np.linalg.norm(observed-self.center) < self.size:
                    self.center = observed
        view = camera_center(projection) - [*self.center, 0]
        if not .14 < np.linalg.norm(view) < 1.6 or view[2] < .08:
            self.status = "请从桌面上方拍摄物体"
            return
        angle = math.atan2(view[1], view[0])
        elevation = math.degrees(math.atan2(view[2], np.linalg.norm(view[:2])))
        cx, cy = self.center
        start, end = self._region(projection, self.size, self.height, dims)
        span = end - start
        if (span < 28).any():
            self.status = "调整距离，让物体完整入镜"
            return
        left, top = start
        right, bottom = end
        roi = frame[top:bottom, left:right]
        seed_height = min(self.height * .45, .045)
        seed = np.rint(project(projection, [cx, cy, seed_height]) - start).astype(int)
        if propagated is None and (np.any(seed < 6) or np.any(seed >= span - 6)):
            return
        local_mask, source, confidence = self._follow(frame, projection, start, end, seed, propagated)
        def usable(mask):
            return mask is not None and mask.mean() < .83 and mask.sum() >= 65

        if not usable(local_mask) and self.memory is None and seed_height > .022:
            lower_seed = np.rint(project(projection, [cx, cy, .018]) - start).astype(int)
            if np.all((lower_seed >= 6) & (lower_seed < span - 6)):
                seed = lower_seed
                local_mask, source, confidence = self._follow(frame, projection, start, end, seed, propagated)
        if not usable(local_mask):
            self.status = "暂时看不清已选物体，请退回刚才的取景角度"
            return
        y, x = np.nonzero(local_mask)
        if min(x.min() + left, y.min() + top, dims[0] - x.max() - left, dims[1] - y.max() - top) < 3:
            self.status = "让指定物体完整入镜"
            return
        if np.linalg.norm(np.array([np.median(x), np.median(y)]) - seed) > .43 * np.linalg.norm(span):
            self.status = "当前轮廓离开指定物体的位置"
            return
        hull = np.zeros(frame.shape[:2], dtype=np.uint8)
        hull[top:bottom, left:right] = local_mask.astype(np.uint8)
        # Keep the full visible silhouette for preview. Geometry still uses
        # only the mask that passed the projected volume and identity checks.
        if self.detection is None:
            self.detection = self._outline(hull, source, confidence)
        self.reference_area = np.count_nonzero(hull)
        if self.identity is not None and self.memory is None:
            self.memory = self.identity.new()
            self.identity.step(self.memory, frame, hull)
            self.tracking_shape = frame.shape[:2]
        if self.identity is None:
            self.previous = projection.copy(), hull.copy()
        self._capture_joint(frame, projection, roi, local_mask, hull, angle, elevation, seq, detail_jpeg)
        if self.use_generated_mesh:
            fusion = getattr(self.joint_depth, "detail_fusion", None)
            generator = getattr(fusion, "generative_shape", None)
            if generator is not None:
                generator.observe(self)

    def _capture_joint(self, frame, projection, roi, mask, hull, angle, elevation, seq=None, detail_jpeg=None):
        if hull.sum() < 260 or hull.shape[0] * hull.shape[1] < 10_000:
            self.status = "请靠近，让物体占据更多画面"
            return
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        sharpness = float(cv2.Laplacian(gray, cv2.CV_32F)[mask].var())
        if sharpness < 13.:
            self.status = "这张图有点模糊，请减慢移动速度或增加照明"
            return
        key = (round(math.degrees(angle) / 12) % 30, round(elevation / 13))
        previous = self.views.get(key)
        anchor = getattr(self, "shape_anchor_seq", None)
        if previous is None or ((anchor is None or previous.seq != anchor) and sharpness > previous.sharpness * 1.18):
            limit = 4 if self.mode == "few" else 11
            if len(self.views) >= limit and previous is None:
                eye = camera_center(projection)
                keys = list(self.views)
                eyes = np.array([camera_center(self.views[old].projection) for old in keys] + [eye])
                pool = list(self.views.values())
                if self.mode == "few":
                    # Preserve the clicked view as an identity reference.
                    # Select complementary viewing rays, including elevation.
                    # Moving towards an item on the same ray adds no parallax.
                    directions = eyes - np.r_[self.center, self.height*.25]
                    directions /= np.maximum(np.linalg.norm(directions, axis=1, keepdims=True), 1e-8)
                    separation = np.maximum(0., 1. - directions @ directions.T)
                    kernel = np.exp(-separation / np.deg2rad(15.)**2) + np.eye(len(eyes))*.025
                    quality = np.array([v.sharpness for v in pool] + [sharpness])
                    quality = np.log1p(np.clip(quality/np.median(quality), .25, 4.))
                    def score(omit):
                        keep = np.arange(len(eyes)) != omit
                        return np.linalg.slogdet(kernel[np.ix_(keep, keep)])[1] + .25*quality[keep].sum()
                    remove = max(range(1, len(eyes)), key=score)
                    if remove == len(pool):
                        return
                else:
                    distance = np.linalg.norm(eyes[:, None, :] - eyes[None, :, :], axis=-1)
                    np.fill_diagonal(distance, np.inf)
                    a, b = np.unravel_index(distance.argmin(), distance.shape)
                    if b == len(pool) and sharpness <= pool[a].sharpness:
                        return
                    remove = b if b < len(pool) and pool[b].sharpness < pool[a].sharpness else a
                del self.views[keys[remove]]
            color = np.median(roi[mask], axis=0)[::-1] / 255
            if self.mode == "few" and getattr(self.segmenter, "prompt_model", None) is not None:
                hull = self.segmenter.refine(frame, hull)
            self.views[key] = View(projection.copy(), hull, color, self.display_name, frame.copy(), sharpness, seq,
                                   detail_jpeg=detail_jpeg)
            self.view_revision += 1
        ready = self._joint_ready()[1]
        if self.mode == "few":
            self.status = ("可以生成模型，未拍到的表面会估算" if ready else
                           self.parallax_hint or "保持物体居中，沿桌边向有空间的一侧平移手机")
        else:
            self.status = ("视角已够，可以生成并验证模型" if ready else
                           "保持物体入镜，在桌前向侧面横移并稍微抬高手机，系统会自动替换相近视角")

    def _joint_ready(self):
        threshold = {"live": 2, "few": 3, "full": 6}[self.mode]
        if len(self.views) < threshold:
            return threshold, False
        eyes = np.array([camera_center(view.projection) for view in self.views.values()])
        baseline = np.linalg.norm(eyes[:, None, :] - eyes[None, :, :], axis=-1)
        directions = eyes - [*self.center, self.height * .4]
        directions /= np.linalg.norm(directions, axis=1, keepdims=True)
        spread = float((directions @ directions.T).min())
        angle = {"live": 8, "few": 15, "full": 30}[self.mode]
        ready = baseline.max() >= .028
        ready = bool(ready and spread < math.cos(math.radians(angle)))
        if ready and self.mode == "few" and self.local_support:
            from .pose_refinement import foreground_view_hint

            # Re-evaluate when a retained frame or its registered pose changes.
            # Keeping only projections avoids retaining images that were replaced.
            views = list(self.views.values())
            key = (self.view_revision, tuple((v.seq, v.projection.tobytes()) for v in views))
            if key != self.parallax_views:
                self.parallax_hint = foreground_view_hint(views)
                self.parallax_ok = self.parallax_hint is None
                self.parallax_views = key
            ready = self.parallax_ok
        elif self.parallax_views is not None:
            self.parallax_views = None
            self.parallax_hint = None
        return threshold, ready

    def public(self):
        threshold, ready = self._joint_ready()
        sectors = sorted({round(sector * 12 / 30) % 12 for sector, _ in self.views})
        return {"sectors": sectors, "view_count": len(self.views), "min_views": threshold,
                "can_finish": ready, "capture_mode": self.mode, "joint_depth": True,
                "view_revision": self.view_revision, "detection": self.detection, "message": self.status,
                "needs_tap": self.needs_tap}

    def finish(self):
        views = list(self.views.values())
        threshold, ready = self._joint_ready()
        if not ready:
            raise ValueError(f"还需 {threshold} 个有效视角和足够视差，请横移手机并补拍斜俯视")
        from .joint_mesh import reconstruct_joint
        detail = getattr(self.joint_depth, "detail_fusion", None)
        reconstruct_mesh = detail.reconstruct if detail is not None else reconstruct_joint
        options = {"generated_scan": self} if self.use_generated_mesh and detail is not None else {}
        mesh = reconstruct_mesh(views, self.center, self.size, self.height, self.joint_depth, self.mode,
                                self.local_support, self.tracked_table, self.world_up, self.up_source, **options)
        if self.use_generated_mesh:
            mesh["reconstruction"].setdefault("generative_prior", {"status": "base_depth_fallback"})
        return mesh
