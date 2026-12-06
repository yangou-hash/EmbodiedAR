from dataclasses import dataclass, field, replace
from threading import Lock
from time import monotonic

import cv2
import numpy as np

from .calibration import project, unit
from .sparse_map import optimize_map, tracked_table
from .pose_refinement import common_vertical, vertical_lines


@dataclass
class Geometry:
    depth: np.ndarray
    valid: np.ndarray
    k: np.ndarray
    normals: np.ndarray


class MoGe:
    def __init__(self, weights, device):
        import torch
        from moge.model.v2 import MoGeModel

        self.torch = torch
        self.device = device
        self.lock = Lock()
        self.model = MoGeModel.from_pretrained(weights).to(device).eval()
        self.infer(np.full((256, 336, 3), 125, dtype=np.uint8), .78)

    def infer(self, bgr, focal_ratio):
        torch = self.torch
        height, width = bgr.shape[:2]
        fov = None if focal_ratio is None else np.rad2deg(2 * np.arctan(width / (2 * max(width, height) * focal_ratio)))
        image = torch.from_numpy(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)).to(self.device)
        image = image.permute(2, 0, 1).float() / 255
        with self.lock:
            result = self.model.infer(image, fov_x=fov, num_tokens=900, use_fp16=self.device.startswith("cuda"))
            norm = result["intrinsics"].float().cpu().numpy()
            k = norm * np.array([[width], [height], [1.]])
            depth = result["depth"].float().cpu().numpy()
            valid = result["mask"].cpu().numpy() & np.isfinite(depth) & (depth > .12) & (depth < 5)
            normals = result["normal"].float().cpu().numpy()
        return Geometry(depth, valid, k, normals)


def rays(points, k):
    return np.c_[points, np.ones(len(points))] @ np.linalg.inv(k).T


def tap_plane(samples, normals, distances, radius, tolerance):
    """Fit the surface under the tap using its depth and local normal estimates."""
    near = distances < radius * 0.45
    if np.count_nonzero(near) < 45:
        return None
    normals = normals * np.where((normals * samples).sum(axis=1)[:, None] > 0, -1., 1.)
    normal = np.median(normals[near], axis=0)
    if np.linalg.norm(normal) < 0.8:
        return None
    normal = unit(normal)
    prior = normal.copy()
    weight = np.exp(-2 * (distances / radius)**2)
    for _ in range(3):
        offset = np.median(samples[near] @ normal)
        keep = (abs(samples @ normal - offset) < tolerance) & (normals @ normal > 0.88)
        if np.count_nonzero(keep) < max(150, 0.30 * len(samples)) or keep[near].mean() < 0.7:
            return None
        patch, weights = samples[keep], weight[keep]
        centroid = np.average(patch, axis=0, weights=weights)
        _, spread, axes = np.linalg.svd((patch-centroid) * np.sqrt(weights[:,None]), full_matrices=False)
        if spread[1] < 3 * spread[-1]:
            return None
        measured = axes[-1] * np.sign(axes[-1] @ prior)
        if measured @ prior < 0.95:
            return None
        normal = unit(measured + prior)
    return np.r_[normal, -np.median(samples[near] @ normal)], np.flatnonzero(keep)


def fit_surface(geometry, uv, gravity, distance=None):
    height, width = geometry.depth.shape
    center = np.asarray(uv) * [width, height]
    yy, xx = np.mgrid[:height:3, :width:3]
    radius = min(width, height) * .26
    region = (xx - center[0]) ** 2 + (yy - center[1]) ** 2 < radius ** 2
    valid = geometry.valid[yy, xx] & region
    if gravity is not None:
        normals = np.asarray(geometry.normals[yy, xx])
        valid &= abs(normals @ gravity) > .79
    if valid.sum() < 160:
        raise ValueError("该位置的水平面证据不足，请把更多桌面或地面拍入画面")
    coordinates = np.stack((xx[valid], yy[valid]), axis=1)
    samples = rays(coordinates, geometry.k) * geometry.depth[yy[valid], xx[valid], None]
    tolerance = float(np.clip(np.median(samples[:, 2]) * .017, .006, .023))
    distances = np.linalg.norm(coordinates-center, axis=1)
    local_fit = tap_plane(samples, geometry.normals[yy[valid],xx[valid]], distances, radius, tolerance)
    if local_fit is not None:
        fitted, inliers = local_fit
    else:
        import open3d as o3d
        cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(samples.astype(np.float64)))
        fitted, inliers = cloud.segment_plane(distance_threshold=tolerance, ransac_n=3,
                                               num_iterations=280, probability=.999)
    if local_fit is None and len(inliers) < max(150, len(samples) * .47):
        # In clutter, voting over the full disk can mix several unrelated
        # surfaces. Fit the tapped patch and validate its extent in the disk.
        nearby = distances < radius*.50
        if nearby.sum() < 85:
            raise ValueError("点击位置周围的平面证据不足")
        patch = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(samples[nearby]))
        fitted, local = patch.segment_plane(distance_threshold=tolerance,ransac_n=3,
                                             num_iterations=280,probability=.999)
        predicted = np.asarray(fitted[:3])
        close = abs(samples @ predicted + fitted[3]) <= tolerance
        aligned = abs(geometry.normals[yy[valid],xx[valid]] @ predicted) > .84
        inliers = np.flatnonzero(close & aligned)
        if (len(local) < nearby.sum()*.65 or len(inliers) < max(150,len(samples)*.27)
                or np.ptp(coordinates[inliers], axis=0).min() < radius*.70):
            raise ValueError("平面拟合不稳定，请点更宽阔、无遮挡的表面")
    normal = unit(np.array(fitted[:3]))
    centroid = samples[inliers].mean(axis=0)
    if normal @ centroid > 0:
        normal = -normal
    if gravity is not None:
        if normal @ gravity < .91:
            raise ValueError("选中的表面倾斜过大，请点水平桌面或地面")
        normal = unit(.66 * normal + .34 * gravity)
    normal_offset = -np.median(samples[inliers] @ normal)
    if not .10 < normal_offset < 3.2:
        raise ValueError("请保持手机镜头与表面有适当距离")
    scale = distance / normal_offset if distance else 1.
    if not .43 < scale < 2.6:
        raise ValueError("所填镜头垂直高度与视觉估计差异太大，请重新量取")
    ray = rays(center[None], geometry.k)[0]
    if ray @ normal > -.10:
        raise ValueError("请让相机略微俯视表面")
    origin = ray * (-normal_offset * scale / (ray @ normal))
    if not .16 < origin[2] < 4.:
        raise ValueError("平面交点太近或太远")
    u = unit(np.array([1., 0., 0.]) - normal * normal[0])
    v = unit(np.cross(normal, u))
    basis = np.stack((u, v, normal), axis=1)
    residual = float(np.sqrt(np.mean((samples[inliers] @ normal + normal_offset) ** 2)) * scale)
    metrics = {"fit_rms_m": round(residual, 4), "inliers": len(inliers), "gravity_used": gravity is not None,
               "height_m": round(normal_offset * scale, 3), "scale_source": "measured_height" if distance else "moge2"}
    return basis, origin, scale, metrics


@dataclass
class Keyframe:
    descriptors: np.ndarray
    points: np.ndarray
    center: np.ndarray


@dataclass
class MapImage:
    pixels: np.ndarray
    descriptors: np.ndarray
    pose: np.ndarray
    # Depth-prior landmarks only initialize the first stereo baseline.
    geometry: Geometry | None = None
    scale: float = 1.
    landmarks: dict = field(default_factory=dict)


class MarkerlessTracker:
    def __init__(self, uv, depth_model, height=None, feature_model=None):
        import pycolmap

        self.colmap = pycolmap
        self.point = uv
        self.depth_model = depth_model
        self.height = height
        self.sift = cv2.SIFT_create(nfeatures=520, contrastThreshold=.019)
        self.matcher = cv2.BFMatcher(cv2.NORM_L2)
        self.current = None
        self.camera = None
        self.metrics = None
        self.keyframes = []
        self.map_images = []
        self.stereo_frames = []
        self.map_points = {}
        self.local_reference = None
        self.map_revision = 0
        self.next_landmark = 0
        self.tracked_table = None
        self.line_samples = []
        self.scene_up = None
        self.frame_features = None
        self.feature_model = feature_model
        self.dense_references = []
        self.inserted_at = 0.
        self.status = "正在初始化场景几何，保持手机稳定"

    def features(self, image):
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        keypoints, descriptors = self.sift.detectAndCompute(gray, None)
        if self.feature_model is not None:
            pixels, learned = self.feature_model.tracking_features(image)
            # The XFeat detector returns maxima on its discrete response grid.
            # Refine only well-conditioned local corners with a short motion.
            if len(pixels):
                locations = np.ascontiguousarray(pixels, dtype=np.float32).reshape(-1, 1, 2)
                corners = cv2.cornerSubPix(
                    gray,
                    locations.copy(),
                    (3, 3),
                    (-1, -1),
                    (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 12, 0.025),
                ).reshape(-1, 2)
                xx, yy = np.rint(pixels).astype(int).T
                xx = xx.clip(0, gray.shape[1] - 1)
                yy = yy.clip(0, gray.shape[0] - 1)
                strength = cv2.cornerMinEigenVal(gray, 5)
                good = (strength[yy, xx] > 0.00025) & (
                    np.linalg.norm(corners - pixels, axis=1) < 1.5
                )
                pixels[good] = corners[good]

            # Keep descriptor spaces disjoint. Cross-family distances are
            # sqrt(2), while genuine same-family correspondences are closer.
            if descriptors is None:
                keypoints, descriptors = [], np.empty((0, 128), np.float32)
            roots = np.sqrt(descriptors / np.maximum(descriptors.sum(axis=1, keepdims=True), 1e-6))
            roots = np.pad(roots, ((0,0),(0,64)))
            learned = np.pad(learned, ((0,0),(128,0)))
            sift_xy = np.array([key.pt for key in keypoints]).reshape(-1,2)
            if len(learned) + len(roots) >= 30:
                return np.vstack((sift_xy,pixels)), np.vstack((roots,learned))
        if descriptors is None or len(descriptors) < 30:
            raise ValueError("可跟踪纹理太少，请多拍入一些桌沿、纹理或静止物体")
        roots = np.sqrt(descriptors / np.maximum(descriptors.sum(axis=1, keepdims=True), 1e-6))
        return np.asarray([key.pt for key in keypoints]), roots

    def initialize(self, image, gravity, focal):
        h, w = image.shape[:2]
        pixels, descriptors = self.features(image)
        geometry = self.depth_model.infer(image, focal)
        basis, origin, scale, metrics = fit_surface(geometry, self.point, gravity, self.height)
        matrix = np.column_stack((basis, origin))
        self.k = geometry.k
        self.camera = self.colmap.Camera(model="PINHOLE", width=w, height=h,
                                         params=[self.k[0, 0], self.k[1, 1], self.k[0, 2], self.k[1, 2]])
        keyframe = self.landmarks(pixels, descriptors, geometry, matrix, scale, seed=True)
        if len(keyframe.points) < 34:
            self.camera = None
            raise ValueError("平面周围纹理太少，请稍微拉远，让桌沿或地面接缝入镜")
        self.keyframes.append(keyframe)
        self.map_images = [MapImage(pixels, descriptors, matrix, geometry, scale)]
        if self.feature_model is not None:
            self.dense_references.append((image.copy(), geometry, matrix, scale))
        self.metrics = metrics
        self.up_samples = [unit(matrix[:,:3].T @ gravity)] if gravity is not None else []
        if gravity is None:
            self.observe_room(image, matrix)
        self.frame_features = (pixels, descriptors)
        self.set_pose(matrix, len(keyframe.points), 0.)
        self.status = "平面已定位"
        self.inserted_at = monotonic()

    def landmarks(self, pixels, descriptors, geometry, pose, scale, seed=False):
        h, w = geometry.depth.shape
        indices = np.rint(pixels).astype(int)
        indices = np.clip(indices, [0, 0], [w - 1, h - 1])
        xx, yy = indices.T
        depth = geometry.depth[yy, xx].astype(float) * scale
        observed = rays(pixels, self.k)
        center = -pose[:, :3].T @ pose[:, 3]
        directions = observed @ pose[:, :3]
        heights = (observed * depth[:, None] - pose[:, 3]) @ pose[:, :3]
        normal_alignment = abs(geometry.normals[yy, xx] @ pose[:, 2])
        valid = geometry.valid[yy, xx]
        planar = valid & (abs(heights[:, 2]) < .023 + .022 * depth) & (normal_alignment > .78)
        with np.errstate(divide="ignore", invalid="ignore"):
            points_on_plane = center - directions * (center[2] / directions[:, 2, None])
        planar &= (directions[:, 2] < -.1) & (np.linalg.norm(points_on_plane[:, :2], axis=1) < 2.0)
        heights[planar] = points_on_plane[planar]
        if seed:
            # Smooth-depth landmarks in the surrounding room also anchor low-texture planes.
            safe_depth = np.where(geometry.valid, geometry.depth, 0.).astype(np.float32)
            neighborhood = np.ones((3, 3), np.uint8)
            spread = cv2.dilate(safe_depth, neighborhood) - cv2.erode(safe_depth, neighborhood)
            stable = valid & (spread[yy, xx] * scale < .024 + .04 * depth)
            stable &= (depth < 3.7) & (abs(heights[:, 2]) < 1.7) & (np.linalg.norm(heights[:, :2], axis=1) < 3.5)
            counts = {}
            limit = min(135, max(48, int(planar.sum() * 1.35)))
            added = 0
            for index in np.flatnonzero(stable & ~planar):
                cell = (xx[index] // 48, yy[index] // 48)
                if counts.get(cell, 0) >= 6:
                    continue
                planar[index] = True
                counts[cell] = counts.get(cell, 0) + 1
                added += 1
                if added >= limit:
                    break
        return Keyframe(descriptors[planar], np.ascontiguousarray(heights[planar], dtype=float), center)

    def set_pose(self, matrix, count, residual):
        self.current = {"projection": (self.k @ matrix).round(7).tolist(),
                        "inliers": count, "reprojection_px": round(residual, 3)}

    def observe_room(self, image, pose):
        """Accumulate room-line directions in the localization map, independent of object capture."""
        eye = -pose[:, :3].T @ pose[:, 3]
        look = pose[2, :3]
        for old_eye, old_look, _ in self.line_samples:
            if np.linalg.norm(old_eye-eye) < 0.065 and old_look @ look > np.cos(np.deg2rad(10)):
                return
        lines = vertical_lines(image, self.k @ pose)
        if lines is None:
            return
        self.line_samples.append((eye, look.copy(), lines))
        if len(self.line_samples) > 10:
            eyes = np.array([sample[0] for sample in self.line_samples])
            looks = np.array([sample[1] for sample in self.line_samples])
            distances = np.linalg.norm(eyes[:, None] - eyes[None, :], axis=2) + 0.25*(1 - looks @ looks.T)
            np.fill_diagonal(distances, np.inf)
            del self.line_samples[int(distances.min(axis=1).argmin())]
        if len(self.line_samples) >= 4:
            axis = common_vertical([sample[2] for sample in self.line_samples])
            if axis is not None:
                self.scene_up = axis

    def solve_pose(self, p2, p3, gravity):
        if len(p2) < 16:
            return None
        try:
            result = self.colmap.estimate_and_refine_absolute_pose(
                p2, p3, self.camera, {"ransac": {"max_error": 3., "max_num_trials": 700, "random_seed": 0}})
        except ValueError:
            return None
        if result is None:
            return None
        mask = np.array(result["inlier_mask"], dtype=bool)
        count = int(mask.sum())
        if count < max(15, .43 * len(p2)) or np.ptp(p2[mask], axis=0).min() < min(self.camera.width, self.camera.height) * .12:
            return None
        pose = result["cam_from_world"].matrix()
        center = -pose[:, :3].T @ pose[:, 3]
        if not .10 < center[2] < 3.5 or (gravity is not None and pose[:, 2] @ gravity < .86):
            return None
        errors = np.linalg.norm(project(self.k @ pose, p3[mask]) - p2[mask], axis=1)
        residual = float(np.median(errors))
        if residual > 2.4:
            return None
        return pose, count, residual

    def relative_pose(self, first, second, geometry, reference, scale, gravity):
        """Recover camera motion from image geometry, then fix scale from the map."""
        essential, inliers = cv2.findEssentialMat(first,second,self.k,method=cv2.USAC_MAGSAC,
                                                  prob=.999,threshold=1.5)
        if essential is None or essential.shape != (3,3):
            return None
        count, rotation, translation, visible = cv2.recoverPose(essential,first,second,self.k,mask=inliers)
        if count < max(24,len(first)*.35):
            return None
        selected = visible.ravel() > 0
        first, second = first[selected], second[selected]
        if np.ptp(first,axis=0).min() < min(geometry.depth.shape)*.18:
            return None
        second_camera = np.column_stack((rotation,translation))
        h = cv2.triangulatePoints(self.k@np.eye(3,4),self.k@second_camera,first.T,second.T).T
        valid = abs(h[:,3]) > 1e-8
        cloud = h[:,:3]/np.where(valid,h[:,3],1)[:,None]
        match = self.landmarks(first,np.arange(len(first)),geometry,reference,scale,seed=True)
        idx = match.descriptors
        if len(idx) < 18:
            return None
        depth = match.points@reference[2,:3]+reference[2,3]
        # Discard near-infinite points whose triangulated scale is ill-conditioned.
        good = valid[idx] & (cloud[idx,2] > 0) & (cloud[idx,2] < 35)
        ratios = depth[good]/cloud[idx[good],2]
        if len(ratios) < 14:
            return None
        motion = np.median(ratios)
        if not .006 < motion < 1.5 or np.median(abs(ratios/motion-1)) > .16:
            return None
        pose = rotation @ reference
        pose[:, 3] += translation[:, 0] * motion
        center = -pose[:,:3].T@pose[:,3]
        if not .10 < center[2] < 3.5 or (gravity is not None and pose[:,2]@gravity < .86):
            return None
        errors = np.linalg.norm(project(self.k@pose,match.points)-second[idx],axis=1)
        supported = errors < 3.5
        if supported.sum() < max(12,len(errors)*.30):
            return None
        return pose, int(supported.sum()), float(np.median(errors[supported]))

    def feature_pairs(self, source, descriptors):
        if self.feature_model is not None:
            matches = self.feature_model.nearest_tracking_pairs(source, descriptors, .78)
            if matches is not None:
                unique = {}
                for q, t, distance in matches:
                    old = unique.get(t)
                    if old is None or distance < old[1]:
                        unique[t] = q, distance
                return np.array([(q, t) for t, (q, _) in unique.items()], dtype=int).reshape(-1, 2)
        pairs = self.matcher.knnMatch(source, descriptors, k=2)
        unique = {}
        for first, second in pairs:
            if first.distance < .78 * second.distance:
                old = unique.get(first.trainIdx)
                if old is None or first.distance < old.distance:
                    unique[first.trainIdx] = first
        return np.array([(m.queryIdx, m.trainIdx) for m in unique.values()], dtype=int).reshape(-1, 2)

    def estimate(self, pixels, descriptors, gravity, frames=None):
        best = None
        for keyframe in reversed(self.keyframes if frames is None else frames):
            if len(descriptors) < 2 or not len(keyframe.descriptors):
                continue
            pairs = self.feature_pairs(keyframe.descriptors, descriptors)
            if len(pairs) < 16:
                continue
            p2 = pixels[pairs[:, 1]]
            p3 = keyframe.points[pairs[:, 0]]
            estimate = self.solve_pose(p2, p3, gravity)
            if estimate is None:
                continue
            pose, count, residual = estimate
            if best is None or count - 4 * residual > best[1] - 4 * best[2]:
                best = pose, count, residual
            if count > 90 and residual < 1.2:
                break
        return best

    def extend_map(self, pixels, descriptors, estimate, gravity, stereo_tracked):
        """Triangulate static texture between keyframes, independently of surface class."""
        pose = estimate[0]
        eye = -pose[:, :3].T @ pose[:, 3]
        reference_eyes = [-ref.pose[:, :3].T @ ref.pose[:, 3] for ref in self.map_images]
        distances = np.linalg.norm(np.array(reference_eyes) - eye, axis=1)
        if distances.min() < .045:
            return estimate
        for index in np.argsort(distances):
            ref = self.map_images[index]
            pairs = self.feature_pairs(ref.descriptors, descriptors)
            if len(pairs) < 35:
                continue
            a, b = ref.pixels[pairs[:, 0]], pixels[pairs[:, 1]]
            if not stereo_tracked:
                if ref.geometry is None:
                    continue
                recovered = self.relative_pose(a, b, ref.geometry, ref.pose, ref.scale, gravity)
                if recovered is None:
                    continue
                pose = recovered[0]
            p, q = self.k @ ref.pose, self.k @ pose
            h = cv2.triangulatePoints(p, q, a.T, b.T).T
            ok = abs(h[:, 3]) > 1e-9
            cloud = h[:, :3] / np.where(ok, h[:, 3], 1)[:, None]
            eye = -pose[:, :3].T @ pose[:, 3]
            u, v = cloud - reference_eyes[index], cloud - eye
            ok &= (u*v).sum(axis=1) < np.cos(np.deg2rad(2.5)) * np.linalg.norm(u, axis=1) * np.linalg.norm(v, axis=1)
            for camera, obs in ((p, a), (q, b)):
                xyz = cloud @ camera[:, :3].T + camera[:, 3]
                ok &= (xyz[:, 2] > .12) & (xyz[:, 2] < 4.)
                ok &= np.linalg.norm(xyz[:, :2] / np.maximum(xyz[:, 2:], 1e-8) - obs, axis=1) < 1.4
            if ok.sum() < 30 or np.ptp(b[ok], axis=0).min() < min(self.camera.width, self.camera.height) * .25:
                continue
            current = MapImage(pixels, descriptors, pose)
            # Associate existing multiview tracks first. Avoid duplicate
            # observations of a landmark in one camera.
            used = set()
            for previous in reversed(self.map_images):
                hits = pairs if previous is ref else self.feature_pairs(previous.descriptors, descriptors)
                candidates = [(new, previous.landmarks[old]) for old, new in hits if old in previous.landmarks]
                if not candidates:
                    continue
                indices, ids = map(np.array, zip(*candidates))
                locations = np.array([self.map_points[k] for k in ids])
                qcam = locations @ q[:, :3].T + q[:, 3]
                residual = np.linalg.norm(qcam[:, :2]/np.maximum(qcam[:, 2:], 1e-6)-pixels[indices], axis=1)
                for at in np.flatnonzero((qcam[:, 2] > .12) & (residual < 3.)):
                    new, key = indices[at], ids[at]
                    if key not in used and new not in current.landmarks:
                        used.add(key)
                        current.landmarks[new] = key
            for (old, new), xyz in zip(pairs[ok], cloud[ok]):
                if old in ref.landmarks or new in current.landmarks:
                    continue
                key = self.next_landmark
                self.next_landmark += 1
                ref.landmarks[old] = current.landmarks[new] = key
                self.map_points[key] = xyz
            self.map_images.append(current)
            if len(self.map_images) > 10:
                del self.map_images[2]
            active = {key for f in self.map_images for key in f.landmarks.values()}
            self.map_points = {key: self.map_points[key] for key in active}
            solution = optimize_map(self.map_images, self.map_points, self.camera)
            if solution is not None:
                poses, updated = solution
                self.map_points.update(updated)
                for f, p_new in zip(self.map_images, poses):
                    f.pose = p_new
            tabletop = tracked_table(self.map_images[0], self.map_points, self.k, self.point)
            if tabletop is not None:
                self.tracked_table = tabletop
            self.stereo_frames = []
            for f in self.map_images:
                if not f.landmarks:
                    continue
                points = np.array([self.map_points[k] for k in f.landmarks.values()])
                self.stereo_frames.append(Keyframe(f.descriptors[list(f.landmarks)], points, -f.pose[:, :3].T @ f.pose[:, 3]))
            self.update_local_reference()
            self.map_revision += 1
            _, count, error = estimate if stereo_tracked else recovered
            return current.pose, count, error
        return estimate

    def update_local_reference(self):
        """Represent a multiview landmark by the observed descriptor closest to its mean."""
        observed = [f for f in self.map_images if f.landmarks]
        if len(observed) < 3:
            self.local_reference = None
            return
        keys = np.concatenate([list(f.landmarks.values()) for f in observed])
        descriptors = np.concatenate(
            [f.descriptors[list(f.landmarks)] for f in observed]
        )
        identifiers, first, inverse, counts = np.unique(
            keys, return_index=True, return_inverse=True, return_counts=True
        )
        eligible = np.flatnonzero(counts >= 3)
        if len(eligible) < 40:
            self.local_reference = None
            return
        totals = np.zeros(
            (len(identifiers), descriptors.shape[1]), dtype=descriptors.dtype
        )
        np.add.at(totals, inverse, descriptors)
        scores = np.einsum("ij,ij->i", descriptors, totals[inverse])
        maxima = np.full(len(identifiers), -np.inf, dtype=scores.dtype)
        np.maximum.at(maxima, inverse, scores)
        best = np.full(len(identifiers), len(keys), dtype=np.intp)
        winners = np.flatnonzero(scores == maxima[inverse])
        np.minimum.at(best, inverse[winners], winners)
        order = eligible[np.argsort(first[eligible])]
        self.local_reference = (
            np.stack([self.map_points[k] for k in identifiers[order]]),
            descriptors[best[order]],
        )

    def refine_local_pose(self, features, pose, gravity):
        """Check a pooled-landmark pose on points withheld from its PnP fit."""
        if self.local_reference is None or features is None:
            return None
        xyz, entries = self.local_reference
        pixels, descriptors = features
        pairs = self.feature_pairs(entries, descriptors)
        if len(pairs) < 40:
            return None
        uv, xyz = pixels[pairs[:, 1]], xyz[pairs[:, 0]]
        initial = np.linalg.norm(project(self.k @ pose, xyz) - uv, axis=1)
        consistent = initial < 8.0
        uv, xyz, initial = uv[consistent], xyz[consistent], initial[consistent]
        if len(uv) < 40:
            return None
        hold = np.arange(len(uv)) % 4 == 0
        solved = self.solve_pose(uv[~hold], xyz[~hold], gravity)
        if solved is None:
            return None
        fitted = solved[0]
        after = np.linalg.norm(project(self.k @ fitted, xyz[hold]) - uv[hold], axis=1)
        before = initial[hold]
        if (
            np.median(after) >= 0.90 * np.median(before)
            or (after < 2.0).sum() < max(9, (before < 2.0).sum())
            or np.trace(fitted[:, :3] @ pose[:, :3].T) < 1 + 2 * np.cos(np.deg2rad(3))
        ):
            return None
        return solved

    def consume(self, image, _projection, gravity, focal=None):
        self.current = None
        self.frame_features = None
        if self.camera is None:
            self.initialize(image, gravity, focal)
            return
        if image.shape[:2] != (self.camera.height, self.camera.width):
            self.status = "画面尺寸变化，请重新定位平面"
            return
        try:
            pixels, descriptors = self.features(image)
            stereo = self.estimate(pixels, descriptors, gravity, self.stereo_frames)
            estimate = stereo or self.estimate(pixels, descriptors, gravity)
        except ValueError:
            pixels = descriptors = estimate = None
        if not estimate and self.feature_model is not None:
            for reference, geometry, pose, scale in reversed(self.dense_references):
                pairs = self.feature_model.match_features([reference, image])
                if not pairs or len(pairs[0][2]) < 16:
                    continue
                _, _, first, second = pairs[0]
                # Use the target pixels as payload so that landmark filtering
                # keeps 2-D/3-D correspondences in exactly the same order.
                matches = self.landmarks(first, second, geometry, pose, scale, seed=True)
                estimate = self.solve_pose(matches.descriptors, matches.points, gravity)
                if estimate is None:
                    estimate = self.relative_pose(first,second,geometry,pose,scale,gravity)
                if estimate:
                    break
        if not estimate:
            self.status = "定位丢失，缓慢移回刚才拍过的位置"
            return
        if pixels is not None and stereo is not None:
            estimate = self.refine_local_pose((pixels,descriptors),estimate[0],gravity) or estimate
        if pixels is not None and (not self.stereo_frames or stereo is not None):
            estimate = self.extend_map(pixels, descriptors, estimate, gravity, stereo is not None)
        pose, count, error = estimate
        if pixels is not None:
            self.frame_features = (pixels, descriptors)
        if gravity is not None:
            up = unit(pose[:,:3].T @ gravity)
            if up[2]>.88:
                self.up_samples = (self.up_samples+[up])[-24:]
        elif count >= 26 and error < 1.65:
            self.observe_room(image, pose)
        self.set_pose(pose, count, error)
        self.status = "平面已跟踪"
        center = -pose[:, :3].T @ pose[:, 3]
        if pixels is not None and count >= 26 and error < 1.65 and monotonic() - self.inserted_at > .7 and min(
            np.linalg.norm(frame.center - center) for frame in self.keyframes
        ) > .075:
            self.inserted_at = monotonic()
            geometry = self.depth_model.infer(image, focal)
            scale = align_floor_depth(geometry, pose, self.k)
            if scale is not None:
                frame = self.landmarks(pixels, descriptors, geometry, pose, scale)
                if len(frame.points) > 45:
                    if len(self.keyframes) > 7:
                        del self.keyframes[1]
                    self.keyframes.append(frame)
                    if self.feature_model is not None:
                        if len(self.dense_references) >= 3:
                            del self.dense_references[1]
                        self.dense_references.append((image.copy(), geometry, pose.copy(), scale))

    def public(self):
        return {"tracking": self.current, "message": self.status, "plane": self.metrics,
                "keyframes": len(self.keyframes)}

    def register_capture(self, view, features):
        """Resect an earlier scan frame against the latest bundle-adjusted map."""
        if not self.stereo_frames or features is None:
            return view
        pixels, descriptors = features
        h, w = view.mask.shape
        resize = np.diag([w/self.camera.width, h/self.camera.height, 1.])
        original = np.linalg.solve(resize, view.projection)
        pooled = self.refine_local_pose(features, np.linalg.solve(self.k, original), None)
        if pooled is not None:
            return replace(view,projection=resize @ self.k @ pooled[0],tracking_projection=view.projection)
        eye = -np.linalg.solve(original[:,:3],original[:,3])
        nearby = sorted(self.stereo_frames, key=lambda ref: np.linalg.norm(ref.center-eye))[:4]
        wins = []
        for ref in nearby:
            pairs = self.feature_pairs(ref.descriptors, descriptors)
            if len(pairs) < 36:
                continue
            uv = pixels[pairs[:,1]]
            xyz = ref.points[pairs[:,0]]
            check = np.arange(len(pairs)) % 4 == 0
            before = np.linalg.norm(project(original, xyz[check])-uv[check],axis=1)
            if np.median(before) < .75:
                continue
            estimate = self.solve_pose(uv[~check], xyz[~check], None)
            if estimate is None:
                continue
            updated = self.k @ estimate[0]
            after = np.linalg.norm(project(updated,xyz[check])-uv[check],axis=1)
            if np.median(after) < min(1.6,np.median(before)*.78) and (after<2.).sum() >= 8:
                wins.append(((after<2.).sum(), np.median(after), updated))
        if not wins:
            return view
        best = max(wins, key=lambda v: v[0]/(1+v[1]))
        return replace(view,projection=resize @ best[2],tracking_projection=view.projection)


def align_floor_depth(geometry, pose, k, exclude=None):
    h, w = geometry.depth.shape
    yy, xx = np.mgrid[3:h - 3:5, 3:w - 3:5]
    normal = pose[:, 2]
    offset = normal @ pose[:, 3]
    camera_rays = rays(np.stack((xx.ravel(), yy.ravel()), axis=1), k)
    with np.errstate(divide="ignore", invalid="ignore"):
        expected = offset / (camera_rays @ normal)
    depth = geometry.depth[yy, xx].ravel()
    keep = geometry.valid[yy, xx].ravel() & (abs(geometry.normals[yy, xx].reshape(-1, 3) @ normal) > .89)
    keep &= (expected > .16) & (expected < 2.2)
    if exclude is not None:
        keep &= ~exclude[yy, xx].ravel().astype(bool)
    ratios = expected[keep] / depth[keep]
    ratios = ratios[np.isfinite(ratios) & (ratios > .45) & (ratios < 2.3)]
    if len(ratios) < 65:
        return None
    median = np.median(ratios)
    inliers = ratios[abs(ratios - median) < .13 * median]
    if len(inliers) < max(55, len(ratios) * .51):
        return None
    return float(np.median(inliers))
