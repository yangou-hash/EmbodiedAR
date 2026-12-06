import cv2
import numpy as np


def unit(vector):
    return vector / max(1e-9, np.linalg.norm(vector))


def camera_center(projection):
    return np.linalg.solve(projection[:, :3], -projection[:, 3])


def project(projection, xyz):
    projected = np.asarray(xyz) @ projection[:, :3].T + projection[:, 3]
    return projected[..., :2] / projected[..., 2:3]


def plane_from_points(points, up):
    rng = np.random.default_rng(14)
    best = np.zeros(len(points), dtype=bool)
    for _ in range(140):
        a, b, c = points[rng.choice(len(points), 3, replace=False)]
        cross = np.cross(b - a, c - a)
        if np.linalg.norm(cross) < .00008:
            continue
        normal = unit(cross)
        if up is not None and abs(normal @ up) < .91:
            continue
        inside = abs((points - a) @ normal) < .009
        if inside.sum() > best.sum():
            best = inside
    if best.sum() < 13 or best.mean() < .57:
        raise ValueError("桌面特征不足或混入了其他平面")
    inliers = points[best]
    center = inliers.mean(axis=0)
    _, extents, vectors = np.linalg.svd(inliers - center, full_matrices=False)
    if extents[1] / np.sqrt(len(inliers)) < .022:
        raise ValueError("桌面特征分布太窄")
    normal = vectors[-1]
    if up is not None and abs(normal @ up) < .93:
        raise ValueError("测得的平面与手机重力方向不一致")
    if up is not None and normal @ up < 0:
        normal = -normal
    error = np.sqrt(np.mean(((inliers - center) @ normal) ** 2))
    return center, normal, int(best.sum()), float(error)


class TableCalibration:
    def __init__(self, point):
        self.point = np.array(point, dtype=float)
        self.reference = None
        self.previous = None
        self.result = None
        self.status = "对准空桌面并缓慢横移手机"

    def consume(self, frame, projection, gravity):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        dimensions = np.array(gray.shape[::-1])
        if self.reference is None:
            center = np.rint(self.point * dimensions).astype(int)
            region = np.zeros_like(gray)
            cv2.circle(region, tuple(center), round(min(dimensions) * .22), 255, -1)
            points = cv2.goodFeaturesToTrack(gray, 140, .012, 6, mask=region, blockSize=5)
            if points is None or len(points) < 24:
                self.status = "请选有木纹或若干平贴纹理点的空桌面"
                return
            self.reference = projection, points.reshape(-1, 2), gravity, center
            self.previous = gray, points
            self.status = "保持标记和桌面纹理可见，平移约 12–20 cm"
            return
        if self.result is not None:
            return
        old_gray, old_points = self.previous
        first_projection, first_points, first_gravity, center = self.reference
        if gray.shape != old_gray.shape:
            self.reference = None
            return
        settings = {"winSize": (25, 25), "maxLevel": 3}
        tracked, flags, _ = cv2.calcOpticalFlowPyrLK(old_gray, gray, old_points, None, **settings)
        if tracked is None:
            self.reference = None
            return
        back, back_flags, _ = cv2.calcOpticalFlowPyrLK(gray, old_gray, tracked, None, **settings)
        if back is None:
            self.reference = None
            return
        keep = (flags.ravel() > 0) & (back_flags.ravel() > 0)
        keep &= np.linalg.norm((back - old_points).reshape(-1, 2), axis=1) < 1.4
        keep &= (tracked.reshape(-1, 2) > 3).all(axis=1) & (tracked.reshape(-1, 2) < dimensions - 3).all(axis=1)
        first_points = first_points[keep]
        tracked = tracked[keep]
        self.reference = first_projection, first_points, first_gravity, center
        self.previous = gray, tracked
        if len(tracked) < 18:
            self.reference = None
            self.status = "跟踪丢失，缓慢移回桌面取景区"
            return
        first_camera = camera_center(first_projection)
        current_camera = camera_center(projection)
        baseline = np.linalg.norm(first_camera - current_camera)
        if baseline < .105:
            self.status = f"已平移 {baseline * 100:.1f} cm，再继续横移"
            return
        tracked = tracked.reshape(-1, 2)
        points = cv2.triangulatePoints(first_projection, projection, first_points.T, tracked.T).T
        xyz = points[:, :3] / np.where(abs(points[:, 3:]) < 1e-8, np.nan, points[:, 3:])
        valid = np.isfinite(xyz).all(axis=1) & (np.linalg.norm(xyz - first_camera, axis=1) < 2.2)
        valid &= (xyz @ first_projection[2, :3] + first_projection[2, 3] > 0)
        valid &= (xyz @ projection[2, :3] + projection[2, 3] > 0)
        valid &= np.linalg.norm(project(first_projection, xyz) - first_points, axis=1) < 2.8
        valid &= np.linalg.norm(project(projection, xyz) - tracked, axis=1) < 2.8
        if valid.sum() < 18:
            self.status = "三角化有效特征不足，尽量横向移动并保持稳定"
            return
        gravity_samples = [value for value in (first_gravity, gravity) if value is not None]
        up = unit(sum(gravity_samples)) if gravity_samples else None
        try:
            plane, normal, count, residual = plane_from_points(xyz[valid], up)
        except ValueError as error:
            self.status = str(error)
            return
        if (first_camera - plane) @ normal < 0:
            if up is not None:
                self.status = "重力与相机位于桌面的两侧，请检查手机姿态"
                return
            normal = -normal
        x_axis = unit(np.array([1., 0., 0.]) - normal * normal[0])
        if np.linalg.norm(x_axis) < .9:
            x_axis = unit(np.array([0., 1., 0.]) - normal * normal[1])
        y_axis = unit(np.cross(normal, x_axis))
        ray = np.linalg.solve(first_projection[:, :3], [*center, 1.])
        divisor = ray @ normal
        if abs(divisor) < 1e-4:
            self.status = "请提高相机俯视角度"
            return
        origin = first_camera + ray * ((plane - first_camera) @ normal / divisor)
        self.result = {"origin_m": origin.round(6).tolist(), "basis": np.stack((x_axis, y_axis, normal), axis=1).round(7).tolist(),
                       "inliers": count, "fit_rms_m": round(residual, 5),
                       "baseline_m": round(float(baseline), 4), "gravity_used": bool(gravity_samples)}
        self.status = "实际桌面平面已拟合"
