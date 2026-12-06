import json
import math
import re
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from .workspace import CONFIG, contains


def vector(value, length):
    if not isinstance(value, list) or len(value) != length or any(
        type(component) not in (int, float) or not -100 < component < 100 for component in value
    ):
        raise ValueError(f"需要 {length} 个有效数值")
    return value


def mesh_payload(data, require_workspace=True):
    if not isinstance(data, dict):
        raise ValueError("需要扫描网格")
    center = vector(data.get("center_uv_m"), 2)
    if require_workspace and not contains(*center):
        raise ValueError("扫描物体中心超出桌面工作区")
    vertices = data.get("vertices")
    faces = data.get("faces")
    if not isinstance(vertices, list) or not 8 <= len(vertices) <= 18000:
        raise ValueError("网格顶点数不符合要求")
    if not isinstance(faces, list) or not 12 <= len(faces) <= 36000:
        raise ValueError("网格三角面数不符合要求")
    bounds = [[math.inf, -math.inf] for _ in range(3)]
    for vertex in vertices:
        vector(vertex, 3)
        for extent, coordinate in zip(bounds, vertex):
            extent[0] = min(extent[0], coordinate)
            extent[1] = max(extent[1], coordinate)
    dimensions = [round(high - low, 5) for low, high in bounds]
    if any(not .014 <= dim <= .22 for dim in dimensions):
        raise ValueError("网格尺寸超出可导入范围 1.4–22 cm")
    if any(abs(low + high) > .012 for low, high in bounds):
        raise ValueError("网格顶点需以模型中心为原点")
    for face in faces:
        if not isinstance(face, list) or len(face) != 3 or any(
            type(index) is not int or not 0 <= index < len(vertices) for index in face
        ) or len(set(face)) != 3:
            raise ValueError("网格包含无效三角面")
    name = data.get("label", "扫描物体")
    if not isinstance(name, str) or not name.strip():
        raise ValueError("物体名称无效")
    color = vector(data.get("color", [.30, .65, .50]), 3)
    if any(not 0 <= x <= 1 for x in color):
        raise ValueError("网格颜色超出范围")
    normalized = {"vertices": vertices, "faces": faces, "color": color, "center_uv_m": center,
                  "dimensions_m": dimensions, "label": name.strip()[:48]}
    reconstruction = data.get("reconstruction")
    methods = ("visual_hull", "visual_hull_open3d_tsdf", "triposr", "da3_joint_depth")
    if isinstance(reconstruction, dict) and reconstruction.get("method") in methods:
        normalized["reconstruction"] = {"method": reconstruction["method"]}
        for key in ("views", "depth_views"):
            value = reconstruction.get(key)
            if type(value) is int and 0 <= value <= 24:
                normalized["reconstruction"][key] = value
        for key in ("silhouette_match", "outline_iou", "surface_support"):
            score = reconstruction.get(key)
            if type(score) in (float, int) and 0. <= score <= 1.:
                normalized["reconstruction"][key] = score
    return normalized


def robot_pose(data):
    uv = vector(data.get("uv_m"), 2)
    yaw = vector([data.get("yaw_deg")], 1)[0]
    if not -.20 <= uv[0] <= .20 or not .28 <= uv[1] <= .64 or not -65 <= yaw <= 65:
        raise ValueError("底座限于 U ±20 cm、V 28–64 cm、朝向 ±65°")
    return {"uv_m": uv, "yaw_deg": yaw}


def reachable(uv, pose):
    region = CONFIG["panda_workspace"]
    u, v = (p - base for p, base in zip(uv, pose["uv_m"]))
    angle = (math.degrees(math.atan2(u, -v)) - pose["yaw_deg"] + 180) % 360 - 180
    radius = math.hypot(u, v)
    return (region["inner_radius_m"] - 1e-8 <= radius <= region["outer_radius_m"] + 1e-8
            and abs(angle) <= region["half_angle_deg"] + 1e-8)


def workspace_outline(pose):
    region = CONFIG["panda_workspace"]
    limit = region["half_angle_deg"]
    angles = [math.radians(pose["yaw_deg"] - limit + 2 * limit * i / 80) for i in range(81)]
    u, v = pose["uv_m"]
    return [(u + r*math.sin(a), v - r*math.cos(a)) for r, arc in (
        (region["outer_radius_m"], angles), (region["inner_radius_m"], reversed(angles))) for a in arc]


def on_workbench(uv, dimensions):
    return all(lo + d / 2 <= p <= hi - d / 2 for p, d, (lo, hi) in
               zip(uv, dimensions[:2], CONFIG["v1_target_bounds_m"]))


def motion_options(data):
    path = data.get("trajectory_uvw_m")
    grasp = data.get("grasp")
    options = {}
    if path is not None:
        if not isinstance(path, list) or not 1 <= len(path) <= 48:
            raise ValueError("轨迹需要 1–48 个采样点")
        path = [vector(point, 3) for point in path]
        if any(not on_workbench(point[:2], [0, 0]) or not .09 <= point[2] <= .41 for point in path):
            raise ValueError("轨迹须在仿真台面上方 9–41 cm")
        if sum(math.dist(a, b) for a, b in zip(path, path[1:])) > 2.5:
            raise ValueError("轨迹过长，请画一条更直接的路径")
        options["trajectory_uvw_m"] = path
    if grasp is not None:
        if not isinstance(grasp, dict):
            raise ValueError("抓取位姿无效")
        yaw, height = vector([grasp.get("yaw_deg"), grasp.get("height_fraction")], 2)
        if not -90 <= yaw <= 90 or not .25 <= height <= .78:
            raise ValueError("夹爪朝向或接触高度超出范围")
        options["grasp"] = {"yaw_deg": yaw, "height_fraction": height}
    return options


SCAN_ROUTE = re.compile(r"/api/v1/(perception/health|model/convert|scans|scans/[a-f0-9]{32}(?:/(?:frame|mesh|finish|object))?)")


def proxy_perception(base, path, body):
    if not base:
        return 503, b'{"error":"Perception service unavailable"}'
    headers = {"Content-Type": "application/json"} if body is not None else {}
    try:
        timeout = 42 if path.endswith("/finish") else 25 if path.endswith("/convert") else 5
        with urlopen(Request(base + path, body, headers), timeout=timeout) as response:
            return response.status, response.read()
    except HTTPError as error:
        return error.code, error.read()
    except (URLError, TimeoutError):
        return 503, json.dumps({"error": "视觉服务暂时无法连接"}, ensure_ascii=False).encode()
