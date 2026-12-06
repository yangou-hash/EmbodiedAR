import json
import math
import mimetypes
import re
from copy import deepcopy
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from queue import SimpleQueue
from threading import Lock, Thread
from time import monotonic, sleep
from urllib.parse import urlsplit

from .v1 import SCAN_ROUTE, mesh_payload, motion_options, on_workbench, proxy_perception, reachable, robot_pose, vector
from .workspace import CONFIG, ROOT, contains, to_sim


TERMINAL = {"SUCCEEDED", "FAILED", "CANCELLED"}
TASK_ID = re.compile(r"[A-Za-z0-9_-]{1,64}")


class ApiError(Exception):
    def __init__(self, status, message):
        super().__init__(message)
        self.status = status


def task_parameters(data, objects):
    if not isinstance(data, dict):
        raise ApiError(400, "任务必须为 JSON 对象")
    task_id = data.get("task_id")
    if not isinstance(task_id, str) or not TASK_ID.fullmatch(task_id):
        raise ApiError(400, "task_id 必须为 1–64 个字母、数字、下划线或连字符")
    if type(data.get("schema_version")) is not int or data["schema_version"] != 1:
        raise ApiError(400, "schema_version 必须为 1")
    if data.get("task_type") not in ("pick_place", "pick_move"):
        raise ApiError(400, "task_type 必须为 pick_place 或 pick_move")
    object_id = data.get("object_id")
    if not isinstance(object_id, str) or object_id not in objects:
        raise ApiError(400, "无法识别操作对象")
    target = data.get("target")
    if not isinstance(target, dict) or target.get("frame_id") != CONFIG["frame_id"]:
        raise ApiError(400, "target.frame_id 必须为 table")
    xy = target.get("position_xy_m")
    if not isinstance(xy, list) or len(xy) != 2 or any(
        type(value) not in (int, float) or (type(value) is float and not math.isfinite(value))
        for value in xy
    ):
        raise ApiError(400, "目标必须包含两个有限的米制坐标")
    if not contains(*xy):
        raise ApiError(422, "目标超出机械臂工作范围")
    return task_id, data["task_type"], object_id, tuple(map(float, xy))


class TaskStore:
    def __init__(self, record_path):
        self.record_path = record_path
        self.commands = SimpleQueue()
        self.lock = Lock()
        self.tasks = {}
        self.active = None
        self.ready = False
        self.objects = {}
        self.scan = None
        self.scan_mesh = None
        self.drop_mesh = None
        self.robot_mesh = None
        self.robot_pose = {"uv_m": [0, .49], "yaw_deg": 0}
        self.cancelled = set()
        self.robot_state = None
        self.frame = None
        self.instance_id = datetime.now(timezone.utc).isoformat()

    def _create(self, task_id, command, **fields):
        self.tasks[task_id] = {
            "task_id": task_id, "status": "RECEIVED", "phase": "RECEIVED",
            "progress": 0, "message": "任务已收到", "backend": "isaac",
            "robot_state": self.robot_state, "objects": self.objects,
            "received_at": datetime.now(timezone.utc).isoformat(), **fields,
        }
        self.active = task_id
        self.commands.put((task_id, command))
        return deepcopy(self.tasks[task_id]), 202

    def submit(self, data):
        with self.lock:
            task_id, kind, object_id, xy = task_parameters(data, self.objects)
            try:
                options = motion_options(data)
            except ValueError as error:
                raise ApiError(422, str(error)) from error
            target = {"frame_id": CONFIG["frame_id"], "position_xy_m": list(xy)}
            existing = self.tasks.get(task_id)
            if existing:
                if (existing.get("task_type"), existing.get("object_id"), existing.get("target")) == (
                    kind, object_id, target
                ) and all(existing.get(key) == options.get(key) for key in ("grasp", "trajectory_uvw_m")):
                    return deepcopy(existing), 200
                raise ApiError(409, "task_id 已用于其他任务")
            self._ensure_available()
            if not reachable(xy, self.robot_pose):
                raise ApiError(422, "目标超出当前底座的操作区域")
            height = self.scan["dimensions_m"][2]
            return self._create(
                task_id, kind, task_type=kind, object_id=object_id, target=target,
                target_sim_xyz_m=to_sim(*xy, height / 2), **options,
            )

    def scene_command(self, data, kind):
        task_id = data.get("task_id") if isinstance(data, dict) else None
        if not isinstance(task_id, str) or not TASK_ID.fullmatch(task_id):
            raise ApiError(400, "无效 task_id")
        fields = {}
        try:
            if kind in ("import_mesh", "extract_mesh"):
                params = mesh_payload(data.get("mesh"), require_workspace=kind == "import_mesh")
            elif kind == "home_arm":
                params = {}
            else:
                params = robot_pose(data)
            if kind == "extract_mesh":
                destination = vector(data.get("target_uv_m"), 2)
                if not contains(*destination):
                    raise ValueError("提取后的放置点须位于绿色区域")
                if not on_workbench(params["center_uv_m"], params["dimensions_m"]):
                    raise ValueError("实物超出仿真台面，请先指定仿真入场点")
                fields = {"object_id": "scan_object", "source_uv_m": params["center_uv_m"],
                          "target": {"frame_id": CONFIG["frame_id"], "position_xy_m": destination},
                          "target_sim_xyz_m": to_sim(*destination, params["dimensions_m"][2] / 2),
                          **motion_options(data)}
        except ValueError as error:
            raise ApiError(422, str(error)) from error
        with self.lock:
            existing = self.tasks.get(task_id)
            if existing:
                if existing["task_type"] == kind:
                    return deepcopy(existing), 200
                raise ApiError(409, "task_id 已用于其他任务")
            self._ensure_available()
            if kind == "extract_mesh" and not all(reachable(point, self.robot_pose) for point in (
                params["center_uv_m"], destination
            )):
                raise ApiError(422, "实物或落点超出当前底座可达区。可移动底座，或指定模型入场点")
            if kind == "import_mesh" and not reachable(params["center_uv_m"], self.robot_pose):
                raise ApiError(422, "入场点超出当前底座的操作区域")
            result = self._create(task_id, kind, task_type=kind, **fields)
            self.scene_payload = params
            return result

    def cancel(self, task_id):
        with self.lock:
            if task_id != self.active or self.tasks[task_id]["task_type"] not in ("pick_place", "pick_move", "extract_mesh"):
                raise ApiError(409, "当前没有可停止的抓取任务")
            self.cancelled.add(task_id)
            return deepcopy(self.tasks[task_id]), 202

    def was_cancelled(self, task_id):
        with self.lock:
            return task_id in self.cancelled

    def reset(self, data):
        task_id = data.get("task_id") if isinstance(data, dict) else None
        if not isinstance(task_id, str) or not TASK_ID.fullmatch(task_id):
            raise ApiError(400, "场景重置需要有效的 task_id")
        with self.lock:
            if task_id in self.tasks:
                if self.tasks[task_id]["task_type"] != "reset":
                    raise ApiError(409, "task_id 已用于其他任务")
                return deepcopy(self.tasks[task_id]), 200
            self._ensure_available()
            return self._create(task_id, "reset", task_type="reset")

    def _ensure_available(self):
        if not self.ready:
            raise ApiError(503, "仿真正在启动")
        if self.active:
            raise ApiError(409, "机械臂正在执行任务")

    def get(self, task_id):
        with self.lock:
            if task_id not in self.tasks:
                raise ApiError(404, "任务不存在")
            return deepcopy(self.tasks[task_id])

    def health(self, task_id=None):
        with self.lock:
            snapshot = {
                "schema_version": 1, "instance_id": self.instance_id, "ready": self.ready,
                "backend": "isaac", "robot": "RUNNING" if self.active else "IDLE",
                "active_task_id": self.active, "objects": self.objects,
                "robot_state": self.robot_state, "simulation_camera": self.frame is not None,
                "v1": True, "scan_object": self.scan, "robot_pose": self.robot_pose,
            }
            if task_id:
                task = self.tasks.get(task_id)
                snapshot["task"] = {key: value for key, value in task.items()
                                    if key not in ("robot_state", "objects")} if task else None
            return deepcopy(snapshot)

    def publish(self, task_id=None, *, objects=None, robot_state=None, ready=None, **fields):
        with self.lock:
            if objects is not None:
                self.objects = deepcopy(objects)
            if robot_state is not None:
                self.robot_state = deepcopy(robot_state)
            if ready is not None:
                self.ready = ready
            if task_id is None:
                return
            state = self.tasks[task_id]
            state.update(fields, objects=self.objects, robot_state=self.robot_state)
            if state["status"] in TERMINAL:
                state["completed_at"] = datetime.now(timezone.utc).isoformat()
                self.cancelled.discard(task_id)
                self.active = None
                if self.record_path:
                    try:
                        with self.record_path.open("a", encoding="utf-8") as log:
                            log.write(json.dumps(state, ensure_ascii=False) + "\n")
                    except OSError as error:
                        print(f"Could not write task log: {error}", flush=True)
                while len(self.tasks) > 200:
                    del self.tasks[next(iter(self.tasks))]


def serve(host, port, store, perception=None):
    web = ROOT / "mobile" / "web"
    static_files = {
        "/": web / "index.html",
        "/marker": web / "marker.html",
        "/v1": web / "index.html",
        "/workspace.json": ROOT / "protocol" / "workspace.json",
    }

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def reply(self, status, content, content_type):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(content)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(content)

        def json_reply(self, status, data):
            self.reply(status, json.dumps(data, ensure_ascii=False).encode(), "application/json; charset=utf-8")

        def read_body(self, limit):
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= limit:
                    raise ValueError()
                self.connection.settimeout(8)
                body = self.rfile.read(length)
                if len(body) != length:
                    raise ValueError()
                return body
            except (ValueError, TimeoutError):
                self.close_connection = True
                raise ApiError(400, "请求体为空、超出限制或传输超时")

        def request_json(self, limit=4096):
            try:
                return json.loads(self.read_body(limit))
            except (ValueError, UnicodeError):
                raise ApiError(400, "请求体需要有效的 JSON")

        def video_stream(self):
            if store.frame is None:
                raise ApiError(404, "仿真相机尚未就绪")
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=embodied")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True
            self.connection.settimeout(3)
            end = monotonic() + 60
            last = None
            while monotonic() < end:
                latest = store.frame
                if latest is not last:
                    header = f"--embodied\r\nContent-Type: image/jpeg\r\nContent-Length: {len(latest)}\r\n\r\n"
                    self.wfile.write(header.encode("ascii") + latest + b"\r\n")
                    last = latest
                sleep(.075)

        def v1_request(self, method, path):
            if path == "/api/v1/health" and method == "GET":
                self.json_reply(200, store.health())
            elif method == "GET" and (state := re.fullmatch(r"/api/v1/state/([A-Za-z0-9_-]{1,64})", path)):
                self.json_reply(200, store.health(state[1]))
            elif path == "/api/v1/calibration" and method == "GET":
                self.json_reply(200, CONFIG)
            elif path == "/api/v1/robot/mesh" and method == "GET":
                if store.robot_mesh is None:
                    raise ApiError(503, "机械臂模型尚未就绪")
                self.reply(200, store.robot_mesh, "application/json")
            elif path == "/api/v1/scene/mesh" and method == "GET":
                if store.scan_mesh is None:
                    raise ApiError(404, "场景还没有扫描网格")
                self.reply(200, store.scan_mesh, "application/json")
            elif method == "GET" and (drop := re.fullmatch(r"/api/v1/scene/drop/([A-Za-z0-9_-]{1,64})", path)):
                with store.lock:
                    saved = store.drop_mesh
                if not saved or saved[0] != drop[1]:
                    raise ApiError(404, "该次掉落模型已经清理")
                self.reply(200, saved[1], "application/json")
            elif path == "/api/v1/video/sim.mjpg" and method == "GET":
                self.video_stream()
            elif path in ("/api/v1/scene/import", "/api/v1/scene/extract", "/api/v1/robot/pose", "/api/v1/robot/home") and method == "POST":
                kind = {"/pose": "move_robot", "/home": "home_arm", "/extract": "extract_mesh",
                        "/import": "import_mesh"}[path[path.rindex("/"):]]
                response, code = store.scene_command(
                    self.request_json(4096 if path.startswith("/api/v1/robot/") else 2_400_000), kind)
                self.json_reply(code, response)
            elif path == "/api/v1/tasks" and method == "POST":
                response, code = store.submit(self.request_json())
                self.json_reply(code, response)
            elif path == "/api/v1/sim/reset" and method == "POST":
                response, code = store.reset(self.request_json())
                self.json_reply(code, response)
            elif (match := re.fullmatch(r"/api/v1/tasks/([A-Za-z0-9_-]{1,64})(/cancel)?", path)):
                if match[2] and method == "POST":
                    self.request_json()
                    response, code = store.cancel(match[1])
                    self.json_reply(code, response)
                elif not match[2] and method == "GET":
                    self.json_reply(200, store.get(match[1]))
                else:
                    raise ApiError(405, "请求方法不受支持")
            elif SCAN_ROUTE.fullmatch(path):
                limit = 11_000_000 if path.endswith("/convert") else 260_000
                body = self.read_body(limit) if method == "POST" else None
                code, response = proxy_perception(perception, path, body)
                self.reply(code, response, "application/json")
            else:
                raise ApiError(404, "V1 接口不存在")

        def dispatch(self, method):
            path = urlsplit(self.path).path
            try:
                if path.startswith("/api/v1/"):
                    self.v1_request(method, path)
                elif method == "GET":
                    file = static_files.get(path)
                    if file is None:
                        file = web / path.lstrip("/")
                        if not file.resolve().is_relative_to(web.resolve()):
                            raise ApiError(404, "文件不存在")
                    if not file.is_file():
                        raise ApiError(404, "文件不存在")
                    self.reply(200, file.read_bytes(), mimetypes.guess_type(file.name)[0] or "application/octet-stream")
                else:
                    raise ApiError(404, "接口不存在")
            except ApiError as error:
                self.json_reply(error.status, {"error": str(error)})
            except (BrokenPipeError, ConnectionResetError, TimeoutError):
                pass

        def do_GET(self):
            self.dispatch("GET")

        def do_POST(self):
            self.dispatch("POST")

        def log_message(self, _format, *_args):
            pass

    http = ThreadingHTTPServer((host, port), Handler)
    Thread(target=http.serve_forever, daemon=True).start()
    print(f"Listening on {host}:{http.server_port} (isaac)", flush=True)
    return http
