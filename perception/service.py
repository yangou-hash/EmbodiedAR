import argparse
import base64
import binascii
import gzip
import json
import re
import time
from collections import deque
from copy import copy
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Condition, Lock, Thread
from uuid import uuid4

import cv2
import numpy as np

try:
    import orjson
except ImportError:
    orjson = None

from .calibration import TableCalibration
from .markerless import MarkerlessTracker, MoGe
from .reconstruct import ObjectScan, Segmenter, import_glb


def numbers(value, shape):
    data = np.asarray(value, dtype=float)
    if data.shape != shape or not np.isfinite(data).all():
        raise ValueError("无效扫描参数")
    return data


def image_bytes(data):
    raw = base64.b64decode(data, validate=True)
    if not 200 < len(raw) <= 150_000 or raw[:2] != b"\xff\xd8":
        raise ValueError("视频帧必须为 JPEG，最大 150 KB")
    return raw


class Session:
    def __init__(self, engine):
        self.engine = engine
        self.touched = time.monotonic()
        self.pending = None
        self.lock = Lock()
        self.seq = -1
        self.received = 0
        self.processed = 0
        self.dropped = 0
        self.milliseconds = 0.0
        self.arrivals = deque(maxlen=24)
        self.result = None
        self.finished = False
        self.object = None
        self.scan_features = {}
        self.registered_views = {}
        self.object_after = -1
        self.rebuilding = False

    def decode_frame(self, data):
        sequence = data.get("seq")
        if type(sequence) is not int or not 0 <= sequence < 10_000_000:
            raise ValueError("无效帧序号")
        focal = None
        projection = None
        if isinstance(self.engine, MarkerlessTracker):
            if data.get("focal_ratio") is not None:
                focal = float(data["focal_ratio"])
                if not .45 < focal < 1.5:
                    raise ValueError("相机焦距范围无效")
        elif not (isinstance(self.engine, ObjectScan) and data.get("tracking_only") is True
                  and data.get("projection") is None):
            projection = numbers(data.get("projection"), (3, 4))
            if abs(np.linalg.det(projection[:, :3])) < 1e-4 or abs(projection).max() > 10_000:
                raise ValueError("相机位姿无效")
        gravity = data.get("gravity")
        gravity = numbers(gravity, (3,)) if gravity is not None else None
        if gravity is not None and not .8 < np.linalg.norm(gravity) < 1.2:
            raise ValueError("重力方向无效")
        raw = image_bytes(data.get("jpeg"))
        tracking_raw = None
        if isinstance(self.engine, MarkerlessTracker) and data.get("tracking_jpeg") is not None:
            tracking_raw = image_bytes(data["tracking_jpeg"])
        tap = data.get("selection_uv")
        if tap is not None:
            tap = numbers(tap, (2,))
            if np.any((tap < 0) | (tap > 1)):
                raise ValueError("选点超出图像")
        detail = image_bytes(data["detail_jpeg"]) if data.get("detail_jpeg") is not None else None
        return sequence, raw, projection, gravity, focal, tracking_raw, detail, tap

    def enqueue(self, frame):
        sequence, raw, _, _, _, tracking_raw, detail, tap = frame
        if self.finished or sequence <= self.seq or (self.pending is not None and sequence <= self.pending[0]):
            return
        self.received += 1
        if self.pending is not None:
            self.dropped += 1
            if self.pending[-1] is not None and tap is None:
                return
        self.touched = time.monotonic()
        self.arrivals.append((self.touched, len(raw) + len(tracking_raw or b"") + len(detail or b"")))
        self.pending = frame

    def push(self, data):
        self.enqueue(self.decode_frame(data))

    def consume(self, frame):
        sequence, raw, projection, gravity, focal, tracking_raw, detail, tap = frame
        start = time.monotonic()
        image = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None or max(image.shape[:2]) > 800 or min(image.shape[:2]) < 96:
            return
        capture_options = {"seq": sequence}
        if detail is not None:
            capture_options["detail_jpeg"] = detail
        with self.lock:
            if self.finished or sequence <= self.seq:
                return
            if self.object is not None:
                self.object.detection = None
            try:
                if isinstance(self.engine, MarkerlessTracker):
                    tracking = image
                    camera = self.engine.camera
                    if tracking_raw is not None and camera is not None:
                        small = cv2.imdecode(np.frombuffer(tracking_raw, dtype=np.uint8), cv2.IMREAD_COLOR)
                        if (small is None or small.shape[:2] != (camera.height, camera.width)
                                or abs(image.shape[1]/image.shape[0] - camera.width/camera.height) >= .005):
                            raise ValueError("同帧定位图像的尺寸与标定不一致")
                        tracking = small
                    elif (camera is not None and self.object is not None and
                            image.shape[:2] != (camera.height, camera.width) and
                            abs(image.shape[1]/image.shape[0] - camera.width/camera.height) < .005):
                        tracking = cv2.resize(image, (camera.width, camera.height), interpolation=cv2.INTER_AREA)
                    self.engine.consume(tracking, None, gravity, focal)
                    if (self.object is not None and sequence > self.object_after and
                            self.result is None and not self.rebuilding):
                        pose = np.array(self.engine.current["projection"]) if self.engine.current else None
                        if pose is not None and tracking is not image:
                            pose = np.diag([image.shape[1]/tracking.shape[1], image.shape[0]/tracking.shape[0], 1.]) @ pose
                        revision = self.object.view_revision
                        self.object.consume(image, pose, gravity, tap, **capture_options)
                        if self.object.mode == "few" and self.object.view_revision != revision:
                            used = {v.seq for v in self.object.views.values()}
                            self.scan_features = {s:f for s,f in self.scan_features.items() if s in used}
                            self.registered_views = {s:v for s,v in self.registered_views.items() if s in used}
                            if sequence in used:
                                self.scan_features[sequence] = self.engine.frame_features
                        if (self.object.mode == "few" and self.engine.stereo_frames
                                and time.monotonic() - start < .065):
                            # Register at most one retained frame within the preview budget.
                            # A map update invalidates every preceding pose estimate.
                            for view in self.object.views.values():
                                cached = self.registered_views.get(view.seq)
                                if cached is None or cached[0] != self.engine.map_revision:
                                    fitted = self.engine.register_capture(view, self.scan_features.get(view.seq))
                                    self.registered_views[view.seq] = (self.engine.map_revision, fitted)
                                    break
                elif isinstance(self.engine, ObjectScan):
                    self.engine.consume(image, projection, gravity, tap, **capture_options)
                else:
                    self.engine.consume(image, projection, gravity)
            except (ValueError, cv2.error, np.linalg.LinAlgError) as error:
                self.engine.status = f"该帧无效，继续移动手机（{str(error)[:66]}）"
            self.seq = sequence
            self.processed += 1
            self.milliseconds = (time.monotonic() - start) * 1000

    def public(self):
        with self.lock:
            if isinstance(self.engine, TableCalibration):
                data = {"message": self.engine.status, "plane": self.engine.result}
            elif isinstance(self.engine, MarkerlessTracker):
                data = self.engine.public()
                if self.object is not None and self.result is None:
                    data.update(self.object.public())
            else:
                data = self.engine.public()
            return {"seq": self.seq, "processed": self.processed, "processing_ms": round(self.milliseconds, 1),
                    "finished": self.finished, **data}

    def finish(self):
        snapshot = None
        with self.lock:
            if self.result is not None:
                return self.result
            if isinstance(self.engine, TableCalibration):
                if self.engine.result is None:
                    raise ValueError("目前没有可靠的桌面平面")
                self.result = self.engine.result
                self.finished = True
                return self.result
            if self.rebuilding:
                raise ValueError("该物体正在生成模型")
            source = self.object if isinstance(self.engine, MarkerlessTracker) else self.engine
            if source is None:
                raise ValueError("请先扫描物体")
            snapshot = copy(source)
            snapshot.views = dict(source.views)
            registered = 0
            if isinstance(self.engine, MarkerlessTracker):
                snapshot.tracked_table = self.engine.tracked_table
                if len(self.engine.up_samples) >= 3:
                    up = np.median(self.engine.up_samples, axis=0)
                    snapshot.world_up = up / np.linalg.norm(up)
                elif self.engine.scene_up is not None:
                    snapshot.world_up = self.engine.scene_up.copy()
                    snapshot.up_source = "room_tracking"
                for key, view in snapshot.views.items():
                    cached = self.registered_views.get(view.seq)
                    if cached is not None and cached[0] == self.engine.map_revision:
                        fitted = cached[1]
                    else:
                        fitted = self.engine.register_capture(view, self.scan_features.get(view.seq))
                    registered += int(fitted is not view)
                    snapshot.views[key] = fitted
            self.rebuilding = True
            if not isinstance(self.engine, MarkerlessTracker):
                self.finished = True
        try:
            result = snapshot.finish()
            if registered and "reconstruction" in result:
                result["reconstruction"]["map_registered_views"] = registered
            with self.lock:
                self.result = result
            return result
        finally:
            with self.lock:
                if self.result is None:
                    self.finished = False
                self.rebuilding = False

    def start_object(self, values, segmenter, identity, joint_depth):
        with self.lock:
            if self.rebuilding:
                raise ValueError("请等待上一件物体生成模型")
            if not isinstance(self.engine, MarkerlessTracker) or self.engine.metrics is None:
                raise ValueError("先完成无卡平面定位")
            center, size, height, mode = object_values(values)
            after = values.get("after_seq", self.seq)
            if type(after) is not int or not -1 <= after < 10_000_000:
                raise ValueError("无效扫描起始帧")
            barrier = max(after, self.seq)
            selected = values.get("selection_frame")
            if selected is not None:
                if not isinstance(selected, dict):
                    raise ValueError("选点帧格式无效")
                frame = self.decode_frame(selected)
                if frame[-1] is None or frame[0] <= barrier or (self.pending and self.pending[0] >= frame[0]):
                    raise ValueError("选点画面已过期，请再次点击物体")
                self.enqueue(frame)
                barrier = max(barrier, frame[0] - 1)
            self.object_after = barrier
            self.registered_views.clear()
            self.scan_features = {}
            self.object = ObjectScan(center, size, height, segmenter, joint_depth, identity, mode, local_support=True)
            self.object.needs_tap = selected is not None
            self.object.use_generated_mesh = values.get("shape_prior") == "hunyuan" and mode == "few"
            self.result = None
            return self.object.public()


def object_values(data):
    center = numbers(data.get("center_uv_m"), (2,))
    size = float(data.get("size_m", 0))
    height = float(data.get("height_m", 0))
    mode = data.get("mode", "full")
    if mode not in ("full", "few", "live"):
        raise ValueError("扫描模式无效")
    if max(abs(center)) > 1.6 or not .045 <= size <= .26 or not .026 <= height <= .26:
        raise ValueError("扫描范围或物体位置无效")
    return center, size, height, mode


class ScanService:
    def __init__(self, segmenter, depth_model, identity, joint_depth):
        self.condition = Condition()
        self.sessions = {}
        self.segmenter = segmenter
        self.depth_model = depth_model
        self.identity = identity
        self.joint_depth = joint_depth
        Thread(target=self.process, daemon=True).start()

    def process(self):
        while True:
            with self.condition:
                self.condition.wait_for(lambda: any(s.pending for s in self.sessions.values()))
                ready = [(s, s.pending) for s in self.sessions.values() if s.pending is not None]
                for session, _ in ready:
                    session.pending = None
            for session, frame in ready:
                try:
                    session.consume(frame)
                except Exception as error:
                    print(f"vision frame failed: {error}", flush=True)

    def create(self, data):
        if data.get("kind") in ("table", "markerless"):
            point = numbers(data.get("point"), (2,))
            if not np.all((point >= 0) & (point <= 1)):
                raise ValueError("桌面采样点不在视频画面内")
            if data["kind"] == "table":
                engine = TableCalibration(point)
            else:
                if self.depth_model is None:
                    raise ValueError("当前服务未加载无卡几何模型")
                distance = data.get("height_m")
                if distance is not None and not .12 <= float(distance) <= 3.0:
                    raise ValueError("镜头垂直高度需在 12–300 cm")
                matcher = self.joint_depth if getattr(self.joint_depth, "matcher", None) is not None else None
                engine = MarkerlessTracker(point, self.depth_model, None if distance is None else float(distance), matcher)
        elif data.get("kind") == "object":
            center, size, height, mode = object_values(data)
            engine = ObjectScan(center, size, height, self.segmenter, self.joint_depth, self.identity, mode,
                                local_support=data.get("pose_source") == "markerless")
        else:
            raise ValueError("无效扫描类型")
        if isinstance(engine, ObjectScan):
            engine.use_generated_mesh = data.get("shape_prior") == "hunyuan" and engine.mode == "few"
        session = Session(engine)
        if data.get("selection_frame") is not None:
            if not isinstance(engine, ObjectScan):
                raise ValueError("仅物体扫描支持选点帧")
            selected = data["selection_frame"]
            if not isinstance(selected, dict) or selected.get("selection_uv") is None:
                raise ValueError("选点帧缺少点击位置")
            engine.needs_tap = True
            session.push(selected)
        uid = uuid4().hex
        with self.condition:
            expired = [key for key, existing in self.sessions.items()
                       if time.monotonic() - existing.touched > 360]
            for key in expired:
                self.sessions.pop(key)
            if len(self.sessions) >= 5:
                oldest = min(self.sessions, key=lambda key: self.sessions[key].touched)
                self.sessions.pop(oldest)
            self.sessions[uid] = session
            self.condition.notify()
        return {"scan_id": uid, **session.public()}

    def push(self, session, data):
        with self.condition:
            session.push(data)
            self.condition.notify()
        # Do not wait for an inference already running on the preceding frame.
        result = {"received": session.received, "dropped": session.dropped}
        arrivals = tuple(session.arrivals)
        if len(arrivals) >= 2:
            duration = max(.02, arrivals[-1][0] - arrivals[0][0])
            result.update(fps=round((len(arrivals) - 1) / duration, 1),
                          kbps=round(sum(size for _, size in arrivals[1:]) * .008 / duration))
        return result


def serve(host, port, segmenter, depth_model, identity, joint_depth):
    service = ScanService(segmenter, depth_model, identity, joint_depth)
    pattern = re.compile(r"/api/v1/scans/([a-f0-9]{32})(?:/(frame|finish|mesh|object))?")

    class Handler(BaseHTTPRequestHandler):
        def answer(self, status, payload, elapsed=None):
            encode_start = time.perf_counter()
            if orjson is not None and isinstance(payload, dict) and isinstance(payload.get("vertices"), np.ndarray):
                raw = orjson.dumps(payload, option=orjson.OPT_SERIALIZE_NUMPY)
            else:
                raw = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            if isinstance(payload, dict) and "vertices" in payload and len(raw) >= 16384:
                self.send_header("Vary", "Accept-Encoding")
                encodings = self.headers.get("Accept-Encoding", "").lower().split(",")
                if any(item.strip() == "gzip" for item in encodings):
                    raw = gzip.compress(raw, compresslevel=1, mtime=0)
                    self.send_header("Content-Encoding", "gzip")
            if elapsed is not None:
                encode_ms = (time.perf_counter() - encode_start) * 1000
                self.send_header("Server-Timing", f"mesh;dur={elapsed*1000:.1f}, encode;dur={encode_ms:.1f}")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def payload(self, limit=260_000):
            length = int(self.headers.get("Content-Length", 0))
            if not 0 < length <= limit:
                raise ValueError("请求体大小超出限制")
            return json.loads(self.rfile.read(length))

        def dispatch(self, method):
            try:
                if self.path == "/api/v1/perception/health" and method == "GET":
                    self.answer(200, {"ready": True, "segmenter": "SAM 2.1 + YOLO" if segmenter.prompt_model else
                                      ("YOLO + GrabCut" if segmenter.model else "GrabCut"),
                                      "markerless": depth_model is not None,
                                      "video_completion": True,
                                      "joint_depth": True,
                                      "same_exposure_detail": getattr(joint_depth,"detail_fusion",None) is not None,
                                      "generative_shape_prior": getattr(getattr(joint_depth, "detail_fusion", None),
                                                                        "generative_shape", None) is not None,
                                      "hidden_surface_prior": getattr(getattr(joint_depth, "detail_fusion", None),
                                                                      "hidden_prior", None) is not None,
                                      "object_tracking": "Cutie" if identity else "projected-mask overlap",
                                      "localization": "MoGe-2 + Open3D + COLMAP" if depth_model else "AprilTag",
                                      "segmentation_device": segmenter.device,
                                      "reconstruction_device": joint_depth.device,
                                      "reconstruction": "DA3 multi-view + projective TSDF + oriented MLS"})
                elif self.path == "/api/v1/scans" and method == "POST":
                    self.answer(201, service.create(self.payload()))
                elif self.path == "/api/v1/model/convert" and method == "POST":
                    data = self.payload(11_000_000)
                    center = numbers(data.get("center_uv_m"), (2,))
                    scale = float(data.get("longest_m", 0))
                    if scale and not .018 <= scale <= .22:
                        raise ValueError("模型最长边需在 1.8–22 cm")
                    self.answer(200, import_glb(base64.b64decode(data.get("glb"), validate=True), center, scale))
                elif match := pattern.fullmatch(self.path):
                    session = service.sessions.get(match[1])
                    if session is None:
                        self.answer(404, {"error": "扫描会话已结束"})
                    elif match[2] == "frame" and method == "POST":
                        self.answer(202, service.push(session, self.payload()))
                    elif match[2] == "finish" and method == "POST":
                        if int(self.headers.get("Content-Length", 0)):
                            self.payload()
                        started = time.perf_counter()
                        mesh = session.finish()
                        self.answer(200, mesh, time.perf_counter() - started)
                    elif match[2] == "object" and method == "POST":
                        data = self.payload()
                        with service.condition:
                            status = session.start_object(data, segmenter, identity, joint_depth)
                            service.condition.notify()
                        self.answer(200, status)
                    elif match[2] == "mesh" and method == "GET" and session.result is not None:
                        self.answer(200, session.result)
                    elif not match[2] and method == "GET":
                        self.answer(200, session.public())
                    else:
                        self.answer(409, {"error": "请先完成扫描"})
                else:
                    self.answer(404, {"error": "视觉接口不存在"})
            except (ValueError, TypeError, binascii.Error, IndexError, OSError) as error:
                self.answer(422, {"error": str(error)[:220]})
            except RuntimeError as error:
                print(f"Perception request failed: {error}", flush=True)
                self.answer(503, {"error": "重建服务暂时无法完成推理，请稍后重试。已收集的视角仍可使用"})

        def do_GET(self):
            self.dispatch("GET")

        def do_POST(self):
            self.dispatch("POST")

        def log_message(self, *_args):
            pass

    cv2.setNumThreads(2)
    with ThreadingHTTPServer((host, port), Handler) as server:
        print(f"Perception ready at {host}:{port}; YOLO={bool(segmenter.model)}", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18766)
    parser.add_argument("--weights")
    parser.add_argument("--prompt-weights")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--depth-weights")
    parser.add_argument("--depth-device", default="cuda:0")
    parser.add_argument("--video-tracker-weights")
    parser.add_argument("--joint-depth-dir", required=True)
    parser.add_argument("--feature-weights")
    parser.add_argument("--joint-depth-device", default="cuda:0")
    parser.add_argument("--joint-depth-resolution", type=int, default=280)
    parser.add_argument("--detail-context-dir")
    parser.add_argument("--detail-context-device", default="cuda:1")
    parser.add_argument("--hidden-prior-dir", help="SuperFlex source and robust checkpoint for same-exposure scans")
    parser.add_argument("--generative-prior-dir", help="Local Hunyuan3D-2mini Turbo checkpoint for opt-in few-view scans")
    args = parser.parse_args()
    depth = MoGe(args.depth_weights, args.depth_device) if args.depth_weights else None
    identity = None
    from .multiview import JointDepth
    joint_depth = JointDepth(args.joint_depth_dir, args.joint_depth_device, args.joint_depth_resolution)
    if args.feature_weights:
        joint_depth.load_matcher(args.feature_weights)
    joint_depth.warmup()
    if args.detail_context_dir:
        from .detail_fusion import DetailFusion
        context = JointDepth(args.detail_context_dir, args.detail_context_device, args.joint_depth_resolution)
        if args.feature_weights:
            context.load_matcher(args.feature_weights)
        context.warmup()
        hidden_prior = None
        if args.hidden_prior_dir:
            from .superflex_prior import HiddenPrior
            hidden_prior = HiddenPrior(args.hidden_prior_dir, args.joint_depth_device)
        generative_shape = None
        if args.generative_prior_dir:
            from .generative_shape import LiveShape
            generative_shape = LiveShape(args.generative_prior_dir, args.joint_depth_device)
        joint_depth.detail_fusion = DetailFusion(context, hidden_prior, array_geometry=orjson is not None,
                                                generative_shape=generative_shape)
    if args.video_tracker_weights:
        from .identity import CutieTracker
        identity = CutieTracker(args.video_tracker_weights, args.depth_device)
    serve(args.host, args.port, Segmenter(args.weights, args.device, args.prompt_weights), depth, identity,
          joint_depth)
