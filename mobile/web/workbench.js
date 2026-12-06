import {apply, invert, quadIsValid, screenFit} from "./geometry.js";
import {MeshOverlay} from "./render.js";
import {LivePose} from "./live-pose.js";
import {ScanOutline} from "./scan-outline.js";
import {dot, inTable, interpolateRigid, interpolateRotation, markerCamera, moveLink, project, tableHomography, toViewport} from "./pose.js";
import {bounded, sampleTrajectory, warpTrajectory} from "./trajectory.js";
import {inReach, projectOutline, reachOutline} from "./workspace.js";
import {dropPose} from "./drop-playback.js";

const $ = id => document.getElementById(id);
const video = $("live");
const livePose = new LivePose();
const surface = $("surface");
const overlay = $("reticle-layer");
const hint = $("hint");
const ctx = overlay.getContext("2d");
const capture = document.createElement("canvas");
const captureCtx = capture.getContext("2d", {willReadFrequently: true});
const scanCapture = document.createElement("canvas");
const scanCtx = scanCapture.getContext("2d");
const nativeCapture = document.createElement("canvas");
const nativeCtx = nativeCapture.getContext("2d");

function scanSource(detailed) {
  if (!detailed || Math.max(video.videoWidth, video.videoHeight) <= Math.max(capture.width, capture.height)) {
    return {source:capture, detailSource:null};
  }
  const ratio = Math.min(1, 768 / Math.max(video.videoWidth, video.videoHeight));
  const w = Math.round(video.videoWidth * ratio), h = Math.round(video.videoHeight * ratio);
  if (scanCapture.width !== w || scanCapture.height !== h) {
    scanCapture.width = w;
    scanCapture.height = h;
  }
  let detailSource = null;
  if (state.vision?.same_exposure_detail && ratio < 1) {
    const scale = Math.min(1, 1280 / Math.max(video.videoWidth, video.videoHeight));
    const nw = Math.round(video.videoWidth * scale), nh = Math.round(video.videoHeight * scale);
    if (nativeCapture.width !== nw || nativeCapture.height !== nh) {
      nativeCapture.width = nw;
      nativeCapture.height = nh;
    }
    nativeCtx.drawImage(video, 0, 0, nw, nh);
    detailSource = nativeCapture;
  }
  scanCtx.drawImage(detailSource ?? video, 0, 0, w, h);
  return {source:scanCapture, detailSource};
}

function frameProjection(projection, source) {
  if (!projection || source === capture) return projection;
  const scale = [source.width / capture.width, source.height / capture.height, 1];
  return projection.map((row, i) => row.map(value => value * scale[i]));
}

async function frameJpeg(canvas, quality) {
  const encode = q => new Promise(resolve => canvas.toBlob(resolve, "image/jpeg", q));
  let blob = await encode(quality);
  if (blob?.size > 150000) blob = await encode(.53);
  return blob;
}
const config = await fetch("workspace.json").then(response => response.json());
const targetBounds = config.v1_target_bounds_m;
const flightBounds = [...targetBounds, [.10, .39]];
const region = config.panda_workspace;
const defaultBase = {uv_m: [0, .49], yaw_deg: 0};
let outlineKey = "", outlinePoints = [];
function workspacePoints() {
  const pose = state.draft ?? state.health?.robot_pose ?? defaultBase;
  const key = [...pose.uv_m, pose.yaw_deg].join(",");
  if (key !== outlineKey) {
    outlineKey = key;
    outlinePoints = reachOutline(pose, region);
  }
  return outlinePoints;
}
const native = window.EmbodiedAndroid;
const defaultServer = native ? config.mobile_api_base : location.origin;
const serverPreference = native && config.mobile_api_base ? "v1-server-" + config.mobile_api_base : "v1-server";
const detector = new window.AR.Detector({dictionaryName: "APRILTAG_36h11", maxHammingDistance: 2});
let renderer;
try { renderer = new MeshOverlay($("mesh-layer")); } catch (error) { tell(error.message, true); }
const chips = Array.from({length: 12}, (_, i) => {
  const chip = document.createElement("span");
  chip.title = `${i * 30}°`;
  $("coverage").append(chip);
  return chip;
});
const state = {
  server: localStorage.getItem(serverPreference) || defaultServer,
  tagSize: Number(localStorage.getItem("v1-tag-size")) || config.marker_size_m,
  health: null, vision: null, online: false, preview: new URLSearchParams(location.search).has("preview"),
  method: "markerless", trackedSeq: -1, visionCheckAt: 0,
  stream: null, mode: "target", session: null, table: null, resultMesh: null, modelId: null,
  target: null, draft: null, task: null, pending: null, staged: null, anchorVersion: 0, busy: false,
  tag: null, display: null, fit: null, links: {}, robotLoaded: false, importing: null,
  route: [], motionMode: null, flightHeight: .22, grasp: null, curve: null, routeRevision: 0,
};
let serial = 0;
let width = 0, height = 0, pixelRatio = 1, paintedAt = 0, lastVideoTime = -1, sampledAt = 0;
let lastSeen = -Infinity, inFlight = false, frameGap = 158, seq = 0, visionAt = 0, statsAt = 0;
let activeDrag = null, nativeTimer = null;
let sensorFrame = null, overviewUntil = -Infinity, overviewRect = null;
let gesture = null;
const pending = new Map();

const sheet = $("settings-sheet"), sheetHandle = $("sheet-handle"), sheetScroll = $("sheet-scroll");
const compact = matchMedia("(max-width:789px)");
let sheetDrag = null, suppressSheetClick = false;
function setSheet(open) {
  sheet.dataset.open = open;
  sheetHandle.setAttribute("aria-expanded", open);
  sheetScroll.inert = compact.matches && !open;
}
setSheet(false);
compact.addEventListener("change", () => setSheet(sheet.dataset.open === "true"));
sheetHandle.onclick = () => {
  if (!suppressSheetClick) setSheet(sheet.dataset.open !== "true");
  suppressSheetClick = false;
};
sheetHandle.onpointerdown = event => {
  if (!compact.matches || !event.isPrimary || event.button !== 0) return;
  sheetHandle.setPointerCapture(event.pointerId);
  const closedOffset = sheet.offsetHeight - sheetHandle.offsetHeight - $("quick-tools").offsetHeight - 1;
  sheetDrag = {id: event.pointerId, start: event.clientY, closedOffset,
    offset: sheet.dataset.open === "true" ? 0 : closedOffset};
  suppressSheetClick = false;
};
sheetHandle.onpointermove = event => {
  if (sheetDrag?.id !== event.pointerId) return;
  const dy = event.clientY - sheetDrag.start;
  if (Math.abs(dy) > 7) suppressSheetClick = true;
  if (!suppressSheetClick) return;
  sheet.dataset.dragging = true;
  sheet.style.setProperty("--sheet-offset", `${bounded(sheetDrag.offset + dy, [0, sheetDrag.closedOffset])}px`);
};
function finishSheetDrag(event) {
  if (sheetDrag?.id !== event.pointerId) return;
  const dy = event.clientY - sheetDrag.start;
  sheetDrag = null;
  if (suppressSheetClick && event.type === "pointerup" && Math.abs(dy) > 26) setSheet(dy < 0);
  sheet.dataset.dragging = false;
  sheet.style.removeProperty("--sheet-offset");
}
sheetHandle.onpointerup = sheetHandle.onpointercancel = sheetHandle.onlostpointercapture = finishSheetDrag;

function tell(text, error = false) {
  if (hint.textContent !== text) hint.textContent = text;
  hint.dataset.error = error;
}

window.embodiedNativeReply = (id, status, text) => {
  const request = pending.get(id);
  if (!request) return;
  pending.delete(id);
  clearTimeout(request.timeout);
  request.resolve({status, text});
};

async function api(path, data) {
  const suffix = "/api/v1" + path;
  const timeout = path.endsWith("/finish") ? 46000 : path.endsWith("/convert") ? 29000 : 4700;
  const body = data === undefined ? undefined : JSON.stringify(data);
  let status, text;
  if (native) {
    const id = ++serial;
    ({status, text} = await new Promise(resolve => {
      const timer = setTimeout(() => {
        pending.delete(id);
        resolve({status: 0, text: ""});
      }, timeout);
      pending.set(id, {resolve, timeout: timer});
      native.request(id, state.server, suffix, body ?? "");
    }));
  } else {
    const response = await fetch(new URL(suffix, state.server), {
      method: body === undefined ? "GET" : "POST",
      headers: body === undefined ? {} : {"Content-Type": "application/json"},
      body, signal: AbortSignal.timeout(timeout),
    });
    status = response.status;
    text = await response.text();
  }
  const payload = text ? JSON.parse(text) : {};
  if (!(status >= 200 && status < 300)) {
    const error = new Error(payload.error || "无法连接 服务");
    error.status = status;
    throw error;
  }
  return payload;
}

function poseLocked() {
  return state.tag && performance.now() - lastSeen < 440;
}

function taskBusy() {
  return state.pending || state.health?.active_task_id;
}

function surfaceReady(now = performance.now()) {
  if (state.preview) return true;
  return Boolean(state.table && livePose.ready(now) && (state.method === "markerless" || poseLocked()));
}

function controls() {
  const ready = state.online && state.health?.ready;
  const locked = Boolean(taskBusy() || state.busy);
  const positioned = state.method === "markerless"
    ? Boolean(state.table && state.session?.kind === "markerless" && livePose.anchor)
    : surfaceReady();
  $("connection").textContent = ready ? "Isaac Sim 已连接" : state.online ? "仿真启动中" : "服务未连接";
  $("sheet-summary").textContent = state.pending ? state.task?.message ?? "仿真执行中" :
    state.target ? "落点已选" : state.staged ? "模型已就绪" : ready ? "Isaac Sim 已连接" : "等待连接";
  $("connection-dot").dataset.live = !!ready;
  $("sim-open").disabled = !ready || !state.health?.simulation_camera;
  $("model-label").textContent = state.staged?.mesh.label || state.health?.scan_object?.label || state.resultMesh?.label || "等待扫描或导入";
  const size = state.staged?.mesh.dimensions_m || state.health?.scan_object?.dimensions_m || state.resultMesh?.dimensions_m;
  $("model-label").title = size ? size.map(n => (n * 100).toFixed(1)).join(" × ") + " cm" : "";
  $("target-coord").textContent = state.target ? state.target.map(n => n.toFixed(3)).join(" / ") : "— / —";
  $("phase-v1").textContent = state.task?.phase ?? (locked ? "RUNNING" : "IDLE");
  $("progress-v1").hidden = !state.task;
  if (state.task) $("progress-v1").value = state.task.progress;
  $("start-panel").hidden = state.preview || Boolean(state.stream);
  $("calibrate").disabled = !ready || state.preview || locked ||
    (state.method === "markerless" ? !state.stream || !state.vision?.markerless : !poseLocked());
  $("scan").disabled = !ready || !positioned || state.preview || locked;
  $("robot").disabled = !ready || !surfaceReady() || locked;
  $("load-model").disabled = !ready || !surfaceReady() || locked;
  const scanning = state.mode.startsWith("object");
  $("scan-controls").hidden = !scanning;
  const hintSlot = $(compact.matches || scanning || state.staged ? "scan-hint-slot" : "hint-slot");
  if (hint.parentElement !== hintSlot) hintSlot.append(hint);
  $("plane-controls").hidden = !(state.mode === "table-wait" && state.method === "markerless");
  $("robot-controls").hidden = state.mode !== "robot";
  $("calibrate").setAttribute("aria-pressed", state.mode.startsWith("table"));
  $("scan").setAttribute("aria-pressed", state.mode.startsWith("object"));
  $("robot").setAttribute("aria-pressed", state.mode === "robot");
  const stoppable = ["pick_place", "extract_mesh"].includes(state.pending?.kind);
  const stagedAction = state.staged && ["extract-target", "place-target"].includes(state.mode);
  $("pending-model-tools").hidden = !state.staged;
  const canEdit = actionableModel();
  $("motion-tools").hidden = !canEdit;
  for (const name of ["draw", "warp", "pose"]) {
    $("motion-" + name).disabled = locked || !surfaceReady();
    $("motion-" + name).setAttribute("aria-pressed", state.motionMode === name);
  }
  $("motion-reset").disabled = locked;
  $("grasp-settings").hidden = state.motionMode !== "pose";
  $("flight-settings").hidden = state.motionMode === "pose";
  $("extract-mode").disabled = locked || !surfaceReady() || state.preview ||
    state.staged?.anchorVersion !== state.anchorVersion;
  $("place-mode").disabled = locked || !surfaceReady();
  $("extract-mode").setAttribute("aria-pressed", state.mode === "extract-target");
  $("place-mode").setAttribute("aria-pressed", state.mode === "place-target");
  $("apply-action").textContent = stoppable ? "停止仿真" : state.mode === "extract-target" ? "执行提取 ↗"
    : state.mode === "place-target" ? "导入仿真 ↗" : "执行抓放 ↗";
  $("apply-action").disabled = !stoppable && (!ready || locked || !surfaceReady() || !state.target ||
    (!stagedAction && (state.staged || !state.health?.scan_object || state.mode !== "target")));
  $("quick-plane").textContent = state.stream || state.preview ? "定位平面" : "打开相机";
  $("quick-plane").disabled = state.stream || state.preview ? $("calibrate").disabled : $("start-live").disabled;
  $("quick-scan").disabled = $("scan").disabled;
  $("quick-action").disabled = $("apply-action").disabled;
  $("quick-action").textContent = $("apply-action").textContent;
  $("reset-v1").disabled = !ready || locked;
  $("robot-save").disabled = locked || !state.draft;
  $("rebuild").hidden = $("scan-mode").value === "live";
  $("rebuild").disabled = locked || !state.session?.canFinish;
  $("scan-mode").disabled = state.mode === "object-running" || state.busy;
  $("scan-width").disabled = $("scan-height").disabled = $("scan-mode").disabled;
  $("scan-mode").querySelector('option[value="live"]').disabled = !state.vision?.video_completion;
  $("camera-mode").disabled = $("marker-mode").disabled = $("preview-mode").disabled = !!state.busy;
}

function mode(name, message) {
  if (state.session) state.session.outline = name === "object-running" ? new ScanOutline() : null;
  if (state.session && state.session.kind !== "markerless" && !name.endsWith("-running")) state.session = null;
  state.mode = name;
  if (!["target", "extract-target"].includes(name)) {
    state.motionMode = null;
    state.grasp = null;
    state.route = [];
    state.routeRevision++;
  }
  if (!name.startsWith("object") || name === "object-wait") state.scanPoint = null;
  if (name !== "target") state.target = null;
  if (name !== "robot") state.draft = null;
  if (message) tell(message);
  controls();
}

function planeLocated(message) {
  mode("target", message);
  if (state.health?.robot_state?.arm_at_home === false && !taskBusy()) {
    void queue("/robot/home", {}, "home_arm");
  }
}

async function startCamera() {
  if (state.stream || $("start-live").disabled) return;
  try {
    if (!navigator.mediaDevices) throw new Error("请使用安卓 APK 打开相机");
    $("start-live").disabled = true;
    state.stream = await navigator.mediaDevices.getUserMedia({
      video: {facingMode: {ideal: "environment"}, width: {ideal: 1280}, height: {ideal: 720},
        frameRate: {ideal: 30, max: 30}}, audio: false,
    });
    if (state.preview) { stopCamera(); return; }
    video.srcObject = state.stream;
    video.hidden = false;
    await video.play();
    tell(state.method === "markerless"
      ? "先点「定位平面」，然后点有纹理的桌面或地面。"
      : "让完整定位图与空桌面同时入镜。");
    controls();
  } catch (error) {
    stopCamera();
    tell(error.name === "NotAllowedError" ? "请允许应用使用摄像头" : error.message, true);
  } finally {
    $("start-live").disabled = false;
  }
}

function stopCamera() {
  state.stream?.getTracks().forEach(track => track.stop());
  state.stream = null;
  video.srcObject = null;
  video.hidden = true;
  state.session = null;
  state.tag = null;
  state.trackedSeq = -1;
  livePose.reset();
  overviewUntil = -Infinity;
  overviewRect = null;
  lastVideoTime = -1;
}

function file64(blob) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(reader.result.split(",")[1]);
    reader.onerror = reject;
    reader.readAsDataURL(blob);
  });
}

function sampleVideo(now) {
  if (state.selectingFrame) return;
  if (!state.stream || video.readyState < 2 || video.currentTime === lastVideoTime ||
      now - sampledAt < (state.method === "markerless" ? 50 : 72)) return;
  sampledAt = now;
  lastVideoTime = video.currentTime;
  const ratio = Math.min(1, 544 / Math.max(video.videoWidth, video.videoHeight));
  const w = Math.round(ratio * video.videoWidth), h = Math.round(ratio * video.videoHeight);
  if (capture.width !== w || capture.height !== h) {
    capture.width = w;
    capture.height = h;
  }
  if (state.method === "markerless") {
    if (state.session && !inFlight && now - statsAt > frameGap) {
      const info = sensorFrame ?? {focalRatio: null, gravity: null};
      const length = info.gravity ? Math.hypot(...info.gravity) : 0;
      const gravity = length > 1 ? info.gravity.map(value => value / length) : null;
      captureCtx.drawImage(video, 0, 0, w, h);
      uploadFrame(state.session, null, gravity, now, info.focalRatio);
    }
    return;
  }
  captureCtx.drawImage(video, 0, 0, w, h);
  const candidates = detector.detect(captureCtx.getImageData(0, 0, w, h));
  const marker = candidates.find(candidate => candidate.id === 0 &&
    quadIsValid(candidate.corners.map(({x, y}) => [x, y]), 700));
  if (!marker) {
    if (state.session?.kind === "object" && !inFlight && now - statsAt > frameGap) {
      uploadFrame(state.session, null, null, now);
    }
    return;
  }
  const corners = marker.corners.map(({x, y}) => [x, y]);
  const info = sensorFrame ?? {focalRatio: .76, gravity: null};
  const raw = markerCamera(corners, state.tagSize, w, h, info);
  if (!raw.plane.every(row => row.every(Number.isFinite))) return;
  const previous = state.tag;
  const drift = previous?.w === w ? Math.max(...corners.map(([x, y], i) =>
    Math.hypot(x - previous.corners[i][0], y - previous.corners[i][1]))) : Infinity;
  const smoothCorners = drift < 13 && now - lastSeen < 200 ? corners.map((point, i) =>
    point.map((value, axis) => value * .78 + previous.filtered[i][axis] * .22)) : corners;
  state.tag = {raw, visual: markerCamera(smoothCorners, state.tagSize, w, h, info), w, h,
    corners, filtered: smoothCorners};
  lastSeen = now;
  if (state.table) {
    livePose.setAnchor(inTable(state.tag.visual.plane, state.table),
      {...livePose.snapshot(), imageWidth: w, imageHeight: h}, now);
  }
  if (state.session && !inFlight && now - statsAt > frameGap) {
    const session = state.session;
    if (session.kind !== "object" || state.table) {
      const projection = session.kind === "table" ? raw.plane : inTable(raw.plane, state.table);
      uploadFrame(session, projection, raw.gravity, now);
    }
  }
}

async function uploadFrame(session, projection, gravity, now, focal = null) {
  inFlight = true;
  statsAt = now;
  const frameId = ++seq;
  const frame = {time: now, colors: session.outline ? livePose.scanImage : null,
    local: {...livePose.snapshot(), imageWidth: capture.width, imageHeight: capture.height}};
  session.poses.set(frameId, frame);
  if (session.poses.size > 20) session.poses.delete(session.poses.keys().next().value);
  try {
    const detailed = state.mode === "object-running" && session.captureMode === "few";
    const {source,detailSource} = scanSource(detailed);
    projection = frameProjection(projection, source);
    const fixedTracker = session.kind === "markerless";
    const [jpeg, trackingJpeg, detailJpeg] = await Promise.all([
      frameJpeg(source, detailed ? .79 : fixedTracker || frameGap <= 230 ? .65 : .53),
      fixedTracker && source !== capture ? frameJpeg(capture, .65) : null,
      detailSource ? frameJpeg(detailSource, .79) : null,
    ]);
    if (!jpeg || state.session !== session) return;
    const total = jpeg.size + (trackingJpeg?.size ?? 0) + (detailJpeg?.size ?? 0);
    const [encoded, tracking, detail] = await Promise.all([file64(jpeg),
      trackingJpeg && jpeg.size + trackingJpeg.size < 185000 ? file64(trackingJpeg) : undefined,
      detailJpeg && detailJpeg.size <= 150000 && total < 185000 ? file64(detailJpeg) : undefined]);
    const result = await api(`/scans/${session.id}/frame`, {seq: frameId, jpeg: encoded, tracking_jpeg: tracking,
      detail_jpeg:detail, projection, gravity, focal_ratio: focal, tracking_only: session.kind === "object" && !projection});
    if (state.session !== session) return;
    session.stats = result;
    const elapsed = performance.now() - now;
    const quickest = session.kind === "markerless" ? 112 : 140;
    frameGap = elapsed > 155 ? Math.min(370, frameGap + 25) : Math.max(quickest, frameGap - 8);
    if (now - visionAt >= (session.kind === "table" ? 230 : 104)) {
      visionAt = now;
      void scanStatus(session);
    }
  } catch (error) {
    if (state.session === session) tell(error.message, true);
  } finally { inFlight = false; }
}

async function scanStatus(session) {
  if (session.query) return;
  session.query = true;
  const outline = session.outline;
  try {
    const result = await api(`/scans/${session.id}`);
    if (state.session !== session || session.outline !== outline) return;
    if (state.mode === "object-running" && result.needs_tap && session.selectionSeq != null &&
        result.seq >= session.selectionSeq) {
      state.scanPoint = null;
      mode("object-wait", "选点画面中的轮廓不清楚，请再点一次实物表面。");
      return;
    }
    session.sectors = result.sectors ?? session.sectors;
    session.canFinish = result.can_finish ?? session.canFinish;
    session.captureMode = result.capture_mode ?? session.captureMode;
    session.jointDepth = result.joint_depth ?? session.jointDepth;
    session.viewRevision = result.view_revision ?? session.viewRevision;
    outline?.observe(result.seq, result.detection, session.poses.get(result.seq), livePose, performance.now());
    session.processing = result.processing_ms;
    if (session.kind === "markerless") {
      if (result.plane) state.table = result.plane;
      const frame = session.poses.get(result.seq);
      if (frame?.local && result.seq > state.trackedSeq) {
        if (result.tracking) livePose.setAnchor(result.tracking.projection, frame.local, frame.time, performance.now());
        else if (result.plane) livePose.lostAt = frame.time;
        state.trackedSeq = result.seq;
      }
      if (state.mode === "table-running" && result.plane) {
        planeLocated(result.plane.scale_source === "moge2"
          ? "平面已定位，当前尺寸由 MoGe-2 估算。"
          : "平面已定位，已按实测镜头高度校准尺度。");
      }
    }
    for (const [i, chip] of chips.entries()) chip.dataset.filled = session.sectors?.includes(i) || false;
    const count = result.view_count !== undefined && session.captureMode !== "live" ?
      ` · ${result.view_count}/${result.min_views} 个视角` : "";
    if (session.scanFailure && session.scanFailure.revision !== session.viewRevision) session.scanFailure = null;
    if (!state.busy && (session.kind !== "markerless" || (!result.tracking && !surfaceReady()) || state.mode === "object-running" ||
      (!result.plane && state.mode === "table-running"))) {
      const failure = session.scanFailure;
      tell(failure ? failure.message : result.message + count, !!failure);
    }
    if (result.plane && session.kind !== "markerless") {
      state.table = result.plane;
      planeLocated(`桌面已标定 · ${result.plane.inliers} 个特征 · 拟合残差 ${(result.plane.fit_rms_m * 1000).toFixed(1)} mm`);
    }
    controls();
    if (state.mode === "object-running" && session.captureMode === "live" &&
        session.canFinish && !session.attempted && !state.busy) {
      session.attempted = true;
      void rebuild();
    }
  } catch (error) {
    if (state.session === session) tell(error.message, true);
  } finally { session.query = false; }
}

function syntheticCamera(w = width, h = height) {
  const [u, v] = (state.draft ?? state.health?.robot_pose ?? defaultBase).uv_m;
  const eye = [u, v - 1.62, 1.58], look = [u, v - .12, .08];
  const length = Math.hypot(...look.map((v, i) => v - eye[i]));
  const forward = look.map((v, i) => (v - eye[i]) / length);
  const right = [1, 0, 0], down = [0, forward[2], -forward[1]];
  const r = (v, center) => v.map((val, i) => val * Math.min(w, h) * 1.13 + forward[i] * center);
  return [r(right, w / 2), r(down, h / 2), forward].map(row => [...row, -dot(row, eye)]);
}

function pointPath(points, color, dash = [], fill) {
  if (points.some(point => !point)) return;
  ctx.beginPath();
  points.forEach(([x, y], i) => i ? ctx.lineTo(x, y) : ctx.moveTo(x, y));
  if (fill) { ctx.fillStyle = fill; ctx.fill(); }
  ctx.setLineDash(dash);
  ctx.strokeStyle = color;
  ctx.lineWidth = 1.4;
  ctx.stroke();
  ctx.setLineDash([]);
}

function drawOffscreenOverview(display, now, pose, object) {
  const visible = point => {
    const pixel = project(display, point);
    return pixel && pixel[0] > 8 && pixel[0] < width - 8 && pixel[1] > 40 &&
      pixel[1] < height - (compact.matches ? 115 : 24);
  };
  const boundary = workspacePoints();
  const joints = ["panda_link0", "panda_link4", "panda_hand"].map(name => state.links[name])
    .filter(Boolean).map(matrix => moveLink(matrix, pose, state.draft).slice(12, 15));
  if (!(visible([0, 0, 0]) || boundary.some(visible)) || (joints.length && !joints.some(visible))) {
    overviewUntil = now + 750;
  }
  if (now >= overviewUntil) return;
  // Keep the registered scene in place. Only the inset uses a separate camera.
  const w = Math.min(178, Math.round(width * .36)), h = Math.round(w * .87);
  const x = 10, y = Math.min(94, Math.round(height * .22));
  overviewRect = {x, y, w, h};
  const size = [Math.round(w * pixelRatio), Math.round(h * pixelRatio)];
  renderer.draw(syntheticCamera(...size), size, {links: state.links}, pose, state.draft, object,
    [Math.round(x * pixelRatio), renderer.canvas.height - Math.round(y * pixelRatio) - size[1]]);
  ctx.save();
  ctx.translate(x, y);
  ctx.clearRect(0, 0, w, h);
  const overview = syntheticCamera(w, h);
  pointPath(projectOutline(overview, boundary), "#9df6cc");
  ctx.strokeStyle = "#9df6cc99";
  ctx.strokeRect(.5, .5, w - 1, h - 1);
  ctx.fillStyle = "#e0f6ef";
  ctx.font = "11px sans-serif";
  ctx.fillText("工作区概览", 6, 15);
  ctx.restore();
}

function paint(now) {
  requestAnimationFrame(paint);
  if (now - paintedAt < 29) return;
  paintedAt = now;
  if (width !== overlay.clientWidth || height !== overlay.clientHeight) {
    width = overlay.clientWidth;
    height = overlay.clientHeight;
    pixelRatio = Math.min(devicePixelRatio, 1.30, Math.sqrt(420_000 / Math.max(1, width * height)));
    overlay.width = Math.round(width * pixelRatio);
    overlay.height = Math.round(height * pixelRatio);
    ctx.setTransform(pixelRatio, 0, 0, pixelRatio, 0, 0);
  }
  if (!state.preview) {
    if (state.stream && (state.session || state.table || state.method === "marker") &&
        video.readyState >= 2 && video.currentTime !== livePose.lastVideo) {
      sensorFrame = native?.cameraInfo ? JSON.parse(native.cameraInfo()) : null;
      if (state.session || state.table) livePose.sample(video, now, sensorFrame, state.session?.outline);
    }
    sampleVideo(now);
  }
  const locked = poseLocked();
  overviewRect = null;
  const markerless = state.method === "markerless";
  const ready = surfaceReady(now);
  const calibrated = Boolean(state.table && livePose.projection);
  const poseLabel = state.preview ? "3D 预览" : ready ? (markerless ? "无卡 · 平面跟踪" : "桌面 · 已跟踪")
    : calibrated ? "保留场景 · 等待重定位"
    : markerless ? (state.stream ? (state.session ? "正在定位 / 重定位" : "选择真实平面") : "等待相机")
    : locked ? "定位图 · 已锁定" : state.stream ? "寻找定位图" : "等待相机";
  if ($("tracking").textContent !== poseLabel) {
    $("tracking").textContent = poseLabel;
    $("tracking").dataset.live = !!ready && !state.preview;
    controls();
  }
  const stats = state.session?.stats;
  const streamLabel = stats?.fps ? `上传 ${stats.fps.toFixed(1)} FPS` : "AR VIDEO";
  if ($("stream-meter").textContent !== streamLabel) $("stream-meter").textContent = streamLabel;
  ctx.clearRect(0, 0, width, height);
  state.display = null;
  state.fit = markerless ? capture.width && video.videoWidth ? screenFit(width, height, capture.width, capture.height) : null
    : locked ? screenFit(width, height, state.tag.w, state.tag.h) : null;
  const localSize = livePose.snapshot();
  const localFit = localSize.width && localSize.height ?
    screenFit(width, height, localSize.width, localSize.height) : null;
  const outline = !state.preview && state.session?.outline?.current(livePose, now);
  const drawOutline = () => {
    if (!outline || !localFit) return;
    const polygon = outline.polygon.map(([u, v]) => [localFit.x + u * localFit.scale, localFit.y + v * localFit.scale]);
    ctx.save();
    ctx.globalAlpha = outline.alpha;
    pointPath([...polygon, polygon[0]], "#ffdb8a", [], "#ffc36148");
    ctx.restore();
  };
  if (!state.preview && !calibrated) {
    renderer?.clear();
    if (state.fit && !markerless) {
      const {scale, x, y} = state.fit;
      const outline = state.tag.filtered.map(([a, b]) => [x + a * scale, y + b * scale]);
      pointPath([...outline, outline[0]], "#9cf4ca");
    }
    drawOutline();
    return;
  }
  const display = state.preview ? syntheticCamera() : toViewport(livePose.projection, localFit);
  state.display = ready ? display : null;
  const p = (u, v, h = 0) => project(display, [u, v, h]);
  const scanning = state.mode.startsWith("object");
  const boundary = projectOutline(display, workspacePoints());
  pointPath(boundary,
    scanning ? "#9df6cc60" : "#9df6cc", [5, 4], scanning ? undefined : "#59cba52a");
  pointPath([p(0, 0), p(.10, 0)], "#ffcc71");
  pointPath([p(0, 0), p(0, .10)], "#a9dfff");
  ctx.save();
  ctx.beginPath();
  boundary.forEach(([x, y], i) => i ? ctx.lineTo(x,y) : ctx.moveTo(x,y));
  ctx.clip();
  for (let i = -10; i <= 10; i++) {
    const x = i * .1;
    const cut = projectOutline(display, [[x,targetBounds[1][0],0], [x,targetBounds[1][1],0]]);
    pointPath(cut, "#9df6cc42");
  }
  ctx.restore();
  const curve = currentCurve();
  if (curve) {
    pointPath([p(...curve.source), p(...curve.start)], "#a2fff0aa", [4, 4]);
    pointPath(curve.samples.map(point => p(...point)), "#5be9e4");
    pointPath([p(...curve.end), p(...curve.target)], "#a2fff0aa", [4, 4]);
  }
  const trail = state.pending?.trail;
  if (trail?.length > 1) pointPath(trail.map(point => p(...point)), "#f2fffb");
  if (state.motionMode === "pose" && !state.pending) {
    const grasp = graspPreview();
    if (grasp) {
      const [u, v, h] = grasp.center;
      const du = Math.cos(grasp.yaw) * (grasp.width / 2 + .009);
      const dv = Math.sin(grasp.yaw) * (grasp.width / 2 + .009);
      for (const sign of [-1, 1]) {
        const x = u + du * sign, y = v + dv * sign;
        pointPath([p(x, y, h + .025), p(x, y, h), p(u + du * sign * .76, v + dv * sign * .76, h)], "#ffce7a");
      }
    }
  }
  const selected = ready && state.scanPoint && !Number.isFinite(state.session?.outline?.observedAt) && p(...state.scanPoint);
  if (selected) {
    ctx.beginPath();
    ctx.arc(...selected, 10, 0, Math.PI * 2);
    ctx.lineWidth = 2;
    ctx.strokeStyle = "#ffdb8a";
    ctx.stroke();
  }
  const ghost = state.target ? p(...state.target) : null;
  if (ghost) {
    ctx.beginPath();
    ctx.arc(...ghost, 13, 0, Math.PI * 2);
    ctx.lineWidth = 2;
    ctx.strokeStyle = "#aaffcf";
    ctx.stroke();
  }
  const point = state.draft ? p(...state.draft.uv_m) : null;
  if (point) {
    ctx.beginPath();
    ctx.arc(...point, 19, 0, Math.PI * 2);
    ctx.strokeStyle = "#ffcd72";
    ctx.stroke();
  }
  drawOutline();
  if (!renderer) return;
  const incoming = state.health?.robot_state?.links || {};
  for (const [name, mat] of Object.entries(incoming)) {
    state.links[name] = interpolateRigid(state.links[name], mat, .55);
  }
  const pose = state.health?.robot_pose;
  const extracting = state.pending?.kind === "extract_mesh";
  const dropped = state.health?.robot_state?.dropped_scan;
  renderer.dropPose = dropped ? dropPose(dropped, state.dropStarted, now) : null;
  const staged = state.staged?.mesh;
  const matchingScan = !staged || (extracting && state.health?.robot_state?.scan_pose?.model_id === state.pending.id);
  const injected = matchingScan ? state.health?.robot_state?.scan_pose : null;
  let object = null;
  const mesh = staged || state.resultMesh;
  const isDropped = dropped && (staged ? state.staged.extractionId === dropped.model_id :
    state.health.scan_object?.model_id === dropped.model_id);
  if (mesh && isDropped && !renderer.dropMesh) {
    object = {...renderer.dropPose, alpha: 1};
  } else if (mesh && !isDropped && (!staged || state.staged.anchorVersion === state.anchorVersion || state.target)) {
    const midpoint = mesh.dimensions_m[2] / 2;
    const center = staged && state.staged.anchorVersion !== state.anchorVersion && state.target
      ? state.target : mesh.center_uv_m;
    const proposed = injected?.center_uvw_m ?? [...center, midpoint];
    if (injected && state.objectCenter && state.objectPoseId === injected.model_id) {
      state.objectCenter = state.objectCenter.map((value, i) => value + .55 * (proposed[i] - value));
      state.objectRotation = interpolateRotation(state.objectRotation, injected.sim_quaternion_wxyz, .55);
    } else {
      state.objectCenter = proposed;
      state.objectRotation = injected?.sim_quaternion_wxyz;
      state.objectPoseId = injected?.model_id;
    }
    const distance = Math.max(0, state.objectCenter[2] - midpoint);
    object = {center: state.objectCenter, q: state.objectRotation,
      modelMatrix: staged && !injected && state.staged.anchorVersion === state.anchorVersion
        ? mesh.ar_model_matrix : undefined,
      alpha: staged ? Math.min(.84, .36 + distance * 5) : .83,
      color: staged ? [.21, .81, 1.] : undefined,
      target: state.target && !state.pending ? [...state.target, midpoint] : null};
    if (extracting && distance > .015 && distance < .29) {
      const from = p(...mesh.center_uv_m);
      const to = p(...state.objectCenter);
      pointPath([from, to], "#5bdef7", [3, 6]);
      if (from) {
        ctx.beginPath();
        ctx.arc(...from, 13 + Math.min(25, distance * 65), 0, Math.PI * 2);
        ctx.strokeStyle = `rgba(95,221,255,${Math.min(1, .27 + distance * 3)})`;
        ctx.stroke();
      }
    }
  }
  const size = [Math.round(width * pixelRatio), Math.round(height * pixelRatio)];
  const pixelProjection = display.map((row, i) => i < 2 ? row.map(value => value * pixelRatio) : row);
  renderer.draw(pixelProjection, size, {links: state.links}, pose, state.draft, object);
  if (!state.preview) drawOffscreenOverview(display, now, pose, object);
}

function xyOnPlane(event, height = 0) {
  if (!state.display || !surfaceReady()) return null;
  const rect = overlay.getBoundingClientRect(), x = event.clientX - rect.left, y = event.clientY - rect.top;
  if (overviewRect && x >= overviewRect.x && x <= overviewRect.x + overviewRect.w &&
      y >= overviewRect.y && y <= overviewRect.y + overviewRect.h) return null;
  const plane = height ? state.display.map(([u, v, w, offset]) => [u, v, w, offset + w * height]) : state.display;
  return apply(invert(tableHomography(plane)), [x, y])
    .map(value => Math.round(value * 1000) / 1000);
}

function inside(uv) {
  return inReach(uv, state.health?.robot_pose ?? defaultBase, region);
}

function actionableModel() {
  return (state.mode === "extract-target" && state.staged) ||
    (state.mode === "target" && !state.staged && state.health?.scan_object);
}

function modelCenter() {
  const dropped = state.health?.robot_state?.dropped_scan;
  const retry = dropped?.model_id === state.health?.scan_object?.model_id ? dropped?.source_uvw_m : null;
  return state.staged?.mesh.center_uv_m ?? retry?.slice(0, 2) ?? state.health?.robot_state?.scan_pose?.center_uvw_m?.slice(0, 2);
}

function graspPreview() {
  const scan = state.staged?.mesh || state.health?.scan_object;
  const source = modelCenter();
  if (!scan || !source) return null;
  const fraction = state.grasp?.height_fraction ?? .53;
  const offset = !state.grasp && scan.grasp_point_uvw_m;
  const center = [source[0] + (offset?.[0] ?? 0), source[1] + (offset?.[1] ?? 0),
    offset ? offset[2] + scan.dimensions_m[2] / 2 : scan.dimensions_m[2] * fraction];
  const yaw = state.grasp ? state.grasp.yaw_deg * Math.PI / 180 : (scan.grasp_yaw_rad ?? 0);
  return {center, yaw, width: scan.grasp_width_m ?? Math.min(...scan.dimensions_m.slice(0, 2), .072)};
}

function currentCurve() {
  if (state.pending?.curve) return state.pending.curve;
  if (!actionableModel() || !state.target) return null;
  const grasp = graspPreview();
  if (!grasp) return null;
  const source = grasp.center;
  const air = Math.max(state.flightHeight, source[2] + .115, .19);
  const key = `${source.join(',')}/${state.target.join(',')}/${air}/${state.routeRevision}`;
  if (state.curve?.key === key) return state.curve;
  const start = [source[0], source[1], Math.max(air, state.route[0]?.[2] ?? 0)];
  const endHeight = Math.max(air, state.route.at(-1)?.[2] ?? 0);
  const end = [...state.target, endHeight];
  const samples = sampleTrajectory([start, ...state.route, end], flightBounds);
  state.curve = {key, source, start, end, samples, target: [...state.target, source[2]]};
  return state.curve;
}

function setMotionMode(name) {
  state.motionMode = name;
  if (state.motionMode === "pose") showGraspSettings();
  const prompts = {
    draw: "在取景画面上画搬运曲线，也可直接拖动落点。",
    warp: "按住曲线任意位置拖动。拖动圆形标记可移动落点。",
    pose: "按住物体拖动。左右旋转夹爪，上下改变接触高度。",
  };
  tell(prompts[state.motionMode] || "点绿色框选择放置位置。");
  controls();
  if (compact.matches && state.motionMode) setSheet(false);
}

function motionMode(name) {
  setMotionMode(state.motionMode === name ? null : name);
}

function showGraspSettings() {
  const preview = graspPreview();
  const yaw = state.grasp?.yaw_deg ?? (preview ? preview.yaw * 180 / Math.PI : 0);
  const height = Math.round((state.grasp?.height_fraction ?? .53) * 100);
  const angle = Math.round(((yaw % 180) + 270) % 180 - 90);
  $("grasp-yaw").value = angle;
  $("grasp-yaw-value").textContent = `${angle}°`;
  $("grasp-height").value = height;
  $("grasp-height-value").textContent = `${height}%`;
}

function motionGesture(event, uv) {
  if (!actionableModel() || !surfaceReady() || !uv) return false;
  const rect = overlay.getBoundingClientRect();
  const screen = [event.clientX - rect.left, event.clientY - rect.top];
  const curve = currentCurve();
  const near = point => {
    const pixel = point && project(state.display, point);
    return pixel ? Math.hypot(pixel[0] - screen[0], pixel[1] - screen[1]) : Infinity;
  };
  const start = [event.clientX, event.clientY];
  const onModel = near(graspPreview()?.center) < 38;
  let curvePoint = null, curveDistance = 26;
  if (curve) for (const point of curve.samples) {
    const pixels = near(point);
    if (pixels < curveDistance) { curvePoint = point; curveDistance = pixels; }
  }
  function beginWarp() {
    const original = state.route.length ? state.route : Array.from({length: 9}, (_, i) =>
      curve.samples[Math.round((i + 1) * (curve.samples.length - 1) / 10)]);
    return {type: "warp", anchor: curvePoint, original, start: xyOnPlane(event, curvePoint[2])};
  }
  function beginPose() {
    showGraspSettings();
    return {type: "pose", start, yaw: Number($("grasp-yaw").value), height: Number($("grasp-height").value) / 100};
  }
  const id = event.pointerId;
  if (state.target && near([...state.target, 0]) < 24) {
    gesture = {id, type: "target"};
  } else if (state.motionMode === "draw" && state.target) {
    const height = state.flightHeight;
    const point = xyOnPlane(event, height);
    if (!point?.every(Number.isFinite)) return false;
    gesture = {id, type: "draw", height};
    state.route = [[...point, height].map((value, axis) => bounded(value, flightBounds[axis]))];
    state.routeRevision++;
  } else if (state.motionMode === "warp" && curvePoint && !onModel) {
    gesture = {id, ...beginWarp()};
  } else if (state.motionMode === "pose" && (onModel || !curvePoint)) {
    gesture = {id, ...beginPose()};
  } else if (onModel || curvePoint) {
    const mode = onModel ? "pose" : "warp";
    gesture = {id, type: "hold", start, uv, timer: setTimeout(() => {
      if (gesture?.id !== id || !surfaceReady()) return;
      gesture = {id, ...(onModel ? beginPose() : beginWarp())};
      setMotionMode(mode);
    }, 360)};
  } else return false;
  surface.setPointerCapture(event.pointerId);
  return true;
}

function moveGesture(event) {
  if (gesture?.id !== event.pointerId || !surfaceReady()) return;
  const {type, start, anchor, original, height, yaw} = gesture;
  if (type === "target") {
    const uv = xyOnPlane(event);
    if (inside(uv)) state.target = uv;
  } else if (type === "draw" || type === "warp") {
    const uv = xyOnPlane(event, type === "draw" ? height : anchor[2]);
    if (!uv?.every(Number.isFinite)) return;
    if (type === "draw") {
      const point = [...uv, height].map((value, axis) => bounded(value, flightBounds[axis]));
      const last = state.route.at(-1);
      if (Math.hypot(point[0] - last[0], point[1] - last[1]) < .012) return;
      if (state.route.length >= 36) state.route = state.route.filter((_, i) => i % 2 === 0);
      state.route.push(point);
    } else if (start?.every(Number.isFinite)) {
      state.route = warpTrajectory(original, anchor, [uv[0] - start[0], uv[1] - start[1], 0], flightBounds);
    }
  } else if (type === "pose") {
    state.grasp = {yaw_deg: bounded(yaw + (event.clientX - start[0]) * .7, [-90, 90]),
      height_fraction: bounded(height - (event.clientY - start[1]) * .003, [.25, .78])};
    showGraspSettings();
  } else if (Math.hypot(event.clientX - start[0], event.clientY - start[1]) > 12) {
    clearTimeout(gesture.timer);
    gesture.type = "cancelled";
  }
  state.routeRevision++;
}

function selectionFrame(event) {
  const w = capture.width, h = capture.height, now = performance.now();
  const fit = screenFit(width, height, w, h);
  const rect = overlay.getBoundingClientRect();
  const uv = [(event.clientX - rect.left - fit.x) / (fit.scale*w),
    (event.clientY - rect.top - fit.y) / (fit.scale*h)];
  captureCtx.drawImage(video, 0, 0, w, h);
  const {source,detailSource} = scanSource($("scan-mode").value === "few");
  let jpeg = source.toDataURL("image/jpeg", .79).split(",")[1];
  if (jpeg.length > 200000) jpeg = source.toDataURL("image/jpeg", .53).split(",")[1];
  const tracking = state.method === "markerless" && source !== capture ?
    capture.toDataURL("image/jpeg", .65).split(",")[1] : null;
  let detail = detailSource?.toDataURL("image/jpeg", .79).split(",")[1];
  if (detail && (detail.length > 200000 || detail.length + jpeg.length + (tracking?.length ?? 0) >= 247000)) {
    detail = undefined;
  }
  const id = ++seq;
  const projection = state.display.map((row,i) => i === 2 ? [...row] :
    row.map((value,j) => (value - (i === 0 ? fit.x : fit.y)*state.display[2][j])/fit.scale));
  return {record: {time:now, local:{...livePose.snapshot(), imageWidth:w,imageHeight:h},
    colors:livePose.scanImage}, id, payload:{seq:id, selection_uv:uv, projection:frameProjection(projection, source),
      focal_ratio:sensorFrame?.focalRatio, jpeg, detail_jpeg:detail,
      tracking_jpeg: tracking && tracking.length + jpeg.length < 247000 ? tracking : undefined}};
}

async function startSession(kind, values, selection = null) {
  if (kind === "object") tell("已选中位置，正在从视频识别物体…");
  state.busy = true;
  if (selection) {
    state.selectingFrame = true;
    values = {...values, selection_frame:selection.payload};
  }
  controls();
  try {
    if (kind === "object" && state.method === "markerless") {
      const session = state.session;
      if (!session || session.kind !== "markerless") throw new Error("先定位真实平面");
      session.sectors = [];
      await api(`/scans/${session.id}/object`, {...values, after_seq: selection ? selection.id-1 : seq});
      if (selection) session.poses.set(selection.id,selection.record);
      session.selectionSeq = selection?.id;
      session.captureMode = values.mode;
      session.jointDepth = state.vision?.joint_depth;
      session.viewRevision = 0;
      session.scanFailure = null;
      session.attempted = false;
      session.canFinish = false;
      chips.forEach(chip => chip.dataset.filled = false);
      mode("object-running", values.mode === "live" && session.jointDepth ? "缓慢横移手机，应用会自动从视频选帧。" :
        values.mode === "live" ? "保持实物清晰，模型会从视频自动生成。" :
        "从同一侧轻微横移，再补一个较高的角度。");
      return;
    }
    const result = await api("/scans", {kind, ...values});
    state.session = {id: result.scan_id, kind, poses: new Map(), sectors: []};
    if (selection) state.session.poses.set(selection.id,selection.record);
    state.session.selectionSeq = selection?.id;
    if (kind === "object") state.session.captureMode = values.mode;
    if (kind === "markerless") {
      livePose.reset();
      state.trackedSeq = -1;
      state.table = null;
    }
    chips.forEach(chip => chip.dataset.filled = false);
    const tool = kind === "object" ? "object-running" : "table-running";
    const instructions = {markerless: "请先稳定握持手机，正在建立平面与相机参考图。",
      table: "保持定位图可见，缓慢将手机向左或右平移约 15 cm。",
      object: values.mode === "live" ? "保持物体清晰，模型会自动生成。" : "从同一侧轻微横移，再补一个较高的角度。"};
    mode(tool, instructions[kind]);
  } catch (error) {
    if (kind === "object") state.scanPoint = null;
    tell(error.message, true);
  }
  finally { state.selectingFrame = false; state.busy = false; controls(); }
}

surface.addEventListener("pointerdown", event => {
  if (!event.isPrimary || event.button !== 0 || event.target.closest("button") || taskBusy() || state.busy) return;
  if (state.mode === "table-wait" && state.fit && (state.method === "markerless" || poseLocked())) {
    const rect = overlay.getBoundingClientRect();
    const {x, y, scale} = state.fit;
    const observed = state.method === "markerless" ? [capture.width, capture.height] : [state.tag.w, state.tag.h];
    const point = [(event.clientX - rect.left - x) / scale / observed[0],
      (event.clientY - rect.top - y) / scale / observed[1]];
    if (state.method === "markerless") {
      const measured = $("camera-height");
      if (!measured.reportValidity()) return;
      void startSession("markerless", {point, height_m: measured.value ? Number(measured.value) / 100 : null});
    } else {
      void startSession("table", {point});
    }
    return;
  }
  const uv = xyOnPlane(event);
  if (state.mode === "object-wait") {
    if (!uv || !surfaceReady()) {
      tell("平面跟踪暂时丢失。对准刚才定位的桌面，恢复后再点实物。", true);
      return;
    }
    if (!uv.every(value => Number.isFinite(value) && Math.abs(value) <= 1.6) || !project(state.display, [...uv, 0])) {
      tell("请点实物与桌面的接触处，或在实物附近重新定位平面。", true);
      return;
    }
    const scanWidth = $("scan-width"), scanHeight = $("scan-height");
    if (!scanWidth.value || !scanWidth.checkValidity() || !scanHeight.value || !scanHeight.checkValidity()) {
      tell("请填写宽度 4.5–26 cm、高度 2.6–26 cm 后再点实物。", true);
      return;
    }
    state.scanPoint = uv;
    void startSession("object", {center_uv_m: uv, size_m: scanWidth.valueAsNumber / 100,
      height_m: scanHeight.valueAsNumber / 100, mode: $("scan-mode").value}, selectionFrame(event));
    return;
  }
  if (!uv) return;
  if (state.mode === "robot") {
    dragTo(uv);
    activeDrag = event.pointerId;
    surface.setPointerCapture(activeDrag);
    return;
  }
  if (motionGesture(event, uv)) return;
  if (!inside(uv)) {
    if (["target", "place-target", "extract-target"].includes(state.mode)) state.target = null;
    tell("请选择绿色范围内的桌面点", true);
    controls();
    return;
  }
  if (state.mode === "file-wait") {
    void convertFile(uv);
  } else if (state.staged && ["place-target", "extract-target"].includes(state.mode)) {
    state.target = uv;
    tell(state.mode === "extract-target" ? "长按模型调夹爪，长按曲线改路线。" : "已选择模型的仿真入场点。");
    controls();
  } else if (state.mode === "target" && !state.staged && state.health?.scan_object) {
    state.target = uv;
    tell("长按模型调夹爪，长按曲线改路线。");
    controls();
  }
});

function dragTo(uv) {
  if (!uv?.every(Number.isFinite) || !state.draft) return;
  state.draft.uv_m = [Math.max(-.20, Math.min(.20, uv[0])), Math.max(.28, Math.min(.64, uv[1]))];
  $("base-coords").textContent = state.draft.uv_m.map(value => value.toFixed(3)).join(" / ") + " m";
}
surface.addEventListener("pointermove", event => {
  if (activeDrag === event.pointerId) dragTo(xyOnPlane(event));
  if (gesture) moveGesture(event);
});
for (const type of ["pointerup", "pointercancel", "lostpointercapture"]) {
  surface.addEventListener(type, event => {
    if (activeDrag === event.pointerId) activeDrag = null;
    if (gesture?.id !== event.pointerId) return;
    const finished = gesture;
    gesture = null;
    clearTimeout(finished.timer);
    if (type === "pointerup" && finished.type === "hold" && surfaceReady() && inside(finished.uv)) {
      state.target = finished.uv;
      tell("长按模型调夹爪，长按曲线改路线。");
    }
    controls();
  });
}

async function saveMesh(model) {
  const stored = await queue("/scene/import", {mesh: model}, "import_mesh");
  if (!stored) return;
  renderer?.setObject(model);
  state.resultMesh = model;
  state.resultMeshId = stored.task_id;
  state.modelId = stored.task_id;
  mode("target");
}

async function convertFile(uv) {
  if (!state.importing) return;
  state.busy = true;
  controls();
  try {
    tell("正在转换 GLB 网格…");
    const {file, length} = state.importing;
    const mesh = await api("/model/convert", {glb: await file64(file), center_uv_m: uv, longest_m: length});
    await saveMesh(mesh);
  } catch (error) { tell(error.message, true); }
  finally { state.busy = false; controls(); }
}

async function rebuild() {
  const session = state.session;
  if (!session || state.mode !== "object-running") return;
  state.busy = true;
  controls();
  try {
    tell(session.jointDepth ? "正在计算多视角深度并核对模型…" :
      session.captureMode === "live" ? "正在补全视频中看不到的表面…" : "正在融合采集的物体轮廓…");
    const mesh = await api(`/scans/${session.id}/finish`, {finish: true});
    state.staged = {mesh, anchorVersion: state.anchorVersion};
    state.objectCenter = null;
    state.task = null;
    renderer?.setObject(mesh);
    const area = mesh.reconstruction?.depth_supported_area;
    const method = mesh.reconstruction?.method === "da3_joint_depth" ?
      (Number.isFinite(area) ? `约 ${Math.round(100*area)}% 的网格表面与可见深度吻合，其余为估计。` :
        `融合了 ${mesh.reconstruction.depth_views} 个深度视角，背面为估计。`) :
      mesh.reconstruction?.method === "hunyuan_four_view_registration" ?
        `已用 ${mesh.reconstruction.views} 个视角校正生成模型，遮挡面为估计。` :
      mesh.reconstruction?.method === "triposr" ? "视频补全完成，背面为模型估计。" :
      mesh.reconstruction?.method === "visual_hull_open3d_tsdf" ? 
        `重建完成，融合 ${mesh.reconstruction.depth_views} 个深度视角。` : "少视角重建完成。";
    mode("extract-target", `${method} 点击绿色框内的放置点，再执行提取。`);
  } catch (error) {
    tell(error.message, true);
    if (session.jointDepth) {
      session.scanFailure = {revision: session.viewRevision, message: error.message};
    } else if (session.captureMode === "live") {
      $("scan-mode").value = "few";
      mode("object-wait", error.message + "。可改用少视角精扫。");
    }
  } finally { state.busy = false; controls(); }
}

function taskState(status) {
  state.task = status;
  const terminal = ["SUCCEEDED", "FAILED", "CANCELLED"].includes(status.status);
  if (terminal) {
    const staged = state.pending?.mesh;
    state.pending = null;
    if (status.status === "SUCCEEDED" && staged) {
      state.resultMesh = staged;
      state.resultMeshId = status.task_id;
      state.modelId = status.task_id;
      renderer?.setObject(staged);
      state.staged = null;
      mode("target");
    }
    const result = Number.isFinite(status.result?.position_error_m) ? ` · 落点误差 ${(status.result.position_error_m * 1000).toFixed(1)} mm` : "";
    tell(status.message + result, status.status === "FAILED");
    if (status.status === "SUCCEEDED" && ["pick_place", "reset", "extract_mesh"].includes(status.task_type)) {
      state.target = null;
      state.route = [];
      state.routeRevision++;
      state.motionMode = null;
      state.grasp = null;
    }
  } else { tell(status.message); }
  $("sim-status").textContent = `${status.phase} · ${status.progress}% · ${status.message}`;
  controls();
}

async function queue(route, details, kind, mesh = null) {
  if (state.pending || !state.online) return null;
  const taskId = `v1_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 8)}`;
  state.pending = {id: taskId, kind, mesh, sent: false, instance: state.health?.instance_id,
    curve: ["pick_place", "extract_mesh"].includes(kind) ? currentCurve() : null, trail: []};
  controls();
  try {
    const result = await api(route, {task_id: taskId, ...details});
    if (state.pending?.id === taskId) state.pending.sent = true;
    taskState(result);
    return result;
  } catch (error) {
    if (error.status === 0 || error.status === undefined) {
      tell("正在核实请求是否送达…");
      if (state.pending?.id === taskId) state.pending.sent = true;
    } else {
      state.pending = null;
      tell(error.message, true);
    }
    return null;
  } finally { controls(); }
}

function syncDrop(health, trackedTask) {
  const drop = health.robot_state?.dropped_scan;
  const id = drop?.task_id;
  if (state.dropId === id) return;
  state.dropId = id;
  renderer?.setDrop(null);
  if (!id) return;
  state.dropStarted = trackedTask === id || health.active_task_id === id ? performance.now() : null;
  if (state.pending?.kind === "extract_mesh" && state.pending.id === drop.model_id && state.staged) {
    state.staged.extractionId = drop.model_id;
    renderer?.setDrop(state.staged.mesh);
    return;
  }
  if (state.resultMesh && state.resultMeshId === drop.model_id) {
    renderer?.setDrop(state.resultMesh);
    return;
  }
  const server = state.server;
  api("/scene/drop/" + id).then(mesh => {
    if (state.server === server && state.dropId === id) renderer?.setDrop(mesh);
  }).catch(() => { if (state.server === server && state.dropId === id) state.dropId = null; });
}

async function poll() {
  const server = state.server;
  try {
    const trackedTask = state.pending?.sent ? state.pending.id : null;
    const health = await api(trackedTask ? `/state/${trackedTask}` : "/health");
    if (state.server !== server) return;
    if (state.pending && state.pending.instance !== health.instance_id) {
      state.pending = null;
      state.task = null;
      tell("仿真服务已重启，请重新选择任务。", true);
    }
    state.health = health;
    syncDrop(health, trackedTask);
    state.online = true;
    if (health.ready && performance.now() >= state.visionCheckAt) {
      state.visionCheckAt = performance.now() + 6000;
      api("/perception/health").then(result => {
        if (state.server === server) {
          state.vision = result;
          controls();
        }
      }).catch(() => {});
    }
    if (health.ready && !state.robotLoaded) {
      state.robotLoaded = true;
      api("/robot/mesh").then(result => {
        if (state.server === server) renderer?.setRobot(result.parts);
      }).catch(() => { if (state.server === server) state.robotLoaded = false; });
    }
    const modelId = health.scan_object?.model_id;
    if (modelId && state.modelId !== modelId && !state.staged) {
      state.modelId = modelId;
      api("/scene/mesh").then(result => {
        if (state.server === server && state.modelId === modelId && !state.staged) {
          state.resultMesh = result;
          state.resultMeshId = modelId;
          renderer?.setObject(result);
        }
      }).catch(() => { if (state.modelId === modelId) state.modelId = null; });
    } else if (!modelId && state.modelId && !state.pending && !state.staged) {
      state.resultMesh = null;
      state.modelId = null;
      renderer?.setObject(null);
    }
    if (trackedTask && state.pending?.id === trackedTask) {
      if (health.task) {
        const tool = health.robot_state?.tool_uvw_m;
        const trail = state.pending.trail;
        if (tool && health.task.phase === "TRANSFER") {
          const last = trail.at(-1);
          if (!last || Math.hypot(tool[0] - last[0], tool[1] - last[1], tool[2] - last[2]) > .012) {
            if (trail.length === 72) trail.shift();
            trail.push(tool);
          }
        }
        taskState(health.task);
      }
      else {
        state.pending = null;
        tell("服务器没有收到任务，请重试。", true);
      }
    }
  } catch { if (state.server === server) state.online = false; }
  finally {
    controls();
    setTimeout(poll, taskBusy() ? 86 : 540);
  }
}

function switchView(view) {
  if (state.busy || (state.preview ? "preview" : state.method) === view) return;
  state.preview = view === "preview";
  state.anchorVersion++;
  state.method = state.preview ? state.method : view;
  stopCamera();
  state.table = null;
  state.target = null;
  mode("target", state.preview ? "预览仿真场景，可编辑底座或检查已导入的网格。" : "打开相机并定位实际平面。");
  $("camera-guide").textContent = view === "marker"
    ? "让完整定位图和空桌面同时进入画面。" : "打开相机，选取一块水平实景。";
  $("camera-mode").setAttribute("aria-pressed", view === "markerless");
  $("marker-mode").setAttribute("aria-pressed", view === "marker");
  $("preview-mode").setAttribute("aria-pressed", state.preview);
}

$("start-live").onclick = startCamera;
$("camera-mode").onclick = () => switchView("markerless");
$("marker-mode").onclick = () => switchView("marker");
$("preview-mode").onclick = () => switchView("preview");
$("calibrate").onclick = () => {
  state.anchorVersion++;
  livePose.reset();
  state.table = null;
  if (state.method === "markerless") {
    state.trackedSeq = -1;
    state.session = null;
  }
  mode("table-wait", "点一块有纹理的水平桌面或地面，将它作为原点。");
};
$("scan").onclick = () => {
  if (!state.vision?.video_completion) $("scan-mode").value = "few";
  mode("object-wait", surfaceReady() ? "点击实物表面的中心，再从侧面与斜上方取景。绿色框外也可以扫描。"
    : "正在恢复桌面定位。仍可调整宽高，定位恢复后点击实物底部中心。");
};
$("scan-mode").onchange = controls;
$("extract-mode").onclick = () => mode("extract-target", "点击绿色框内的放置点，机械臂会先到实物位置提起模型。");
$("place-mode").onclick = () => mode("place-target", "点击绿色框内的入场点，再导入已扫描的模型。");
$("rebuild").onclick = rebuild;
$("robot").onclick = () => {
  if (state.mode === "robot") return mode("target");
  const current = state.health.robot_pose;
  state.draft = {uv_m: [...current.uv_m], yaw_deg: current.yaw_deg};
  $("robot-yaw").value = state.draft.yaw_deg;
  $("yaw-value").textContent = `${state.draft.yaw_deg}°`;
  dragTo(state.draft.uv_m);
  mode("robot", "在桌面上拖拽底座。旋转后点「应用底座」。");
};
$("robot-yaw").oninput = event => {
  if (!state.draft) return;
  state.draft.yaw_deg = Number(event.target.value);
  $("yaw-value").textContent = `${state.draft.yaw_deg}°`;
};
$("robot-save").onclick = async () => {
  if (state.draft && await queue("/robot/pose", state.draft, "move_robot")) mode("target");
};
$("load-model").onclick = () => $("import-dialog").showModal();
$("import-close").onclick = () => $("import-dialog").close();
$("import-form").onsubmit = event => {
  event.preventDefault();
  const file = $("glb-file").files[0];
  if (!file) return;
  if (file.size > 8_000_000) {
    $("glb-file").setCustomValidity("请选择 8 MB 以内的 GLB 网格");
    $("glb-file").reportValidity();
    return;
  }
  state.importing = {file, length: Number($("model-size").value) / 100};
  $("import-dialog").close();
  mode("file-wait", "点击桌面上放置这个扫描模型的中心位置。");
};
$("glb-file").onchange = () => $("glb-file").setCustomValidity("");
$("reset-v1").onclick = () => queue("/sim/reset", {}, "reset");
$("quick-plane").onclick = () => state.stream || state.preview ? $("calibrate").click() : startCamera();
$("quick-scan").onclick = () => $("scan").click();
$("quick-action").onclick = () => $("apply-action").click();
for (const name of ["draw", "warp", "pose"]) $("motion-" + name).onclick = () => motionMode(name);
$("motion-reset").onclick = () => {
  state.route = [];
  state.routeRevision++;
  state.grasp = null;
  state.motionMode = null;
  $("flight-height").value = 22;
  $("flight-height").dispatchEvent(new Event("input"));
  tell("已恢复默认轨迹与抓取位姿。");
  controls();
};
$("flight-height").oninput = event => {
  state.flightHeight = Number(event.target.value) / 100;
  $("flight-value").textContent = `${event.target.value} cm`;
};
$("grasp-yaw").oninput = $("grasp-height").oninput = () => {
  state.grasp = {yaw_deg: Number($("grasp-yaw").value), height_fraction: Number($("grasp-height").value) / 100};
  showGraspSettings();
};
$("apply-action").onclick = async () => {
  const options = {};
  if (state.grasp) options.grasp = state.grasp;
  const path = currentCurve()?.samples.slice(1, -1);
  if (path?.length) options.trajectory_uvw_m = path.map(point => point.map(value => Math.round(value * 1000) / 1000));
  if (["pick_place", "extract_mesh"].includes(state.pending?.kind)) {
    try { await api(`/tasks/${state.pending.id}/cancel`, {cancel: true}); }
    catch (error) { tell(error.message, true); }
  } else if (state.target && state.staged && state.mode === "extract-target") {
    const mesh = state.staged.mesh;
    void queue("/scene/extract", {mesh, target_uv_m: state.target, ...options}, "extract_mesh", mesh);
  } else if (state.target && state.staged && state.mode === "place-target") {
    const mesh = {...state.staged.mesh, center_uv_m: state.target};
    void queue("/scene/import", {mesh}, "import_mesh", mesh);
  } else if (state.target && !state.staged && state.mode === "target") {
    void queue("/tasks", {schema_version: 1, task_type: "pick_place", object_id: "scan_object",
      target: {frame_id: "table", position_xy_m: state.target}, ...options}, "pick_place");
  }
};
$("prefs-open").onclick = () => {
  $("server-v1").value = state.server;
  $("tag-width").value = state.tagSize * 100;
  $("prefs").showModal();
};
$("prefs-close").onclick = () => $("prefs").close();
$("prefs-form").onsubmit = event => {
  event.preventDefault();
  const url = new URL($("server-v1").value);
  if (!["http:", "https:"].includes(url.protocol) || url.username || url.password || taskBusy()) {
    tell("当前地址无效或有任务正在执行。", true);
    return;
  }
  if (state.server !== url.origin) {
    state.server = url.origin;
    state.anchorVersion++;
    state.health = null;
    state.online = false;
    state.session = null;
    livePose.reset();
    state.trackedSeq = -1;
    state.table = null;
    state.vision = null;
    state.visionCheckAt = 0;
    state.robotLoaded = false;
    state.resultMesh = null;
    state.modelId = null;
    state.links = {};
    renderer?.setObject(null);
    renderer?.setRobot([]);
    renderer?.setDrop(null);
    state.dropId = undefined;
    state.resultMeshId = null;
    mode("target");
  }
  const size = Number($("tag-width").value) / 100;
  if (size !== state.tagSize) {
    state.tagSize = size;
    if (state.method === "marker" && !state.preview) {
      livePose.reset();
      state.table = null;
      state.target = null;
      mode("target", "定位图宽度已更新，请重新定位平面。");
    }
  }
  localStorage.setItem(serverPreference, state.server);
  localStorage.setItem("v1-tag-size", state.tagSize);
  $("prefs").close();
  controls();
};

function openStream() {
  const src = native ? `/sim-stream?server=${encodeURIComponent(state.server)}`
    : new URL("/api/v1/video/sim.mjpg", state.server).href;
  $("sim-image").src = src;
  nativeTimer = setTimeout(() => { if ($("sim-dialog").open) openStream(); }, 54000);
}
$("sim-open").onclick = () => { $("sim-dialog").showModal(); openStream(); };
$("sim-close").onclick = () => $("sim-dialog").close();
$("sim-dialog").onclose = () => {
  $("sim-image").removeAttribute("src");
  clearTimeout(nativeTimer);
};
$("camera-mode").setAttribute("aria-pressed", !state.preview);
$("preview-mode").setAttribute("aria-pressed", state.preview);
window.addEventListener("pagehide", stopCamera);
controls();
requestAnimationFrame(paint);
void poll();
