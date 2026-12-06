// Local image motion keeps the AR projection on the native video frame. The
// server supplies metric anchors, while optical flow fills the gaps between them.
import {dot, interpolateCamera} from "./pose.js";
import {apply} from "./geometry.js";

const identity = [1, 0, 0, 0, 1, 0, 0, 0, 1];
const freshAnchorMs = 1050;
const trackedAnchorMs = 1850;
const probes = [[0, 0, 0], [.14, 0, 0], [-.14, .12, 0], [0, .28, 0], [0, .45, .16]];

function multiply(a, b) {
  const result = [];
  for (let r = 0; r < 9; r += 3) for (let c = 0; c < 3; c++) {
    result.push(a[r] * b[c] + a[r + 1] * b[c + 3] + a[r + 2] * b[c + 6]);
  }
  return result;
}

function similarity([a, b, x, y]) {
  return [a, -b, x, b, a, y, 0, 0, 1];
}

function warpProjection(warp, p) {
  return [0, 3, 6].map(r => p[0].map((x, i) => warp[r] * x + warp[r + 1] * p[1][i] + warp[r + 2] * p[2][i]));
}

export function rotationWarp(previous, current, width, height, focalRatio) {
  const cx = width / 2, cy = height / 2, f = Math.max(width, height) * focalRatio;
  // K R_current^T R_previous K^-1, for rotation only. Translation requires vision.
  const transpose = [0, 3, 6, 1, 4, 7, 2, 5, 8].map(i => current[i]);
  return multiply(multiply([f, 0, cx, 0, f, cy, 0, 0, 1], multiply(transpose, previous)),
    [1 / f, 0, -cx / f, 0, 1 / f, -cy / f, 0, 0, 1]);
}

function fitSimilarity(from, to, indices) {
  let x = 0, y = 0, u = 0, v = 0;
  for (const index of indices) {
    x += from[2 * index]; y += from[2 * index + 1];
    u += to[2 * index]; v += to[2 * index + 1];
  }
  const n = indices.length;
  x /= n; y /= n; u /= n; v /= n;
  let dot = 0, cross = 0, norm = 0;
  for (const i of indices) {
    const dx = from[i * 2] - x, dy = from[i * 2 + 1] - y;
    const du = to[i * 2] - u, dv = to[i * 2 + 1] - v;
    dot += dx * du + dy * dv;
    cross += dx * dv - dy * du;
    norm += dx * dx + dy * dy;
  }
  if (norm < 140) return null;
  const a = dot / norm, b = cross / norm;
  return [a, b, u - a * x + b * y, v - b * x - a * y];
}

export function estimateImageMotion(from, to, indices) {
  if (indices.length < 9) return null;
  let best = [];
  let bestCost = Infinity;
  for (let trial = 0; trial < 34; trial++) {
    const sample = [indices[(trial * 17 + 3) % indices.length], indices[(trial * 23 + 11) % indices.length]];
    const fit = fitSimilarity(from, to, sample);
    if (!fit || fit[0] < .87 || fit[0] > 1.13 || Math.abs(fit[1]) > .15) continue;
    let cost = 0;
    const inliers = [];
    for (const i of indices) {
      const x = from[2 * i], y = from[2 * i + 1];
      const dx = fit[0] * x - fit[1] * y + fit[2] - to[2 * i];
      const dy = fit[1] * x + fit[0] * y + fit[3] - to[2 * i + 1];
      const error = dx * dx + dy * dy;
      if (error < 1.85) { inliers.push(i); cost += error; }
    }
    if (inliers.length > best.length || (inliers.length === best.length && cost < bestCost)) {
      best = inliers;
      bestCost = cost;
    }
  }
  return best.length >= Math.max(8, indices.length * .51) ? fitSimilarity(from, to, best) : null;
}

export function smoothCorrection(from, to, dt, snap = false) {
  if (snap || !from) return to;
  const gain = 1 - Math.exp(-Math.min(dt, 65) / 115);
  return to.map((row, i) => row.map((value, j) => from[i][j] + gain * (value - from[i][j])));
}

function projectionShift(from, to, width, height) {
  const focal = .76 * Math.max(width, height);
  const bearing = (camera, point) => {
    const [x, y, z] = camera.map(row => dot(row, point));
    const ray = [x - z * width / 2, y - z * height / 2, z * focal];
    const norm = Math.max(1e-8, Math.hypot(...ray));
    return ray.map(v => v / norm);
  };
  // Bearings stay finite when the workspace crosses the camera plane during a turn.
  const distances = probes.map(probe => {
    const point = [...probe, 1], a = bearing(from, point), b = bearing(to, point);
    return Math.hypot(...a.map((v, i) => v - b[i])) * focal;
  });
  distances.sort((a, b) => a - b);
  return distances[Math.floor(distances.length / 2)];
}

export class LivePose {
  constructor() {
    this.engine = window.jsfeat;
    this.canvas = document.createElement("canvas");
    this.ctx = this.canvas.getContext("2d", {willReadFrequently: true});
    this.epoch = 0;
    this.reset();
  }

  reset() {
    this.epoch++;
    this.anchor = null;
    this.pendingAnchor = null;
    this.projection = null;
    this.steps = [];
    this.scanSteps = [];
    this.scanImage = null;
    this.sampleId = 0;
    this.sensor = null;
    this.count = 0;
    this.lastSample = 0;
    this.lastVideo = -1;
    this.goodAt = -Infinity;
    this.flowBreakAt = -Infinity;
    this.seedAt = 0;
    this.settleUntil = 0;
    this.correcting = false;
    this.lostAt = -Infinity;
  }

  sourceSize(video) {
    const rate = 240 / Math.max(video.videoWidth, video.videoHeight);
    return [Math.round(rate * video.videoWidth), Math.round(rate * video.videoHeight)];
  }

  setup(w, h) {
    if (this.canvas.width === w && this.canvas.height === h && this.configured) return;
    const previous = this.projection, oldWidth = this.canvas.width, oldHeight = this.canvas.height;
    this.reset();
    if (previous) this.projection = warpProjection([w / oldWidth, 0, 0, 0, h / oldHeight, 0, 0, 0, 1], previous);
    [this.canvas.width, this.canvas.height] = [w, h];
    this.configured = true;
    if (!this.engine) return;
    const js = this.engine;
    this.pyramids = [new js.pyramid_t(3), new js.pyramid_t(3)];
    this.pyramids.forEach(p => p.allocate(w, h, js.U8_t | js.C1_t));
    this.corners = Array.from({length: w * h}, () => new js.keypoint_t(0, 0, 0, 0));
    this.coords = [new Float32Array(180), new Float32Array(180)];
    this.flags = new Uint8Array(90);
    this.objectPoints = Array.from({length: 3}, () => new Float32Array(48));
    this.objectFlags = [new Uint8Array(24), new Uint8Array(24)];
    js.fast_corners.set_threshold(16);
  }

  snapshot() {
    return {epoch: this.epoch, sampleId: this.sampleId,
      width: this.canvas.width, height: this.canvas.height};
  }

  setAnchor(projection, source, timestamp, now = timestamp) {
    if (source?.epoch !== this.epoch || !source.width || !source.height ||
        !source.imageWidth || !source.imageHeight || (this.anchor && now - timestamp > 1600) ||
        timestamp <= Math.max(this.anchor?.timestamp ?? -Infinity, this.pendingAnchor?.timestamp ?? -Infinity, this.lostAt) ||
        !projection?.every(row => row.length === 4 && row.every(Number.isFinite)) || projection.length !== 3) return false;
    const x = source.width / source.imageWidth, y = source.height / source.imageHeight;
    const mapped = projection.map((row, i) => row.map(value => value * (i === 0 ? x : i === 1 ? y : 1)));
    const anchor = {projection: mapped, source, timestamp};
    const warp = this.relative(source);
    if (!warp) return false;
    const projected = warpProjection(warp, mapped);
    const limit = Math.max(12, Math.max(source.width, source.height) * .065);
    const shift = (a, b) => projectionShift(a, b, source.width, source.height);
    const acceptedWarp = this.correcting && this.anchor && this.relative(this.anchor.source);
    const reference = acceptedWarp ? warpProjection(acceptedWarp, this.anchor.projection) : this.projection;
    if (reference && shift(reference, projected) > limit) {
      // A single relocalization outlier must not send the whole workspace jumping.
      const pending = this.pendingAnchor;
      const priorWarp = pending && this.relative(pending.source);
      if (!priorWarp || timestamp - pending.timestamp > 2400 ||
          shift(warpProjection(priorWarp, pending.projection), projected) > limit * .65) {
        this.pendingAnchor = anchor;
        return false;
      }
      this.settleUntil = now + 240;
      this.correcting = true;
    }
    this.pendingAnchor = null;
    this.anchor = anchor;
    if (!this.projection) this.projection = projected;
    return true;
  }

  relative(source) {
    if (source?.epoch !== this.epoch) return null;
    const count = this.sampleId - source.sampleId;
    if (count < 0 || count > this.steps.length) return null;
    let transform = identity;
    for (let i = this.steps.length - count; i < this.steps.length; i++) transform = multiply(this.steps[i], transform);
    return transform;
  }

  canPredict(now) {
    if (!this.anchor || now - this.anchor.timestamp > trackedAnchorMs || now - this.goodAt > 270 ||
        this.anchor.timestamp < this.flowBreakAt) return false;
    const transform = this.relative(this.anchor.source);
    if (!transform) return false;
    const center = [this.canvas.width / 2, this.canvas.height / 2];
    const [x, y] = apply(transform, center);
    const [u, v] = apply(transform, [center[0] + 10, center[1]]);
    const scale = Math.hypot(u - x, v - y) / 10;
    return scale > .80 && scale < 1.25 && Math.hypot(x - center[0], y - center[1]) <
      Math.max(this.canvas.width, this.canvas.height) * .18;
  }

  ready(now) {
    if (!this.anchor || !this.projection || this.pendingAnchor || this.correcting ||
        this.anchor.timestamp <= this.lostAt || now - this.lastSample >= 500 || now < this.settleUntil) return false;
    // A just-observed metric frame still supports a tap on a low-texture surface.
    // Extending it over longer gaps requires an unbroken visual track.
    const age = now - this.anchor.timestamp;
    if (this.anchor.timestamp < this.flowBreakAt) return age <= 220;
    return age <= freshAnchorMs || this.canPredict(now);
  }

  reseed(current, next, now) {
    const js = this.engine;
    const image = current.data[0];
    const found = js.fast_corners.detect(image, this.corners, 11);
    const ranked = this.corners.slice(0, found).sort((a, b) => b.score - a.score);
    const occupancy = new Uint8Array(140);
    this.count = 0;
    for (const key of ranked) {
      const cell = Math.floor(key.x / 22) + 12 * Math.floor(key.y / 22);
      if (occupancy[cell] >= 2) continue;
      occupancy[cell]++;
      next[this.count * 2] = key.x;
      next[this.count * 2 + 1] = key.y;
      if (++this.count === 90) break;
    }
    this.seedAt = now;
  }

  objectMatches(previous, current, polygon) {
    const [before, after, back] = this.objectPoints;
    const [valid, returned] = this.objectFlags;
    const center = polygon.reduce(([x,y], p) => [x+p[0]/polygon.length, y+p[1]/polygon.length], [0,0]);
    for (let i = 0; i < 24; i++) {
      const point = polygon[Math.floor(i * polygon.length / 24)];
      const weight = i % 2 ? .65 : .94;
      for (let k = 0; k < 2; k++) before[2*i+k] = center[k] + weight * (point[k] - center[k]);
    }
    const lk = this.engine.optical_flow_lk;
    lk.track(previous, current, before, after, 24, 9, 10, valid, .015, .001);
    lk.track(current, previous, after, back, 24, 9, 10, returned, .015, .001);
    const matches = [];
    for (let i = 0; i < 24; i++) {
      const j = 2*i;
      if (valid[i] && returned[i] && Math.hypot(back[j]-before[j], back[j+1]-before[j+1]) < .9) {
        matches.push([before[j], before[j+1], after[j], after[j+1]]);
      }
    }
    return matches;
  }

  sample(video, now, sensor = null, outline = null) {
    if (video.readyState < 2 || !video.videoWidth || this.lastVideo === video.currentTime) return;
    this.setup(...this.sourceSize(video));
    this.lastVideo = video.currentTime;
    const dt = this.lastSample ? now - this.lastSample : 33;
    this.lastSample = now;
    let estimate = null;
    let matches = [];
    let scanImage = null;
    if (this.engine && this.pyramids) {
      const js = this.engine;
      const [previous, current] = this.pyramids, [before, after] = this.coords;
      const {width, height} = this.canvas;
      this.ctx.drawImage(video, 0, 0, width, height);
      const pixels = this.ctx.getImageData(0, 0, width, height).data;
      if (outline) scanImage = pixels;
      js.imgproc.grayscale(pixels, width, height, current.data[0]);
      current.build(current.data[0], true);
      const survivors = [];
      if (this.count >= 9 && dt < 130) {
        js.optical_flow_lk.track(previous, current, before, after, this.count, 15, 13, this.flags, .015, .001);
        for (let i = 0; i < this.count; i++) {
          if (this.flags[i] && after[2 * i] > 8 && after[2 * i + 1] > 8 &&
              after[2 * i] < width - 8 && after[2 * i + 1] < height - 8) survivors.push(i);
        }
        estimate = estimateImageMotion(before, after, survivors);
        if (outline) {
          matches = survivors.map(i => [before[2*i], before[2*i+1], after[2*i], after[2*i+1]]);
        }
        if (estimate) {
          this.goodAt = now;
        }
      }
      if (outline?.polygon && dt < 130) {
        matches.push(...this.objectMatches(previous, current, outline.polygon));
      }
      if (!estimate || survivors.length < 30 || now - this.seedAt > 630) this.reseed(current, after, now);
      else {
        for (const [index, i] of survivors.entries()) {
          after[index * 2] = after[i * 2];
          after[index * 2 + 1] = after[i * 2 + 1];
        }
        this.count = survivors.length;
      }
      this.pyramids.reverse();
      this.coords.reverse();
    }
    const {width, height} = this.canvas;
    const inertial = this.sensor?.rotation && sensor?.rotation && sensor.sensorEpoch === this.sensor.sensorEpoch ?
      rotationWarp(this.sensor.rotation, sensor.rotation, width, height, sensor.focalRatio) : null;
    this.sensor = sensor;
    const delta = estimate ? similarity(estimate) : inertial ?? identity;
    if (outline) {
      this.scanSteps.push({warp: delta, matches,
        gap: dt > 280 && !inertial});
      if (this.scanSteps.length > 72) this.scanSteps.shift();
    } else if (this.scanSteps.length) this.scanSteps.length = 0;
    this.scanImage = scanImage;
    if (!estimate) this.flowBreakAt = now;
    this.steps.push(delta);
    if (this.steps.length > 128) this.steps.shift();
    this.sampleId++;
    if (!this.projection) return;
    this.projection = warpProjection(delta, this.projection);
    if (this.anchor && !this.pendingAnchor && this.anchor.timestamp > this.lostAt &&
        (now - this.anchor.timestamp <= freshAnchorMs || this.canPredict(now))) {
      const warp = this.relative(this.anchor.source);
      if (warp) {
        const target = warpProjection(warp, this.anchor.projection);
        this.projection = this.correcting ? interpolateCamera(this.projection, target, 1 - Math.exp(-Math.min(dt, 65) / 115)) :
          smoothCorrection(this.projection, target, dt);
        if (this.correcting && projectionShift(this.projection, target, width, height) < 2.5) this.correcting = false;
      }
    }
  }
}
