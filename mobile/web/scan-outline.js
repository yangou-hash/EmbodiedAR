import {apply} from "./geometry.js";

const samples = 48;
const median = values => values.sort((a, b) => a - b)[Math.floor(values.length / 2)];

function resample(points) {
  const lengths = points.map(([x, y], i) => {
    const end = points[(i + 1) % points.length];
    return Math.hypot(end[0] - x, end[1] - y);
  });
  const perimeter = lengths.reduce((a, b) => a + b, 0);
  if (!Number.isFinite(perimeter) || perimeter < 5) return null;
  let edge = 0, start = 0;
  return Array.from({length: samples}, (_, i) => {
    const distance = i * perimeter / samples;
    while (edge < lengths.length - 1 && distance >= start + lengths[edge]) start += lengths[edge++];
    const t = (distance - start) / (lengths[edge] || 1);
    const a = points[edge], b = points[(edge + 1) % points.length];
    return a.map((v, k) => v + (b[k] - v) * t);
  });
}

function blend(previous, measured) {
  // Contour extraction can start at a different vertex and wind either way.
  let best = Infinity, offset = 0, direction = 1;
  for (const sign of [-1, 1]) for (let start = 0; start < samples; start++) {
    let cost = 0;
    for (let i = 0; i < samples; i += 4) {
      const [x, y] = previous[(start + sign * i + samples) % samples];
      cost += (x - measured[i][0]) ** 2 + (y - measured[i][1]) ** 2;
    }
    if (cost < best) { best = cost; offset = start; direction = sign; }
  }
  if (best > samples / 4 * 16) return measured;
  return measured.map((point, i) => point.map((v, k) =>
    .72 * v + .28 * previous[(offset + direction * i + samples) % samples][k]));
}

function inside(x, y, polygon) {
  let odd = false;
  for (let i = 0, j = polygon.length - 1; i < polygon.length; j = i++) {
    const [ax, ay] = polygon[i], [bx, by] = polygon[j];
    if ((ay > y) !== (by > y) && x < ax + (bx - ax) * (y - ay) / (by - ay)) odd = !odd;
  }
  return odd;
}

function flowPrediction(polygon, step) {
  const moved = polygon.map(p => apply(step.warp, p));
  if (!step.matches?.length) return moved;
  // Foreground parallax can differ substantially from the tabletop. Correct
  // the scene warp using flow on the object, in local 240px image coordinates.
  const xs = polygon.map(p => p[0]), ys = polygon.map(p => p[1]);
  const left = Math.min(...xs), right = Math.max(...xs), top = Math.min(...ys), bottom = Math.max(...ys);
  const residuals = [];
  for (const [x, y, u, v] of step.matches) {
    if (x < left || x > right || y < top || y > bottom || !inside(x, y, polygon)) continue;
    const [a, b] = apply(step.warp, [x, y]);
    residuals.push([u - a, v - b]);
  }
  if (residuals.length < 3) return moved;
  const dx = median(residuals.map(p => p[0])), dy = median(residuals.map(p => p[1]));
  if (Math.hypot(dx, dy) > 20 ||
      residuals.filter(([x, y]) => Math.hypot(x - dx, y - dy) < 2).length < Math.max(3, residuals.length * .55)) return moved;
  return moved.map(([x, y]) => [x + dx, y + dy]);
}

// Build a foreground/background color histogram on the segmented camera frame.
// It supplies a translation measurement on smooth objects with few LK corners.
function colorBin(data, i) {
  return ((data[i] >> 5) << 6) | ((data[i+1] >> 5) << 3) | (data[i+2] >> 5);
}

function bounds(polygon) {
  const xs = polygon.map(p => p[0]), ys = polygon.map(p => p[1]);
  return [Math.min(...xs), Math.min(...ys), Math.max(...xs), Math.max(...ys)];
}

function windowPixels(box, width, height, margin, visit) {
  const [x0,y0,x1,y1] = box;
  const dx = Math.max(4,(x1-x0)*margin), dy = Math.max(4,(y1-y0)*margin);
  const xmax = Math.min(width-1, x1+dx), ymax = Math.min(height-1, y1+dy);
  for (let y = Math.max(0, Math.floor(y0-dy)); y <= ymax; y+=2) {
    for (let x = Math.max(0, Math.floor(x0-dx)); x <= xmax; x+=2) visit(x, y, 4*(y*width+x));
  }
}

function appearance(data, width, height, points) {
  if (!data) return null;
  const fg = new Uint32Array(512), bg = new Uint32Array(512);
  let n = 0, m = 0;
  const box = bounds(points);
  windowPixels(box, width, height, .32, (x,y,i) => {
    const bin = colorBin(data, i);
    if (inside(x,y,points)) { fg[bin]++; n++; } else { bg[bin]++; m++; }
  });
  if (n < 18 || m < 15) return null;
  const bins = Uint8Array.from(fg, (count,i) => count >= 2 && count/n > 3*(bg[i]/m+.004) ? 1 : 0);
  let xsum = 0, ysum = 0, area = 0;
  windowPixels(box, width, height, .32, (x,y,i) => {
    if (bins[colorBin(data,i)] && inside(x,y,points)) { xsum+=x; ysum+=y; area++; }
  });
  if (area < .60*n) return null;
  return {bins, area, biasX:xsum/area-(box[0]+box[2])/2, biasY:ysum/area-(box[1]+box[3])/2};
}

function alignColor(points, model, pose) {
  if (!points || !model || !pose.scanImage) return points;
  const box = bounds(points);
  let area=0, sumX=0, sumY=0;
  windowPixels(box,pose.canvas.width,pose.canvas.height,.48,(x,y,i)=>{
    if (model.bins[colorBin(pose.scanImage,i)]) { area++; sumX+=x; sumY+=y; }
  });
  if (area < model.area*.6 || area > model.area*1.55) return points;
  const dx = sumX/area - model.biasX - (box[0]+box[2])/2;
  const dy = sumY/area - model.biasY - (box[1]+box[3])/2;
  if (Math.abs(dx) > .48*(box[2]-box[0]) || Math.abs(dy) > .48*(box[3]-box[1])) return points;
  return points.map(([x,y]) => [x+.9*dx,y+.9*dy]);
}

export class ScanOutline {
  constructor() {
    this.polygon = null;
    this.seq = -1;
    this.missingSince = null;
    this.observedAt = -Infinity;
  }

  advance(pose, source, polygon) {
    if (!polygon || source.epoch !== pose.epoch) return null;
    const count = pose.sampleId - source.sampleId;
    if (count < 0 || count > pose.scanSteps.length) return null;
    for (let i = pose.scanSteps.length - count; i < pose.scanSteps.length; i++) {
      const step = pose.scanSteps[i];
      if (!step || step.gap) return null;
      polygon = flowPrediction(polygon, step);
      if (polygon.some(([x, y]) => !Number.isFinite(x + y) ||
          Math.abs(x) > source.width * 3 || Math.abs(y) > source.height * 3)) return null;
    }
    return polygon;
  }

  current(pose, now) {
    const fadeAt = Math.min(this.observedAt + 1500, (this.missingSince ?? Infinity) + 420);
    const alpha = Math.max(0, Math.min(1, (fadeAt + 430 - now) / 430));
    if (!alpha) this.polygon = null;
    if (!this.polygon) return null;
    const changed = this.source.sampleId !== pose.sampleId;
    this.polygon = this.advance(pose, this.source, this.polygon);
    if (changed) this.polygon = alignColor(this.polygon, this.colors, pose);
    this.source = pose.snapshot();
    return this.polygon && {polygon: this.polygon, alpha};
  }

  observe(seq, detection, frame, pose, now) {
    if (seq <= this.seq || !frame || frame.local.epoch !== pose.epoch) return;
    this.seq = seq;
    if (!detection?.polygon?.length) {
      this.missingSince ??= now;
      return;
    }
    if (now - frame.time > 1850) return;
    const {width, height} = frame.local;
    const points = resample(detection.polygon.map(([x, y]) => [x * width, y * height]));
    if (!points) return;
    const colors = appearance(frame.colors, width, height, points);
    const measured = alignColor(this.advance(pose, frame.local, points), colors, pose);
    if (!measured) return;
    const prior = this.current(pose, now);
    this.polygon = prior ? blend(prior.polygon, measured) : measured;
    this.colors = colors;
    this.source = pose.snapshot();
    this.observedAt = frame.time;
    this.missingSince = null;
  }
}
