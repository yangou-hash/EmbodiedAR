import {homography, tableCorners} from "./geometry.js";

export const dot = (a, b) => a.reduce((sum, value, i) => sum + value * b[i], 0);
const normalized = vector => vector.map(value => value / Math.hypot(...vector));
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2],
  a[0] * b[1] - a[1] * b[0]];

export function markerCamera(corners, size, width, height, info) {
  const f = Math.max(width, height) * info.focalRatio;
  const cx = width / 2;
  const cy = height / 2;
  const h = homography(tableCorners(size, size), corners);
  const column = i => [(h[i] - cx * h[i + 6]) / f, (h[i + 3] - cy * h[i + 6]) / f, h[i + 6]];
  const u = column(0);
  const v = column(1);
  const t = column(2);
  const scale = 2 / (Math.hypot(...u) + Math.hypot(...v));
  const axisU = normalized(u);
  const uv = dot(v, axisU);
  const axisV = normalized(v.map((value, i) => value - uv * axisU[i]));
  const axisH = normalized(cross(axisU, axisV));
  const camera = axisU.map((_, i) => [axisU[i], axisV[i], axisH[i], t[i] * scale]);
  const plane = [
    camera[0].map((value, i) => f * value + cx * camera[2][i]),
    camera[1].map((value, i) => f * value + cy * camera[2][i]),
    camera[2],
  ];
  const gravity = info.gravity ? [axisU, axisV, axisH].map(axis => dot(normalized(info.gravity), axis)) : null;
  return {plane, gravity};
}

export function inTable(projection, table) {
  return projection.map(row => [
    ...[0, 1, 2].map(i => dot(row.slice(0, 3), table.basis.map(axis => axis[i]))),
    row[3] + dot(row.slice(0, 3), table.origin_m),
  ]);
}

export function toViewport(projection, fit, scaleX = 1, scaleY = 1) {
  const z = projection[2];
  return [projection[0].map((n, i) => n * fit.scale * scaleX + fit.x * z[i]),
    projection[1].map((n, i) => n * fit.scale * scaleY + fit.y * z[i]), z];
}

export function tableHomography(projection) {
  return projection.flatMap(row => [row[0], row[1], row[3]]);
}

export function project(projection, point) {
  const xyz = [...point, 1];
  const depth = dot(projection[2], xyz);
  if (depth < .025) return null;
  return [dot(projection[0], xyz) / depth, dot(projection[1], xyz) / depth];
}

export function moveLink(matrix, current, draft) {
  if (!draft) return matrix;
  const radians = (draft.yaw_deg - current.yaw_deg) * Math.PI / 180;
  const cos = Math.cos(radians), sin = Math.sin(radians);
  const result = matrix.slice();
  for (const column of [0, 4, 8, 12]) {
    const position = column === 12;
    const x = matrix[column] - (position ? current.uv_m[0] : 0);
    const y = matrix[column + 1] - (position ? current.uv_m[1] : 0);
    result[column] = cos * x - sin * y + (position ? draft.uv_m[0] : 0);
    result[column + 1] = sin * x + cos * y + (position ? draft.uv_m[1] : 0);
  }
  return result;
}

export function objectTransform(center, q = [1, 0, 0, 0]) {
  const [w, simX, simY, z] = q;
  const x = simY, y = -simX;
  return [1 - 2 * (y * y + z * z), 2 * (x * y + z * w), 2 * (x * z - y * w), 0,
    2 * (x * y - z * w), 1 - 2 * (x * x + z * z), 2 * (y * z + x * w), 0,
    2 * (x * z + y * w), 2 * (y * z - x * w), 1 - 2 * (x * x + y * y), 0, ...center, 1];
}

export function interpolateRotation(previous, next, scale) {
  if (!previous || !next) return next;
  const sign = dot(previous, next) < 0 ? -1 : 1;
  return normalized(previous.map((value, i) => value + scale * (sign * next[i] - value)));
}

// Decompose K[R|t] before blending a large relocalization. A coefficient-wise
// average of two opposite rotations can collapse the whole robot to a line.
function cameraComponents(projection) {
  const length = Math.hypot(...projection[2].slice(0, 3));
  if (length < 1e-7) return null;
  const [px, py, pz] = projection.map(row => row.map(v => v / length));
  const z = pz.slice(0, 3), cy = dot(z, py), cx = dot(z, px);
  const vertical = z.map((v, i) => py[i] - cy * v);
  const fy = Math.hypot(...vertical);
  if (fy < 1e-6) return null;
  const y = vertical.map(v => v / fy), x = cross(y, z);
  const fx = dot(x, px), skew = dot(y, px);
  if (fx < 1e-6) return null;
  const tz = pz[3], ty = (py[3] - cy * tz) / fy, tx = (px[3] - cx * tz - skew * ty) / fx;
  const center = x.map((v, i) => -(v * tx + y[i] * ty + z[i] * tz));
  // Use the largest quaternion component to remain well-conditioned at 180 degrees.
  const diagonal = [1+x[0]+y[1]+z[2], 1+x[0]-y[1]-z[2], 1-x[0]+y[1]-z[2], 1-x[0]-y[1]+z[2]];
  const i = diagonal.indexOf(Math.max(...diagonal));
  const candidates = [
    [diagonal[0], z[1]-y[2], x[2]-z[0], y[0]-x[1]],
    [z[1]-y[2], diagonal[1], x[1]+y[0], x[2]+z[0]],
    [x[2]-z[0], x[1]+y[0], diagonal[2], y[2]+z[1]],
    [y[0]-x[1], x[2]+z[0], y[2]+z[1], diagonal[3]],
  ];
  return {intrinsics: [fx, fy, cx, cy, skew], center, rotation: normalized(candidates[i])};
}

export function interpolateCamera(from, to, gain) {
  const a = cameraComponents(from), b = cameraComponents(to);
  if (!a || !b) return to;
  const mix = (v, w) => v.map((n, i) => n + gain * (w[i] - n));
  const [fx, fy, cx, cy, skew] = mix(a.intrinsics, b.intrinsics);
  const center = mix(a.center, b.center);
  const [w, x, y, z] = interpolateRotation(a.rotation, b.rotation, gain);
  const right = [1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y)];
  const down = [2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x)];
  const forward = [2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)];
  return [right.map((v, i) => fx*v + skew*down[i] + cx*forward[i]),
    down.map((v, i) => fy*v + cy*forward[i]), forward].map(row => [...row, -dot(row, center)]);
}

export function interpolateRigid(previous, next, scale) {
  if (!previous || previous === next) return next;
  const value = previous.map((old, i) => old + scale * (next[i] - old));
  const a = normalized(value.slice(0, 3)), b = value.slice(4, 7);
  const projection = dot(a, b);
  const y = normalized(b.map((component, i) => component - a[i] * projection));
  return [...a, 0, ...y, 0, ...cross(a, y), 0, ...value.slice(12, 15), 1];
}
