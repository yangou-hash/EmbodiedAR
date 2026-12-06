const mix = (a, b, t) => a.map((value, i) => value + (b[i] - value) * t);
const distance = (a, b) => Math.hypot(...a.map((value, i) => value - b[i]));
const extrapolate = (p, q) => p.map((value, i) => value * 2 - q[i]);

// Centripetal Catmull–Rom (alpha = 0.5), as used by d3-shape. Sample in
// world coordinates so the same points are sent to the Cartesian controller.
export function sampleTrajectory(points, bounds) {
  const controls = [];
  for (const point of points) {
    if (!controls.length || distance(point, controls.at(-1)) > .003) controls.push(point);
  }
  if (controls.length < 2) return controls;
  const dense = [controls[0]];
  for (let i = 0; i + 1 < controls.length; i++) {
    const b = controls[i], c = controls[i + 1];
    const a = controls[i - 1] ?? extrapolate(b, c), d = controls[i + 2] ?? extrapolate(c, b);
    const ab = Math.sqrt(distance(a, b)), bc = Math.sqrt(distance(b, c)), cd = Math.sqrt(distance(c, d));
    for (let k = 1; k <= 4; k++) {
      const t = k * bc / 4;
      const p = mix(a, b, 1 + t / ab), q = mix(b, c, t / bc), r = mix(c, d, (t - bc) / cd);
      const s = mix(p, q, (t + ab) / (ab + bc)), v = mix(q, r, t / (bc + cd));
      dense.push(mix(s, v, t / bc).map((value, axis) => bounded(value, bounds[axis])));
    }
  }
  const arc = [0];
  for (let i = 1; i < dense.length; i++) arc.push(arc[i - 1] + distance(dense[i], dense[i - 1]));
  const length = arc.at(-1), count = Math.min(48, Math.max(2, Math.ceil(length / .014) + 1));
  let upper = 1;
  return Array.from({length: count}, (_, i) => {
    const goal = i * length / (count - 1);
    while (upper < arc.length - 1 && arc[upper] < goal) upper++;
    return mix(dense[upper - 1], dense[upper], (goal - arc[upper - 1]) / Math.max(1e-6, arc[upper] - arc[upper - 1]));
  });
}

export const bounded = (value, [low, high]) => Math.max(low, Math.min(value, high));

export function warpTrajectory(points, anchor, delta, bounds) {
  return points.map(point => {
    const influence = Math.exp(-.5 * (distance(point, anchor) / .09) ** 2);
    return point.map((value, axis) => bounded(value + influence * delta[axis], bounds[axis]));
  });
}
