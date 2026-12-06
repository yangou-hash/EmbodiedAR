import {interpolateRotation} from "./pose.js";

export function dropPose(drop, started, now) {
  const samples = drop.samples;
  if (started == null || !samples?.length) {
    return {center: drop.center_uvw_m, q: drop.sim_quaternion_wxyz};
  }
  const frame = samples[0][0] + Math.max(0, now - started) * .060;
  const end = samples.findIndex(sample => sample[0] >= frame);
  if (end < 0) return {center: drop.center_uvw_m, q: drop.sim_quaternion_wxyz};
  const a = samples[Math.max(0, end - 1)], b = samples[end];
  const t = (frame - a[0]) / Math.max(1, b[0] - a[0]);
  return {center: a.slice(1, 4).map((v, i) => v + t*(b[1+i] - v)),
    q: interpolateRotation(a.slice(4), b.slice(4), t)};
}
