import {dot, project} from "./pose.js";

export function inReach(point, pose, region) {
  if (!point || !pose) return false;
  const u = point[0] - pose.uv_m[0], v = point[1] - pose.uv_m[1];
  const radius = Math.hypot(u, v);
  const angle = (Math.atan2(u, -v) * 180 / Math.PI - pose.yaw_deg + 540) % 360 - 180;
  return radius >= region.inner_radius_m - 1e-8 && radius <= region.outer_radius_m + 1e-8 &&
    Math.abs(angle) <= region.half_angle_deg + 1e-8;
}

export function reachOutline(pose, region) {
  const points = [];
  for (const outer of [true, false]) {
    const radius = outer ? region.outer_radius_m : region.inner_radius_m;
    for (let i = 0; i <= 80; i++) {
      const angle = (pose.yaw_deg + (outer ? 1 : -1) * (2*i/80 - 1) * region.half_angle_deg) * Math.PI / 180;
      points.push([pose.uv_m[0] + radius*Math.sin(angle), pose.uv_m[1] - radius*Math.cos(angle), 0]);
    }
  }
  return points;
}

// On a large table some boundary points can be behind the phone while the
// part directly in front of it is still visible.
export function projectOutline(camera, points) {
  const result = [];
  let previous = points.at(-1), depth = p => dot(camera[2], [...p, 1]);
  let oldZ = depth(previous);
  for (const point of points) {
    const z = depth(point);
    if ((z >= .03) !== (oldZ >= .03)) {
      const t = (.03 - oldZ) / (z - oldZ);
      result.push(project(camera, point.map((x, i) => previous[i] + t*(x - previous[i]))));
    }
    if (z >= .03) result.push(project(camera, point));
    previous = point;
    oldZ = z;
  }
  if (result.length) result.push(result[0]);
  return result;
}
