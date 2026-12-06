import {moveLink, objectTransform} from "./pose.js";

const VERTEX = `
attribute vec3 position;
attribute vec3 normal;
uniform vec4 rowX, rowY, rowZ;
uniform vec2 viewport;
uniform mat4 model;
uniform vec3 tint;
varying vec3 color;
void main() {
  vec4 world = model * vec4(position, 1.0);
  float depth = dot(rowZ, world);
  vec2 projected = vec2(2.0 * dot(rowX, world) / viewport.x - depth,
                        depth - 2.0 * dot(rowY, world) / viewport.y);
  gl_Position = vec4(projected, depth * .998 - .036, depth);
  vec3 n = normalize(mat3(model) * normal);
  float light = .50 + .44 * max(0.0, dot(n, normalize(vec3(-.4,-.6,.8))));
  color = tint * light + vec3(.03);
}`;
const FRAGMENT = `
precision mediump float;
varying vec3 color;
uniform float alpha;
void main() {
  gl_FragColor = vec4(color * alpha, alpha);
}`;

function normals(positions, faces) {
  const result = new Float32Array(positions.length);
  for (let i = 0; i < faces.length; i += 3) {
    const a = faces[i] * 3, b = faces[i + 1] * 3, c = faces[i + 2] * 3;
    const u = [positions[b] - positions[a], positions[b + 1] - positions[a + 1], positions[b + 2] - positions[a + 2]];
    const v = [positions[c] - positions[a], positions[c + 1] - positions[a + 1], positions[c + 2] - positions[a + 2]];
    const n = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]];
    for (const k of [a, b, c]) for (let j = 0; j < 3; j++) result[k + j] += n[j];
  }
  return result;
}

export class MeshOverlay {
  constructor(canvas) {
    this.canvas = canvas;
    this.gl = canvas.getContext("webgl", {alpha: true, antialias: !matchMedia("(pointer:coarse)").matches,
      depth: true, powerPreference: "low-power"});
    if (!this.gl) throw new Error("设备无法启动 WebGL 模型渲染");
    const gl = this.gl;
    const program = gl.createProgram();
    for (const [type, source] of [[gl.VERTEX_SHADER, VERTEX], [gl.FRAGMENT_SHADER, FRAGMENT]]) {
      const shader = gl.createShader(type);
      gl.shaderSource(shader, source);
      gl.compileShader(shader);
      if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(shader));
      gl.attachShader(program, shader);
    }
    gl.linkProgram(program);
    if (!gl.getProgramParameter(program, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(program));
    this.location = Object.fromEntries(["rowX", "rowY", "rowZ", "viewport", "model", "tint", "alpha"]
      .map(name => [name, gl.getUniformLocation(program, name)]));
    this.attributes = ["position", "normal"].map(name => gl.getAttribLocation(program, name));
    gl.useProgram(program);
    this.attributes.forEach(location => gl.enableVertexAttribArray(location));
    gl.enable(gl.DEPTH_TEST);
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
    this.parts = [];
    this.object = null;
  }

  buffer(mesh) {
    const gl = this.gl;
    const upload = (data, target) => {
      const buffer = gl.createBuffer();
      gl.bindBuffer(target, buffer);
      gl.bufferData(target, data, gl.STATIC_DRAW);
      return buffer;
    };
    const vertices = new Float32Array(mesh.vertices.flat());
    const indices = new Uint16Array(mesh.faces.flat());
    return {link: mesh.link, color: mesh.color,
      positions: upload(vertices, gl.ARRAY_BUFFER),
      normals: upload(normals(vertices, indices), gl.ARRAY_BUFFER),
      indices: upload(indices, gl.ELEMENT_ARRAY_BUFFER), size: indices.length};
  }

  setRobot(parts) {
    this.parts.forEach(part => this.release(part));
    this.parts = parts.map(part => this.buffer(part));
  }

  release(mesh) {
    if (!mesh) return;
    for (const key of ["positions", "normals", "indices"]) this.gl.deleteBuffer(mesh[key]);
  }

  setObject(mesh) {
    this.release(this.object);
    this.object = mesh ? this.buffer(mesh) : null;
  }

  clear() {
    this.gl.clear(this.gl.COLOR_BUFFER_BIT | this.gl.DEPTH_BUFFER_BIT);
  }

  setDrop(mesh) {
    this.release(this.dropMesh);
    this.dropMesh = mesh ? this.buffer(mesh) : null;
    this.dropPose = null;
  }

  draw(projection, viewport, robot, pose, draft, object, inset = null) {
    const gl = this.gl, loc = this.location;
    if (!inset && (this.canvas.width !== viewport[0] || this.canvas.height !== viewport[1])) {
      [this.canvas.width, this.canvas.height] = viewport;
    }
    const origin = inset ?? [0, 0];
    gl.viewport(...origin, ...viewport);
    if (inset) {
      gl.enable(gl.SCISSOR_TEST);
      gl.scissor(...origin, ...viewport);
      gl.clearColor(.055, .12, .12, .92);
    }
    this.clear();
    for (let i = 0; i < 3; i++) gl.uniform4fv(loc[["rowX", "rowY", "rowZ"][i]], projection[i]);
    gl.uniform2fv(loc.viewport, viewport);
    const mesh = (part, transform, alpha, color = part.color) => {
      gl.uniformMatrix4fv(loc.model, false, transform);
      gl.uniform3fv(loc.tint, color);
      gl.uniform1f(loc.alpha, alpha);
      for (const [i, key] of ["positions", "normals"].entries()) {
        gl.bindBuffer(gl.ARRAY_BUFFER, part[key]);
        gl.vertexAttribPointer(this.attributes[i], 3, gl.FLOAT, false, 0, 0);
      }
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, part.indices);
      gl.drawElements(gl.TRIANGLES, part.size, gl.UNSIGNED_SHORT, 0);
    };
    for (const part of this.parts) {
      const matrix = robot?.links?.[part.link];
      if (matrix) mesh(part, moveLink(matrix, pose, draft), 1);
    }
    if (this.object && object) {
      mesh(this.object, object.modelMatrix ?? objectTransform(object.center, object.q), object.alpha ?? .83, object.color);
      if (object.target) {
        mesh(this.object, objectTransform(object.target, object.q), .34, [.39, .96, .72]);
      }
    }
    if (this.dropMesh && this.dropPose) {
      mesh(this.dropMesh, objectTransform(this.dropPose.center, this.dropPose.q), 1);
    }
    if (inset) {
      gl.disable(gl.SCISSOR_TEST);
      gl.clearColor(0, 0, 0, 0);
    }
  }
}
