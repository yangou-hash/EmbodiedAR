export function homography(source, image) {
  const equations = source.flatMap(([u, v], index) => {
    const [x, y] = image[index];
    return [[u, v, 1, 0, 0, 0, -x * u, -x * v, x],
      [0, 0, 0, u, v, 1, -y * u, -y * v, y]];
  });
  for (let col = 0; col < 8; col++) {
    let pivot = col;
    for (let row = col + 1; row < 8; row++) {
      if (Math.abs(equations[row][col]) > Math.abs(equations[pivot][col])) pivot = row;
    }
    if (Math.abs(equations[pivot][col]) < 1e-9) throw new Error("标定点接近一条直线");
    [equations[col], equations[pivot]] = [equations[pivot], equations[col]];
    const factor = equations[col][col];
    equations[col] = equations[col].map(value => value / factor);
    equations.forEach((row, index) => {
      if (index !== col) {
        const coefficient = row[col];
        equations[index] = row.map((value, i) => value - coefficient * equations[col][i]);
      }
    });
  }
  return [...equations.map(row => row[8]), 1];
}

export function quadIsValid(points, minimumArea) {
  let area = 0;
  const turns = [];
  for (let i = 0; i < 4; i++) {
    const [ax, ay] = points[i];
    const [bx, by] = points[(i + 1) % 4];
    const [cx, cy] = points[(i + 2) % 4];
    turns.push((bx - ax) * (cy - by) - (by - ay) * (cx - bx));
    area += ax * by - ay * bx;
  }
  return Math.abs(area) / 2 >= minimumArea &&
    (turns.every(turn => turn > 0) || turns.every(turn => turn < 0));
}

export function tableCorners(width, length, [u, v] = [0, 0]) {
  return [[u - width / 2, v + length / 2], [u + width / 2, v + length / 2],
    [u + width / 2, v - length / 2], [u - width / 2, v - length / 2]];
}

export function apply(matrix, [u, v]) {
  const divisor = matrix[6] * u + matrix[7] * v + matrix[8];
  return [(matrix[0] * u + matrix[1] * v + matrix[2]) / divisor,
    (matrix[3] * u + matrix[4] * v + matrix[5]) / divisor];
}

export function invert([a, b, c, d, e, f, g, h, i]) {
  return [e * i - f * h, c * h - b * i, b * f - c * e,
    f * g - d * i, a * i - c * g, c * d - a * f,
    d * h - e * g, b * g - a * h, a * e - b * d];
}

export function screenFit(width, height, videoWidth, videoHeight) {
  const scale = Math.max(width / videoWidth, height / videoHeight);
  return {scale, x: (width - videoWidth * scale) / 2, y: (height - videoHeight * scale) / 2};
}
