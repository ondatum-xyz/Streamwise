// Shapes as signed distances, in cells: above zero outside, below zero inside. y runs down the screen.

export const circle = (cx, cy, r) => (x, y) => Math.hypot(x - cx, y - cy) - r;

export const capsule = (ax, ay, bx, by, r) => {
  const dx = bx - ax, dy = by - ay, l2 = dx * dx + dy * dy || 1e-9;
  return (x, y) => {
    const t = Math.min(1, Math.max(0, ((x - ax) * dx + (y - ay) * dy) / l2));
    return Math.hypot(x - ax - t * dx, y - ay - t * dy) - r;
  };
};

export const union = (...fs) => (x, y) => {
  let d = 1e3;
  for (const f of fs) d = Math.min(d, f(x, y));
  return d;
};

// A NACA 00xx wing of chord c about its quarter chord, nose into the flow. `down`: the flow runs down the screen.
// Gap to the surface straight across the chord, scaled by the slope: near enough to a distance close to the wall.
export const wing = (cx, cy, c, angle, thick = 0.15, down = false) => {
  const ca = Math.cos(angle), sa = Math.sin(angle);
  return (x, y) => {
    let px = x - cx, py = y - cy;
    if (down) [px, py] = [py, -px];
    const u = (px * ca + py * sa) / c + 0.25, v = (py * ca - px * sa) / c;
    const t = Math.min(1, Math.max(0, u)), q = Math.sqrt(t);
    const half = 5 * thick * (0.2969 * q + t * (-0.126 + t * (-0.3516 + t * (0.2843 - 0.1036 * t))));
    const slope = 5 * thick * (0.14845 / Math.max(q, 0.08) - 0.126 + t * (-0.7032 + t * (0.8529 - 0.4144 * t)));
    const side = (Math.abs(v) - half) / Math.hypot(1, slope);
    const off = u - t;
    return c * (off === 0 ? side : Math.hypot(off, Math.max(side, 0))) - 0.35;      // the tail kept thicker than a cell
  };
};

// The cut z = 0 through a gyroid wall: sheets that wave across the flow's way, as in docs/gyroid.png.
export const gyroid = (x0, y0, period, level, from, to, down = false) => {
  const k = 2 * Math.PI / period;
  return (x, y) => {
    let a = x, b = y;
    if (down) [a, b] = [y, x];
    const X = (a - x0) * k, Y = (b - y0) * k;
    const g = Math.sin(X) * Math.cos(Y) + Math.sin(Y);
    const gx = Math.cos(X) * Math.cos(Y), gy = Math.cos(Y) - Math.sin(X) * Math.sin(Y);
    const wall = (Math.abs(g) - level) / (k * Math.max(Math.hypot(gx, gy), 0.35));
    return Math.max(wall, from - a, a - to);
  };
};
