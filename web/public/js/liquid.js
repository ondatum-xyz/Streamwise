// Water with a surface: particles carry it, a grid keeps it from being squeezed (FLIP), on the processor.
// Cells are 1 wide, seconds are real, y runs down. Solids are a distance field, sampled twice to a cell.
const FLUID = 1, AIR = 0, SOLID = 2, R = 0.3;

export class Liquid {
  constructor(w, h, { most = 6000, open = false, gravity = 130 } = {}) {
    Object.assign(this, { w, h, most, open, gravity, n: 0, flip: 0.93, g: [0, 1], spout: null, wheel: null, fingers: [], debt: 0 });
    const c = w * h;
    this.x = new Float32Array(most); this.y = new Float32Array(most); this.vx = new Float32Array(most); this.vy = new Float32Array(most);
    for (const k of ["u", "v", "uOld", "vOld", "uSum", "vSum", "dense"]) this[k] = new Float32Array(c);      // u on a cell's left face, v on its top
    this.kind = new Uint8Array(c); this.hard = new Uint8Array(c);
    this.sw = 2 * w + 1; this.sd = new Float32Array(this.sw * (2 * h + 1)).fill(1e3);
    this.bw = Math.ceil(w / (2 * R)) + 1; this.bh = Math.ceil(h / (2 * R)) + 1;
    this.first = new Int32Array(this.bw * this.bh + 1); this.order = new Int32Array(most);
    this.rest = 0;
  }

  setSolid(f) {
    for (let j = 0, n = 0; j <= 2 * this.h; j++) for (let i = 0; i < this.sw; i++, n++) this.sd[n] = f ? f(i / 2, j / 2) : 1e3;
    for (let j = 0, c = 0; j < this.h; j++) for (let i = 0; i < this.w; i++, c++) this.hard[c] = this.far(i + .5, j + .5) < 0 ? 1 : 0;
  }

  addSolid(f, x0, y0, x1, y1) {
    for (let j = Math.max(0, 2 * y0 | 0); j <= Math.min(2 * this.h, 2 * y1); j++) for (let i = Math.max(0, 2 * x0 | 0); i <= Math.min(2 * this.w, 2 * x1); i++) { const n = j * this.sw + i; this.sd[n] = Math.min(this.sd[n], f(i / 2, j / 2)); }
    for (let j = Math.max(0, y0 | 0); j < Math.min(this.h, y1); j++) for (let i = Math.max(0, x0 | 0); i < Math.min(this.w, x1); i++) if (this.far(i + .5, j + .5) < 0) this.hard[j * this.w + i] = 1;
  }

  far(x, y) {
    const a = Math.min(Math.max(x * 2, 0), this.sw - 1.001), b = Math.min(Math.max(y * 2, 0), 2 * this.h - .001), i = a | 0, j = b | 0, s = a - i, t = b - j, k = j * this.sw + i, d = this.sd;
    return (d[k] * (1 - s) + d[k + 1] * s) * (1 - t) + (d[k + this.sw] * (1 - s) + d[k + this.sw + 1] * s) * t;
  }

  add(x, y, vx = 0, vy = 0) {
    if (this.n >= this.most) return false;
    const n = this.n++;
    this.x[n] = x; this.y[n] = y; this.vx[n] = vx; this.vy[n] = vy;
    return true;
  }

  take(k) { const l = --this.n; for (const a of [this.x, this.y, this.vx, this.vy]) a[k] = a[l]; }

  // Fill a box, hexagonally packed, clear of the solids.
  pour(x0, y0, x1, y1) {
    const d = 2 * R, e = d * Math.sqrt(3) / 2;
    for (let y = y0 + R, row = 0; y < y1; y += e, row++) for (let x = x0 + R + (row & 1) * R; x < x1; x += d) if (this.far(x, y) > R && !this.add(x, y)) return;
  }

  // The level the packing is held to, from a full tank rather than from whatever the first frame holds.
  get full() { return 1 / (2 * Math.sqrt(3) * R * R); }

  step(dt, rounds = 24) {
    const speed = this.gravity * 1.8 * dt, subs = Math.min(3, Math.max(1, Math.ceil(speed / 1.6)));
    for (let s = 0; s < subs; s++) this.sub(dt / subs, rounds);
  }

  sub(dt, rounds) {
    const { x, y, vx, vy, w, h } = this, G = this.gravity * dt, gx = this.g[0] * G, gy = this.g[1] * G, cap = 0.9 / dt;
    if (this.spout) {
      const s = this.spout;
      this.debt += s.rate * dt;
      while (this.debt > 1) { this.debt--; this.add(s.x + (Math.random() - .5) * s.wide, 1 + Math.random() * .8, (Math.random() - .5) * 3, s.speed); }
    }
    for (let k = 0; k < this.n; k++) {
      let a = vx[k] + gx, b = vy[k] + gy;
      const q = Math.hypot(a, b);
      if (q > cap) { a *= cap / q; b *= cap / q; }
      vx[k] = a; vy[k] = b; x[k] += a * dt; y[k] += b * dt;
    }
    this.apart();
    this.walls(dt);
    this.toGrid();
    this.squeeze(rounds);
    this.toParticles();
    if (this.wheel) { const o = this.wheel; o.spin *= Math.exp(-o.drag * dt); o.spin = Math.max(-o.most, Math.min(o.most, o.spin)); o.angle += o.spin * dt; }
  }

  sort() {
    const { x, y, bw, bh, first, order, n } = this, k = 1 / (2 * R);
    first.fill(0);
    const at = (p) => Math.min(bh - 1, Math.max(0, y[p] * k | 0)) * bw + Math.min(bw - 1, Math.max(0, x[p] * k | 0));
    for (let p = 0; p < n; p++) first[at(p)]++;
    for (let c = 1; c < first.length; c++) first[c] += first[c - 1];
    for (let p = 0; p < n; p++) order[--first[at(p)]] = p;
  }

  apart() {                                            // push overlapping particles off each other
    this.sort();
    const { x, y, bw, bh, first, order, n } = this, k = 1 / (2 * R), d2 = 4 * R * R;
    for (let p = 0; p < n; p++) {
      const cx = x[p] * k | 0, cy = y[p] * k | 0;
      for (let j = Math.max(0, cy - 1); j <= Math.min(bh - 1, cy + 1); j++) for (let i = Math.max(0, cx - 1); i <= Math.min(bw - 1, cx + 1); i++)
        for (let c = j * bw + i, o = first[c]; o < first[c + 1]; o++) {
          const q = order[o];
          if (q <= p) continue;
          let ax = x[q] - x[p], ay = y[q] - y[p], r = ax * ax + ay * ay;
          if (r >= d2) continue;
          if (r < 1e-8) { ax = (Math.random() - .5) * .01; ay = .01; r = ax * ax + ay * ay; }
          r = Math.sqrt(r);
          const m = .5 * (2 * R - r) / r;
          x[p] -= ax * m; y[p] -= ay * m; x[q] += ax * m; y[q] += ay * m;
        }
    }
  }

  walls(dt) {
    const { x, y, vx, vy, w, h, open, wheel: o, fingers } = this, lo = R, r = w - R, b = h - R;
    for (let k = 0; k < this.n; k++) {
      for (const f of fingers) {
        const ax = x[k] - f.x, ay = y[k] - f.y, d = Math.hypot(ax, ay) || 1e-3;
        if (d < f.r) { x[k] += ax / d * (f.r - d) * .6; y[k] += ay / d * (f.r - d) * .6; vx[k] += (f.vx - vx[k]) * .5; vy[k] += (f.vy - vy[k]) * .5; }
      }
      const d = this.far(x[k], y[k]);
      if (d < R) {
        const e = .5, nx = this.far(x[k] + e, y[k]) - this.far(x[k] - e, y[k]), ny = this.far(x[k], y[k] + e) - this.far(x[k], y[k] - e), l = Math.hypot(nx, ny) || 1;
        const push = Math.min(R - d, 1.5); x[k] += nx / l * push; y[k] += ny / l * push;
        const into = (vx[k] * nx + vy[k] * ny) / l;
        if (into < 0) { vx[k] -= into * nx / l; vy[k] -= into * ny / l; }
      }
      if (o) this.paddle(k, o);
      if (open && y[k] > h + 1) { this.take(k--); continue; }
      if (x[k] < lo) { x[k] = lo; if (vx[k] < 0) vx[k] = 0; }
      if (x[k] > r) { x[k] = r; if (vx[k] > 0) vx[k] = 0; }
      if (y[k] < lo) { y[k] = lo; if (vy[k] < 0) vy[k] = 0; }
      if (!open && y[k] > b) { y[k] = b; if (vy[k] > 0) vy[k] = 0; }
    }
  }

  paddle(k, o) {                                       // a wheel the water turns: what a particle loses, the wheel gains
    const { x, y, vx, vy } = this, ax = x[k] - o.x, ay = y[k] - o.y, d = Math.hypot(ax, ay);
    if (d > o.r + R) return;
    let nx, ny, deep;
    if (d < o.hub + R) { nx = ax / (d || 1); ny = ay / (d || 1); deep = o.hub + R - d; }
    else {
      const turn = 2 * Math.PI / o.blades, a = Math.atan2(ay, ax) - o.angle, near = Math.round(a / turn) * turn + o.angle, c = Math.cos(near), s = Math.sin(near);
      const off = ay * c - ax * s, side = off < 0 ? -1 : 1;
      deep = o.thick + R - Math.abs(off);
      if (deep <= 0) return;
      nx = -s * side; ny = c * side;
    }
    x[k] += nx * deep; y[k] += ny * deep;
    const into = (vx[k] + o.spin * ay) * nx + (vy[k] - o.spin * ax) * ny;
    if (into >= 0) return;
    vx[k] -= into * nx; vy[k] -= into * ny;
    o.spin += into * (ax * ny - ay * nx) / o.inertia;
  }

  toGrid() {
    const { x, y, vx, vy, w, h, u, v, uSum, vSum, kind, hard, dense, n } = this;
    for (let c = 0; c < w * h; c++) kind[c] = hard[c] ? SOLID : AIR;
    u.fill(0); v.fill(0); uSum.fill(0); vSum.fill(0); dense.fill(0);
    const spread = (px, py, val, to, sum) => {
      const a = Math.min(Math.max(px, 0), w - 1.001), b = Math.min(Math.max(py, 0), h - 1.001), i = a | 0, j = b | 0, s = a - i, t = b - j, c = j * w + i;
      const q = (1 - s) * (1 - t), r = s * (1 - t), e = (1 - s) * t, f = s * t;
      to[c] += q * val; to[c + 1] += r * val; to[c + w] += e * val; to[c + w + 1] += f * val;
      if (sum) { sum[c] += q; sum[c + 1] += r; sum[c + w] += e; sum[c + w + 1] += f; }
    };
    for (let k = 0; k < n; k++) {
      const c = Math.min(h - 1, y[k] | 0) * w + Math.min(w - 1, x[k] | 0);
      if (kind[c] === AIR) kind[c] = FLUID;
      spread(x[k], y[k] - .5, vx[k], u, uSum); spread(x[k] - .5, y[k], vy[k], v, vSum); spread(x[k] - .5, y[k] - .5, 1, dense, null);
    }
    for (let c = 0; c < w * h; c++) { if (uSum[c] > 0) u[c] /= uSum[c]; if (vSum[c] > 0) v[c] /= vSum[c]; }
    for (let j = 0, c = 0; j < h; j++) for (let i = 0; i < w; i++, c++) {
      if (i === 0 || hard[c] || hard[c - 1]) u[c] = 0;
      if (j === 0 || hard[c] || hard[c - w]) v[c] = 0;
    }
    this.uOld.set(u); this.vOld.set(v);
  }

  squeeze(rounds) {                                    // as much out of each full cell as in, over-relaxed
    const { w, h, u, v, kind, hard, dense, open, full } = this, cells = this.cells ??= new Int32Array(w * h);
    let m = 0;
    for (let c = 0; c < w * h; c++) if (kind[c] === FLUID) cells[m++] = c;
    for (let r = 0; r < rounds; r++) for (let q = 0; q < m; q++) {
      const c = cells[q], i = c % w, top = c < w, low = c >= w * (h - 1);
      const sl = i > 0 && !hard[c - 1] ? 1 : 0, sr = i < w - 1 && !hard[c + 1] ? 1 : 0, st = !top && !hard[c - w] ? 1 : 0, sb = low ? (open ? 1 : 0) : hard[c + w] ? 0 : 1;
      const s = sl + sr + st + sb;
      if (!s) continue;
      const ur = i < w - 1 ? u[c + 1] : 0, vb = low ? (open ? this.out(c) : 0) : v[c + w];
      let div = ur - u[c] + vb - v[c];
      const over = dense[c] - full;
      if (over > 0) div -= over * 1.2;
      const p = -div / s * 1.85;
      u[c] -= sl * p; v[c] -= st * p;
      if (sr) u[c + 1] += p;
      if (sb && !low) v[c + w] += p;
    }
  }

  out(c) { return this.v[c]; }                         // the open floor: water leaves as fast as it came

  toParticles() {
    const { x, y, vx, vy, w, h, u, v, uOld, vOld, uSum, vSum, flip, n } = this;
    const pull = (px, py, now, old, sum, was) => {
      const a = Math.min(Math.max(px, 0), w - 1.001), b = Math.min(Math.max(py, 0), h - 1.001), i = a | 0, j = b | 0, s = a - i, t = b - j, c = j * w + i;
      const q = sum[c] > 0 ? (1 - s) * (1 - t) : 0, r = sum[c + 1] > 0 ? s * (1 - t) : 0, e = sum[c + w] > 0 ? (1 - s) * t : 0, f = sum[c + w + 1] > 0 ? s * t : 0, all = q + r + e + f;
      if (all <= 0) return was;
      const pic = (q * now[c] + r * now[c + 1] + e * now[c + w] + f * now[c + w + 1]) / all;
      const old_ = (q * old[c] + r * old[c + 1] + e * old[c + w] + f * old[c + w + 1]) / all;
      return pic * (1 - flip) + (was + pic - old_) * flip;
    };
    for (let k = 0; k < n; k++) { vx[k] = pull(x[k], y[k] - .5, u, uOld, uSum, vx[k]); vy[k] = pull(x[k] - .5, y[k], v, vOld, vSum, vy[k]); }
  }
}
