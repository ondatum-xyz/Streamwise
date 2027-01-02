// The scenes. Each says what it is, what its one slider does, and builds itself for a screen of any shape.
import { Field } from "./field.js";
import { Liquid } from "./liquid.js";
import { Surface } from "./surface.js";
import { capsule, circle, gyroid, union, wing } from "./shapes.js";

const RATE = 1000;                                     // solver steps to a second, when the device keeps up
const INKS = [[1, 0, 0], [0, 1, 0], [0, 0, 1], [.7, .5, 0]];
const near = (v, lo, hi) => Math.min(hi, Math.max(lo, v));

// Flow that fills the picture.
class FieldRun {
  constructor(ctx, { closed = false, short = 1 } = {}) {
    const [pw, ph] = ctx.pixels, n = Math.round((ctx.small ? 160 : 192) * short), k = n / Math.min(pw, ph);
    const w = Math.round(pw * k), h = Math.round(ph * k);
    this.ctx = ctx; this.w = w; this.h = h; this.s = n; this.long = Math.max(w, h); this.down = h > w;
    this.f = new Field(ctx.g, w, h, { way: closed ? 0 : this.down ? 2 : 1 });
    this.held = null; this.shape = null; this.trace = []; this.drag = this.lift = null; this.nextInk = 0; this.inkOf = new Map();
    this.warm = !closed;
  }

  // Along the flow and across it, to x and y.
  at(along, across) { return this.down ? [across, along] : [along, across]; }

  ready(rest) { this.f.setRest(rest); this.f.setBody(this.shape?.()); }

  wall(ax, ay, bx, by) {
    const r = this.s * .016, p = r + 10; [ax, bx] = [ax * this.w, bx * this.w]; [ay, by] = [ay * this.h, by * this.h];
    this.f.addRest(capsule(ax, ay, bx, by, r), Math.min(ax, bx) - p, Math.min(ay, by) - p, Math.max(ax, bx) + p, Math.max(ay, by) + p);
    this.redraw = true;
  }

  frame(dt, fingers) {
    const { f, w, h } = this, steps = Math.max(2, Math.round(RATE * dt * this.ctx.quality));
    f.touch.fill(0); f.drag.fill(0); f.dye.fill(0);
    this.move?.(steps, dt, fingers);
    fingers.slice(0, 3).forEach((p, i) => {
      if (p === this.held) return;
      const vx = near(p.vx * w * dt / steps, -.15, .15), vy = near(p.vy * h * dt / steps, -.15, .15);
      f.touch.set([p.x * w, p.y * h, this.s * .07, Math.min(1, Math.hypot(vx, vy) * 60)], i * 4); f.drag.set([vx, vy, 0, 0], i * 4);
      if (this.inks) { if (!this.inkOf.has(p.id)) this.inkOf.set(p.id, INKS[this.nextInk++ % INKS.length]); f.dye.set([...this.inkOf.get(p.id), .5], i * 4); }
    });
    if (this.redraw) { f.setBody(this.shape?.()); this.redraw = false; }
    f.run(steps); f.carry(steps);
    if (this.size) this.weigh();
  }

  weigh() {
    const a = this.f.weigh();
    if (!a) return;
    const q = .5 * this.f.speed ** 2 * this.size, [along, across] = this.down ? [a.y, a.x] : [a.x, a.y];
    const d = along / q, l = (this.down ? 1 : -1) * across / q;
    const pass = this.size / this.f.speed;               // steps for the stream to pass the body once
    if (!isFinite(d) || a.at < 4 * pass) return;         // the jolt at the start says nothing
    this.trace.push([a.at, l, d]); if (this.trace.length > 600) this.trace.shift();
    const k = this.drag === null ? 1 : 1 - Math.exp((this.seen - a.at) / (3 * pass)); this.seen = a.at; this.drag = (this.drag ?? d) + (d - (this.drag ?? d)) * k; this.lift = (this.lift ?? l) + (l - (this.lift ?? l)) * k;
  }

  // How often it sheds: times between the lift crossing its mean on the way up, counted from full swings once they come evenly.
  shedding() {
    const t = this.trace.slice(-400);
    if (t.length < 60) return null;
    const mean = t.reduce((a, b) => a + b[1], 0) / t.length, swing = Math.sqrt(t.reduce((a, b) => a + (b[1] - mean) ** 2, 0) / t.length), up = [];
    if (swing < .03) return null;
    for (let i = 1, low = false, at = 0; i < t.length; i++) {
      const [a, b] = [t[i - 1], t[i]];
      if (b[1] < mean - .7 * swing) { low = true; at = 0; }
      if (low && !at && b[1] >= mean) at = a[0] + (b[0] - a[0]) * (mean - a[1]) / (b[1] - a[1] || 1);
      if (at && b[1] > mean + .7 * swing) { up.push(at); low = false; at = 0; }
    }
    const last = up.slice(-5), gaps = last.slice(1).map((a, i) => a - last[i]);
    return gaps.length < 2 || Math.max(...gaps) > 1.4 * Math.min(...gaps) ? null : gaps.length / (last.at(-1) - last[0]) * this.size / this.f.speed;
  }

  clear() { this.ready(this.rest); }
  show(view) { this.f.view = view; this.f.show(); }
  end() { this.f.end(); }
}

class Wake extends FieldRun {
  constructor(ctx, v) {
    super(ctx);
    this.size = this.s * .14;
    const [x, y] = this.at(this.long * .26, this.s * .502);
    Object.assign(this.f.body, { x, y }); this.to = [x, y];
    this.shape = () => circle(this.f.body.x, this.f.body.y, this.size / 2);
    this.set(v); this.ready();
  }
  set(v) { this.re = v; this.f.nu = this.f.speed * this.size / v; this.trace = []; }
  grab(p) { if (Math.hypot(p.x * this.w - this.f.body.x, p.y * this.h - this.f.body.y) < Math.max(this.size, this.s * .12)) this.held = p; }
  drop(p) { if (p === this.held) this.held = null; }
  move(steps) {
    const o = this.f.body, r = this.size / 2 + 3;
    if (this.held) this.to = [near(this.held.x * this.w, r, this.w - r), near(this.held.y * this.h, r, this.h - r)];
    let dx = (this.to[0] - o.x) * .3, dy = (this.to[1] - o.y) * .3;
    const l = Math.hypot(dx, dy), most = .12 * steps;
    if (l > most) { dx *= most / l; dy *= most / l; }
    if (l < .02) { o.vx = o.vy = 0; return; }
    o.x += dx; o.y += dy; o.vx = dx / steps; o.vy = dy / steps; this.redraw = true;
  }
  read() {
    const s = this.shedding();
    return [["Drag coefficient", this.drag === null ? "settling" : this.drag.toFixed(2)], ["Strouhal number", s ? s.toFixed(3) : "settling"]];
  }
}

class Wing extends FieldRun {
  constructor(ctx, v) {
    super(ctx);
    this.size = this.s * .44; this.a = this.to = v * Math.PI / 180;
    [this.f.body.x, this.f.body.y] = this.at(this.long * .3, this.s * .5);
    this.f.nu = this.f.speed * this.size / 1500;
    this.shape = () => wing(this.f.body.x, this.f.body.y, this.size, this.a, .14, this.down);
    this.ready();
  }
  set(v) { this.to = v * Math.PI / 180; }
  grab(p) { if (Math.hypot(p.x * this.w - this.f.body.x, p.y * this.h - this.f.body.y) < this.size * .8) this.held = p; }
  drop(p) { if (p === this.held) this.held = null; }
  move(steps, dt) {
    const o = this.f.body;
    if (this.held) {
      const x = this.held.x * this.w - o.x, y = this.held.y * this.h - o.y, across = this.down ? -x : y, along = this.down ? y : x;
      if (Math.hypot(x, y) > this.size * .1) { let a = Math.atan2(across, along); if (Math.abs(a) > Math.PI / 2) a -= Math.sign(a) * Math.PI; this.to = near(a, -.6, .6); }
    } else if (this.ctx.tilt.live) this.to = near(this.ctx.tilt.down[0] * 1.1, -.6, .6);
    const d = near((this.to - this.a) * .2, -.0006 * steps, .0006 * steps);
    if (Math.abs(d) < 2e-4) { o.spin = 0; return; }
    this.a += d; o.spin = d / steps; this.redraw = true;
    this.ctx.knob(Math.round(this.a * 180 / Math.PI));
  }
  read() { return [["Lift coefficient", this.lift === null ? "settling" : this.lift.toFixed(2)], ["Drag coefficient", this.drag === null ? "settling" : this.drag.toFixed(2)]]; }
}

class Gyroid extends FieldRun {
  constructor(ctx, v) {
    super(ctx, { short: 1.1 });
    const period = this.s / 2;
    this.gap = period / 2 * .68;
    this.f.speed = .06; this.f.top = 3; this.f.press = 3.5;
    const from = this.long * .17;
    this.rest = gyroid(from, 0, period, .42, from, from + period * Math.max(1, Math.round(this.long * .62 / period)), this.down);
    this.set(v); this.f.start(); this.ready(this.rest);
  }
  set(v) { this.re = v; this.f.nu = this.f.speed * this.gap / v; }
  read() { return []; }
}

class Ink extends FieldRun {
  constructor(ctx, v) {
    super(ctx, { closed: true });
    const { w, h, s } = this, c = (x, y, r) => circle(w / 2 + x * s, h / 2 + y * s, r * s);
    this.inks = true; this.f.nu = .004; this.f.fade = 1;
    this.rest = union(c(0, -.16, .085), c(-.27, .12, .06), c(.25, .17, .075), ...(this.down ? [c(-.08, .47, .07), c(.27, -.5, .05)] : [c(-.62, -.1, .07), c(.64, -.12, .06)]));
    this.set(v); this.ready(this.rest); this.t = 0;
  }
  set(v) { this.heavy = v; }
  move(steps, dt) {
    const f = this.f, [x, y] = this.ctx.tilt.down, l = Math.hypot(x, y) || 1;
    this.t += dt;
    f.weight = [x * 7e-5 * this.heavy, y * 7e-5 * this.heavy, 1]; f.fade = Math.exp(-dt / 7);
    for (let i = 0; i < 2; i++) {                       // two inks come in from whichever side is up
      const off = (i ? 1 : -1) * .13 + .05 * Math.sin(this.t * (.7 + i * .23) + i * 2), ux = x / l, uy = y / l;
      const reach = Math.min((this.w / 2 - 8) / Math.max(Math.abs(ux), 1e-3), (this.h / 2 - 8) / Math.max(Math.abs(uy), 1e-3));
      f.touch.set([near(this.w / 2 - ux * reach - uy * off * this.s, 6, this.w - 6), near(this.h / 2 - uy * reach + ux * off * this.s, 6, this.h - 6), this.s * .05, 0], 12 + i * 4);
      f.dye.set([...INKS[i], .35], 12 + i * 4);
    }
  }
  read() { return []; }
}

// Water with a surface.
class WaterRun {
  constructor(ctx, { open = false } = {}) {
    const [pw, ph] = ctx.pixels, s = this.s = ctx.small ? 50 : 60, k = s / Math.min(pw, ph);
    this.ctx = ctx; this.w = Math.round(pw * k); this.h = Math.round(ph * k);
    this.l = new Liquid(this.w, this.h, { most: ctx.small ? 7000 : 11000, open, gravity: 1.25 * Math.max(this.h, s * 1.3) });
    this.surface = new Surface(ctx.g, this.l); this.slow = 0;
  }
  ready(rest) { this.rest = rest; this.l.setSolid(rest); this.surface.setSolid(rest); }
  wall(ax, ay, bx, by) {
    const r = this.s * .016, p = r + 3; [ax, bx] = [ax * this.w, bx * this.w]; [ay, by] = [ay * this.h, by * this.h];
    const a = [capsule(ax, ay, bx, by, r), Math.min(ax, bx) - p, Math.min(ay, by) - p, Math.max(ax, bx) + p, Math.max(ay, by) + p];
    this.l.addSolid(...a); this.surface.addSolid(...a);
  }
  clear() { this.ready(this.rest); }
  frame(dt, fingers) {
    const { l, w, h } = this;
    l.g = this.ctx.tilt.down;
    l.fingers = fingers.map((p) => ({ x: p.x * w, y: p.y * h, vx: near(p.vx * w, -150, 150), vy: near(p.vy * h, -150, 150), r: this.s * .085 }));
    l.step(Math.min(dt, 1 / 40), this.ctx.quality < .7 ? 16 : 26);
    if (l.wheel) this.slow += (l.wheel.spin - this.slow) * Math.min(1, dt * 2);
  }
  show() { this.surface.show(Math.sqrt(2 * this.l.gravity * this.h) * (this.l.open ? .62 : .34)); }
  end() { this.surface.end(); }
}

class Falls extends WaterRun {
  constructor(ctx, v) {
    super(ctx, { open: true });
    const { w, h, s, l } = this, c = w / 2, parts = [], r = s * .032, tall = h > w;
    const rows = tall ? [.17, .25, .33] : [.2, .33];
    rows.forEach((y, j) => { for (let i = -3; i <= 3; i++) { const x = c + (i + (j & 1 ? .5 : 0)) * s * .15; if (Math.abs(x - c) < s * .42) parts.push(circle(x, y * h, r)); } });
    const wy = tall ? .55 : .62, wr = s * (tall ? .21 : .19);
    parts.push(capsule(c - s * .5, h * (tall ? .76 : .84), c - s * .14, h * (tall ? .84 : .94), s * .016), capsule(c + s * .5, h * (tall ? .78 : .84), c + s * .22, h * (tall ? .84 : .94), s * .016));
    if (tall) parts.push(circle(c + s * .03, h * .93, s * .05));
    l.wheel = { x: c + s * .1, y: h * wy, r: wr, hub: s * .035, thick: .55, blades: 7, angle: .2, spin: 0, drag: .25, inertia: 9000 * (s / 50) ** 2, most: 9 };
    l.spout = { x: c, wide: s * .2, speed: 22, rate: 0 };
    this.set(v); this.ready(union(...parts));
  }
  set(v) { this.l.spout.rate = v * 9 * (this.s / 50) ** 2; }
  read() { return [["Wheel", `${Math.abs(this.slow * 30 / Math.PI).toFixed(0)} rpm`]]; }
}

class Slosh extends WaterRun {
  constructor(ctx, v) { super(ctx); this.ready(null); this.set(v); }
  set(v) {
    const { l, w, h } = this, a = v / 100;
    l.n = 0;
    if (h > w) l.pour(0, h * (1 - a), w, h); else l.pour(0, h * Math.max(.08, 1 - 1.9 * a), w * Math.min(1, Math.max(.52, a * 1.09)), h);      // wide screens start with a dam breaking
  }
  read() { return []; }
}

const FLOW_VIEWS = [["Smoke", 0], ["Speed", 1], ["Spin", 2], ["Pressure", 3]];

export const SCENES = [
  { id: "falls", name: "Falls", make: Falls, tilts: true, legend: ["slow", "fast"], knob: { name: "Flow", min: 20, max: 160, value: 90, unit: " %" },
    hint: { tilt: "Tilt your phone to steer the water.", touch: "Push the water with a finger. Drag the dial to change which way is down." } },
  { id: "slosh", name: "Slosh", make: Slosh, tilts: true, legend: ["slow", "fast"], knob: { name: "Fill", min: 15, max: 55, value: 38, unit: " %" },
    hint: { tilt: "Your phone is the tank. Tilt it, or give it a shake.", touch: "Push the water, or drag the dial to tip the tank." } },
  { id: "ink", name: "Ink", make: Ink, tilts: true, knob: { name: "Weight", min: 20, max: 250, value: 100, unit: " %", to: (v) => v / 100 },
    hint: { tilt: "Heavy ink sinks through still water. Tilt to choose where it falls, touch to add more.", touch: "Heavy ink sinks through still water. Touch to add more, or drag the dial." } },
  { id: "wake", name: "Wake", make: Wake, views: FLOW_VIEWS, view: 1, knob: { name: "Reynolds number", min: 30, max: 1000, value: 200, log: true },
    hint: { touch: "Drag the cylinder. Below a Reynolds number of about 50 the wake holds steady." } },
  { id: "wing", name: "Wing", make: Wing, views: FLOW_VIEWS, view: 0, knob: { name: "Angle", min: -34, max: 34, value: 9, unit: "°" }, tiltsBody: true,
    hint: { tilt: "Tilt to pitch the wing. Too steep and the flow breaks away.", touch: "Drag round the wing to pitch it. Too steep and the flow breaks away." } },
  { id: "gyroid", name: "Gyroid", make: Gyroid, views: FLOW_VIEWS, view: 1, top: 3, knob: { name: "Reynolds number", min: 10, max: 600, value: 200, log: true },
    hint: { touch: "A slice through a gyroid lattice, the kind printed into heat exchangers." } },
];
