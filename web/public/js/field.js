// Flow past walls in 2D on the GPU: a lattice Boltzmann solver, for flows that fill the picture.
//
// Nine directions to a cell. Only the moments are kept (pressure, velocity, stress) and the nine parts are put back together from them
// each step, which both steadies it at low viscosity and needs two textures in place of three. Walls are cut where the distance field
// crosses zero between two cells (Bouzidi's rule), not at the nearest cell edge, so a cylinder is round. A small Smagorinsky
// viscosity holds it together when the cells are too coarse for the flow. Velocity is in cells a step.
import { HEAD, RAMP } from "./gl.js";

const COMMON = HEAD + `
uniform sampler2D A, B, walls;                 // A: pressure, velocity. B: stress after collision. walls: distance, whether it is the body that moves
uniform vec2 size; uniform vec4 bodyAt, bodyMove;   // centre; velocity and turn rate
const ivec2 C[9] = ivec2[9](ivec2(0), ivec2(1,0), ivec2(0,1), ivec2(-1,0), ivec2(0,-1), ivec2(1,1), ivec2(-1,1), ivec2(-1,-1), ivec2(1,-1));
const float W[9] = float[9](4./9., 1./9., 1./9., 1./9., 1./9., 1./36., 1./36., 1./36., 1./36.);
float part(int i, vec3 m, vec3 s) {
  vec2 c = vec2(C[i]); float cu = dot(c, m.yz);
  return W[i] * (m.x + 3. * cu + 4.5 * cu * cu - 1.5 * dot(m.yz, m.yz) + 4.5 * (c.x * c.x * s.x + 2. * c.x * c.y * s.y + c.y * c.y * s.z - (s.x + s.z) / 3.));
}
bool outside(ivec2 p) { return any(lessThan(p, ivec2(0))) || any(greaterThanEqual(p, ivec2(size))); }
vec2 wallSpeed(ivec2 p) { vec2 r = vec2(p) + .5 - bodyAt.xy; return texelFetch(walls, p, 0).g * (bodyMove.xy + bodyMove.z * vec2(-r.y, r.x)); }
// What comes back along C[i] from a wall one cell behind: mine, going in, is given too.
float back(int i, ivec2 p, ivec2 n, vec3 m, vec3 s, float d) {
  float into = part(i, vec3(m.x, -m.yz), s);        // the opposite direction: same form with the velocity turned
  if (outside(n)) return into;
  float q = clamp(d / max(d - texelFetch(walls, n, 0).r, 1e-6), .02, 1.);
  float push = 6. * W[i] * dot(vec2(C[i]), wallSpeed(n));
  ivec2 o = p + C[i];
  if (q < .5) {
    if (outside(o) || texelFetch(walls, o, 0).r < 0.) return into + push;
    vec4 mo = texelFetch(A, o, 0);
    return 2. * q * into + (1. - 2. * q) * part(i, vec3(mo.x, -mo.yz), texelFetch(B, o, 0).xyz) + push;
  }
  return (into + (2. * q - 1.) * part(i, m, s) + push) / (2. * q);
}`;

const STEP = COMMON + `
uniform sampler2D ink; uniform int way; uniform float speed, tau, eddy; uniform vec3 weight; uniform vec4 touch[5], drag[5];
uniform float seed; uniform bool half16;
layout(location = 0) out vec4 a; layout(location = 1) out vec4 b;
float rnd(vec2 p) { vec3 q = fract(vec3(p.xyx) * .1031); q += dot(q, q.yzx + 33.33); return fract((q.x + q.y) * q.z); }
// To 16 bits by chance, up or down as the remainder has it. Cut off instead, each step would lose a little speed, and a wake its swing.
vec3 keep(vec3 v, float k) {
  if (!half16) return v;
  vec3 unit = exp2(max(floor(log2(max(abs(v), 1e-9))), vec3(-14.)) - 10.);
  return floor(v / unit + fract(rnd(gl_FragCoord.xy + seed) + vec3(0., .382, .764) + k)) * unit;
}
void main() {
  ivec2 p = ivec2(gl_FragCoord.xy), last = ivec2(size) - 1;
  float d = texelFetch(walls, p, 0).r;
  vec3 m = texelFetch(A, p, 0).xyz, s = texelFetch(B, p, 0).xyz;
  b = vec4(0);
  if (d < 0.) { a = vec4(0, wallSpeed(p), 0); return; }
  if (way > 0) {                                     // 1: left to right, 2: top to bottom
    ivec2 f = way == 1 ? ivec2(1, 0) : ivec2(0, 1), g = ivec2(1) - f;
    int l = p.x * f.x + p.y * f.y, e = last.x * f.x + last.y * f.y, t = p.x * g.x + p.y * g.y, te = last.x * g.x + last.y * g.y;
    if (l == 0) { a = vec4(texelFetch(A, p + f, 0).x, vec2(f) * speed, 0); return; }
    if (l == e) { vec4 n = texelFetch(A, p - f, 0); a = vec4(0, n.yz, 0); b = texelFetch(B, p - f, 0); return; }
    if (t == 0 || t == te) { ivec2 q = p + (t == 0 ? g : -g); a = texelFetch(A, q, 0); a.yz *= vec2(f); return; }      // slip
  }
  float r = 0.; vec2 u = vec2(0); vec3 P = vec3(0);
  bool open = d > 2. && all(greaterThan(p, ivec2(0))) && all(lessThan(p, last));       // no wall within reach: most cells
  for (int i = 0; i < 9; i++) {
    ivec2 n = p - C[i]; float h;
    if (!open && i > 0 && (outside(n) || texelFetch(walls, n, 0).r < 0.)) h = back(i, p, n, m, s, d);
    else h = part(i, texelFetch(A, n, 0).xyz, texelFetch(B, n, 0).xyz);
    vec2 c = vec2(C[i]);
    r += h; u += h * c; P += h * vec3(c.x * c.x, c.x * c.y, c.y * c.y);
  }
  P -= vec3(r / 3. + u.x * u.x, u.x * u.y, r / 3. + u.y * u.y);
  float pp = sqrt(P.x * P.x + 2. * P.y * P.y + P.z * P.z);
  float t = .5 * (tau + sqrt(tau * tau + 25.456 * eddy * pp));     // Smagorinsky
  vec2 x = vec2(p) + .5;
  if (weight.z > 0.) { vec3 k = textureLod(ink, x / size, 0.).rgb; u += weight.xy * min(k.r + k.g + k.b, 2.); }
  for (int i = 0; i < 5; i++) if (touch[i].z > 0.) {
    vec2 o = (x - touch[i].xy) / touch[i].z;
    u += (drag[i].xy - u) * .06 * exp(-dot(o, o)) * touch[i].w;
  }
  float v = length(u); if (v > .22) u *= .22 / v;
  a = vec4(keep(vec3(r, u), 0.), 0); b = vec4(keep(P * (1. - 1. / t), .19), 0);
}`;

// The push on the walls: what goes in and what comes back, cell by cell, to be added up.
const PUSH = COMMON + `
out vec4 o;
void main() {
  ivec2 p = ivec2(gl_FragCoord.xy); o = vec4(0);
  float d = texelFetch(walls, p, 0).r; if (d < 0.) return;
  vec3 m = texelFetch(A, p, 0).xyz, s = texelFetch(B, p, 0).xyz;
  for (int i = 1; i < 9; i++) {
    ivec2 n = p - C[i];
    if (outside(n)) continue;
    vec2 w = texelFetch(walls, n, 0).rg;
    if (w.r < 0. && w.g > .5) o.xy -= vec2(C[i]) * (part(i, vec3(m.x, -m.yz), s) + back(i, p, n, m, s, d));
  }
}`;
const ADD = HEAD + `
uniform sampler2D t; out vec4 o;
void main() { ivec2 p = ivec2(gl_FragCoord.xy) * 8, e = textureSize(t, 0); o = vec4(0);
  for (int j = 0; j < 8; j++) for (int i = 0; i < 8; i++) { ivec2 q = p + ivec2(i, j); if (q.x < e.x && q.y < e.y) o += texelFetch(t, q, 0); } }`;

const READ = `
uniform sampler2D A, walls; uniform vec2 size;
vec3 flow(vec2 x) {                                  // smooth between cells, by hand: 32-bit textures do not filter everywhere
  x = clamp(x - .5, vec2(0), size - 1.001); ivec2 i = ivec2(x); vec2 f = x - vec2(i); ivec2 e = ivec2(1, 0);
  return mix(mix(texelFetch(A, i, 0).xyz, texelFetch(A, i + e.xy, 0).xyz, f.x), mix(texelFetch(A, i + e.yx, 0).xyz, texelFetch(A, i + e.xx, 0).xyz, f.x), f.y);
}`;

const CARRY = HEAD + READ + `
uniform sampler2D ink; uniform float steps, fade, rake; uniform int way; uniform vec2 inkSize; uniform vec4 touch[5], dye[5];
out vec4 o;
vec4 sharp(vec2 p) {                                 // Catmull-Rom: keeps the strands thin, held to the texels around it
  p -= .5; vec2 i = floor(p), f = p - i;
  vec2 a = f * (-.5 + f * (1. - .5 * f)), b = 1. + f * f * (-2.5 + 1.5 * f), c = f * (.5 + f * (2. - 1.5 * f)), d = f * f * (-.5 + .5 * f);
  vec4 s = vec4(0), lo = vec4(1e3), hi = vec4(-1e3); ivec2 e = ivec2(inkSize) - 1;
  for (int y = -1; y < 3; y++) for (int x = -1; x < 3; x++) {
    vec4 v = texelFetch(ink, clamp(ivec2(i) + ivec2(x, y), ivec2(0), e), 0);
    vec4 wx = vec4(a.x, b.x, c.x, d.x), wy = vec4(a.y, b.y, c.y, d.y);
    s += v * wx[x + 1] * wy[y + 1];
    if (x >= 0 && x < 2 && y >= 0 && y < 2) { lo = min(lo, v); hi = max(hi, v); }
  }
  return clamp(s, lo, hi);
}
void main() {
  vec2 k = size / inkSize, x = gl_FragCoord.xy * k;
  vec2 mid = x - .5 * steps * flow(x).yz;
  vec2 from = x - steps * flow(mid).yz;
  o = sharp(from / k) * fade;
  if (way > 0) {
    float l = way == 1 ? x.x : x.y, t = way == 1 ? x.y : x.x;
    if (l < 3.) { float n = t / rake, f = abs(fract(n) - .5); o = smoothstep(.2, .1, f) * (mod(floor(n), 2.) < 1. ? vec4(1, 0, 0, 0) : vec4(0, 1, 0, 0)); }
  }
  for (int i = 0; i < 5; i++) if (dye[i].w > 0.) { vec2 q = (x - touch[i].xy) / (touch[i].z * .55); o.rgb = mix(o.rgb, dye[i].rgb, exp(-dot(q, q) * 2.) * dye[i].w); }
  if (texelFetch(walls, ivec2(x), 0).r < -1.) o = vec4(0);
}`;

// Specks that ride the flow. A position is a whole number of cells and the rest, so that 16 bits hold it.
const SPECK = HEAD + READ + `
uniform sampler2D specks; uniform float steps, seed; uniform int way; out vec4 o;
float rnd(vec2 p) { vec3 q = fract(vec3(p.xyx) * .1031); q += dot(q, q.yzx + 33.33); return fract((q.x + q.y) * q.z); }
void main() {
  vec4 s = texelFetch(specks, ivec2(gl_FragCoord.xy), 0); vec2 x = s.xy + s.zw;
  vec2 v = flow(x).yz; v = flow(x + .5 * steps * v).yz; x += steps * v;
  float life = rnd(gl_FragCoord.xy + seed);
  if (life < .006 || any(lessThan(x, vec2(1))) || any(greaterThan(x, size - 1.)) || texelFetch(walls, ivec2(x), 0).r < 0.)
    x = vec2(rnd(gl_FragCoord.yx + seed * 1.7), rnd(gl_FragCoord.xy * 1.3 + seed * 2.9)) * size;
  o = vec4(floor(x), fract(x));
}`;
const SPECK_V = `#version 300 es
precision highp float; precision highp sampler2D;
uniform sampler2D was, specks; uniform vec2 size; out float on;
void main() {
  int w = textureSize(specks, 0).x, k = gl_VertexID / 2; ivec2 t = ivec2(k % w, k / w);
  vec4 a = texelFetch(was, t, 0), b = texelFetch(specks, t, 0); vec2 p = a.xy + a.zw, q = b.xy + b.zw;
  on = distance(p, q) < 12. ? 1. : 0.;
  gl_Position = vec4((gl_VertexID % 2 == 0 ? p : q) / size * 2. - 1., 0, 1);
}`;
const SPECK_F = `#version 300 es
precision highp float; in float on; out vec4 o; void main() { if (on < .99) discard; o = vec4(1); }`;
const FADE = HEAD + `uniform sampler2D t; out vec4 o; void main() { o = max(texelFetch(t, ivec2(gl_FragCoord.xy), 0) * .93 - .006, 0.); }`;

const SHOW = HEAD + READ + RAMP + `
uniform sampler2D ink, shape, trail; uniform int view; uniform float speed, cell; out vec4 o;
void main() {
  vec2 q = vec2(uv.x, 1. - uv.y), x = q * size;
  vec3 m = flow(x), c = GROUND;
  float d = textureLod(shape, q, 0.).r;
  if (view == 0) {
    vec3 k = textureLod(ink, q, 0.).rgb;
    c = vec3(.925, .922, .910) * exp(-k.r * vec3(2.6, 1.9, .28) - k.g * vec3(.16, 2.3, 2.5) - k.b * vec3(.05, .42, 2.9));       // inks take light away
  } else {
    float e = 1.;
    if (view == 1) c = ramp(length(m.yz) / speed);
    else {
      float v = view == 2 ? (flow(x + vec2(e, 0)).z - flow(x - vec2(e, 0)).z - flow(x + vec2(0, e)).y + flow(x - vec2(0, e)).y) / speed * 9.
                          : m.x / 3. / (speed * speed) * 3.2;
      float a = 1. - exp(-abs(v) * 1.3);
      c = mix(vec3(.94), v > 0. ? vec3(.863, .118, .110) : vec3(.133, .216, .769), a);
    }
    float s = textureLod(trail, q, 0.).r;
    c = view == 1 ? mix(c, vec3(1), s * .55) : mix(c, vec3(.12), s * .28);
  }
  vec2 g = vec2(textureLod(shape, q + vec2(1, 0) / size, 0.).r - textureLod(shape, q - vec2(1, 0) / size, 0.).r,
                textureLod(shape, q + vec2(0, 1) / size, 0.).r - textureLod(shape, q - vec2(0, 1) / size, 0.).r);
  float edge = clamp(.5 - d * cell, 0., 1.);
  c *= 1. - .16 * exp(-max(d, 0.) * .55) * (1. - edge);                                             // a soft shade where fluid meets wall
  o = vec4(mix(c, stone(d, normalize(g + 1e-5)), edge), 1);
}`;

const SPECKS = 72;

export class Field {
  static programs(g) {
    return g.fieldPrograms ??= {
      step: g.program(STEP), push: g.program(PUSH), add: g.program(ADD), carry: g.program(CARRY), speck: g.program(SPECK),
      line: g.program(SPECK_F, SPECK_V), fade: g.program(FADE), show: g.program(SHOW),
    };
  }

  // way: 0 a closed box, 1 left to right, 2 top to bottom
  constructor(g, w, h, { way = 0, speed = 0.1, nu = 0.01 } = {}) {
    Object.assign(this, { g, w, h, way, speed, nu, p: Field.programs(g), size: [w, h], count: 0, weight: [0, 0, 0], fade: 1, eddy: .0144, body: { x: 0, y: 0, vx: 0, vy: 0, spin: 0 }, view: 0, top: 2, press: 1, rake: Math.min(w, h) / 18 });
    this.state = g.pair(w, h, ["state", "state"]);
    this.ink = g.pair(w * 3, h * 3, ["soft"]);
    this.specks = g.pair(SPECKS, SPECKS, ["state"]);
    this.trail = g.pair(w * 3, h * 3, ["byte"]);
    this.walls = g.texture(w, h, "walls");
    this.shape = g.texture(w * 2, h * 2, "field");
    this.sums = [[w, h], [w / 8, h / 8], [w / 64, h / 64]].map(([a, b]) => g.target(g.texture(Math.ceil(a), Math.ceil(b), "state")));
    this.touch = new Float32Array(20); this.drag = new Float32Array(20); this.dye = new Float32Array(20);
    this.rests = [[1, this.walls], [2, this.shape]].map(([k, t]) => [new Float32Array(w * h * k * k).fill(1e3), k, new Float32Array(w * h * k * k * 2), t]);
    this.start();
  }

  start() {
    const { g, w, h, way, speed } = this, gl = g.gl;
    for (const s of [this.state.now, this.state.next]) {
      gl.bindFramebuffer(gl.FRAMEBUFFER, s.f);
      gl.clearBufferfv(gl.COLOR, 0, [0, way === 1 ? speed : 0, way === 2 ? speed : 0, 0]);
      gl.clearBufferfv(gl.COLOR, 1, [0, 0, 0, 0]);
    }
    const n = SPECKS * SPECKS, s = new Float32Array(n * 4);
    for (let i = 0; i < n; i++) { const x = Math.random() * w, y = Math.random() * h; s.set([Math.floor(x), Math.floor(y), x % 1, y % 1], i * 4); }
    const t = this.specks.now.t[0];
    gl.bindTexture(gl.TEXTURE_2D, t);
    gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, SPECKS, SPECKS, gl.RGBA, t.type, t.type === gl.FLOAT ? s : halves(s));
    this.count = 0;
  }

  // The walls that stay put. Distances in cells.
  setRest(f) {
    for (const [d, k] of this.rests) for (let j = 0, n = 0; j < this.h * k; j++) for (let i = 0; i < this.w * k; i++, n++) d[n] = f ? Math.min(1e3, f((i + .5) / k, (j + .5) / k)) : 1e3;
  }

  // One more of them, worked out only inside the box x0..x1, y0..y1.
  addRest(f, x0, y0, x1, y1) {
    for (const [d, k] of this.rests) {
      const w = this.w * k, l = Math.max(0, Math.floor(x0 * k)), r = Math.min(w, Math.ceil(x1 * k)), b = Math.min(this.h * k, Math.ceil(y1 * k));
      for (let j = Math.max(0, Math.floor(y0 * k)); j < b; j++) for (let i = l; i < r; i++) d[j * w + i] = Math.min(d[j * w + i], f((i + .5) / k, (j + .5) / k));
    }
  }

  // The part that moves and is weighed, laid over the rest.
  setBody(f) {
    for (const [rest, k, out, to] of this.rests) {
      for (let j = 0, n = 0; j < this.h * k; j++) for (let i = 0; i < this.w * k; i++, n++) {
        const d = f ? f((i + .5) / k, (j + .5) / k) : 1e3, e = rest[n];
        out[2 * n] = d <= e ? d : e; out[2 * n + 1] = f && d <= e ? 1 : 0;
      }
      this.g.fill(to, out);
    }
  }

  run(steps) {
    const { g, p, size, body: o } = this;
    const set = { walls: this.walls, size, bodyAt: [o.x, o.y, 0, 0], bodyMove: [o.vx, o.vy, o.spin, 0], ink: this.ink.now.t[0], way: { int: this.way }, speed: this.speed,
      tau: 3 * this.nu + .5, eddy: this.eddy, weight: this.weight, touch: this.touch, drag: this.drag };
    for (let i = 0; i < steps; i++) {
      const [A, B] = this.state.now.t;
      g.draw(p.step, this.state.next, { A, B, ...set, half16: g.half, seed: (this.count + i) * 7.31 % 977 });
      this.state.swap();
    }
    this.count += steps;
  }

  carry(steps) {
    const { g, p, size } = this, A = this.state.now.t[0], gl = g.gl, way = { int: this.way };
    g.draw(p.carry, this.ink.next, { A, walls: this.walls, size, ink: this.ink.now.t[0], steps, fade: this.fade, rake: this.rake, way, inkSize: [this.ink.now.w, this.ink.now.h], touch: this.touch, dye: this.dye });
    this.ink.swap();
    if (!this.view) return;
    g.draw(p.speck, this.specks.next, { A, walls: this.walls, size, specks: this.specks.now.t[0], steps, seed: Math.random() * 100, way });
    g.draw(p.fade, this.trail.next, { t: this.trail.now.t[0] });
    g.use(p.line, this.trail.next, { was: this.specks.now.t[0], specks: this.specks.next.t[0], size });
    gl.drawArrays(gl.LINES, 0, SPECKS * SPECKS * 2);
    this.specks.swap(); this.trail.swap();
  }

  addUp() {                                            // the push on the body, summed down to a few texels
    const { g, p, size, body: o } = this, [A, B] = this.state.now.t, [full, mid, small] = this.sums;
    g.draw(p.push, full, { A, B, walls: this.walls, size, bodyAt: [o.x, o.y, 0, 0], bodyMove: [o.vx, o.vy, o.spin, 0] });
    g.draw(p.add, mid, { t: full.t[0] }); g.draw(p.add, small, { t: mid.t[0] });
    this.got ??= new Float32Array(small.w * small.h * 4);
    return small;
  }

  total(at) {
    let x = 0, y = 0;
    for (let i = 0; i < this.got.length; i += 4) { x += this.got[i]; y += this.got[i + 1]; }
    return { x, y, at };
  }

  // The force on the body, in cells and steps, read without waiting: null until one is in.
  weigh() {
    const gl = this.g.gl;
    if (this.sync) {
      if (gl.clientWaitSync(this.sync, 0, 0) === gl.TIMEOUT_EXPIRED) return null;
      gl.deleteSync(this.sync); this.sync = null;
      gl.bindBuffer(gl.PIXEL_PACK_BUFFER, this.pbo);
      gl.getBufferSubData(gl.PIXEL_PACK_BUFFER, 0, this.got);
      gl.bindBuffer(gl.PIXEL_PACK_BUFFER, null);
      return this.total(this.asked);
    }
    const small = this.addUp();
    this.pbo ??= gl.createBuffer();
    gl.bindBuffer(gl.PIXEL_PACK_BUFFER, this.pbo); gl.bufferData(gl.PIXEL_PACK_BUFFER, this.got.byteLength, gl.STREAM_READ);      // fresh room each time, so nothing waits
    gl.readPixels(0, 0, small.w, small.h, gl.RGBA, gl.FLOAT, 0);
    gl.bindBuffer(gl.PIXEL_PACK_BUFFER, null);
    this.sync = gl.fenceSync(gl.SYNC_GPU_COMMANDS_COMPLETE, 0); gl.flush(); this.asked = this.count;
    return null;
  }

  // The same, waiting for it: for checks.
  weighNow() {
    const gl = this.g.gl, small = this.addUp();
    gl.readPixels(0, 0, small.w, small.h, gl.RGBA, gl.FLOAT, this.got);
    return this.total(this.count);
  }

  // Slow, for checks: the whole state, [pressure, u, v, 0] to a cell.
  read() {
    const gl = this.g.gl, out = new Float32Array(this.w * this.h * 4);
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.state.now.f); gl.readBuffer(gl.COLOR_ATTACHMENT0);
    gl.readPixels(0, 0, this.w, this.h, gl.RGBA, gl.FLOAT, out);
    return out;
  }

  show() {
    const gl = this.g.gl;
    this.g.draw(this.p.show, null, { A: this.state.now.t[0], walls: this.walls, size: this.size, ink: this.ink.now.t[0], shape: this.shape, trail: this.trail.now.t[0],
      view: { int: this.view }, speed: this.speed * (this.view === 1 ? this.top : this.view === 3 ? this.press : 1), cell: gl.drawingBufferWidth / this.w });
  }

  end() {
    const gl = this.g.gl;
    if (this.sync) gl.deleteSync(this.sync);
    if (this.pbo) gl.deleteBuffer(this.pbo);
    this.g.drop(this.state, this.ink, this.specks, this.trail, this.walls, this.shape, this.sums);
  }
}

function halves(f) {                                 // 32-bit numbers as 16-bit ones
  const i = new Uint32Array(f.buffer), o = new Uint16Array(f.length);
  for (let n = 0; n < f.length; n++) { const v = i[n], e = (v >>> 23 & 255) - 112; o[n] = e <= 0 ? 0 : (v >>> 16 & 0x8000) | e << 10 | (v >>> 13 & 1023); }
  return o;
}
