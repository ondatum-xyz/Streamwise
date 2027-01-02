// Draws the particles of a Liquid as one body of water, coloured by its speed.
import { HEAD, RAMP } from "./gl.js";

const DOT_V = `#version 300 es
precision highp float;
layout(location = 0) in float x; layout(location = 1) in float y; layout(location = 2) in float vx; layout(location = 3) in float vy;
uniform vec2 size; uniform float dot_, top; out float v;
void main() { v = length(vec2(vx, vy)) / top; gl_Position = vec4(x / size.x * 2. - 1., y / size.y * 2. - 1., 0, 1); gl_PointSize = dot_; }`;
const DOT_F = `#version 300 es
precision highp float; in float v; out vec4 o;
void main() { vec2 q = gl_PointCoord * 2. - 1.; float r = dot(q, q); if (r > 1.) discard; float w = (1. - r) * (1. - r); o = vec4(w, w * min(v, 1.2), 0, 1); }`;
const SHOW = HEAD + RAMP + `
uniform sampler2D drops, shape; uniform vec2 size; uniform float cell; uniform vec4 wheel, blade; out vec4 o;       // wheel: centre, radius, angle; blade: hub, half thickness, how many
float solid(vec2 q) {
  float d = textureLod(shape, q, 0.).r;
  if (wheel.z > 0.) {
    vec2 p = q * size - wheel.xy; float turn = 6.2831853 / blade.z, a = atan(p.y, p.x) - wheel.w, n = a - turn * floor(a / turn + .5), r = length(p);
    vec2 l = r * vec2(cos(n), sin(n));
    d = min(d, min(r - blade.x, length(vec2(max(l.x - wheel.z + blade.y, 0.), l.y)) - blade.y));
  }
  return d;
}
void main() {
  vec2 q = vec2(uv.x, 1. - uv.y), e = 1.6 / vec2(textureSize(drops, 0));
  vec2 m = textureLod(drops, q, 0.).rg;
  vec2 g = vec2(textureLod(drops, q + vec2(e.x, 0), 0.).r - textureLod(drops, q - vec2(e.x, 0), 0.).r, textureLod(drops, q + vec2(0, e.y), 0.).r - textureLod(drops, q - vec2(0, e.y), 0.).r);
  float cut = .42, wet = smoothstep(cut - .07, cut + .07, m.r), deep = smoothstep(cut, 1.7, m.r);
  vec3 n = normalize(vec3(-g * (1. - .75 * deep), .55));
  vec3 c = ramp(m.g / max(m.r, 1e-3));
  c *= .80 + .20 * deep + .25 * dot(n.xy, vec2(-.45, -.75));
  c += .75 * pow(max(dot(n, normalize(vec3(-.45, -.75, .9))), 0.), 26.);
  float shade = smoothstep(.1, .5, textureLod(drops, q - vec2(.25, .7) / size, 0.).r);
  vec3 b = mix(GROUND * (1. - .09 * shade), c, wet);
  float d = solid(q); vec2 k = .5 / size;
  vec2 s = vec2(solid(q + vec2(k.x, 0)) - solid(q - vec2(k.x, 0)), solid(q + vec2(0, k.y)) - solid(q - vec2(0, k.y)));
  float edge = clamp(.5 - d * cell, 0., 1.);
  b *= 1. - .15 * exp(-max(d, 0.) * 1.4) * (1. - edge);
  o = vec4(mix(b, stone(d * 3., normalize(s + 1e-5)), edge), 1);
}`;

export class Surface {
  constructor(g, water) {
    const gl = g.gl;
    Object.assign(this, { g, water });
    this.p = g.surfacePrograms ??= { dot: g.program(DOT_F, DOT_V), show: g.program(SHOW) };
    this.fine = Math.min(8, Math.max(4, Math.round(gl.drawingBufferWidth / water.w / 2)));
    this.drops = g.target(g.texture(water.w * this.fine, water.h * this.fine, "soft"));
    this.k = 4; this.shape = g.texture(water.w * this.k, water.h * this.k, "field"); this.data = new Float32Array(water.w * water.h * this.k ** 2 * 2);
    this.vao = gl.createVertexArray(); this.bufs = [0, 1, 2, 3].map(() => gl.createBuffer());
    this.plain = gl.getParameter(gl.VERTEX_ARRAY_BINDING);
    gl.bindVertexArray(this.vao);
    this.bufs.forEach((b, i) => { gl.bindBuffer(gl.ARRAY_BUFFER, b); gl.bufferData(gl.ARRAY_BUFFER, water.most * 4, gl.DYNAMIC_DRAW); gl.enableVertexAttribArray(i); gl.vertexAttribPointer(i, 1, gl.FLOAT, false, 0, 0); });
    gl.bindVertexArray(this.plain);
  }

  setSolid(f) {
    const { k, water: { w, h }, data } = this;
    for (let j = 0, n = 0; j < h * k; j++) for (let i = 0; i < w * k; i++, n += 2) data[n] = f ? f((i + .5) / k, (j + .5) / k) : 1e3;
    this.g.fill(this.shape, data);
  }

  addSolid(f, x0, y0, x1, y1) {
    const { k, water: { w, h }, data } = this;
    for (let j = Math.max(0, y0 * k | 0); j < Math.min(h * k, y1 * k); j++) for (let i = Math.max(0, x0 * k | 0); i < Math.min(w * k, x1 * k); i++) { const n = 2 * (j * w * k + i); data[n] = Math.min(data[n], f((i + .5) / k, (j + .5) / k)); }
    this.g.fill(this.shape, data);
  }

  show(top) {
    const { g, p, water: s, drops } = this, gl = g.gl, o = s.wheel;
    g.use(p.dot, drops, { size: [s.w, s.h], dot_: this.fine * 2.1, top });
    gl.clearColor(0, 0, 0, 0); gl.clear(gl.COLOR_BUFFER_BIT);
    gl.bindVertexArray(this.vao);
    [s.x, s.y, s.vx, s.vy].forEach((a, i) => { gl.bindBuffer(gl.ARRAY_BUFFER, this.bufs[i]); gl.bufferSubData(gl.ARRAY_BUFFER, 0, a, 0, s.n); });
    gl.enable(gl.BLEND); gl.blendFunc(gl.ONE, gl.ONE);
    gl.drawArrays(gl.POINTS, 0, s.n);
    gl.disable(gl.BLEND); gl.bindVertexArray(this.plain);
    g.draw(p.show, null, { drops: drops.t[0], shape: this.shape, size: [s.w, s.h], cell: gl.drawingBufferWidth / s.w, wheel: o ? [o.x, o.y, o.r, o.angle] : [0, 0, 0, 0], blade: o ? [o.hub, o.thick, o.blades, 0] : [0, 0, 1, 0] });
  }

  end() { const gl = this.g.gl; this.bufs.forEach((b) => gl.deleteBuffer(b)); gl.deleteVertexArray(this.vao); this.g.drop(this.drops, this.shape); }
}
