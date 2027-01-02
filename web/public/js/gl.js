// The little of WebGL2 that the drawing and the solver share.

const VERT = `#version 300 es
out vec2 uv;
void main() { vec2 p = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2); uv = p; gl_Position = vec4(p * 2. - 1., 0., 1.); }`;

export const HEAD = `#version 300 es
precision highp float; precision highp int; precision highp sampler2D;
in vec2 uv;
`;

// The ramp of the pictures in docs/.
export const RAMP = `
vec3 ramp(float t) {
  t = clamp(t, 0., 1.) * 4.;
  vec3 a = vec3(.133, .216, .769), b = vec3(.118, .608, .922), c = vec3(.200, .761, .302), d = vec3(.973, .800, .149), e = vec3(.863, .118, .110);
  return t < 1. ? mix(a, b, t) : t < 2. ? mix(b, c, t - 1.) : t < 3. ? mix(c, d, t - 2.) : mix(d, e, t - 3.);
}
const vec3 GROUND = vec3(.902), STONE = vec3(.769, .749, .722);
vec3 stone(float d, vec2 n) {                          // a solid, its edge lit from the upper left
  float rim = smoothstep(-5., 0., d);
  return STONE * (1. + rim * .16 * dot(n, normalize(vec2(-.6, -.8)))) ;
}`;

export class GL {
  constructor(canvas, deep = false) {
    const gl = this.gl = canvas.getContext("webgl2", { alpha: false, antialias: false, powerPreference: "high-performance" });
    if (!gl) throw new Error("no WebGL2");
    gl.getExtension("EXT_color_buffer_float") || gl.getExtension("EXT_color_buffer_half_float");
    gl.getExtension("EXT_float_blend");
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
    this.half = !deep;                                 // solve in 16 bits: half the memory to move, every phone can, and as good with the rounding in field.js (web/test)
    if (!this.holds(...(deep ? [gl.RGBA32F, gl.FLOAT] : [gl.RGBA16F, gl.HALF_FLOAT]))) throw new Error("no float targets");
    gl.bindVertexArray(gl.createVertexArray());
  }

  holds(inner, type) {
    const gl = this.gl, t = gl.createTexture(), f = gl.createFramebuffer();
    gl.bindTexture(gl.TEXTURE_2D, t);
    gl.texImage2D(gl.TEXTURE_2D, 0, inner, 4, 4, 0, gl.RGBA, type, null);
    gl.bindFramebuffer(gl.FRAMEBUFFER, f);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, t, 0);
    const ok = gl.checkFramebufferStatus(gl.FRAMEBUFFER) === gl.FRAMEBUFFER_COMPLETE;
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.deleteFramebuffer(f); gl.deleteTexture(t);
    return ok;
  }

  program(frag, vert = VERT) {
    const gl = this.gl, p = gl.createProgram();
    for (const [kind, src] of [[gl.VERTEX_SHADER, vert], [gl.FRAGMENT_SHADER, frag]]) {
      const s = gl.createShader(kind);
      gl.shaderSource(s, src); gl.compileShader(s);
      if (!gl.getShaderParameter(s, gl.COMPILE_STATUS) && !gl.isContextLost()) throw new Error(gl.getShaderInfoLog(s) + "\n" + src.split("\n").map((l, i) => `${i + 1} ${l}`).join("\n"));
      gl.attachShader(p, s); gl.deleteShader(s);
    }
    gl.linkProgram(p);
    if (!gl.getProgramParameter(p, gl.LINK_STATUS) && !gl.isContextLost()) throw new Error(gl.getProgramInfoLog(p));
    const at = {};
    return { p, at: (n) => n in at ? at[n] : (at[n] = gl.getUniformLocation(p, n)) };
  }

  // kind: "state" (what the solver keeps), "soft" (16 bits, smooth between texels), "byte", "field" (two 16-bit numbers, smooth), "walls" (two 32-bit)
  texture(w, h, kind) {
    const gl = this.gl, t = gl.createTexture();
    const [inner, fmt, type, smooth] = {
      state: this.half ? [gl.RGBA16F, gl.RGBA, gl.HALF_FLOAT, 0] : [gl.RGBA32F, gl.RGBA, gl.FLOAT, 0],
      soft: [gl.RGBA16F, gl.RGBA, gl.HALF_FLOAT, 1],
      byte: [gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE, 1],
      field: [gl.RG16F, gl.RG, gl.FLOAT, 1],
      walls: [gl.RG32F, gl.RG, gl.FLOAT, 0],
    }[kind];
    gl.bindTexture(gl.TEXTURE_2D, t);
    gl.texImage2D(gl.TEXTURE_2D, 0, inner, w, h, 0, fmt, type, null);
    for (const k of [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER]) gl.texParameteri(gl.TEXTURE_2D, k, smooth ? gl.LINEAR : gl.NEAREST);
    for (const k of [gl.TEXTURE_WRAP_S, gl.TEXTURE_WRAP_T]) gl.texParameteri(gl.TEXTURE_2D, k, gl.CLAMP_TO_EDGE);
    return Object.assign(t, { w, h, fmt, type });
  }

  fill(t, data) {
    const gl = this.gl;
    gl.bindTexture(gl.TEXTURE_2D, t);
    gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, t.w, t.h, t.fmt, t.type, data);
  }

  target(...textures) {
    const gl = this.gl, f = gl.createFramebuffer();
    gl.bindFramebuffer(gl.FRAMEBUFFER, f);
    textures.forEach((t, i) => gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0 + i, gl.TEXTURE_2D, t, 0));
    gl.drawBuffers(textures.map((_, i) => gl.COLOR_ATTACHMENT0 + i));
    gl.clearColor(0, 0, 0, 0); gl.clear(gl.COLOR_BUFFER_BIT);
    return { f, t: textures, w: textures[0].w, h: textures[0].h };
  }

  pair(w, h, kinds) {
    const one = () => this.target(...kinds.map((k) => this.texture(w, h, k)));
    return { now: one(), next: one(), swap() { [this.now, this.next] = [this.next, this.now]; } };
  }

  use(prog, to, set = {}) {
    const gl = this.gl;
    gl.useProgram(prog.p);
    gl.bindFramebuffer(gl.FRAMEBUFFER, to ? to.f : null);
    gl.viewport(0, 0, to ? to.w : gl.drawingBufferWidth, to ? to.h : gl.drawingBufferHeight);
    let unit = 0;
    for (const [k, v] of Object.entries(set)) {
      const at = prog.at(k);
      if (at === null) continue;
      if (v instanceof WebGLTexture) { gl.activeTexture(gl.TEXTURE0 + unit); gl.bindTexture(gl.TEXTURE_2D, v); gl.uniform1i(at, unit++); }
      else if (v instanceof Float32Array) gl.uniform4fv(at, v);
      else if (typeof v === "number") gl.uniform1f(at, v);
      else if (typeof v === "boolean") gl.uniform1i(at, v);
      else if (v.int !== undefined) gl.uniform1i(at, v.int);
      else gl[`uniform${v.length}f`](at, ...v);
    }
  }

  draw(prog, to, set) { this.use(prog, to, set); this.gl.drawArrays(this.gl.TRIANGLES, 0, 3); }

  drop(...things) {
    const gl = this.gl;
    for (const x of things.flat()) {
      if (!x) continue;
      if (x instanceof WebGLTexture) gl.deleteTexture(x);
      else if (x.now) this.drop(x.now, x.next);
      else if (x.f) { x.t.forEach((t) => gl.deleteTexture(t)); gl.deleteFramebuffer(x.f); }
    }
  }
}
