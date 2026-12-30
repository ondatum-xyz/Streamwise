// Compressible flow with k-omega SST on a stretched rectangular grid with cut cells. Finite volume, MUSCL (minmod), HLLC with HLL
// at strong shocks, two-stage Runge-Kutta. With `chem` the gas is a mix of two streams, part burnt, looked up in tables made
// beforehand (streamwise/chem.py); energy then includes the heat of formation, so burning is a change of make-up and needs no source.
// Units: m, km/s, kg/m3, MPa, ms, 1000 K. All geometry (axisymmetric or planar) is in
// the areas and volumes handed in, so nothing here knows which it is.
struct P {
  nx: u32, nr: u32, viscous: u32, turb: u32,
  g: f32, R: f32, As: f32, Ts: f32,
  Pr: f32, pa: f32, Ta: f32, Tw: f32,
  m_in: f32, T_in: f32, k_in: f32, w_in: f32,
  k_far: f32, w_far: f32, left_fixed: u32, dt: f32,
  fix: vec4<f32>,
  chem: u32, nz: u32, nc: u32, ne: u32,
  nd: u32, lr0: f32, dlr: f32, elo0: f32,
  elo1: f32, react: u32, ehi0: f32, ehi1: f32,
  gin: vec4<f32>,                                         // the inlet's gamma, e0, T, R
  gfar: vec4<f32>,                                        // and the still air's
  sin: vec2<f32>, sfar: vec2<f32>,                        // their Z and Yc
  hush: f32, cold: f32, stag: f32, pad0: f32,              // ms over which an outer edge forgets its draught (0: held at ambient); wall law's density
};
@group(0) @binding(0) var<uniform> q: P;
@group(0) @binding(1) var<storage, read> X: array<vec2<f32>>;     // centre, size
@group(0) @binding(2) var<storage, read> Y: array<vec2<f32>>;
@group(0) @binding(3) var<storage, read> A: array<vec4<f32>>;     // open face areas west, east, south, north
@group(0) @binding(4) var<storage, read> B: array<vec4<f32>>;     // 1/volume, hoop area, wall vector x, r (into the gas is minus)
@group(0) @binding(5) var<storage, read> C: array<vec4<f32>>;     // wall distance, share of slope kept, kind (0 solid, 1 gas, 2 gas with the inlet on its west), wall area
@group(0) @binding(6) var<storage, read_write> U0: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read_write> U1: array<vec4<f32>>;
@group(0) @binding(8) var<storage, read_write> K0: array<vec2<f32>>;
@group(0) @binding(9) var<storage, read_write> K1: array<vec2<f32>>;
@group(0) @binding(10) var<storage, read_write> W: array<vec4<f32>>;   // rho, u, v, p
@group(0) @binding(11) var<storage, read_write> K: array<vec2<f32>>;   // k, omega
@group(0) @binding(12) var<storage, read_write> N: array<vec4<f32>>;   // mu_t, F1, source of k, source of omega
@group(0) @binding(13) var<storage, read_write> M: array<vec4<f32>>;   // running sum of W
@group(0) @binding(14) var<storage, read_write> top: array<atomic<u32>>;
@group(0) @binding(15) var<storage, read_write> S0: array<vec2<f32>>;  // rho Z, rho Yc
@group(0) @binding(16) var<storage, read_write> S1: array<vec2<f32>>;
@group(0) @binding(17) var<storage, read_write> S: array<vec2<f32>>;
@group(0) @binding(18) var<storage, read_write> G: array<vec4<f32>>;   // gamma, e0, T, R: near the cell's state e = p / (rho (gamma - 1)) + e0
@group(0) @binding(19) var<storage, read> H: array<f32>;               // the tables: Yc unburnt; its end and pull; T, R, cv, rate
@group(0) @binding(20) var<storage, read_write> Rate: array<vec2<f32>>;   // rate of Yc and its slope against Yc
@group(0) @binding(21) var<storage, read_write> Un: array<f32>;        // each outer edge face's slow mean outward speed: left, right, top
override STAGE: u32 = 0u;

const BS = 0.09; const A1 = 0.31; const KAP = 0.41; const EE = 9.8; const PRT = 0.85;

fn id(i: u32, j: u32) -> u32 { return j * q.nx + i; }
fn gas(c: u32) -> bool { return C[c].z > 0.5; }
fn visc(T: f32) -> f32 { return q.As * sqrt(T) * T / (T + q.Ts); }
fn energy(w: vec4<f32>, g: vec4<f32>) -> f32 { return w.w / (g.x - 1.0) + w.x * (g.y + 0.5 * dot(w.yz, w.yz)); }
fn enth(c: u32) -> f32 { let g = G[c]; return g.x * g.w * g.z / (g.x - 1.0) + g.y; }

// T, R, cv, and the rate of Yc with its slope, at (Z, Yc), density and energy
struct Look { g: vec4<f32>, r: vec2<f32> };
fn look(s: vec2<f32>, rho: f32, e: f32) -> Look {
  let z = clamp(s.x, 0.0, 1.0);
  let lo = mix(q.elo0, q.elo1, z); let hi = mix(q.ehi0, q.ehi1, z);
  let top = vec3(f32(q.nz), f32(q.nd), f32(q.ne)) - 1.0;
  let a = clamp(vec3(z * top.x, (log(rho) - q.lr0) / q.dlr, (e - lo) / (hi - lo) * top.z), vec3(0.0), top);
  let i = min(vec3<u32>(a), vec3<u32>(top) - 1u);
  let f = a - vec3<f32>(i);
  var at: array<u32, 8>; var wt: array<f32, 8>;
  var end = vec2(0.0);
  for (var n = 0u; n < 8u; n++) {
    let u = vec3(n & 1u, (n >> 1u) & 1u, n >> 2u);
    let m = i + u;
    at[n] = (m.x * q.nd + m.y) * q.ne + m.z;
    let w3 = select(1.0 - f, f, u == vec3(1u));
    wt[n] = w3.x * w3.y * w3.z;
    end += wt[n] * vec2(H[q.nz + 2u * at[n]], H[q.nz + 2u * at[n] + 1u]);
  }
  let y0 = mix(H[i.x], H[i.x + 1u], f.x);
  let span = end.x - y0;
  var c = 1.0;
  if (span > 1e-4) { c = clamp((s.y - y0) / span, 0.0, 1.0); }
  let last = f32(q.nc - 1u); let j = min(u32(sqrt(c) * last), q.nc - 2u);   // steps go as squares, packed toward the start
  let g = (c * last * last - f32(j * j)) / f32(2u * j + 1u);
  let o = q.nz + 2u * q.nz * q.nd * q.ne;
  var x = vec4(0.0); var y = vec4(0.0);
  for (var n = 0u; n < 8u; n++) {
    let k = o + 4u * (at[n] * q.nc + j);
    x += wt[n] * vec4(H[k], H[k + 1u], H[k + 2u], H[k + 3u]);
    y += wt[n] * vec4(H[k + 4u], H[k + 5u], H[k + 6u], H[k + 7u]);
  }
  let v = mix(x, y, g);
  if (span <= 1e-4 || s.y > end.x) {                      // past equilibrium, or nothing to burn: drawn to the end
    let k = exp(end.y) - 1.0;
    return Look(v, vec2(-k * (s.y - end.x), -k));
  }
  let r = 1e-3 * (exp(v.w) - 1.0);
  let dc = f32(2u * j + 1u) / (last * last);
  return Look(v, vec2(r, (r + 1e-3) * (y.w - x.w) / (dc * span)));
}

@compute @workgroup_size(16, 8)
fn prim(@builtin(global_invocation_id) h: vec3<u32>) {
  if (h.x >= q.nx || h.y >= q.nr) { return; }
  let c = id(h.x, h.y);
  if (!gas(c)) { return; }
  var u = U0[c]; var k = K0[c]; var s = S0[c];
  if (STAGE == 1u) { u = U1[c]; k = K1[c]; s = S1[c]; }
  let r = max(u.x, 1e-4);
  let v = u.yz / r;
  let e = u.w / r - 0.5 * dot(v, v);
  if (q.chem == 1u) {
    s = clamp(s / r, vec2(0.0), vec2(1.0));
    let m = look(s, r, e);
    let g = 1.0 + m.g.y / m.g.z;
    G[c] = vec4(g, e - m.g.z * m.g.x, m.g.x, m.g.y);
    W[c] = vec4(r, v, r * m.g.y * m.g.x);
    Rate[c] = m.r;
  } else {
    let p = max((q.g - 1.0) * r * e, 1e-4);
    G[c] = vec4(q.g, 0.0, p / (r * q.R), q.R);
    W[c] = vec4(r, v, p);
  }
  S[c] = s;
  K[c] = max(k / r, vec2(1e-12, 1e-6));
}

struct Six { w: vec4<f32>, k: vec2<f32>, g: vec4<f32>, s: vec2<f32> };

// The state beyond an outer edge: still ambient gas drawn in at its total pressure, or gas leaving at ambient pressure. With `hush` a
// slow edge lets sound out: a wave leaving carries p = rho c u, so the pressure departs from ambient by rho c times the speed's
// departure from its own slow mean. The mean, which entrainment sets, still meets ambient pressure. Fast outflow is left as it was.
fn beyond(c: u32, n: vec2<f32>, e: u32) -> Six {
  let w = W[c]; let g = G[c];
  let un = dot(w.yz, n);
  let a = sqrt(g.x * w.w / w.x);
  if (un > a) { return Six(w, K[c], g, S[c]); }
  var p = q.pa; var ub = un;
  if (un < 0.0) { p = max(q.pa * (1.0 - 0.5 * un * un / (q.gfar.w * q.Ta)), 0.5 * q.pa); }
  if (q.hush > 0.0) {
    let z = w.x * a;
    let share = clamp(1.5 - abs(un) / (0.1 * a), 0.0, 1.0);
    let o = clamp(0.5 * (w.w - p + z * (un - Un[e])), -0.3 * q.pa, 0.3 * q.pa);
    ub = un + share * (w.w - p - o) / z;
    p += share * o;
  }
  if (ub > 0.0) { return Six(vec4(p / (g.w * g.z), w.yz + (ub - un) * n, p), K[c], g, S[c]); }
  return Six(vec4(p / (q.gfar.w * q.Ta), ub * n, p), vec2(q.k_far, q.w_far), q.gfar, q.sfar);
}

fn mm(a: vec4<f32>, b: vec4<f32>) -> vec4<f32> {
  return select(vec4(0.0), sign(a) * min(abs(a), abs(b)), a * b > vec4(0.0));
}
// half the limited slope of the cell c between its neighbours a (before) and b (after)
fn slope(a: u32, c: u32, b: u32, ha: bool, hb: bool) -> vec4<f32> {
  if (!ha || !hb) { return vec4(0.0); }
  if (!gas(a) || !gas(b)) { return vec4(0.0); }
  return 0.5 * C[c].y * mm(W[c] - W[a], W[b] - W[c]);
}

fn pflux(w: vec4<f32>, g: vec4<f32>, d: u32) -> vec4<f32> {
  let un = select(w.y, w.z, d == 1u);
  var f = w.x * un * vec4(1.0, w.y, w.z, 0.0);
  if (d == 0u) { f.y += w.w; } else { f.z += w.w; }
  f.w = un * (energy(w, g) + w.w);
  return f;
}
fn cons(w: vec4<f32>, g: vec4<f32>) -> vec4<f32> { return vec4(w.x, w.x * w.yz, energy(w, g)); }

fn riemann(l: vec4<f32>, r: vec4<f32>, gl: vec4<f32>, gr: vec4<f32>, d: u32, keep: f32) -> vec4<f32> {
  let ul = select(l.y, l.z, d == 1u); let ur = select(r.y, r.z, d == 1u);
  let cl = sqrt(gl.x * l.w / l.x); let cr = sqrt(gr.x * r.w / r.x);
  let rl = sqrt(l.x); let rr = sqrt(r.x);
  let ua = (rl * ul + rr * ur) / (rl + rr);
  let ca = sqrt((rl * cl * cl + rr * cr * cr) / (rl + rr) + 0.5 * rl * rr / ((rl + rr) * (rl + rr)) * (ur - ul) * (ur - ul));
  let sl = min(ul - cl, ua - ca); let sr = max(ur + cr, ua + ca);
  let fl = pflux(l, gl, d); let fr = pflux(r, gr, d);
  if (sl >= 0.0) { return fl; }
  if (sr <= 0.0) { return fr; }
  let ql = cons(l, gl); let qr = cons(r, gr);
  let hll = (sr * fl - sl * fr + sl * sr * (qr - ql)) / (sr - sl);
  if (keep <= 0.0) { return hll; }
  let ml = l.x * (sl - ul); let mr = r.x * (sr - ur);
  let sm = (r.w - l.w + ml * ul - mr * ur) / (ml - mr);
  var hllc: vec4<f32>;
  if (sm >= 0.0) {
    let f = ml / (sl - sm);
    var s = vec4(f, f * l.y, f * l.z, f * (ql.w / l.x + (sm - ul) * (sm + l.w / ml)));
    if (d == 0u) { s.y = f * sm; } else { s.z = f * sm; }
    hllc = fl + sl * (s - ql);
  } else {
    let f = mr / (sr - sm);
    var s = vec4(f, f * r.y, f * r.z, f * (qr.w / r.x + (sm - ur) * (sm + r.w / mr)));
    if (d == 0u) { s.y = f * sm; } else { s.z = f * sm; }
    hllc = fr + sr * (s - qr);
  }
  return mix(hll, hllc, keep);
}

// centred slope of the velocity (xy) and k, omega (zw) at a cell along d; one-sided beside metal
fn vk(c: u32) -> vec4<f32> { return vec4(W[c].yz, K[c]); }
fn grad(i: u32, j: u32, d: u32) -> vec4<f32> {
  let c = id(i, j); let o = vk(c);
  var lo = o; var hi = o; var s = 0.0;
  if (d == 0u) {
    if (i > 0u && gas(c - 1u)) { lo = vk(c - 1u); s += X[i].x - X[i - 1u].x; }
    if (i + 1u < q.nx && gas(c + 1u)) { hi = vk(c + 1u); s += X[i + 1u].x - X[i].x; }
  } else {
    if (j == 0u) { if (B[c].y > 0.0) { lo = o * vec4(1.0, -1.0, 1.0, 1.0); s += 2.0 * Y[0].x; } }
    else if (gas(c - q.nx)) { lo = vk(c - q.nx); s += Y[j].x - Y[j - 1u].x; }
    if (j + 1u < q.nr && gas(c + q.nx)) { hi = vk(c + q.nx); s += Y[j + 1u].x - Y[j].x; }
  }
  if (s <= 0.0) { return vec4(0.0); }
  return (hi - lo) / s;
}

// How many times the plain viscous flux the wall takes, from the turbulence beside it (so gas standing at a wall still loses heat), and
// the viscosity it multiplies. The log layer's density runs from the wall's to the gas's: carried through it, the density that counts
// is the one at their log-mean temperature. cold = 1 takes the wall's own, as OpenFOAM's wall functions do.
// The friction speed is the larger of the turbulence's and the passing gas's: the first is right where gas stands or turns back, the
// second where the layer is thinner than a cell. Returns the factor, the viscosity, and the friction speed.
fn walled(c: u32, sp: f32) -> vec3<f32> {
  let T = G[c].z; let mu = visc(q.Tw);
  let d = T / q.Tw;
  var r = d;
  if (q.cold < 0.5) { r = select(d * log(d) / (d - 1.0), 1.0, abs(d - 1.0) < 1e-2); }
  let per = C[c].x * W[c].x * r / mu;
  var yp = 0.5477 * sqrt(K[c].x) * per;
  if (q.cold < 0.5) {
    var ys = sqrt(sp * per);
    if (ys > 11.53) { for (var n = 0; n < 6; n++) { ys = sp * per * KAP / log(EE * max(ys, 11.53)); } }
    yp = max(yp, ys);
  }
  return vec3(select(1.0, yp * KAP / log(EE * yp), yp > 11.53), mu, yp / per);
}

@compute @workgroup_size(16, 8)
fn turb(@builtin(global_invocation_id) h: vec3<u32>) {
  if (h.x >= q.nx || h.y >= q.nr) { return; }
  let c = id(h.x, h.y);
  if (!gas(c)) { return; }
  let w = W[c]; let k = K[c].x; let om = K[c].y; let y = C[c].x;
  let nu = visc(G[c].z) / w.x;
  let gx = grad(h.x, h.y, 0u); let gr = grad(h.x, h.y, 1u);
  let hoop = select(0.0, w.z / Y[h.y].x, B[c].y > 0.0);
  let dv = gx.x + gr.y + hoop;
  let S2 = 2.0 * (gx.x * gx.x + gr.y * gr.y + hoop * hoop) + (gx.y + gr.x) * (gx.y + gr.x);
  let cd = 2.0 * 0.856 * dot(vec2(gx.z, gr.z), vec2(gx.w, gr.w)) / om;
  let a0 = max(sqrt(k) / (BS * om * y), 500.0 * nu / (y * y * om));
  let a1 = min(min(a0, 4.0 * 0.856 * k / (max(cd, 1e-16) * y * y)), 10.0);
  let F1 = tanh(min(a1 * a1 * a1 * a1, 20.0));                   // the GPU's tanh overflows on large numbers
  let a2 = min(max(2.0 * sqrt(k) / (BS * om * y), 500.0 * nu / (y * y * om)), 100.0);
  let F2 = tanh(min(a2 * a2, 20.0));
  let lim = max(A1 * om, F2 * sqrt(S2));
  let nut = A1 * k / lim;
  let G = max(S2 - 2.0 / 3.0 * dv * dv, 0.0);
  let gam = mix(0.44, 5.0 / 9.0, F1);
  let Pk = w.x * (min(nut * G, 10.0 * BS * k * om) - 2.0 / 3.0 * k * dv);
  let Pw = w.x * (gam * min(G, 10.0 / A1 * BS * om * lim) - 2.0 / 3.0 * gam * om * dv + (1.0 - F1) * cd);
  N[c] = vec4(w.x * nut, F1, Pk, Pw);
}

struct Flux { f: vec4<f32>, k: vec2<f32>, s: vec2<f32> };
fn slope2(a: u32, c: u32, b: u32, ha: bool, hb: bool) -> vec2<f32> {
  if (!ha || !hb) { return vec2(0.0); }
  if (!gas(a) || !gas(b)) { return vec2(0.0); }
  let x = S[c] - S[a]; let y = S[b] - S[c];
  return 0.5 * C[c].y * select(vec2(0.0), sign(x) * min(abs(x), abs(y)), x * y > vec2(0.0));
}

// the flux from cell a to the next one b along d (0 along x, 1 along r)
fn face(i: u32, j: u32, d: u32) -> Flux {
  let st = select(1u, q.nx, d == 1u);
  let at = select(q.nx, 1u, d == 1u);
  let a = id(i, j); let b = a + st;
  let n = select(i, j, d == 1u); let most = select(q.nx, q.nr, d == 1u);
  let t = select(j, i, d == 1u); let tm = select(q.nr, q.nx, d == 1u);
  let l = W[a] + slope(a - select(st, 0u, n == 0u), a, b, n > 0u, true);
  let r = W[b] - slope(a, b, b + select(st, 0u, n + 2u >= most), true, n + 2u < most);
  var lo = min(W[a].w, W[b].w); var hi = max(W[a].w, W[b].w);
  if (t > 0u) {
    if (gas(a - at)) { lo = min(lo, W[a - at].w); hi = max(hi, W[a - at].w); }
    if (gas(b - at)) { lo = min(lo, W[b - at].w); hi = max(hi, W[b - at].w); }
  }
  if (t + 1u < tm) {
    if (gas(a + at)) { lo = min(lo, W[a + at].w); hi = max(hi, W[a + at].w); }
    if (gas(b + at)) { lo = min(lo, W[b + at].w); hi = max(hi, W[b + at].w); }
  }
  var o: Flux;
  o.f = riemann(l, r, G[a], G[b], d, clamp((lo / hi - 0.5) / 0.3, 0.0, 1.0));
  if (q.chem == 1u) {
    if (o.f.x > 0.0) { o.s = o.f.x * (S[a] + slope2(a - select(st, 0u, n == 0u), a, b, n > 0u, true)); }
    else { o.s = o.f.x * (S[b] - slope2(a, b, b + select(st, 0u, n + 2u >= most), true, n + 2u < most)); }
  }
  if (q.viscous == 0u) { return o; }
  let ds = select(X[min(i + 1u, q.nx - 1u)].x - X[i].x, Y[min(j + 1u, q.nr - 1u)].x - Y[j].x, d == 1u);
  let ib = i + 1u - d; let jb = j + d;
  let dn = (vk(b) - vk(a)) / ds;
  let dt = 0.5 * (grad(i, j, 1u - d) + grad(ib, jb, 1u - d));
  let Ta = G[a].z; let Tb = G[b].z;
  let mu = visc(0.5 * (Ta + Tb));
  var mt = 0.0; var F1 = 0.0;
  if (q.turb == 1u) { mt = 0.5 * (N[a].x + N[b].x); F1 = 0.5 * (N[a].y + N[b].y); }
  let me = mu + mt;
  let v = 0.5 * (W[a].yz + W[b].yz);
  var hoop = 0.0;
  if (B[a].y > 0.0) { hoop = v.y / (0.5 * (Y[j].x + Y[jb].x)); }
  let gx = select(dn.xy, dt.xy, d == 1u); let gr = select(dt.xy, dn.xy, d == 1u);
  let dv = gx.x + gr.y + hoop;
  let shear = me * (gr.x + gx.y);
  var tau = vec2(me * (2.0 * gx.x - 2.0 / 3.0 * dv), shear);
  if (d == 1u) { tau = vec2(shear, me * (2.0 * gr.y - 2.0 / 3.0 * dv)); }
  let de = mu / q.Pr + mt / PRT;                          // heat and make-up spread alike (Lewis number 1), so energy goes by the enthalpy
  o.f -= vec4(0.0, tau, dot(tau, v) + de * (enth(b) - enth(a)) / ds);
  if (q.chem == 1u) { o.s -= de * (S[b] - S[a]) / ds; }
  if (q.turb == 1u) {
    let s = vec2(mix(1.0, 0.85, F1), mix(0.856, 0.5, F1));
    o.k = o.f.x * select(K[b], K[a], o.f.x > 0.0) - (vec2(mu) + s * mt) * dn.zw;
  }
  return o;
}

fn edge(c: u32, n: vec2<f32>, d: u32, sgn: f32, at: u32) -> Flux {
  var o: Flux;
  let e = beyond(c, n, at);
  if (sgn > 0.0) { o.f = riemann(W[c], e.w, G[c], e.g, d, 0.0); } else { o.f = riemann(e.w, W[c], e.g, G[c], d, 0.0); }
  o.k = o.f.x * select(e.k, K[c], o.f.x * sgn > 0.0);
  o.s = o.f.x * select(e.s, S[c], o.f.x * sgn > 0.0);
  return o;
}

@compute @workgroup_size(16, 8)
fn step(@builtin(global_invocation_id) h: vec3<u32>) {
  if (h.x >= q.nx || h.y >= q.nr) { return; }
  let i = h.x; let j = h.y; let c = id(i, j);
  if (!gas(c)) { return; }
  let ar = A[c]; let g = B[c]; let w = W[c];
  var f = vec4(0.0); var fk = vec2(0.0); var fs = vec2(0.0); let gc = G[c];
  if (ar.x > 0.0) {
    var o: Flux;
    if (C[c].z > 1.5) {                                   // the inlet: set mass flow and temperature, the pressure of the gas beside it
      let u = q.m_in * q.gin.w * q.T_in / w.w;
      let s = vec4(w.w / (q.gin.w * q.T_in), u, 0.0, w.w);
      o.f = pflux(s, q.gin, 0u); o.k = o.f.x * vec2(q.k_in, q.w_in); o.s = o.f.x * q.sin;
    } else if (i == 0u) {
      if (q.stag > 0.0) {                                 // a chamber at rest feeds this edge: q.fix holds its density and pressure
        let gm = q.g; let t0 = q.fix.w / q.fix.x;           // the wave leaving upstream sets the speed, the chamber the rest
        let m = clamp(select(0.0, sqrt(2.0 / (gm - 1.0) * (pow(max(q.fix.w / w.w, 1.0), (gm - 1.0) / gm) - 1.0)), w.w < q.fix.w), 0.0, 1.0);
        let z = 1.0 + 0.5 * (gm - 1.0) * m * m;
        let s = vec4(q.fix.x * pow(z, -1.0 / (gm - 1.0)), m * sqrt(gm * t0 / z), 0.0, q.fix.w * pow(z, -gm / (gm - 1.0)));
        let v = vec4(s.x, 0.5 * (s.y + w.y), 0.0, s.w);
        o.f = pflux(v, gc, 0u); o.k = o.f.x * select(K[c], vec2(q.k_in, q.w_in), o.f.x > 0.0); o.s = o.f.x * q.sin;
      } else if (q.left_fixed == 1u) { o.f = riemann(q.fix, w, q.gfar, gc, 0u, 0.0); o.s = o.f.x * q.sfar; o.k = o.f.x * vec2(q.k_far, q.w_far); } else { o = edge(c, vec2(-1.0, 0.0), 0u, -1.0, j); }
    } else { o = face(i - 1u, j, 0u); }
    f += ar.x * o.f; fk += ar.x * o.k; fs += ar.x * o.s;
  }
  if (ar.y > 0.0) { var o: Flux; if (i + 1u == q.nx) { o = edge(c, vec2(1.0, 0.0), 0u, 1.0, q.nr + j); } else { o = face(i, j, 0u); } f -= ar.y * o.f; fk -= ar.y * o.k; fs -= ar.y * o.s; }
  if (ar.z > 0.0 && j > 0u) { let o = face(i, j - 1u, 1u); f += ar.z * o.f; fk += ar.z * o.k; fs += ar.z * o.s; }
  if (ar.w > 0.0) { var o: Flux; if (j + 1u == q.nr) { o = edge(c, vec2(0.0, 1.0), 1u, 1.0, 2u * q.nr + i); } else { o = face(i, j, 1u); } f -= ar.w * o.f; fk -= ar.w * o.k; fs -= ar.w * o.s; }
  // the hoop term: pressure, less the viscous hoop stress
  var pt = w.w;
  if (q.viscous == 1u && g.y > 0.0) {
    let gx = grad(i, j, 0u); let gr = grad(i, j, 1u); let hs = w.z / Y[j].x;
    pt -= (visc(G[c].z) + select(0.0, N[c].x, q.turb == 1u)) * (2.0 * hs - 2.0 / 3.0 * (gx.x + gr.y + hs));
  }
  f.z += g.y * pt;
  // the wall: its pressure (raised where gas runs into it), friction and heat
  var sink = 0.0; var ww = 0.0; var pk = N[c].z;
  if (C[c].w > 0.0) {
    let nw = g.zw / C[c].w;
    let un = dot(w.yz, nw);                                // nw points out of the gas into the metal
    let ps = max(w.w + w.x * sqrt(gc.x * w.w / w.x) * un, 0.2 * w.w);
    f.y -= ps * g.z; f.z -= ps * g.w;
    if (q.viscous == 1u) {
      let T = G[c].z; let y = C[c].x; let nu = visc(T) / w.x;
      let sp = length(w.yz - un * nw);
      var f1 = vec3(1.0, visc(T), 0.0);
      if (q.turb == 1u) { f1 = walled(c, sp); }
      sink = f1.y * f1.x / y * C[c].w * g.x / w.x;          // 1/ms, taken implicitly
      let cp = gc.x * gc.w / (gc.x - 1.0);
      f.w -= C[c].w * cp * f1.y * (1.0 / q.Pr + (f1.x - 1.0) / PRT) * (T - q.Tw) / y * f32(q.Tw > 0.0);
      let us = f1.z;
      let wl = us / (0.3 * KAP * y); let wv = 6.0 * nu / (0.075 * y * y);
      ww = sqrt(wl * wl + wv * wv);
      pk = select(0.0, f1.y * f1.x * sp / y * us / (KAP * y), f1.x > 1.0);
      if (q.cold > 0.5) { pk *= q.Tw / T; }                 // OpenFOAM feeds the turbulence by the gas's own density, not the wall's
    }
  }
  let dt = q.dt;
  var u = U0[c]; if (STAGE == 1u) { u = U1[c]; }
  u += dt * g.x * f;
  if (sink > 0.0) {                                       // friction slows the gas; what it loses stays in it as heat
    let m0 = u.yz; u = vec4(u.x, m0 / (1.0 + dt * sink), u.w);
  }
  if (STAGE == 1u) { u = 0.5 * (U0[c] + u); }
  // keep the pressure and density above a floor
  u.x = max(u.x, 1e-3);
  if (q.chem == 0u) { u.w = max(u.w, 0.5 * dot(u.yz, u.yz) / u.x + 1e-3 / (q.g - 1.0)); }
  if (q.chem == 1u) {
    var s = S0[c]; if (STAGE == 1u) { s = S1[c]; }
    s += dt * g.x * fs;
    if (q.react == 1u) {                                  // the rate's own slope is taken implicitly: near equilibrium it is steep
      let b = Rate[c];
      s.y += w.x * clamp(dt * b.x / (1.0 - dt * min(b.y, 0.0)), -0.2, 0.2);
    }
    if (STAGE == 1u) { s = 0.5 * (S0[c] + s); }
    s = clamp(s, vec2(0.0), vec2(u.x));
    if (STAGE == 0u) { S1[c] = s; } else { S0[c] = s; }
  }
  if (q.turb == 1u) {
    var k = K0[c]; if (STAGE == 1u) { k = K1[c]; }
    let om = K[c].y; let bt = mix(0.0828, 0.075, N[c].y);
    k += dt * (g.x * fk + vec2(pk, N[c].w));
    k = max(k, vec2(0.0)) / vec2(1.0 + dt * BS * om, 1.0 + dt * bt * om);
    if (STAGE == 1u) { k = 0.5 * (K0[c] + k); }
    if (ww > 0.0) { k.y = u.x * ww; }
    k = max(k, u.x * vec2(1e-12, 1e-6));
    if (STAGE == 0u) { K1[c] = k; } else { K0[c] = k; }
  }
  if (STAGE == 0u) { U1[c] = u; } else { U0[c] = u; }
}

// 1/time step the fastest cell asks for: at a Courant number of 0.4 diffusion takes 0.8 of its own limit. Then the running sum
@compute @workgroup_size(16, 8)
fn rate(@builtin(global_invocation_id) h: vec3<u32>) {
  if (h.x >= q.nx || h.y >= q.nr) { return; }
  let c = id(h.x, h.y);
  if (!gas(c)) { return; }
  let w = W[c]; let a = sqrt(G[c].x * w.w / w.x);
  let dx = X[h.x].y; let dr = Y[h.y].y;
  var s = (abs(w.y) + a) / dx + (abs(w.z) + a) / dr;
  if (q.viscous == 1u) { s += (visc(G[c].z) + N[c].x) / (0.69 * w.x) * (1.0 / (dx * dx) + 1.0 / (dr * dr)); }
  if (!(s < 1e9)) { s = 1e9; }
  atomicMax(&top[0], u32(s));
}
@compute @workgroup_size(16, 8)
fn add(@builtin(global_invocation_id) h: vec3<u32>) {
  if (h.x >= q.nx || h.y >= q.nr) { return; }
  let c = id(h.x, h.y);
  if (!gas(c)) { return; }
  M[c] += W[c];
  if (q.hush > 0.0) {
    let a = min(5.0 * q.dt / q.hush, 1.0);
    if (h.x == 0u) { Un[h.y] += a * (-W[c].y - Un[h.y]); }
    if (h.x + 1u == q.nx) { Un[q.nr + h.y] += a * (W[c].y - Un[q.nr + h.y]); }
    if (h.y + 1u == q.nr) { Un[2u * q.nr + h.x] += a * (W[c].z - Un[2u * q.nr + h.x]); }
  }
}
