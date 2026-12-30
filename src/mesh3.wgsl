// Compressible flow with k-omega SST on any mesh of polyhedra (streamwise/mesh3.py: cubes cut by a shape, or mapped bricks with wall layers).
// The same scheme as mesh.wgsl, in three dimensions: slopes by least squares, face states limited by van Albada, HLLC with HLL at strong
// shocks, two-stage Runge-Kutta, wall law. Units: m, km/s, kg/m3, MPa, ms, 1000 K.
// A state is two vec4: (density, velocity) and (pressure, k, omega, -); conserved, (density, momentum) and (energy, rho k, rho omega, -).
struct P {
  nc: u32, nf: u32, viscous: u32, turb: u32,
  g: f32, R: f32, As: f32, Ts: f32,
  Pr: f32, pa: f32, Ta: f32, Tw: f32,
  k_in: f32, w_in: f32, k_far: f32, w_far: f32,
  fix: vec4<f32>,                                         // a fixed stream's density and velocity, or the chamber's density in x
  dt: f32, cfl: f32, hush: f32, steady: u32,
  fix_p: f32, z0: f32, z1: f32, z2: f32,
  turn: vec4<f32>,                                        // two sides joined by a turn about this axis; its angle
};
const INNER = 0u; const CHAMBER = 1u; const OPEN = 2u; const WALL = 3u; const SLIP = 4u; const STREAM = 5u;
const NONE = 0xffffffffu;
const TURN = 0x80000000u; const BACK = 0x40000000u;       // a neighbour beyond a turned side: its vectors turn by the angle, or back
const ROW = 4194240u;                                     // most work items one dispatch takes along x
const BS = 0.09; const A1 = 0.31; const KAP = 0.41; const PRT = 0.85;

@group(0) @binding(0) var<uniform> q: P;
@group(0) @binding(1) var<storage, read> C: array<vec2<f32>>;      // 1/volume, wall distance
@group(0) @binding(2) var<storage, read> Pt: array<u32>;           // where each cell's faces start in Ad
@group(0) @binding(3) var<storage, read> Ad: array<vec2<u32>>;     // face, cell beyond it (NONE at an edge)
@group(0) @binding(4) var<storage, read> Lc: array<vec4<f32>>;     // that neighbour's share of the slope
@group(0) @binding(5) var<storage, read> Fi: array<vec4<u32>>;     // cell a, cell b, kind; a wall's own temperature (0: Tw)
@group(0) @binding(6) var<storage, read> Fn: array<vec4<f32>>;     // unit normal a to b, area
@group(0) @binding(7) var<storage, read> Fd: array<vec4<f32>>;     // a to b (to the face at an edge); where along it the face sits
@group(0) @binding(8) var<storage, read> Ft: array<vec4<f32>>;     // from that line to the face's middle
@group(0) @binding(9) var<storage, read_write> U0: array<vec4<f32>>;
@group(0) @binding(10) var<storage, read_write> U1: array<vec4<f32>>;
@group(0) @binding(11) var<storage, read_write> W: array<vec4<f32>>;
@group(0) @binding(12) var<storage, read_write> G: array<vec4<f32>>;   // slopes along x, y, z: of (density, velocity), then of (p, k, omega)
@group(0) @binding(13) var<storage, read_write> Lh: array<vec2<f32>>;  // least and most pressure of a cell and its neighbours
@group(0) @binding(14) var<storage, read_write> N: array<vec4<f32>>;   // mu_t, F1, source of k, source of omega
@group(0) @binding(15) var<storage, read_write> Fo: array<vec4<f32>>;  // mass, momentum without pressure; energy, pressure, k, omega
@group(0) @binding(16) var<storage, read_write> Fs: array<f32>;        // fastest speed at a face
@group(0) @binding(17) var<storage, read_write> Dt: array<f32>;
@group(0) @binding(18) var<storage, read_write> M: array<vec4<f32>>;
@group(0) @binding(19) var<storage, read_write> top: array<atomic<u32>>;
@group(0) @binding(20) var<storage, read_write> Un: array<f32>;        // open edges: slow mean outward speed
@group(0) @binding(21) var<storage, read> Up: array<vec4<f32>>;     // a wall layer's cell: the way out from the wall
override STAGE: u32 = 0u;
// Two cells side by side in one wall layer (a face marked 1) see each other along their own wall: round a bend, the line between them
// leaves the layer by far more than its thickness
fn along(c: u32, v: vec3<f32>, layered: bool) -> vec3<f32> { let u = Up[c].xyz; return select(v, v - dot(v, u) * u, layered); }


fn spin(v: vec3<f32>, a: f32) -> vec3<f32> { let k = q.turn.xyz; return v * cos(a) + cross(k, v) * sin(a) + k * dot(k, v) * (1.0 - cos(a)); }

fn visc(T: f32) -> f32 { return q.As * sqrt(T) * T / (T + q.Ts); }
struct S { a: vec4<f32>, p: f32 };                        // density and velocity; pressure
fn temp(w: S) -> f32 { return w.p / (w.a.x * q.R); }
fn at(c: u32) -> S { return S(W[2u * c], W[2u * c + 1u].x); }
fn tk(c: u32) -> vec2<f32> { return W[2u * c + 1u].yz; }
fn slope(c: u32, d: vec3<f32>) -> S {
  let i = 6u * c;
  return S(G[i] * d.x + G[i + 1u] * d.y + G[i + 2u] * d.z, G[i + 3u].x * d.x + G[i + 4u].x * d.y + G[i + 5u].x * d.z);
}

// The same for a cell beyond a turned side, seen from this one
fn at_(c: u32, far: bool) -> S { var w = at(c); if (far) { w.a = vec4(w.a.x, spin(w.a.yzw, q.turn.w)); } return w; }
fn slope_(c: u32, d: vec3<f32>, far: bool) -> S {
  if (!far) { return slope(c, d); }
  var w = slope(c, spin(d, -q.turn.w)); w.a = vec4(w.a.x, spin(w.a.yzw, q.turn.w)); return w;
}

@compute @workgroup_size(64)
fn prim(@builtin(global_invocation_id) h: vec3<u32>) {
  let c = h.x + h.y * ROW; if (c >= q.nc) { return; }
  var u = U0[2u * c]; var e = U0[2u * c + 1u];
  if (STAGE == 1u) { u = U1[2u * c]; e = U1[2u * c + 1u]; }
  let r = max(u.x, 1e-4); let v = u.yzw / r;
  W[2u * c] = vec4(r, v);
  W[2u * c + 1u] = vec4(max((q.g - 1.0) * (e.x - 0.5 * r * dot(v, v)), 1e-4), max(e.yz / r, vec2(1e-12, 1e-6)), 0.0);
}

@compute @workgroup_size(64)
fn grad(@builtin(global_invocation_id) h: vec3<u32>) {
  let c = h.x + h.y * ROW; if (c >= q.nc) { return; }
  var g: array<vec4<f32>, 6>;
  let w = W[2u * c]; let e = W[2u * c + 1u]; var lh = vec2(e.x);
  for (var n = Pt[c]; n < Pt[c + 1u]; n++) {
    let to = Ad[n].y; if (to == NONE) { continue; }
    let b = to & ~(TURN | BACK); var x = W[2u * b];
    if (b != to) { x = vec4(x.x, spin(x.yzw, select(-q.turn.w, q.turn.w, (to & TURN) != 0u))); }
    let d = x - w; let o = W[2u * b + 1u]; let z = o - e; let l = Lc[n];
    g[0] += l.x * d; g[1] += l.y * d; g[2] += l.z * d;
    g[3] += l.x * z; g[4] += l.y * z; g[5] += l.z * z;
    lh = vec2(min(lh.x, o.x), max(lh.y, o.x));
  }
  for (var i = 0u; i < 6u; i++) { G[6u * c + i] = g[i]; }
  Lh[c] = lh;
}

@compute @workgroup_size(64)
fn turb(@builtin(global_invocation_id) h: vec3<u32>) {
  let c = h.x + h.y * ROW; if (c >= q.nc) { return; }
  let w = at(c); let k = tk(c).x; let om = tk(c).y; let y = C[c].y; let rho = w.a.x;
  let nu = visc(temp(w)) / rho;
  let i = 6u * c;
  let gx = G[i].yzw; let gy = G[i + 1u].yzw; let gz = G[i + 2u].yzw;
  let dv = gx.x + gy.y + gz.z;
  let sh = vec3(gx.y + gy.x, gx.z + gz.x, gy.z + gz.y);
  let S2 = 2.0 * (gx.x * gx.x + gy.y * gy.y + gz.z * gz.z) + dot(sh, sh);
  let cross_ = G[i + 3u].y * G[i + 3u].z + G[i + 4u].y * G[i + 4u].z + G[i + 5u].y * G[i + 5u].z;
  let cd = 2.0 * 0.856 * cross_ / om;
  let a0 = max(sqrt(k) / (BS * om * y), 500.0 * nu / (y * y * om));
  let a1 = min(min(a0, 4.0 * 0.856 * k / (max(cd, 1e-16) * y * y)), 10.0);
  let F1 = tanh(min(a1 * a1 * a1 * a1, 20.0));
  let a2 = min(max(2.0 * sqrt(k) / (BS * om * y), 500.0 * nu / (y * y * om)), 100.0);
  let F2 = tanh(min(a2 * a2, 20.0));
  let lim = max(A1 * om, F2 * sqrt(S2));
  let nut = A1 * k / lim;
  let G = max(S2 - 2.0 / 3.0 * dv * dv, 0.0);
  let gam = mix(0.44, 5.0 / 9.0, F1);
  let Pk = rho * (min(nut * G, 10.0 * BS * k * om) - 2.0 / 3.0 * k * dv);
  let Pw = rho * (gam * min(G, 10.0 / A1 * BS * om * lim) - 2.0 / 3.0 * gam * om * dv + (1.0 - F1) * cd);
  N[c] = vec4(rho * nut, F1, Pk, Pw);
}

// A state's flux across the normal n: mass and momentum without pressure; energy; pressure travels apart (see `step`)
struct Two { f: vec4<f32>, e: f32, p: f32 };
fn energy(w: S) -> f32 { return w.p / (q.g - 1.0) + 0.5 * w.a.x * dot(w.a.yzw, w.a.yzw); }
fn pflux(w: S, n: vec3<f32>) -> Two {
  let un = dot(w.a.yzw, n);
  return Two(w.a.x * un * vec4(1.0, w.a.yzw), un * (energy(w) + w.p), w.p);
}
fn riemann(l: S, r: S, n: vec3<f32>, keep: f32) -> Two {
  let ul = dot(l.a.yzw, n); let ur = dot(r.a.yzw, n);
  let cl = sqrt(q.g * l.p / l.a.x); let cr = sqrt(q.g * r.p / r.a.x);
  let rl = sqrt(l.a.x); let rr = sqrt(r.a.x);
  let ua = (rl * ul + rr * ur) / (rl + rr);
  let ca = sqrt((rl * cl * cl + rr * cr * cr) / (rl + rr) + 0.5 * rl * rr / ((rl + rr) * (rl + rr)) * (ur - ul) * (ur - ul));
  let sl = min(ul - cl, ua - ca); let sr = max(ur + cr, ua + ca);
  let fl = pflux(l, n); let fr = pflux(r, n);
  if (sl >= 0.0) { return fl; }
  if (sr <= 0.0) { return fr; }
  let el = energy(l); let er = energy(r);
  let z = 1.0 / (sr - sl);
  let hll = Two(z * (sr * fl.f - sl * fr.f + sl * sr * (r.a.x * vec4(1.0, r.a.yzw) - l.a.x * vec4(1.0, l.a.yzw))),
                z * (sr * fl.e - sl * fr.e + sl * sr * (er - el)), z * (sr * fl.p - sl * fr.p));
  if (keep <= 0.0) { return hll; }
  let ml = l.a.x * (sl - ul); let mr = r.a.x * (sr - ur);
  let sm = (r.p - l.p + ml * ul - mr * ur) / (ml - mr);
  var o: Two;
  if (sm >= 0.0) {
    let f = ml / (sl - sm); let ps = l.p + ml * (sm - ul);
    o = Two(sm * f * vec4(1.0, l.a.yzw + (sm - ul) * n), sm * (f * (el / l.a.x + (sm - ul) * (sm + l.p / ml)) + ps), ps);
  } else {
    let f = mr / (sr - sm); let ps = r.p + mr * (sm - ur);
    o = Two(sm * f * vec4(1.0, r.a.yzw + (sm - ur) * n), sm * (f * (er / r.a.x + (sm - ur) * (sm + r.p / mr)) + ps), ps);
  }
  return Two(mix(hll.f, o.f, keep), mix(hll.e, o.e, keep), mix(hll.p, o.p, keep));
}

// The state at a face from the cell o behind it: D is the change to the cell beyond, H the slope along the same line, s how far along
// the face sits, T the change from there sideways to the face's middle
fn lim(D: vec4<f32>, H: vec4<f32>, T: vec4<f32>, s: f32) -> vec4<f32> {
  let b = 2.0 * H - D;
  let m = select(vec4(0.0), D * b * (D + b) / (D * D + b * b + 1e-20), D * b > vec4(0.0));
  return s * m + min(abs(m) / (abs(D) + 1e-12), vec4(1.0)) * T;
}
fn reach(o: S, D: S, H: S, T: S, s: f32) -> S {
  let w = S(o.a + lim(D.a, H.a, T.a, s), o.p + lim(vec4(D.p), vec4(H.p), vec4(T.p), s).x);
  if (w.a.x < 0.2 * o.a.x || w.p < 0.2 * o.p || w.a.x > 3.0 * o.a.x || w.p > 5.0 * o.p) { return o; }
  return w;
}

struct Out { w: S, k: vec2<f32> };
fn beyond(c: u32, n: vec3<f32>, e: u32) -> Out {
  let w = at(c); let un = dot(w.a.yzw, n); let a = sqrt(q.g * w.p / w.a.x);
  if (un > a) { return Out(w, tk(c)); }
  var p = q.pa; var ub = un;
  if (un < 0.0) { p = max(q.pa * (1.0 - 0.5 * un * un / (q.R * q.Ta)), 0.5 * q.pa); }
  if (q.hush > 0.0) {
    let z = w.a.x * a;
    let share = clamp(1.5 - abs(un) / (0.1 * a), 0.0, 1.0);
    let o = clamp(0.5 * (w.p - p + z * (un - Un[e])), -0.3 * q.pa, 0.3 * q.pa);
    ub = un + share * (w.p - p - o) / z;
    p += share * o;
  }
  if (ub > 0.0) { return Out(S(vec4(p / (q.R * temp(w)), w.a.yzw + (ub - un) * n), p), tk(c)); }
  return Out(S(vec4(p / (q.R * q.Ta), ub * n), p), vec2(q.k_far, q.w_far));
}

@compute @workgroup_size(64)
fn flux(@builtin(global_invocation_id) h: vec3<u32>) {
  let e = h.x + h.y * ROW; if (e >= q.nf) { return; }
  let i = Fi[e]; let a = i.x; let n = Fn[e].xyz; let kind = i.z;
  if (kind == WALL || kind == SLIP) { return; }
  let wa = at(a); let ka = tk(a);
  if (kind != INNER) {
    var o: Two; var ko = ka; let fx = S(q.fix, q.fix_p);
    if (kind == OPEN) {
      let b = beyond(a, n, e); o = riemann(wa, b.w, n, 0.0); if (o.f.x < 0.0) { ko = b.k; }
    } else if (kind == STREAM) {
      o = riemann(wa, fx, n, 0.0); if (o.f.x < 0.0) { ko = vec2(q.k_in, q.w_in); }
    } else {                                              // a chamber at rest feeds this edge: the wave leaving upstream sets the speed
      let gm = q.g; let t0 = q.fix_p / q.fix.x;
      let m = clamp(sqrt(max(2.0 / (gm - 1.0) * (pow(max(q.fix_p / wa.p, 1.0), (gm - 1.0) / gm) - 1.0), 0.0)), 0.0, 1.0);
      let z = 1.0 + 0.5 * (gm - 1.0) * m * m;
      let u = 0.5 * (m * sqrt(gm * t0 / z) - dot(wa.a.yzw, n));
      o = pflux(S(vec4(q.fix.x * pow(z, -1.0 / (gm - 1.0)), -u * n), q.fix_p * pow(z, -gm / (gm - 1.0))), n);
      if (o.f.x < 0.0) { ko = vec2(q.k_in, q.w_in); }
    }
    Fo[2u * e] = o.f; Fo[2u * e + 1u] = vec4(o.e, o.p, o.f.x * ko); Fs[e] = abs(dot(wa.a.yzw, n)) + sqrt(q.g * wa.p / wa.a.x);
    return;
  }
  let far = (i.w & 2u) != 0u;
  let b = i.y; let wb = at_(b, far); let kb = tk(b); let d = Fd[e].xyz; let s = Fd[e].w; let t = Ft[e].xyz;
  let D = S(wb.a - wa.a, wb.p - wa.p);
  let lay = (i.w & 1u) != 0u; let da = along(a, d, lay); let db = along(b, d, lay);
  let l = reach(wa, D, slope(a, da), slope(a, along(a, t, lay)), s);
  let r = reach(wb, S(-D.a, -D.p), slope_(b, -db, far), slope_(b, along(b, t, lay), far), 1.0 - s);
  let lo = min(Lh[a].x, Lh[b].x); let hi = max(Lh[a].y, Lh[b].y);
  var o = riemann(l, r, n, clamp((lo / hi - 0.4) / 0.3, 0.0, 1.0));
  var ko = o.f.x * select(kb, ka, o.f.x > 0.0);
  let am = 0.5 * (sqrt(q.g * wa.p / wa.a.x) + sqrt(q.g * wb.p / wb.a.x));
  var fast = 0.5 * abs(dot(wa.a.yzw + wb.a.yzw, n)) + am;
  if (q.viscous == 1u) {
    let dn = max(dot(d, n), 0.3 * length(d));
    let Ta = temp(wa); let Tb = temp(wb);
    let mu = visc(0.5 * (Ta + Tb));
    var mt = 0.0; var F1 = 0.0;
    if (q.turb == 1u) { mt = mix(N[a].x, N[b].x, s); F1 = 0.5 * (N[a].y + N[b].y); }
    let me = mu + mt;
    // rows are the slopes of velocity along x, y and z
    var hx = G[6u * b].yzw; var hy = G[6u * b + 1u].yzw; var hz = G[6u * b + 2u].yzw;
    if (far) { hx = slope_(b, vec3(1.0, 0.0, 0.0), true).a.yzw; hy = slope_(b, vec3(0.0, 1.0, 0.0), true).a.yzw; hz = slope_(b, vec3(0.0, 0.0, 1.0), true).a.yzw; }
    var gx = 0.5 * (G[6u * a].yzw + hx); var gy = 0.5 * (G[6u * a + 1u].yzw + hy); var gz = 0.5 * (G[6u * a + 2u].yzw + hz);
    let miss = (D.a.yzw - 0.5 * (slope(a, da).a.yzw + slope_(b, db, far).a.yzw)) / dn;         // so that the slope along a to b is the difference between them
    gx += miss * n.x; gy += miss * n.y; gz += miss * n.z;
    let v = mix(wa.a.yzw, wb.a.yzw, s);
    let dv = gx.x + gy.y + gz.z;
    let tau = me * (gx * n.x + gy * n.y + gz * n.z + vec3(dot(gx, n), dot(gy, n), dot(gz, n)) - 2.0 / 3.0 * dv * n);
    let de = mu / q.Pr + mt / PRT;
    o.f -= vec4(0.0, tau); o.e -= dot(tau, v) + de * q.g * q.R / (q.g - 1.0) * (Tb - Ta) / dn;
    if (q.turb == 1u) {
      let sg = vec2(mix(1.0, 0.85, F1), mix(0.856, 0.5, F1));
      ko -= (vec2(mu) + sg * mt) * vec2(1.0, steep(ka.y, kb.y, s)) * (kb - ka) / dn;
    }
    fast += 2.0 * (mu / q.Pr + mt / PRT) * q.g / (min(wa.a.x, wb.a.x) * dn);
  }
  Fo[2u * e] = o.f; Fo[2u * e + 1u] = vec4(o.e, o.p, ko); Fs[e] = fast;
}

// Beside a wall omega falls as 1 / y2, too steep for straight lines between cells (see simple.wgsl): omega^-1/2 is straight there instead
fn curl(w: f32) -> f32 { return 1.0 / sqrt(w); }
fn steep(wa: f32, wb: f32, s: f32) -> f32 {               // the true spreading through a face against the straight line's
  let a = curl(wa); let b = curl(wb); let f = mix(a, b, s);
  return 2.0 * (a / f) * (a / f) * (b / f) * (b / (a + b));
}

// Friction from the speed sp at y+ per unit friction speed `per`, by Reichardt's law, good from the wall itself out through the log layer
fn uplus(y: f32) -> f32 { return log(1.0 + KAP * y) / KAP + 7.8 * (1.0 - exp(-y / 11.0) - y / 11.0 * exp(-y / 3.0)); }
fn tplus(y: f32) -> f32 {                                 // Kader's law for heat
  let g = 0.01 * pow(q.Pr * y, 4.0) / (1.0 + 5.0 * q.Pr * q.Pr * q.Pr * y);
  let b = pow(3.85 * pow(q.Pr, 1.0 / 3.0) - 1.3, 2.0) + 2.12 * log(q.Pr);
  return q.Pr * y * exp(-g) + (2.12 * log(1.0 + y) + b) * exp(-1.0 / max(g, 1e-6));
}
// friction speed, y+, and the friction's and heat's coefficients against plain conduction across y
fn walled(c: u32, sp: f32, y: f32, Tw: f32) -> vec4<f32> {
  let T = temp(at(c)); let mu = visc(Tw); let d = T / Tw;
  let per = y * W[2u * c].x * select(d * log(d) / (d - 1.0), 1.0, abs(d - 1.0) < 1e-2) / mu;
  var ut = sqrt(sp / per);
  for (var n = 0; n < 8; n++) { ut = sqrt(ut * sp / uplus(max(ut * per, 1e-3))); }
  let uk = 0.5477 * sqrt(tk(c).x);
  if (uk * per > 11.0) { ut = max(ut, uk); }              // gas standing at a wall still rubs and heats it
  let yp = max(ut * per, 1e-3);
  return vec4(ut, yp, max(yp / uplus(yp), 1.0), max(q.Pr * yp / tplus(yp), 1.0));
}

@compute @workgroup_size(64)
fn step(@builtin(global_invocation_id) h: vec3<u32>) {
  let c = h.x + h.y * ROW; if (c >= q.nc) { return; }
  let w = at(c); let vel = w.a.yzw; let rho = w.a.x; let vol = C[c].x; let T = temp(w); let a = sqrt(q.g * w.p / rho);
  var f = vec4(0.0); var fe = vec3(0.0); var fast = 0.0;
  var sink = 0.0; var ksink = 0.0; var ww = 0.0; var pk = N[c].z; let g0 = curl(tk(c).y); var gs = vec2(g0);
  for (var m = Pt[c]; m < Pt[c + 1u]; m++) {
    let e = Ad[m].x; let i = Fi[e]; let n = Fn[e].xyz; let ar = Fn[e].w;
    if (i.z == WALL || i.z == SLIP) {
      let un = dot(vel, n);
      // what still runs into the wall at the wall: a radial flow beside a flat side, or one turning along a curve, meets nothing there
      let uf = un + dot(slope(c, Fd[e].xyz).a.yzw, n);
      let ps = max(w.p + rho * a * clamp(uf, min(un, 0.0), max(un, 0.0)), 0.2 * w.p);
      f -= vec4(0.0, (ps - w.p) * ar * n); fast += (abs(un) + a) * ar;
      if (i.z == WALL && q.viscous == 1u) {
        let y = max(dot(Fd[e].xyz, n), 1e-9); let sp = length(vel - un * n) + 1e-9;
        let Tw = select(q.Tw, bitcast<f32>(i.w), i.w != 0u);
        var mu = visc(T); var z = vec4(0.0, 0.0, 1.0, 1.0);
        if (q.turb == 1u) {
          mu = visc(Tw); z = walled(c, sp, y, Tw);
          let nu = visc(T) / rho;
          let lam = exp(-0.01 * z.y * z.y * z.y * z.y / (1.0 + 5.0 * z.y));   // 1 in the sublayer, 0 in the log layer
          let wl = z.x / (0.3 * KAP * y); let wv = 6.0 * nu / (0.075 * y * y);
          ww = max(ww, sqrt(wl * wl + wv * wv));
          pk = lam * pk + (1.0 - lam) * mu * z.z * sp / y * z.x / (KAP * y);
          ksink += lam * mu / y * ar * vol / rho;
        }
        sink += mu * z.z / y * ar * vol / rho;
        let cp = q.g * q.R / (q.g - 1.0);
        if (Tw > 0.0) { fe.x -= ar * cp * mu / q.Pr * z.w * (T - Tw) / y; }
        fast += 2.0 * mu * z.w * q.g / (q.Pr * rho * y) * ar;
      }
      continue;
    }
    if (q.turb == 1u && Ad[m].y != NONE) { let g = mix(g0, curl(tk(Ad[m].y & ~(TURN | BACK)).y), select(1.0 - Fd[e].w, Fd[e].w, i.x == c)); gs = vec2(min(gs.x, g), max(gs.y, g)); }
    let sg = select(-1.0, 1.0, i.x == c) * ar;
    let fo = Fo[2u * e]; let fp = Fo[2u * e + 1u];
    var push = fo.yzw + (fp.y - w.p) * n;
    if (i.x != c && (i.w & 2u) != 0u) { push = spin(push, -q.turn.w); }
    f -= sg * vec4(fo.x, push);      // the cell's own pressure closes to nothing, so only the difference counts
    fe -= sg * fp.xzw;
    fast += Fs[e] * ar;
  }
  var dt = q.dt;
  if (q.steady == 1u) {
    if (STAGE == 0u) { Dt[c] = q.cfl * 2.0 / (fast * vol); }
    dt = Dt[c];
  }
  let o = U0[2u * c]; let oe = U0[2u * c + 1u].xyz;
  var u = o; var ue = oe; if (STAGE == 1u) { u = U1[2u * c]; ue = U1[2u * c + 1u].xyz; }
  u += dt * vol * f; ue.x += dt * vol * fe.x;
  u = vec4(u.x, u.yzw / (1.0 + dt * sink));
  if (STAGE == 1u) { u = 0.5 * (o + u); ue.x = 0.5 * (oe.x + ue.x); }
  u.x = max(u.x, 1e-3);
  ue.x = max(ue.x, 0.5 * dot(u.yzw, u.yzw) / u.x + 1e-3 / (q.g - 1.0));
  if (q.turb == 1u) {
    let om = tk(c).y; let r = min(0.5 * (gs.y - gs.x) / g0, 0.6); let r1 = 1.0 - r * r;
    let bt = mix(0.0828, 0.075, N[c].y) * (1.0 + r * r / 3.0) / (r1 * r1 * r1);       // the mean of omega2 across the cell
    var k = ue.yz + dt * (vol * fe.yz + vec2(pk, N[c].w));
    k = max(k, vec2(0.0)) / vec2(1.0 + dt * (BS * om + ksink), 1.0 + dt * bt * om);
    if (STAGE == 1u) { k = 0.5 * (oe.yz + k); }
    if (ww > 0.0) { k.y = u.x * ww; }
    k = max(k, u.x * vec2(1e-12, 1e-6));
    ue = vec3(ue.x, k);
  }
  if (STAGE == 0u) { U1[2u * c] = u; U1[2u * c + 1u] = vec4(ue, 0.0); } else { U0[2u * c] = u; U0[2u * c + 1u] = vec4(ue, 0.0); }
}

@compute @workgroup_size(64)
fn rate(@builtin(global_invocation_id) h: vec3<u32>) {
  let c = h.x + h.y * ROW; if (c >= q.nc) { return; }
  let w = at(c); var s = 0.0;
  for (var m = Pt[c]; m < Pt[c + 1u]; m++) {
    let e = Ad[m].x; let ar = Fn[e].w;
    if (Fi[e].z == WALL || Fi[e].z == SLIP) {
      s += (length(w.a.yzw) + sqrt(q.g * w.p / w.a.x)) * ar;
      if (Fi[e].z == WALL && q.viscous == 1u) { s += 4.0 * visc(temp(w)) / (w.a.x * max(dot(Fd[e].xyz, Fn[e].xyz), 1e-9)) * ar; }
    } else { s += Fs[e] * ar; }
  }
  s *= 0.5 * C[c].x;
  if (!(s < 1e9)) { s = 1e9; }
  atomicMax(&top[0], u32(s));
}

@compute @workgroup_size(64)
fn add(@builtin(global_invocation_id) h: vec3<u32>) {
  let c = h.x + h.y * ROW; if (c >= q.nc) { return; }
  M[2u * c] += W[2u * c]; M[2u * c + 1u] += W[2u * c + 1u];
  if (q.hush <= 0.0) { return; }
  for (var m = Pt[c]; m < Pt[c + 1u]; m++) {
    let e = Ad[m].x;
    if (Fi[e].z == OPEN) { Un[e] += select(min(5.0 * q.dt / q.hush, 1.0), 0.01, q.steady == 1u) * (dot(W[2u * c].yzw, Fn[e].xyz) - Un[e]); }
  }
}
