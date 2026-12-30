// Compressible flow with k-omega SST on any mesh of polygons (streamwise/mesh.py: layers on the walls, split squares elsewhere). Finite
// volume: slopes by least squares, face states limited by van Albada, HLLC with HLL at strong shocks, two-stage Runge-Kutta. With
// `steady` every cell takes its own step, so thin wall layers cost no more steps than the rest; only the settled answer then means anything.
// Units: m, km/s, kg/m3, MPa, ms, 1000 K. Axisymmetric or planar is in the areas and volumes handed in.
struct P {
  nc: u32, nf: u32, viscous: u32, turb: u32,
  g: f32, R: f32, As: f32, Ts: f32,
  Pr: f32, pa: f32, Ta: f32, Tw: f32,
  k_in: f32, w_in: f32, k_far: f32, w_far: f32,
  fix: vec4<f32>,                                         // rho, u, v, p: a fixed stream, or the chamber's rest state in x and w
  dt: f32, cfl: f32, hush: f32, steady: u32,
};
const INNER = 0u; const CHAMBER = 1u; const OPEN = 2u; const WALL = 3u; const SLIP = 4u; const STREAM = 5u;
const NONE = 0xffffffffu;
const BS = 0.09; const A1 = 0.31; const KAP = 0.41; const PRT = 0.85;

@group(0) @binding(0) var<uniform> q: P;
@group(0) @binding(1) var<storage, read> C: array<vec4<f32>>;      // 1/volume, hoop area, wall distance, 1/r (0 when planar)
@group(0) @binding(2) var<storage, read> Pt: array<u32>;           // where each cell's faces start in Ad
@group(0) @binding(3) var<storage, read> Ad: array<vec2<u32>>;     // face, cell beyond it (NONE at an edge)
@group(0) @binding(4) var<storage, read> Lc: array<vec2<f32>>;     // that neighbour's share of the slope
@group(0) @binding(5) var<storage, read> Fi: array<vec4<u32>>;     // cell a, cell b, kind
@group(0) @binding(6) var<storage, read> Fn: array<vec4<f32>>;     // unit normal a to b, area, where along a to b the face sits
@group(0) @binding(7) var<storage, read> Fd: array<vec4<f32>>;     // a to b (to the face at an edge); from that line to the face's middle
@group(0) @binding(8) var<storage, read_write> U0: array<vec4<f32>>;
@group(0) @binding(9) var<storage, read_write> U1: array<vec4<f32>>;
@group(0) @binding(10) var<storage, read_write> K0: array<vec2<f32>>;
@group(0) @binding(11) var<storage, read_write> K1: array<vec2<f32>>;
@group(0) @binding(12) var<storage, read_write> W: array<vec4<f32>>;   // rho, u, v, p
@group(0) @binding(13) var<storage, read_write> K: array<vec2<f32>>;
@group(0) @binding(14) var<storage, read_write> Gx: array<vec4<f32>>;
@group(0) @binding(15) var<storage, read_write> Gr: array<vec4<f32>>;
@group(0) @binding(16) var<storage, read_write> Gk: array<vec4<f32>>;  // slopes of k, omega along x, then r
@group(0) @binding(17) var<storage, read_write> Lh: array<vec2<f32>>;  // least and most pressure of a cell and its neighbours
@group(0) @binding(18) var<storage, read_write> N: array<vec4<f32>>;   // mu_t, F1, source of k, source of omega
@group(0) @binding(19) var<storage, read_write> Fo: array<vec4<f32>>;  // mass, momentum without pressure, energy
@group(0) @binding(20) var<storage, read_write> Fk: array<vec4<f32>>;  // k, omega, pressure, fastest speed
@group(0) @binding(21) var<storage, read_write> Dt: array<f32>;
@group(0) @binding(22) var<storage, read_write> M: array<vec4<f32>>;
@group(0) @binding(23) var<storage, read_write> top: array<atomic<u32>>;
@group(0) @binding(24) var<storage, read_write> Un: array<f32>;        // open edges: slow mean outward speed
override STAGE: u32 = 0u;

fn visc(T: f32) -> f32 { return q.As * sqrt(T) * T / (T + q.Ts); }
fn temp(w: vec4<f32>) -> f32 { return w.w / (w.x * q.R); }

@compute @workgroup_size(64)
fn prim(@builtin(global_invocation_id) h: vec3<u32>) {
  let c = h.x; if (c >= q.nc) { return; }
  var u = U0[c]; var k = K0[c];
  if (STAGE == 1u) { u = U1[c]; k = K1[c]; }
  let r = max(u.x, 1e-4); let v = u.yz / r;
  W[c] = vec4(r, v, max((q.g - 1.0) * (u.w - 0.5 * r * dot(v, v)), 1e-4));
  K[c] = max(k / r, vec2(1e-12, 1e-6));
}

@compute @workgroup_size(64)
fn grad(@builtin(global_invocation_id) h: vec3<u32>) {
  let c = h.x; if (c >= q.nc) { return; }
  var gx = vec4(0.0); var gr = vec4(0.0); var gk = vec4(0.0);
  let w = W[c]; let k = K[c]; var lh = vec2(w.w);
  for (var n = Pt[c]; n < Pt[c + 1u]; n++) {
    let b = Ad[n].y; if (b == NONE) { continue; }
    let d = W[b] - w; let e = K[b] - k; let l = Lc[n];
    gx += l.x * d; gr += l.y * d; gk += vec4(l.x * e, l.y * e);
    lh = vec2(min(lh.x, W[b].w), max(lh.y, W[b].w));
  }
  Gx[c] = gx; Gr[c] = gr; Gk[c] = gk; Lh[c] = lh;
}

@compute @workgroup_size(64)
fn turb(@builtin(global_invocation_id) h: vec3<u32>) {
  let c = h.x; if (c >= q.nc) { return; }
  let w = W[c]; let k = K[c].x; let om = K[c].y; let y = C[c].z;
  let nu = visc(temp(w)) / w.x;
  let gx = Gx[c]; let gr = Gr[c]; let gk = Gk[c];
  let hoop = w.z * C[c].w;
  let dv = gx.y + gr.z + hoop;
  let S2 = 2.0 * (gx.y * gx.y + gr.z * gr.z + hoop * hoop) + (gx.z + gr.y) * (gx.z + gr.y);
  let cd = 2.0 * 0.856 * dot(gk.xz, gk.yw) / om;
  let a0 = max(sqrt(k) / (BS * om * y), 500.0 * nu / (y * y * om));
  let a1 = min(min(a0, 4.0 * 0.856 * k / (max(cd, 1e-16) * y * y)), 10.0);
  let F1 = tanh(min(a1 * a1 * a1 * a1, 20.0));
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

// A state's flux across the normal n: mass, momentum without pressure, energy; pressure travels apart (see `step`)
struct Two { f: vec4<f32>, p: f32 };
fn energy(w: vec4<f32>) -> f32 { return w.w / (q.g - 1.0) + 0.5 * w.x * dot(w.yz, w.yz); }
fn pflux(w: vec4<f32>, n: vec2<f32>) -> Two {
  let un = dot(w.yz, n);
  return Two(vec4(w.x * un, w.x * un * w.yz, un * (energy(w) + w.w)), w.w);
}
fn cons(w: vec4<f32>) -> vec4<f32> { return vec4(w.x, w.x * w.yz, energy(w)); }
fn riemann(l: vec4<f32>, r: vec4<f32>, n: vec2<f32>, keep: f32) -> Two {
  let ul = dot(l.yz, n); let ur = dot(r.yz, n);
  let cl = sqrt(q.g * l.w / l.x); let cr = sqrt(q.g * r.w / r.x);
  let rl = sqrt(l.x); let rr = sqrt(r.x);
  let ua = (rl * ul + rr * ur) / (rl + rr);
  let ca = sqrt((rl * cl * cl + rr * cr * cr) / (rl + rr) + 0.5 * rl * rr / ((rl + rr) * (rl + rr)) * (ur - ul) * (ur - ul));
  let sl = min(ul - cl, ua - ca); let sr = max(ur + cr, ua + ca);
  let fl = pflux(l, n); let fr = pflux(r, n);
  if (sl >= 0.0) { return fl; }
  if (sr <= 0.0) { return fr; }
  let ql = cons(l); let qr = cons(r);
  let z = 1.0 / (sr - sl);
  let hll = Two(z * (sr * fl.f - sl * fr.f + sl * sr * (qr - ql)), z * (sr * fl.p - sl * fr.p));
  if (keep <= 0.0) { return hll; }
  let ml = l.x * (sl - ul); let mr = r.x * (sr - ur);
  let sm = (r.w - l.w + ml * ul - mr * ur) / (ml - mr);
  var o: Two;
  if (sm >= 0.0) {
    let f = ml / (sl - sm); let ps = l.w + ml * (sm - ul);
    let s = vec4(f, f * (l.yz + (sm - ul) * n), f * (ql.w / l.x + (sm - ul) * (sm + l.w / ml)));
    o = Two(vec4(sm * s.x, sm * s.yz, sm * (s.w + ps)), ps);
  } else {
    let f = mr / (sr - sm); let ps = r.w + mr * (sm - ur);
    let s = vec4(f, f * (r.yz + (sm - ur) * n), f * (qr.w / r.x + (sm - ur) * (sm + r.w / mr)));
    o = Two(vec4(sm * s.x, sm * s.yz, sm * (s.w + ps)), ps);
  }
  return Two(mix(hll.f, o.f, keep), mix(hll.p, o.p, keep));
}

// The state at a face from the cell o behind it: D is the change to the cell beyond, G the slope along the same line, s how far along
// the face sits, T the change from there sideways to the face's middle
fn reach(o: vec4<f32>, D: vec4<f32>, G: vec4<f32>, T: vec4<f32>, s: f32) -> vec4<f32> {
  let b = 2.0 * G - D;
  let m = select(vec4(0.0), D * b * (D + b) / (D * D + b * b + 1e-20), D * b > vec4(0.0));
  let phi = min(abs(m) / (abs(D) + 1e-12), vec4(1.0));
  let w = o + s * m + phi * T;
  if (w.x < 0.2 * o.x || w.w < 0.2 * o.w || w.x > 3.0 * o.x || w.w > 5.0 * o.w) { return o; }
  return w;
}

struct Out { w: vec4<f32>, k: vec2<f32> };
fn beyond(c: u32, n: vec2<f32>, e: u32) -> Out {
  let w = W[c]; let un = dot(w.yz, n); let a = sqrt(q.g * w.w / w.x);
  if (un > a) { return Out(w, K[c]); }
  var p = q.pa; var ub = un;
  if (un < 0.0) { p = max(q.pa * (1.0 - 0.5 * un * un / (q.R * q.Ta)), 0.5 * q.pa); }
  if (q.hush > 0.0) {
    let z = w.x * a;
    let share = clamp(1.5 - abs(un) / (0.1 * a), 0.0, 1.0);
    let o = clamp(0.5 * (w.w - p + z * (un - Un[e])), -0.3 * q.pa, 0.3 * q.pa);
    ub = un + share * (w.w - p - o) / z;
    p += share * o;
  }
  if (ub > 0.0) { return Out(vec4(p / (q.R * temp(w)), w.yz + (ub - un) * n, p), K[c]); }
  return Out(vec4(p / (q.R * q.Ta), ub * n, p), vec2(q.k_far, q.w_far));
}

@compute @workgroup_size(64)
fn flux(@builtin(global_invocation_id) h: vec3<u32>) {
  let e = h.x; if (e >= q.nf) { return; }
  let i = Fi[e]; let a = i.x; let n = Fn[e].xy; let kind = i.z;
  if (kind == WALL || kind == SLIP) { return; }
  let wa = W[a];
  if (kind != INNER) {
    var o: Two; var ko = K[a];
    if (kind == OPEN) {
      let b = beyond(a, n, e); o = riemann(wa, b.w, n, 0.0); if (o.f.x < 0.0) { ko = b.k; }
    } else if (kind == STREAM) {
      o = riemann(wa, q.fix, n, 0.0); if (o.f.x < 0.0) { ko = vec2(q.k_in, q.w_in); }
    } else {                                              // a chamber at rest feeds this edge: the wave leaving upstream sets the speed
      let gm = q.g; let t0 = q.fix.w / q.fix.x;
      let m = clamp(sqrt(max(2.0 / (gm - 1.0) * (pow(max(q.fix.w / wa.w, 1.0), (gm - 1.0) / gm) - 1.0), 0.0)), 0.0, 1.0);
      let z = 1.0 + 0.5 * (gm - 1.0) * m * m;
      let u = 0.5 * (m * sqrt(gm * t0 / z) - dot(wa.yz, n));
      o = pflux(vec4(q.fix.x * pow(z, -1.0 / (gm - 1.0)), -u * n, q.fix.w * pow(z, -gm / (gm - 1.0))), n);
      if (o.f.x < 0.0) { ko = vec2(q.k_in, q.w_in); }
    }
    Fo[e] = o.f; Fk[e] = vec4(o.f.x * ko, o.p, abs(dot(wa.yz, n)) + sqrt(q.g * wa.w / wa.x));
    return;
  }
  let b = i.y; let wb = W[b]; let d = Fd[e].xy; let t = Fd[e].zw; let s = Fn[e].w;
  let D = wb - wa;
  let l = reach(wa, D, Gx[a] * d.x + Gr[a] * d.y, Gx[a] * t.x + Gr[a] * t.y, s);
  let r = reach(wb, -D, -(Gx[b] * d.x + Gr[b] * d.y), Gx[b] * t.x + Gr[b] * t.y, 1.0 - s);
  let lo = min(Lh[a].x, Lh[b].x); let hi = max(Lh[a].y, Lh[b].y);
  var o = riemann(l, r, n, clamp((lo / hi - 0.4) / 0.3, 0.0, 1.0));
  var ko = o.f.x * select(K[b], K[a], o.f.x > 0.0);
  let am = 0.5 * (sqrt(q.g * wa.w / wa.x) + sqrt(q.g * wb.w / wb.x));
  var fast = 0.5 * abs(dot(wa.yz + wb.yz, n)) + am;
  if (q.viscous == 1u) {
    let dn = max(dot(d, n), 0.3 * length(d));
    let Ta = temp(wa); let Tb = temp(wb);
    let mu = visc(0.5 * (Ta + Tb));
    var mt = 0.0; var F1 = 0.0;
    if (q.turb == 1u) { mt = mix(N[a].x, N[b].x, s); F1 = 0.5 * (N[a].y + N[b].y); }
    let me = mu + mt;
    var gx = 0.5 * (Gx[a].yz + Gx[b].yz); var gr = 0.5 * (Gr[a].yz + Gr[b].yz);
    let miss = (D.yz - gx * d.x - gr * d.y) / dn;         // so that the slope along a to b is the difference between them
    gx += miss * n.x; gr += miss * n.y;
    let v = mix(wa.yz, wb.yz, s);
    let dv = gx.x + gr.y + v.y * 0.5 * (C[a].w + C[b].w);
    let sh = me * (gr.x + gx.y);
    let tau = vec2(me * (2.0 * gx.x - 2.0 / 3.0 * dv) * n.x + sh * n.y, sh * n.x + me * (2.0 * gr.y - 2.0 / 3.0 * dv) * n.y);
    let de = mu / q.Pr + mt / PRT;
    o.f -= vec4(0.0, tau, dot(tau, v) + de * q.g * q.R / (q.g - 1.0) * (Tb - Ta) / dn);
    if (q.turb == 1u) {
      let sg = vec2(mix(1.0, 0.85, F1), mix(0.856, 0.5, F1));
      ko -= (vec2(mu) + sg * mt) * vec2(1.0, steep(K[a].y, K[b].y, s)) * (K[b] - K[a]) / dn;
    }
    fast += 2.0 * (mu / q.Pr + mt / PRT) * q.g / (min(wa.x, wb.x) * dn);
  }
  Fo[e] = o.f; Fk[e] = vec4(ko, o.p, fast);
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
fn walled(c: u32, sp: f32, y: f32) -> vec4<f32> {
  let T = temp(W[c]); let mu = visc(q.Tw); let d = T / q.Tw;
  let per = y * W[c].x * select(d * log(d) / (d - 1.0), 1.0, abs(d - 1.0) < 1e-2) / mu;
  var ut = sqrt(sp / per);
  for (var n = 0; n < 8; n++) { ut = sqrt(ut * sp / uplus(max(ut * per, 1e-3))); }
  let uk = 0.5477 * sqrt(K[c].x);
  if (uk * per > 11.0) { ut = max(ut, uk); }              // gas standing at a wall still rubs and heats it
  let yp = max(ut * per, 1e-3);
  return vec4(ut, yp, max(yp / uplus(yp), 1.0), max(q.Pr * yp / tplus(yp), 1.0));
}

@compute @workgroup_size(64)
fn step(@builtin(global_invocation_id) h: vec3<u32>) {
  let c = h.x; if (c >= q.nc) { return; }
  let w = W[c]; let vol = C[c].x; let T = temp(w);
  var f = vec4(0.0); var fk = vec2(0.0); var fast = 0.0;
  var sink = 0.0; var ksink = 0.0; var ww = 0.0; var pk = N[c].z; let g0 = curl(K[c].y); var gs = vec2(g0);
  for (var m = Pt[c]; m < Pt[c + 1u]; m++) {
    let e = Ad[m].x; let i = Fi[e]; let n = Fn[e].xy; let ar = Fn[e].z;
    if (i.z == WALL || i.z == SLIP) {
      let un = dot(w.yz, n); let a = sqrt(q.g * w.w / w.x);
      let ps = max(w.w + w.x * a * un, 0.2 * w.w);
      f -= vec4(0.0, (ps - w.w) * ar * n, 0.0); fast += (abs(un) + a) * ar;
      if (i.z == WALL && q.viscous == 1u) {
        let y = max(dot(Fd[e].xy, n), 1e-9); let sp = length(w.yz - un * n) + 1e-9;
        var mu = visc(T); var z = vec4(0.0, 0.0, 1.0, 1.0);
        if (q.turb == 1u) {
          mu = visc(q.Tw); z = walled(c, sp, y);
          let nu = visc(T) / w.x;
          let lam = exp(-0.01 * z.y * z.y * z.y * z.y / (1.0 + 5.0 * z.y));   // 1 in the sublayer, 0 in the log layer
          let wl = z.x / (0.3 * KAP * y); let wv = 6.0 * nu / (0.075 * y * y);
          ww = max(ww, sqrt(wl * wl + wv * wv));
          pk = lam * pk + (1.0 - lam) * mu * z.z * sp / y * z.x / (KAP * y);
          ksink += lam * mu / y * ar * vol / w.x;
        }
        sink += mu * z.z / y * ar * vol / w.x;
        let cp = q.g * q.R / (q.g - 1.0);
        if (q.Tw > 0.0) { f.w -= ar * cp * mu / q.Pr * z.w * (T - q.Tw) / y; }
        fast += 2.0 * mu * z.w * q.g / (q.Pr * w.x * y) * ar;
      }
      continue;
    }
    if (q.turb == 1u && Ad[m].y != NONE) { let g = mix(g0, curl(K[Ad[m].y].y), select(1.0 - Fn[e].w, Fn[e].w, i.x == c)); gs = vec2(min(gs.x, g), max(gs.y, g)); }
    let sg = select(-1.0, 1.0, i.x == c) * ar;
    f -= sg * Fo[e]; fk -= sg * Fk[e].xy;
    let push = (Fk[e].z - w.w) * sg;                      // the cell's own pressure closes to nothing with the hoop's, so only the difference counts
    f.y -= push * n.x; f.z -= push * n.y;
    fast += Fk[e].w * ar;
  }
  if (q.viscous == 1u && C[c].y > 0.0) {
    let hs = w.z * C[c].w;
    f.z -= C[c].y * (visc(T) + select(0.0, N[c].x, q.turb == 1u)) * (2.0 * hs - 2.0 / 3.0 * (Gx[c].y + Gr[c].z + hs));
  }
  var dt = q.dt;
  if (q.steady == 1u) {
    if (STAGE == 0u) { Dt[c] = q.cfl * 2.0 / (fast * vol); }
    dt = Dt[c];
  }
  var u = U0[c]; if (STAGE == 1u) { u = U1[c]; }
  u += dt * vol * f;
  u = vec4(u.x, u.yz / (1.0 + dt * sink), u.w);
  if (STAGE == 1u) { u = 0.5 * (U0[c] + u); }
  u.x = max(u.x, 1e-3);
  u.w = max(u.w, 0.5 * dot(u.yz, u.yz) / u.x + 1e-3 / (q.g - 1.0));
  if (q.turb == 1u) {
    var k = K0[c]; if (STAGE == 1u) { k = K1[c]; }
    let om = K[c].y; let r = min(0.5 * (gs.y - gs.x) / g0, 0.6); let r1 = 1.0 - r * r;
    let bt = mix(0.0828, 0.075, N[c].y) * (1.0 + r * r / 3.0) / (r1 * r1 * r1);       // the mean of omega2 across the cell
    k += dt * (vol * fk + vec2(pk, N[c].w));
    k = max(k, vec2(0.0)) / vec2(1.0 + dt * (BS * om + ksink), 1.0 + dt * bt * om);
    if (STAGE == 1u) { k = 0.5 * (K0[c] + k); }
    if (ww > 0.0) { k.y = u.x * ww; }
    k = max(k, u.x * vec2(1e-12, 1e-6));
    if (STAGE == 0u) { K1[c] = k; } else { K0[c] = k; }
  }
  if (STAGE == 0u) { U1[c] = u; } else { U0[c] = u; }
}

@compute @workgroup_size(64)
fn rate(@builtin(global_invocation_id) h: vec3<u32>) {
  let c = h.x; if (c >= q.nc) { return; }
  var s = 0.0;
  for (var m = Pt[c]; m < Pt[c + 1u]; m++) {
    let e = Ad[m].x; let ar = Fn[e].z;
    if (Fi[e].z == WALL || Fi[e].z == SLIP) {
      s += (length(W[c].yz) + sqrt(q.g * W[c].w / W[c].x)) * ar;
      if (Fi[e].z == WALL && q.viscous == 1u) { s += 4.0 * visc(temp(W[c])) / (W[c].x * dot(Fd[e].xy, Fn[e].xy)) * ar; }
    } else { s += Fk[e].w * ar; }
  }
  s *= 0.5 * C[c].x;
  if (!(s < 1e9)) { s = 1e9; }
  atomicMax(&top[0], u32(s));
}

@compute @workgroup_size(64)
fn add(@builtin(global_invocation_id) h: vec3<u32>) {
  let c = h.x; if (c >= q.nc) { return; }
  M[c] += W[c];
  if (q.hush <= 0.0) { return; }
  for (var m = Pt[c]; m < Pt[c + 1u]; m++) {
    let e = Ad[m].x;
    if (Fi[e].z == OPEN) { Un[e] += select(min(5.0 * q.dt / q.hush, 1.0), 0.01, q.steady == 1u) * (dot(W[c].yz, Fn[e].xy) - Un[e]); }
  }
}
