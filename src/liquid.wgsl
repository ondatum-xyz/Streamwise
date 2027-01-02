// Liquid (or slow gas), steady or in time, with k-omega SST on the meshes of mesh3.wgsl: what its solver (simple.wgsl) shares, the fluid, slopes,
// turbulence and wall laws. The fluid sits near one pressure, so everything it is follows from its enthalpy: temperature, density,
// viscosity, conductivity and heat capacity come from a table (streamwise/liquid.py). Units: m, km/s, kg/m3, MPa, ms, 1000 K, so enthalpy in
// MJ/kg and heat in GW/m2. State: (density, velocity) and (pressure, k, omega, enthalpy); what is solved for: (pressure, velocity) and
// (enthalpy, k, omega, -).
struct P {
  nc: u32, nf: u32, edges: u32, turb: u32,
  h0: f32, per_h: f32, last: f32, pa: f32,                // the table's first enthalpy, entries per MJ/kg and last entry's number
  h_in: f32, h_far: f32, Tw: f32, p0: f32,
  k_in: f32, w_in: f32, k_far: f32, w_far: f32,
  force: vec3<f32>, ks: f32,                              // a push on every m3 [MPa/m]; the walls' sand roughness [m]
  ease: f32, alike: f32, press: f32, keen: f32,          // how much of each round's change is taken: of speeds; how alike neighbours' speeds answer; of pressure; 1: speeds are carried by a third-order line (lim)
  turn: vec4<f32>,                                        // as in mesh3.wgsl
  spin: vec4<f32>,                                        // how fast the mesh itself turns about an axis through the origin [1/ms]
  time: vec4<f32>,                                        // a solve in time: rate of change = x (now - last step) + y (last step - the one before) [1/ms]; 0 when steady
};
const INNER = 0u; const CHAMBER = 1u; const OPEN = 2u; const WALL = 3u; const SLIP = 4u; const STREAM = 5u; const HEATED = 6u;
const NONE = 0xffffffffu; const TURN = 0x80000000u; const BACK = 0x40000000u;
const ROW = 4194240u;
const BS = 0.09; const A1 = 0.31; const KAP = 0.41; const PRT = 0.85;

@group(0) @binding(0) var<uniform> q: P;
@group(0) @binding(1) var<storage, read> C: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read> Pt: array<u32>;
@group(0) @binding(3) var<storage, read> Ad: array<vec2<u32>>;
@group(0) @binding(4) var<storage, read> Lc: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read> Fi: array<vec4<u32>>;     // cell a, cell b, kind; the edge's own number: wall temperature, wall heat, inflow speed or outside pressure
@group(0) @binding(6) var<storage, read> Fn: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read> Fd: array<vec4<f32>>;
@group(0) @binding(8) var<storage, read> Ft: array<vec4<f32>>;     // at a wall its own velocity instead; last, how fast the mesh itself moves through the face
@group(0) @binding(9) var<storage, read_write> U0: array<vec4<f32>>;
@group(0) @binding(10) var<storage, read_write> U1: array<vec4<f32>>;
@group(0) @binding(11) var<storage, read_write> W: array<vec4<f32>>;
@group(0) @binding(12) var<storage, read_write> G: array<vec4<f32>>;
@group(0) @binding(13) var<storage, read_write> Lh: array<vec2<f32>>;
@group(0) @binding(14) var<storage, read_write> N: array<vec4<f32>>;
@group(0) @binding(15) var<storage, read_write> Fo: array<vec4<f32>>;  // mass, momentum without pressure; heat, pressure, k, omega
@group(0) @binding(16) var<storage, read_write> Fs: array<f32>;
@group(0) @binding(18) var<storage, read_write> M: array<vec4<f32>>;
@group(0) @binding(20) var<storage, read_write> Un: array<f32>;
@group(0) @binding(21) var<storage, read> Up: array<vec4<f32>>;
@group(0) @binding(22) var<storage, read> Tab: array<vec4<f32>>;       // temperature, density, viscosity, conductivity; heat capacity
override STAGE: u32 = 0u;
// Two cells side by side in one wall layer (a face marked 1) see each other along their own wall: round a bend, the line between them
// leaves the layer by far more than its thickness
fn along(c: u32, v: vec3<f32>, layered: bool) -> vec3<f32> { let u = Up[c].xyz; return select(v, v - dot(v, u) * u, layered); }


fn fluid(h: f32) -> vec4<f32> {
  let x = clamp((h - q.h0) * q.per_h, 0.0, q.last - 0.001); let i = u32(x);
  return mix(Tab[2u * i], Tab[2u * i + 2u], x - f32(i));
}
fn heat_cap(h: f32) -> f32 {
  let x = clamp((h - q.h0) * q.per_h, 0.0, q.last - 0.001); let i = u32(x);
  return mix(Tab[2u * i + 1u].x, Tab[2u * i + 3u].x, x - f32(i));
}
fn slope(c: u32, d: vec3<f32>, z: u32) -> vec4<f32> { let i = 6u * c + z; return G[i] * d.x + G[i + 1u] * d.y + G[i + 2u] * d.z; }
fn spin(v: vec3<f32>, a: f32) -> vec3<f32> { let k = q.turn.xyz; return v * cos(a) + cross(k, v) * sin(a) + k * dot(k, v) * (1.0 - cos(a)); }
// The same for a cell beyond a turned side, seen from this one
fn at_(c: u32, far: bool) -> vec4<f32> { var w = W[2u * c]; if (far) { w = vec4(w.x, spin(w.yzw, q.turn.w)); } return w; }
fn slope_(c: u32, d: vec3<f32>, z: u32, far: bool) -> vec4<f32> {
  if (!far) { return slope(c, d, z); }
  let w = slope(c, spin(d, -q.turn.w), z); return select(w, vec4(w.x, spin(w.yzw, q.turn.w)), z == 0u);
}

@compute @workgroup_size(64)
fn prim(@builtin(global_invocation_id) h: vec3<u32>) {
  let c = h.x + h.y * ROW; if (c >= q.nc) { return; }
  var u = U0[2u * c]; var e = U0[2u * c + 1u];
  if (STAGE == 1u) { u = U1[2u * c]; e = U1[2u * c + 1u]; }
  W[2u * c] = vec4(fluid(e.x).y, u.yzw);
  W[2u * c + 1u] = vec4(u.x, max(e.yz, vec2(1e-14, 1e-6)), e.x);
}

@compute @workgroup_size(64)
fn grad(@builtin(global_invocation_id) h: vec3<u32>) {
  let c = h.x + h.y * ROW; if (c >= q.nc) { return; }
  var g: array<vec4<f32>, 6>;
  let w = W[2u * c]; let e = W[2u * c + 1u];
  for (var n = Pt[c]; n < Pt[c + 1u]; n++) {
    let to = Ad[n].y; if (to == NONE) { continue; }
    let b = to & ~(TURN | BACK); var x = W[2u * b];
    if (b != to) { x = vec4(x.x, spin(x.yzw, select(-q.turn.w, q.turn.w, (to & TURN) != 0u))); }
    let d = x - w; let z = W[2u * b + 1u] - e; let l = Lc[n];
    g[0] += l.x * d; g[1] += l.y * d; g[2] += l.z * d;
    g[3] += l.x * z; g[4] += l.y * z; g[5] += l.z * z;
  }
  for (var i = 0u; i < 6u; i++) { G[6u * c + i] = g[i]; }
}

@compute @workgroup_size(64)
fn turb(@builtin(global_invocation_id) h: vec3<u32>) {
  let c = h.x + h.y * ROW; if (c >= q.nc) { return; }
  let e = W[2u * c + 1u]; let k = e.y; let om = e.z; let y = C[c].y; let rho = W[2u * c].x;
  let nu = fluid(e.w).z / rho;
  let i = 6u * c;
  let gx = G[i].yzw; let gy = G[i + 1u].yzw; let gz = G[i + 2u].yzw;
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
  let gam = mix(0.44, 5.0 / 9.0, F1);
  N[c] = vec4(rho * nut, F1, min(nut * S2, 10.0 * BS * k * om), gam * min(S2, 10.0 / A1 * BS * om * lim) + (1.0 - F1) * cd);   // sources per kg
}

fn lim(D: vec4<f32>, H: vec4<f32>, T: vec4<f32>, s: f32) -> vec4<f32> {
  let b = 2.0 * H - D;
  if (q.keen > 0.0) {                                       // (heat, speeds): two parts of the step ahead to one of the step behind; heat never past its neighbours (Koren 1993)
    let m = (2.0 * D + b) / 3.0; let x = select(0.0, sign(D.x) * min(abs(m.x), 2.0 * min(abs(D.x), abs(b.x))), D.x * b.x > 0.0);
    return s * vec4(x, m.yzw) + vec4(min(abs(x) / (abs(D.x) + 1e-20), 1.0), vec3(1.0)) * T;
  }
  let m = select(vec4(0.0), D * b * (D + b) / (D * D + b * b + 1e-30), D * b > vec4(0.0));
  return s * m + min(abs(m) / (abs(D) + 1e-20), vec4(1.0)) * T;
}

fn uplus(y: f32) -> f32 { return log(1.0 + KAP * y) / KAP + 7.8 * (1.0 - exp(-y / 11.0) - y / 11.0 * exp(-y / 3.0)); }
fn rough(y: f32, ks: f32) -> f32 {                        // sand roughness lowers the log law (Colebrook's blend)
  let u = uplus(y);
  return max(u - log(1.0 + 0.3 * ks) / KAP * (1.0 - exp(-y / 11.0)), 0.2 * u);
}
fn tplus(y: f32, Pr: f32) -> f32 {
  let g = 0.01 * pow(Pr * y, 4.0) / (1.0 + 5.0 * Pr * Pr * Pr * y);
  let b = pow(3.85 * pow(Pr, 1.0 / 3.0) - 1.3, 2.0) + 2.12 * log(Pr);
  return Pr * y * exp(-g) + (2.12 * log(1.0 + y) + b) * exp(-1.0 / max(g, 1e-6));
}
// Sand grains stir the film too, though less than they drag (Dipprey & Sabersky 1963): between grains of 5 and 70 wall units, from the
// smooth law to theirs
fn trough(y: f32, Pr: f32, ks: f32) -> f32 {
  let t = tplus(y, Pr);
  let grains = rough(y, ks) + 5.19 * pow(max(ks, 1.0), 0.2) * pow(Pr, 0.44) - 8.48;
  return mix(t, min(t, grains), clamp(log(max(ks, 1e-3) / 5.0) / 2.639, 0.0, 1.0));
}
// friction speed, y+, and friction's and heat's coefficients against plain conduction, for kinematic viscosity nu
fn walled(k: f32, sp: f32, y: f32, nu: f32, Pr: f32) -> vec4<f32> {
  let per = y / nu;
  var ut = sqrt(sp / per);
  for (var n = 0; n < 8; n++) { ut = sqrt(ut * sp / rough(max(ut * per, 1e-3), ut * q.ks / nu)); }
  let uk = 0.5477 * sqrt(k);
  if (uk * per > 11.0) { ut = max(ut, uk); }
  let yp = max(ut * per, 1e-3);
  return vec4(ut, yp, max(yp / rough(yp, ut * q.ks / nu), 1.0), max(Pr * yp / trough(yp, Pr, ut * q.ks / nu), 1.0));
}
