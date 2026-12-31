// One pressure for the whole mesh: conjugate gradients, sped by gathering cells four at a time into ever coarser meshes (algebraic
// multigrid by pairing along the strongest links, after Notay 2010). Every kernel works on one level's own arrays; the finest level's
// `X`, `B` are the solver's z and r.
struct S { n: u32, g1: u32, g2: u32, coarse: u32 };
@group(0) @binding(0) var<uniform> P: S;
@group(0) @binding(1) var<storage, read> Pt: array<u32>;
@group(0) @binding(2) var<storage, read> A: array<vec2<u32>>;          // cell, strength
@group(0) @binding(3) var<storage, read> D: array<vec2<f32>>;          // load (finest level), diagonal
@group(0) @binding(4) var<storage, read_write> B: array<f32>;
@group(0) @binding(5) var<storage, read_write> X: array<f32>;
@group(0) @binding(6) var<storage, read_write> T: array<f32>;
@group(0) @binding(7) var<storage, read> Pa: array<u32>;               // whom each cell belongs to one level up
@group(0) @binding(8) var<storage, read> Ch: array<vec4<u32>>;         // who belongs to each cell one level up
@group(0) @binding(9) var<storage, read_write> Bc: array<f32>;
@group(0) @binding(10) var<storage, read_write> Xc: array<f32>;
@group(0) @binding(11) var<storage, read_write> Q: array<f32>;         // the solver's direction, and it times the matrix
@group(0) @binding(12) var<storage, read_write> Z: array<f32>;         // the answer
@group(0) @binding(13) var<storage, read_write> sums: array<f32>;
@group(0) @binding(14) var<storage, read_write> num: array<f32>;       // r.z, step, turn, |r| at first and now, the least r.z so far (below 0: stopped)
const ROW = 4194240u; const NONE = 0xffffffffu;
override W: f32 = 1.0;
override WHAT: u32 = 0u;
@compute @workgroup_size(64) fn begin(@builtin(global_invocation_id) h: vec3<u32>) { let c = h.x + h.y * ROW; if (c < P.n) { X[c] = W * B[c] / D[c].y; } }
@compute @workgroup_size(64) fn left(@builtin(global_invocation_id) h: vec3<u32>) {
  let c = h.x + h.y * ROW; if (c >= P.n) { return; }
  var r = B[c] - D[c].y * X[c];
  for (var m = Pt[c]; m < Pt[c + 1u]; m++) { let l = A[m]; r += bitcast<f32>(l.y) * X[l.x]; }
  T[c] = r;
}
@compute @workgroup_size(64) fn relax(@builtin(global_invocation_id) h: vec3<u32>) { let c = h.x + h.y * ROW; if (c < P.n) { X[c] += W * T[c] / D[c].y; } }
@compute @workgroup_size(64) fn down(@builtin(global_invocation_id) h: vec3<u32>) {
  let c = h.x + h.y * ROW; if (c >= P.coarse) { return; }
  let k = Ch[c]; var s = 0.0;
  for (var i = 0u; i < 4u; i++) { if (k[i] != NONE) { s += T[k[i]]; } }
  Bc[c] = s;
}
@compute @workgroup_size(64) fn up(@builtin(global_invocation_id) h: vec3<u32>) { let c = h.x + h.y * ROW; if (c < P.n) { X[c] += W * Xc[Pa[c]]; } }

@compute @workgroup_size(64) fn load(@builtin(global_invocation_id) h: vec3<u32>) { let c = h.x + h.y * ROW; if (c < P.n) { B[c] = D[c].x; Z[c] = 0.0; Q[2u * c] = 0.0; Q[2u * c + 1u] = 0.0; } }
@compute @workgroup_size(64) fn apply(@builtin(global_invocation_id) h: vec3<u32>) {
  let c = h.x + h.y * ROW; if (c >= P.n) { return; }
  var r = D[c].y * Q[2u * c];
  for (var m = Pt[c]; m < Pt[c + 1u]; m++) { let l = A[m]; r -= bitcast<f32>(l.y) * Q[2u * l.x]; }
  Q[2u * c + 1u] = r;
}
@compute @workgroup_size(64) fn walk(@builtin(global_invocation_id) h: vec3<u32>) { let c = h.x + h.y * ROW; if (c < P.n) { Z[c] += num[1] * Q[2u * c]; B[c] -= num[1] * Q[2u * c + 1u]; } }
@compute @workgroup_size(64) fn turn(@builtin(global_invocation_id) h: vec3<u32>) { let c = h.x + h.y * ROW; if (c < P.n) { Q[2u * c] = X[c] + num[2] * Q[2u * c]; } }
fn term(c: u32) -> f32 {
  if (WHAT == 0u) { return Q[2u * c] * Q[2u * c + 1u]; }
  if (WHAT == 1u) { return B[c] * X[c]; }
  return abs(B[c]);
}
// sums by 256, then by 256, then the rest
@compute @workgroup_size(1) fn dots(@builtin(global_invocation_id) h: vec3<u32>) {
  let g = h.x + h.y * 65535u; if (g >= P.g1) { return; }
  var s = 0.0; for (var c = 256u * g; c < min(256u * g + 256u, P.n); c++) { s += term(c); }
  sums[g] = s;
}
@compute @workgroup_size(1) fn some(@builtin(global_invocation_id) h: vec3<u32>) {
  if (h.x >= P.g2) { return; }
  var s = 0.0; for (var c = 256u * h.x; c < min(256u * h.x + 256u, P.g1); c++) { s += sums[c]; }
  sums[P.g1 + h.x] = s;
}
@compute @workgroup_size(1) fn number() {
  var s = 0.0; for (var c = 0u; c < P.g2; c++) { s += sums[P.g1 + c]; }
  if (WHAT == 0u) { num[1] = select(0.0, num[0] / s, s > 0.0 && num[5] >= 0.0); }
  if (WHAT == 1u) { num[2] = select(0.0, s / num[0], num[0] > 0.0); num[0] = s; 
    if (s > 100.0 * num[5]) { num[5] = -1.0; } num[5] = min(num[5], s); }                     // past round-off it only climbs again: stop there
  if (WHAT == 2u) { num[3] = s; num[5] = 1e30; }
  if (WHAT == 3u) { num[4] = s; }
}
