// Conjugate gradients for a solid cut into equal cubes (streamwise/solid.py): three numbers at every corner, being a displacement or
// three temperature fields at once. Each step is preconditioned by a multigrid sweep through copies of the part in cubes twice, four times... as
// large (a big cube is as stiff as its eight small ones on average), smoothed by Chebyshev's polynomial of the diagonal.
//  A corner knows its 27 neighbours and the stiffness of its 8 cubes; every cube has the same matrix `K`.
struct P { n: u32, groups: u32, groups2: u32, coarse: u32, K: array<vec4<f32>, 192> };   // K: for corners a, b the three columns of a 3 x 3 block
@group(0) @binding(0) var<uniform> q: P;
@group(0) @binding(1) var<storage, read> Nb: array<u32>;             // 27 a corner, x fastest; 0xffffffff where there is none
@group(0) @binding(2) var<storage, read> Ec: array<f32>;             // 8 a corner, x fastest
@group(0) @binding(3) var<storage, read> Dg: array<vec4<f32>>;       // what holds the corner itself (film cooling, springs); 1 or 0 in the last: unused
@group(0) @binding(4) var<storage, read> Mi: array<vec4<f32>>;       // 1 / diagonal, 0 where the number is given
@group(0) @binding(5) var<storage, read_write> X: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read_write> R: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read_write> D: array<vec4<f32>>;
@group(0) @binding(8) var<storage, read_write> A: array<vec4<f32>>;
@group(0) @binding(9) var<storage, read_write> S: array<f32>;        // sums, group by group
@group(0) @binding(10) var<storage, read_write> C: array<f32>;       // 0: r.z before, 1: d.Ad, 2: r.z after, 3: alpha, 4: beta
@group(0) @binding(11) var<storage, read_write> Z: array<vec4<f32>>;   // the preconditioned residual
@group(0) @binding(12) var<storage, read> Pa: array<u32>;              // 8 a corner: the big cubes' corners it lies between, evenly
@group(0) @binding(13) var<storage, read> Ch: array<u32>;              // 27 a big cube's corner: the corners about it
@group(0) @binding(14) var<storage, read_write> Dc: array<vec4<f32>>;  // the big cubes' answer and load
@group(0) @binding(15) var<storage, read_write> Rc: array<vec4<f32>>;
const NONE = 0xffffffffu;
const ROW = 4194240u;
override W: f32 = 0.0;
override WHAT: u32 = 0u;

@compute @workgroup_size(64)
fn apply(@builtin(global_invocation_id) h: vec3<u32>) {
  let c = h.x + h.y * ROW; if (c >= q.n) { return; }
  var v: array<vec3<f32>, 27>;
  for (var i = 0u; i < 27u; i++) { let b = Nb[27u * c + i]; v[i] = select(vec3(0.0), D[min(b, q.n - 1u)].xyz, b != 0xffffffffu); }
  let own = v[13]; var y = Dg[c].xyz * own;
  for (var i = 0u; i < 27u; i++) { v[i] -= own; }                    // moving as one makes no force: taken off first, or 32 bits lose a large part's small strains
  for (var e = 0u; e < 8u; e++) {
    let s = Ec[8u * c + e]; if (s == 0.0) { continue; }
    let o = vec3(e & 1u, (e >> 1u) & 1u, e >> 2u);                   // the cube on this side of the corner; the corner is its corner 7 - e
    let a = 7u - e; let at = o.x + 3u * o.y + 9u * o.z;
    var f = vec3(0.0);
    for (var b = 0u; b < 8u; b++) {
      let w = v[at + (b & 1u) + 3u * ((b >> 1u) & 1u) + 9u * (b >> 2u)]; let k = 3u * (8u * a + b);
      f += q.K[k].xyz * w.x + q.K[k + 1u].xyz * w.y + q.K[k + 2u].xyz * w.z;
    }
    y += s * f;
  }
  A[c] = vec4(select(vec3(0.0), y, Mi[c].xyz > vec3(0.0)), 0.0);
}

var<workgroup> part: array<f32, 256>;
@compute @workgroup_size(256)
fn dots(@builtin(global_invocation_id) h: vec3<u32>, @builtin(local_invocation_index) l: u32, @builtin(workgroup_id) g: vec3<u32>) {
  let c = l + 256u * (g.x + g.y * 65535u); var s = 0.0;
  if (WHAT == 0u && c < q.n) { s = dot(D[c].xyz, A[c].xyz); }
  if (WHAT == 1u && c < q.n) { s = dot(R[c].xyz, Z[c].xyz); }
  if (WHAT == 2u && c < q.groups) { s = S[c]; }
  if (WHAT == 3u && c < q.groups2) { s = S[q.groups + c]; }
  part[l] = s;
  workgroupBarrier();
  for (var w = 128u; w > 0u; w >>= 1u) { if (l < w) { part[l] += part[l + w]; } workgroupBarrier(); }
  if (l == 0u) { let at = c / 256u; S[select(at, select(q.groups + at, q.groups + q.groups2, WHAT == 3u), WHAT >= 2u)] = part[0]; }
}
@compute @workgroup_size(1)
fn number() {                                                        // after the sums: what they are for
  let s = S[q.groups + q.groups2];
  if (WHAT == 0u) { C[1] = s; C[3] = select(0.0, C[0] / s, s > 0.0); }
  if (WHAT == 1u) { C[2] = s; C[4] = select(0.0, s / C[0], C[0] > 0.0); C[0] = s; }
  if (WHAT == 2u) { C[0] = s; C[4] = 0.0; }
}
@compute @workgroup_size(64)
fn walk(@builtin(global_invocation_id) h: vec3<u32>) {
  let c = h.x + h.y * ROW; if (c >= q.n) { return; }
  X[c] += C[3] * D[c]; R[c] -= C[3] * A[c];
}
@compute @workgroup_size(64)
fn turn(@builtin(global_invocation_id) h: vec3<u32>) {
  let c = h.x + h.y * ROW; if (c >= q.n) { return; }
  D[c] = Z[c] + C[4] * D[c];
}
// On one level D is the answer, R the load, A what the answer so far makes of it
@compute @workgroup_size(64)
fn begin(@builtin(global_invocation_id) h: vec3<u32>) {
  let c = h.x + h.y * ROW; if (c >= q.n) { return; }
  D[c] = vec4(W * Mi[c].xyz * R[c].xyz, 0.0);
}
@compute @workgroup_size(64)
fn relax(@builtin(global_invocation_id) h: vec3<u32>) {
  let c = h.x + h.y * ROW; if (c >= q.n) { return; }
  D[c] += vec4(W * Mi[c].xyz * (R[c].xyz - A[c].xyz), 0.0);
}
@compute @workgroup_size(64)
fn down(@builtin(global_invocation_id) h: vec3<u32>) {
  let c = h.x + h.y * ROW; if (c >= q.coarse) { return; }
  var s = vec3(0.0);
  for (var i = 0u; i < 27u; i++) {
    let b = Ch[27u * c + i]; if (b == NONE) { continue; }
    let o = vec3(i % 3u, (i / 3u) % 3u, i / 9u); let w = select(vec3(0.5), vec3(1.0), o == vec3(1u));
    s += w.x * w.y * w.z * select(vec3(0.0), R[b].xyz - A[b].xyz, Mi[b].xyz > vec3(0.0));
  }
  Rc[c] = vec4(s, 0.0);
}
@compute @workgroup_size(64)
fn up(@builtin(global_invocation_id) h: vec3<u32>) {
  let c = h.x + h.y * ROW; if (c >= q.n) { return; }
  var s = vec3(0.0); var k = 0.0;
  for (var i = 0u; i < 8u; i++) { let b = Pa[8u * c + i]; if (b != NONE) { s += Dc[b].xyz; k += 1.0; } }
  D[c] += vec4(select(vec3(0.0), s / max(k, 1.0), Mi[c].xyz > vec3(0.0)), 0.0);
}
