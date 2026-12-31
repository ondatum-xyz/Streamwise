// Steady flow by SIMPLE (Patankar & Spalding 1972; the consistent form of Van Doormaal & Raithby 1984), after liquid.wgsl, whose
// fluid, gradients and turbulence it shares. Each round: speeds, heat and turbulence step implicitly with the last round's mass flows;
// then one pressure for the whole mesh (amg.wgsl) makes every cell give what it gets. Mass flows live on the faces (Rhie & Chow 1983).
@group(0) @binding(23) var<storage, read_write> Fe: array<vec4<f32>>;   // each face's spreading of momentum, heat, k, omega, per area
@group(0) @binding(24) var<storage, read_write> Rr: array<vec4<f32>>;   // what each cell has too much of: momentum and heat; k, omega, 1 where omega is set
@group(0) @binding(25) var<storage, read_write> Ap: array<vec4<f32>>;   // each cell's own hold on momentum, heat, k, omega, eased
@group(0) @binding(26) var<storage, read_write> Ax: array<vec2<u32>>;   // the pressure's links: cell, how strongly
@group(0) @binding(17) var<storage, read_write> Bd: array<vec2<f32>>;   // the pressure's load and diagonal
@group(0) @binding(19) var<storage, read_write> Dp: array<f32>;         // the pressure's change
// A spinning mesh (q.spin): speeds are the liquid's own, as seen standing still but along axes that turn with the mesh. Mass flows are
// against the moving faces, and turning the axes shows as a push of density x (speed x spin). A wall at rest in the engine is then at rest here.
// In time (q.time.x > 0) every cell shares one step: a few such rounds inside each step find the end of it, second order in time.
@group(0) @binding(27) var<storage, read_write> Was: array<vec4<f32>>;  // each cell's (velocity, enthalpy), (k, omega) one step back and two; then sums for the means: cells, edges
@group(0) @binding(28) var<storage, read_write> Fw: array<vec2<f32>>;   // how much faster the flow went through each face than the cells beside it said, one step back and two
// Here Un is each face's mass flow per area from its first cell, Fs its answer to pressure (its whole area's), Lh each cell's

// what the outside holds an open face at; coming in from rest, less what the speed takes
fn rim(kind: u32, own: f32, m: f32, r: f32) -> f32 {
  let u = min(m, 0.0) / r;
  return select(q.pa, q.p0, kind == CHAMBER) + own - 0.5 * r * u * u;
}

// how far the line between two cells strays along their face
fn aside(e: u32) -> vec3<f32> { let d = Fd[e].xyz; let n = Fn[e].xyz; return d - n * max(dot(d, n), 0.3 * length(d)); }
@compute @workgroup_size(64)
fn faces(@builtin(global_invocation_id) h: vec3<u32>) {
  let e = h.x + h.y * ROW; if (e >= q.nf) { return; }
  let i = Fi[e]; let a = i.x; let n = Fn[e].xyz; let kind = i.z; let own = bitcast<f32>(i.w);
  if (kind == WALL || kind == SLIP || kind == HEATED) { return; }
  let wa = W[2u * a]; let ea = W[2u * a + 1u]; let m = Un[e];
  if (kind != INNER) {
    var p = ea.x + slope(a, Fd[e].xyz, 3u).x; var v = wa.yzw; var o = ea.yzw;
    if (kind == STREAM) { if (own >= 0.0) { v = (Ft[e].w - own) * n; o = vec3(q.k_in, q.w_in, q.h_in); } }   // drawn off, it leaves as it is
    else {
      p = rim(kind, own, m, wa.x);
      if (m < 0.0) {
        if (kind == CHAMBER) { o = vec3(q.k_in, q.w_in, q.h_in); } else { o = vec3(q.k_far, q.w_far, q.h_far); }
        v = (m / fluid(o.z).y + Ft[e].w) * n;
      }
    }
    Fo[2u * e] = vec4(m, m * v); Fo[2u * e + 1u] = vec4(m * o.z, p, m * o.xy); Fe[e] = vec4(0.0);
    return;
  }
  let far = (i.w & 2u) != 0u; let b = i.y; let wb = at_(b, far); let eb = W[2u * b + 1u];
  let d = Fd[e].xyz; let s = Fd[e].w; let t = Ft[e].xyz;
  let D = vec4(eb.w - ea.w, wb.yzw - wa.yzw);
  let lay = (i.w & 1u) != 0u; let da = along(a, d, lay); let db = along(b, d, lay); let sa = along(a, t, lay); let sb = along(b, t, lay);
  let ga = slope(a, da, 0u); let gb = slope_(b, db, 0u, far); let ha = slope(a, da, 3u); let hb = slope_(b, db, 3u, far);
  let ta = slope(a, sa, 0u); let tb = slope_(b, sb, 0u, far); let ka = slope(a, sa, 3u); let kb = slope_(b, sb, 3u, far);
  let from_a = m >= 0.0;
  var hu = vec4(ea.w, wa.yzw); var kw = ea.yz;
  if (from_a) { hu += lim(D, vec4(ha.w, ga.yzw), vec4(ka.w, ta.yzw), s); }
  else { hu = vec4(eb.w, wb.yzw) + lim(-D, -vec4(hb.w, gb.yzw), vec4(kb.w, tb.yzw), 1.0 - s); kw = eb.yz; }
  let p = mix(ea.x + ka.x, eb.x + kb.x, s);
  var f = m * hu.yzw; var fh = m * hu.x; var fk = m * kw;
  let dn = max(dot(d, n), 0.3 * length(d));
  let fa = fluid(ea.w); let fb = fluid(eb.w);
  let mu = mix(fa.z, fb.z, s); let la = mix(fa.w, fb.w, s);
  var mt = 0.0; var F1 = 0.0;
  if (q.turb == 1u) { mt = mix(N[a].x, N[b].x, s); F1 = 0.5 * (N[a].y + N[b].y); }
  var hx = G[6u * b].yzw; var hy = G[6u * b + 1u].yzw; var hz = G[6u * b + 2u].yzw;
  if (far) { hx = slope_(b, vec3(1.0, 0.0, 0.0), 0u, true).yzw; hy = slope_(b, vec3(0.0, 1.0, 0.0), 0u, true).yzw; hz = slope_(b, vec3(0.0, 0.0, 1.0), 0u, true).yzw; }
  var gx = 0.5 * (G[6u * a].yzw + hx); var gy = 0.5 * (G[6u * a + 1u].yzw + hy); var gz = 0.5 * (G[6u * a + 2u].yzw + hz);
  let miss = (D.yzw - 0.5 * (ga.yzw + gb.yzw)) / dn;
  gx += miss * n.x; gy += miss * n.y; gz += miss * n.z;
  f -= (mu + mt) * (gx * n.x + gy * n.y + gz * n.z + vec3(dot(gx, n), dot(gy, n), dot(gz, n)));
  // straight across, plus what the slopes along the face add where the two cells do not face each other squarely
  let sq = dot(d, n) / dot(d, d); let side = n - d * sq; let up = 0.5 * (slope(a, along(a, side, lay), 3u) + slope_(b, along(b, side, lay), 3u, far));
  let cp = max(0.5 * (heat_cap(ea.w) + heat_cap(eb.w)), 1e-9);
  // turbulence carries heat less well than momentum where it is weak beside conduction, by the wall (Kays 1994: 0.85 + 0.7 / turbulent Peclet number)
  let ht = mt * mt / max(PRT * mt + 0.7 * la / cp, 1e-30);
  fh -= la * ((fb.x - fa.x) * sq + up.w / cp) + ht * (D.x * sq + up.w);
  let sg = vec2(mix(1.0, 0.85, F1), mix(0.856, 0.5, F1));
  var kd = (vec2(mu) + sg * mt) / dn;
  if (q.turb == 1u) { kd.y *= steep(ea.z, eb.z, s); fk -= kd * (eb.yz - ea.yz); }
  Fo[2u * e] = vec4(m, f); Fo[2u * e + 1u] = vec4(fh, p, fk);
  Fe[e] = vec4((mu + mt) / dn, (la / cp + ht) * max(sq, 0.0), kd);
}

// Beside a wall omega falls as 1 / y2, far too steep for straight lines between cells: they spread 60 % too much of it through the first face,
// which starves the turbulence and lost a pipe an eighth of its friction with the first cell at y+ 1. omega^-1/2 is straight there, so faces
// take that for what lies between two cells, and a cell's own loss of omega is the mean of omega2 across it.
fn curl(w: f32) -> f32 { return 1.0 / sqrt(w); }
fn steep(wa: f32, wb: f32, s: f32) -> f32 {               // the true spreading through a face against the straight line's
  let a = curl(wa); let b = curl(wb); let f = mix(a, b, s);
  return 2.0 * (a / f) * (a / f) * (b / f) * (b / (a + b));
}

// how much of its neighbour each cell takes up through a face, for momentum, heat, k and omega
fn takes(e: u32, c: u32) -> vec4<f32> { let out = select(-Un[e], Un[e], Fi[e].x == c); return (vec4(max(-out, 0.0)) + Fe[e]) * Fn[e].w; }

@compute @workgroup_size(64)
fn weigh(@builtin(global_invocation_id) h: vec3<u32>) {
  let c = h.x + h.y * ROW; if (c >= q.nc) { return; }
  let w = W[2u * c]; let e4 = W[2u * c + 1u]; let vel = w.yzw; let rho = w.x; let V = 1.0 / C[c].x; let p = e4.x; let me = fluid(e4.w);
  let cp = heat_cap(e4.w);
  var f = q.force * V; var fh = 0.0; var fk = vec2(0.0); var hold = vec4(0.0); var kill = 0.0; var ww = 0.0; var pk = N[c].z; var stick = 0.0; let g0 = curl(e4.z); var gs = vec2(g0); f -= rho * V * cross(q.spin.xyz, vel);
  for (var m = Pt[c]; m < Pt[c + 1u]; m++) {
    let e = Ad[m].x; let i = Fi[e]; let n = Fn[e].xyz; let ar = Fn[e].w; let own = bitcast<f32>(i.w);
    if (i.z == WALL || i.z == SLIP || i.z == HEATED) {
      f -= slope(c, Fd[e].xyz, 3u).x * ar * n;
      if (i.z == SLIP) { let z = 2.0 * (me.z + N[c].x) / max(dot(Fd[e].xyz, n), 1e-9) * ar; f -= z * (dot(vel, n) - Ft[e].w) * n; continue; }
      let y = max(dot(Fd[e].xyz, n), 1e-9); let past = vel - Ft[e].xyz; let sp = length(past - dot(past, n) * n) + 1e-12;
      var T = select(q.Tw, own, own != 0.0);
      if (i.z == HEATED) { T = me.x + own * y / me.w * 0.5; }
      let hw = e4.w + select(0.0, clamp(cp * (T - me.x), q.h0 - e4.w, 1e3), T > 0.0 && i.z == WALL);
      let film = fluid(0.5 * (e4.w + hw));              // what lies between the cell and the wall
      let nu = film.z / film.y;
      var z = vec4(0.0, 0.0, 1.0, 1.0);
      if (q.turb == 1u) {
        z = walled(e4.y, sp, y, nu, film.z * cp / film.w);
        let lam = exp(-0.01 * z.y * z.y * z.y * z.y / (1.0 + 5.0 * z.y));
        let wl = z.x / (0.3 * KAP * y); let wv = 6.0 * nu / (0.075 * y * y);
        ww = max(ww, sqrt(wl * wl + wv * wv));
        pk = lam * pk + (1.0 - lam) * nu * z.z * sp / y * z.x / (KAP * y);
        kill += lam * film.z / y * ar;
      }
      stick += film.z * z.z / y * ar; f += film.z * z.z / y * ar * Ft[e].xyz;
      if (i.z == HEATED) { fh += ar * own; } else if (T > 0.0) { let g = film.w * z.w / y * ar; fh += g * (T - me.x); hold.y += g / cp; }
      continue;
    }
    let sg = select(-1.0, 1.0, i.x == c) * ar;
    let fo = Fo[2u * e]; let fp = Fo[2u * e + 1u];
    var got = fo.yzw + (fp.y - p) * n; if (i.x != c && (i.w & 2u) != 0u) { got = spin(got, -q.turn.w); }
    f -= sg * (got - fo.x * vel);
    fh -= sg * (fp.x - fo.x * e4.w); fk -= sg * (fp.zw - fo.x * e4.yz);
    hold += takes(e, c);
    if (i.z == INNER) { let g = mix(g0, curl(W[2u * (Ad[m].y & ~(TURN | BACK)) + 1u].z), select(1.0 - Fd[e].w, Fd[e].w, i.x == c)); gs = vec2(min(gs.x, g), max(gs.y, g)); }
  }
  stick += 0.5 * rho * Up[c].w * length(vel) * V;    // what a filling (a swirler, a screen) takes
  // what the step itself holds each cell to: as a wall does, it holds a cell and its neighbours alike
  var late = 0.0;
  if (q.time.x > 0.0) {
    late = rho * V * q.time.x; let o = 4u * c;
    let a = Was[o]; let b = Was[o + 2u]; let ka = Was[o + 1u].xy; let kb = Was[o + 3u].xy;
    f -= rho * V * (q.time.x * (vel - a.xyz) + q.time.y * (a.xyz - b.xyz)); fh -= rho * V * (q.time.x * (e4.w - a.w) + q.time.y * (a.w - b.w));
    fk -= rho * V * (q.time.x * (e4.yz - ka) + q.time.y * (ka - kb)); hold += vec4(late);
  }
  // the pressures above are measured from the cell's own, and so must the walls' be: slope() gives them so
  f -= stick * vel; hold.x += stick;
  let r = min(0.5 * (gs.y - gs.x) / g0, 0.6); let r1 = 1.0 - r * r;
  let bt = mix(0.0828, 0.075, N[c].y) * (1.0 + r * r / 3.0) / (r1 * r1 * r1); let k = e4.y; let om = e4.z;
  var r2 = vec4(fk.x + rho * V * (pk - BS * om * k) - kill * k, fk.y + rho * V * (N[c].w - bt * om * om), 0.0, 0.0);
  hold.z += rho * V * BS * om + kill; hold.w += 2.0 * rho * V * bt * om;
  if (q.turb == 0u) { r2 = vec4(0.0); hold.z = 1.0; hold.w = 1.0; }
  else if (ww > 0.0) { r2.y = 0.0; r2.z = 1.0; r2.w = ww; }
  let a = q.ease; let x = hold / vec4(a, min(1.0, a + 0.08), min(a, 0.8), min(a, 0.8));
  Rr[2u * c] = vec4(f, fh); Rr[2u * c + 1u] = r2; Ap[c] = max(x, vec4(1e-30));
  // how speed answers pressure: on its own, and when its neighbours answer alike
  Lh[c] = vec2(V / max(hold.x, 1e-30), V / max(mix(x.x, x.x - hold.x + stick + late, q.alike), 1e-30));
  U1[2u * c] = vec4(0.0); U1[2u * c + 1u] = vec4(0.0);
}

fn V_(c: u32) -> f32 { return W[2u * c].x / C[c].x; }       // the cell's mass
fn swept(c: u32, first: bool) -> array<vec4<f32>, 2> {
  var a = Rr[2u * c]; var b = Rr[2u * c + 1u].xy; var mirror = false;
  for (var m = Pt[c]; m < Pt[c + 1u]; m++) {
    let to = Ad[m].y; if (to == NONE) { mirror = mirror || Fi[Ad[m].x].z == SLIP; continue; }
    let nb = to & ~(TURN | BACK);
    let t = takes(Ad[m].x, c);
    var u: vec4<f32>; var k: vec2<f32>;
    if (first) { u = U1[2u * nb]; k = U1[2u * nb + 1u].xy; } else { u = M[2u * nb]; k = M[2u * nb + 1u].xy; }
    if (nb != to) { u = vec4(spin(u.xyz, select(-q.turn.w, q.turn.w, (to & TURN) != 0u)), u.w); }
    a += t.xxxy * u; b += t.zw * k;
  }
  let x = Ap[c];
  b = b / x.zw; if (Rr[2u * c + 1u].z > 0.0) { b.y = 0.0; }
  let turned = V_(c) * q.spin.xyz;                          // the turning axes' push taken with the new speeds, or fast spin overshoots
  a = vec4((x.x * a.xyz - cross(turned, a.xyz) + turned * dot(turned, a.xyz) / x.x) / (x.x * x.x + dot(turned, turned)), a.w / x.y);
  // a mirror holds back only what heads through it, so it must not slow the rest
  if (mirror) { for (var m = Pt[c]; m < Pt[c + 1u]; m++) {
    let f = Ad[m].x; if (Fi[f].z != SLIP) { continue; }
    let n = Fn[f].xyz; let z = 2.0 * (fluid(W[2u * c + 1u].w).z + N[c].x) / max(dot(Fd[f].xyz, n), 1e-9) * Fn[f].w;
    a -= vec4(n * dot(a.xyz, n) * z / (z + x.x), 0.0);
  } }
  return array(a, vec4(b, 0.0, 0.0));
}
@compute @workgroup_size(64)
fn sweep(@builtin(global_invocation_id) h: vec3<u32>) {
  let c = h.x + h.y * ROW; if (c >= q.nc) { return; }
  let r = swept(c, STAGE == 0u);
  if (STAGE == 0u) { M[2u * c] = r[0]; M[2u * c + 1u] = r[1]; } else { U1[2u * c] = r[0]; U1[2u * c + 1u] = r[1]; }
}

@compute @workgroup_size(64)
fn move_(@builtin(global_invocation_id) h: vec3<u32>) {
  let c = h.x + h.y * ROW; if (c >= q.nc) { return; }
  let d = U1[2u * c]; let k = U1[2u * c + 1u].xy; let r = Rr[2u * c + 1u];
  var u = U0[2u * c]; var e = U0[2u * c + 1u];
  u = vec4(u.x, u.yzw + d.xyz);
  e.x = clamp(e.x + d.w, q.h0, q.h0 + q.last / q.per_h);
  if (q.turb == 1u) {
    e.y = max(e.y + k.x, max(0.1 * e.y, 1e-14)); e.z = max(e.z + k.y, max(0.1 * e.z, 1e-6));
    if (r.z > 0.0) { e.z = r.w; }
  }
  U0[2u * c] = u; U0[2u * c + 1u] = e;
}

// What the face's own flow kept from the steps before, beyond what the cells kept: with it the smoothing by pressure is that of a steady
// flow however short the step (after Choi 1999)
fn kept(e: u32, r: f32, hold: f32) -> f32 {
  if (q.time.x <= 0.0) { return 0.0; }
  let x = Fw[e]; return min(q.time.x * r * hold, 1.0) * (x.x - q.time.y / q.time.x * (x.x - x.y));
}

// The mass flow through every face from the speeds beside it, smoothed by how far the pressure step differs from the slopes about it
@compute @workgroup_size(64)
fn guess(@builtin(global_invocation_id) h: vec3<u32>) {
  let e = h.x + h.y * ROW; if (e >= q.nf) { return; }
  let i = Fi[e]; let a = i.x; let n = Fn[e].xyz; let ar = Fn[e].w; let kind = i.z; let own = bitcast<f32>(i.w);
  if (kind == WALL || kind == SLIP || kind == HEATED) { Un[e] = 0.0; Fs[e] = 0.0; return; }
  if (kind == STREAM) { Un[e] = -fluid(select(q.h_in, W[2u * a + 1u].w, own < 0.0)).y * own; Fs[e] = 0.0; return; }
  let wa = W[2u * a]; let pa = W[2u * a + 1u].x; let d = Fd[e].xyz; let dn = max(dot(d, n), 0.3 * length(d));
  let Pa = vec3(G[6u * a + 3u].x, G[6u * a + 4u].x, G[6u * a + 5u].x);
  if (kind != INNER) {
    let pb = rim(kind, own, Un[e], wa.x);
    // what comes in lowers the pressure that draws it by its speed squared: the two are found together, or each overshoots the other
    let g = max(-Un[e], 0.0) / wa.x; let y = wa.x * Lh[a] / dn;
    Un[e] = (wa.x * (dot(wa.yzw, n) - Ft[e].w + kept(e, wa.x, Lh[a].x)) - y.x * (pb - g * Un[e] - pa - dot(Pa, d))) / (1.0 + g * y.x); Fs[e] = y.y * ar / (1.0 + g * y.y);
    return;
  }
  let far = (i.w & 2u) != 0u; let b = i.y; let wb = at_(b, far); let s = Fd[e].w; let t = Ft[e].xyz; let lay = (i.w & 1u) != 0u;
  let u = mix(wa.yzw + slope(a, along(a, t, lay), 0u).yzw, wb.yzw + slope_(b, along(b, t, lay), 0u, far).yzw, s);
  let y = mix(Lh[a], Lh[b], s); let r = mix(wa.x, wb.x, s);
  let miss = W[2u * b + 1u].x - pa - mix(dot(Pa, along(a, d, lay)), slope_(b, along(b, d, lay), 3u, far).x, s);
  Un[e] = r * (dot(u, n) - Ft[e].w - y.x * miss / dn + kept(e, r, y.x)); Fs[e] = r * y.y / dn * ar;
}

@compute @workgroup_size(64)
fn fill(@builtin(global_invocation_id) h: vec3<u32>) {
  let c = h.x + h.y * ROW; if (c >= q.nc) { return; }
  var b = 0.0; var g = 0.0;
  for (var m = Pt[c]; m < Pt[c + 1u]; m++) {
    let e = Ad[m].x; b -= select(-Un[e], Un[e], Fi[e].x == c) * Fn[e].w; g += Fs[e];
    Ax[m] = vec2(select(Ad[m].y & ~(TURN | BACK), c, Ad[m].y == NONE), bitcast<u32>(select(Fs[e], 0.0, Ad[m].y == NONE)));
  }
  if (q.time.x > 0.0) {                                     // what warms and swells sends some out
    let ra = fluid(Was[4u * c].w).y; b -= (q.time.x * (W[2u * c].x - ra) + q.time.y * (ra - fluid(Was[4u * c + 2u].w).y)) / C[c].x;
  }
  Bd[c] = vec2(b, max(g, 1e-30));
}

@compute @workgroup_size(64)
fn mend(@builtin(global_invocation_id) h: vec3<u32>) {
  let e = h.x + h.y * ROW; if (e >= q.nf) { return; }
  if (Fs[e] == 0.0) { return; }
  let i = Fi[e]; var pb = 0.0; if (i.z == INNER) { pb = Dp[i.y]; }
  Un[e] -= Fs[e] / Fn[e].w * (pb - Dp[i.x]);
}
// Where two cells do not face each other squarely, part of the pressure's pull runs along their face: the solve leaves it out, so its
// slopes (lean) put it in after (skew), and a second solve evens out what that upsets. Without it speeds overshoot past about 45 degrees.
@compute @workgroup_size(64)
fn lean(@builtin(global_invocation_id) h: vec3<u32>) {
  let c = h.x + h.y * ROW; if (c >= q.nc) { return; }
  var g = vec3(0.0);
  for (var m = Pt[c]; m < Pt[c + 1u]; m++) { let to = Ad[m].y; if (to != NONE) { g += Lc[m].xyz * (Dp[to & ~(TURN | BACK)] - Dp[c]); } }
  G[6u * c] = vec4(g, 1.0);
}
@compute @workgroup_size(64)
fn skew(@builtin(global_invocation_id) h: vec3<u32>) {
  let e = h.x + h.y * ROW; if (e >= q.nf) { return; }
  let i = Fi[e]; if (Fs[e] == 0.0 || i.z != INNER) { return; }
  var g = G[6u * i.y].xyz; if ((i.w & 2u) != 0u) { g = spin(g, q.turn.w); }
  Un[e] += Fs[e] / Fn[e].w * dot(mix(G[6u * i.x].xyz, g, Fd[e].w), aside(e));
}
@compute @workgroup_size(64)
fn push(@builtin(global_invocation_id) h: vec3<u32>) {
  let c = h.x + h.y * ROW; if (c >= q.nc) { return; }
  var g = vec3(0.0); let p = Dp[c];
  for (var m = Pt[c]; m < Pt[c + 1u]; m++) {
    let e = Ad[m].x; let i = Fi[e]; let sg = select(-1.0, 1.0, i.x == c) * Fn[e].w; var x = 0.0;
    if (i.z == INNER) { x = select(1.0 - Fd[e].w, Fd[e].w, i.x == c) * (Dp[Ad[m].y & ~(TURN | BACK)] - p); } else if (i.z == OPEN || i.z == CHAMBER) { x = -p; }
    else if (STAGE == 1u && i.z != STREAM) { x = dot(G[6u * c].xyz, aside(e)); }
    var n = Fn[e].xyz; if (i.x != c && i.z == INNER && (i.w & 2u) != 0u) { n = spin(n, -q.turn.w); }
    g += sg * x * n;
  }
  U0[2u * c] += vec4(q.press * p, -Lh[c].y * C[c].x * g);
}

// The end of a step: its state joins the means, and becomes what the next one starts from
@compute @workgroup_size(64)
fn add(@builtin(global_invocation_id) h: vec3<u32>) {
  let c = h.x + h.y * ROW; let to = 4u * q.nc;
  if (c < q.nc) { let w = W[2u * c]; let e = W[2u * c + 1u]; let o = to + 3u * c; Was[o] += w; Was[o + 1u] += e; Was[o + 2u] += vec4(e.w * w.yzw, dot(w.yzw, w.yzw)); }
  if (c < q.edges) { let o = to + 3u * q.nc + 2u * c; Was[o] += Fo[2u * c]; Was[o + 1u] += Fo[2u * c + 1u]; }
}
@compute @workgroup_size(64)
fn past(@builtin(global_invocation_id) h: vec3<u32>) {
  let c = h.x + h.y * ROW; if (c >= q.nc) { return; }
  let o = 4u * c; let e = W[2u * c + 1u];
  Was[o + 2u] = Was[o]; Was[o + 3u] = Was[o + 1u]; Was[o] = vec4(W[2u * c].yzw, e.w); Was[o + 1u] = vec4(e.yz, 0.0, 0.0);
}
@compute @workgroup_size(64)
fn stray(@builtin(global_invocation_id) h: vec3<u32>) {
  let e = h.x + h.y * ROW; if (e >= q.nf) { return; }
  let i = Fi[e]; let a = i.x; let n = Fn[e].xyz; let kind = i.z;
  if (kind == WALL || kind == SLIP || kind == HEATED || kind == STREAM) { return; }
  let wa = W[2u * a]; var u = wa.yzw; var r = wa.x;
  if (kind == INNER) {
    let far = (i.w & 2u) != 0u; let b = i.y; let wb = at_(b, far); let s = Fd[e].w; let t = Ft[e].xyz; let lay = (i.w & 1u) != 0u;
    u = mix(u + slope(a, along(a, t, lay), 0u).yzw, wb.yzw + slope_(b, along(b, t, lay), 0u, far).yzw, s); r = mix(r, wb.x, s);
    Fw[e] = vec2(Un[e] / r - dot(u, n) + Ft[e].w, Fw[e].x);
  } else { Fw[e] = vec2(Un[e] / r - dot(u, n) + Ft[e].w, Fw[e].x); }
}
