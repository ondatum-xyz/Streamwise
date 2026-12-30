"""Published flow cases run on Streamwise. One function for each case and mesh; the limits were set before the first run.

    python -m tests.classics short 1 2          # case, then mesh sizes: each doubles the cells along every direction
    python -m tests.classics picture            # docs/classics.png from what the runs left

Where each reference number comes from is in docs/classics.md. Work goes to ``WORK``, results to ``WORK/results.json``.
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

from streamwise import fitted, liquid as L, mesh as G2, mesh3 as G

WORK = Path(os.environ.get("STREAMWISE_CLASSICS", Path(__file__).resolve().parents[1] / "runs/classics"))
TOL, ROUNDS = 5e-5, 4000                                                          # one rule for every liquid case

# share of the reference (or a distance where said) each finest mesh may be off by. Set 2026-12-30, before any run.
LIMIT = dict(step800=0.03, step_turbulent=0.10, orifice=0.03, short=0.04, jet=0.05, tunnel_bow=0.03, tunnel_reflection=0.06,
             nozzle_pressure=0.02, nozzle_heat=0.20, cylinder_St=0.03, cylinder_Cd=0.05,
             base_pressure=0.10, base_closes=0.10, base_back=0.20,                # these three and the next set 2026-12-30 before the first run of either case
             mix=0.01)                                                            # of either stream's own mass, gained or lost
ROUND = np.pi / np.sin(np.radians(4))                                              # a whole circle over the wedge's two flat-sided slices
STEP800 = dict(lower=6.10, upper_off=4.85, upper_on=10.48)                        # Gartling 1990, step heights: whole channel height
DRIVER, DRIVER_SST = 6.26, 6.50                                                   # Driver & Seegmiller 1985; NASA's own k-omega SST
TUNNEL = dict(bow_floor=0.312, triple_x=0.592, triple_y=0.752, step_x=1.30, roof_x=2.45)      # read off a picture, to 0.01
CYLINDER = dict(St=0.165, Cd=1.35)
# Herrin & Dutton 1994, Mach 2.46. pressure: on the base over the stream's, at r/R = 0, 0.1 .. 0.9 (read off Tucker 1993, p. 900); speed on the axis:
# x/R and u over the stream's (read off arXiv 2102.06705, figure 5). Both to about 0.005
BASE_P = np.array([.554, .557, .560, .560, .565, .565, .565, .568, .574, .576])
BASE_U = np.array([[.18, -.04], [.27, -.05], [.35, -.08], [.48, -.09], [.64, -.14], [.80, -.15], [.96, -.185], [1.12, -.24], [1.28, -.262], [1.43, -.275], [1.59, -.27], [1.90, -.223],
                   [2.06, -.19], [2.21, -.16], [2.37, -.125], [2.53, -.073], [2.69, .03], [2.83, .10], [2.99, .143], [3.13, .20], [3.30, .268], [3.46, .30], [3.61, .345], [3.77, .392],
                   [3.92, .403], [4.08, .45], [4.24, .456], [4.39, .47], [4.56, .485], [4.71, .496], [5.04, .535], [5.34, .568]])
BASE = dict(p=float(np.average(BASE_P[1:], weights=np.arange(1, 10))), closes=2.65, back=-0.275)


def iso_orifice(beta, Re, D, corner=True):
    """ISO 5167-2 (Reader-Harris/Gallagher): discharge coefficient, corner taps or D and D/2 taps."""
    L1, L2 = (0, 0) if corner else (1, 0.47)
    A, M = (19000 * beta / Re) ** 0.8, 2 * L2 / (1 - beta)
    C = (0.5961 + 0.0261 * beta ** 2 - 0.216 * beta ** 8 + 0.000521 * (1e6 * beta / Re) ** 0.7 + (0.0188 + 0.0063 * A) * beta ** 3.5 * (1e6 / Re) ** 0.3
         + (0.043 + 0.080 * np.exp(-10 * L1) - 0.123 * np.exp(-7 * L1)) * (1 - 0.11 * A) * beta ** 4 / (1 - beta ** 4) - 0.031 * (M - 0.8 * M ** 1.1) * beta ** 1.3)
    return C + (0.011 * (0.75 - beta) * (2.8 - D / 0.0254) if D < 0.07112 else 0)


def short_hole(ld, Re):
    """Lichtarowicz, Duggins & Markland 1965: square-edged hole ``ld`` diameters long, between two large spaces, no cavitation."""
    return 1 / (1 / (0.827 - 0.0085 * ld) + 20 / Re * (1 + 2.25 * ld) - 0.005 * ld / (1 + 7.5 * np.log10(0.00015 * Re) ** 2))


def grid(points, f=1.0, grow=0.15, most=np.inf):
    """Lattice points through every ``(place, size there)``: sizes grow by ``grow`` of the distance, up to ``most``; all over ``f``."""
    p = np.array(points, float)
    size = lambda x: np.minimum((p[:, 1] + grow * np.abs(np.asarray(x)[..., None] - p[:, 0])).min(-1), most)
    out = [p[:1, 0]]
    for a, b in zip(p[:-1, 0], p[1:, 0]):
        u = 0.5 * (1 - np.cos(np.linspace(0, np.pi, 20001)))
        x = a + (b - a) * u
        c = np.r_[0, np.cumsum(np.diff(x) / size(0.5 * (x[1:] + x[:-1])))] * f
        out.append(np.interp(np.linspace(0, c[-1], max(int(np.ceil(c[-1])), 2) + 1), c, x)[1:])
    return np.concatenate(out)


class Blocked(G.Bricks):
    """``Bricks`` with some cells made solid: a flat duct (one cell across) or, ``round_``, a thin wedge of a round one.
    ``solid(x, q)``; ``walls``: straight pieces (x0, q0, x1, q1) of every friction wall, for the distance to it."""

    def __init__(self, x, q, solid, walls, round_=False, **sides):
        self.solid_at, self.pieces, self.round_ = solid, np.array(walls, float), round_
        X, Q = (lambda i: np.interp(i, np.arange(len(x)), x)), (lambda j: np.interp(j, np.arange(len(q)), q))
        a = lambda k: np.radians(4) * (k - 1)
        wide = 0.02 * np.ptp(q)
        place = (lambda i, j, k: (X(i), Q(j) * np.cos(a(k)), Q(j) * np.sin(a(k)))) if round_ else (lambda i, j, k: (X(i), Q(j), wide * k))
        super().__init__(len(x) - 1, len(q) - 1, 2, place, dict(down=G.SLIP, up=G.SLIP) | sides)

    def across(self, P):
        return np.hypot(P[:, 1], P[:, 2]) if self.round_ else P[:, 1]

    def _finish(self, a, b, kind, S, mid, V, at, *, J, shift, dref, turned):
        gas = ~self.solid_at(at[:, 0], self.across(at))
        inner = kind == G.INNER
        ga, gb = gas[a], gas[b] & inner
        wall = inner & (ga != gb)
        S = np.where((wall & gb)[:, None], -S, S)
        a, b = np.where(wall & gb, b, a), np.where(wall, -1, b)
        kind = np.where(wall, G.WALL, kind)
        keep, new = np.where(inner, ga | gb, ga), np.cumsum(gas) - 1
        super()._finish(new[a[keep]], np.where(b[keep] >= 0, new[b[keep]], -1), kind[keep], S[keep], mid[keep], V[gas], at[gas], J=J[gas], shift=shift[keep],
                        dref=dref[keep], turned=turned[keep])

    def distance(self, most=1e3):
        P, best = np.c_[self.at[:, 0], self.across(self.at)], np.full(self.n, most)
        for x0, y0, x1, y1 in self.pieces:
            o, e = np.array([x0, y0]), np.array([x1 - x0, y1 - y0])
            u = np.clip((P - o) @ e / (e @ e), 0, 1)
            best = np.minimum(best, np.linalg.norm(P - o - u[:, None] * e, axis=1))
        return best


def turns(x, v):
    """Where ``v`` changes sign along ``x``, from the first to the last."""
    o = np.argsort(x)
    x, v = x[o], v[o]
    i = np.flatnonzero(v[:-1] * v[1:] < 0)
    return x[i] - v[i] * (x[i + 1] - x[i]) / (v[i + 1] - v[i])


def liquid(out, m, w, **kw):
    L.write(out, m, w, T_in=300, **kw)
    said = str(L.run(out, ROUNDS, TOL)).splitlines()[-1]
    s = L.Saved(out, m, w)
    into = np.isin(m.kind[:m.edges], (G.STREAM, G.CHAMBER))
    return s, dict(cells=m.n, said=said[-120:], lost=float(s.mass[m.kind[:m.edges] == G.OPEN].sum() / -s.mass[into].sum() - 1))


def step800(out, f):
    """Laminar flow over a backward step, Re 800, the channel twice as high behind it."""
    H, U, rho, mu = 0.01, 0.08, 1000.0, 1e-3
    x, y = H * grid([(0, 0.05), (14, 0.08), (30, 0.5)], f, 0.03), H * np.linspace(0, 1, int(32 * f) + 1)
    m = Blocked(x, y, lambda x, q: x < -1, [(0, 0, 0, H / 2), (0, 0, 30 * H, 0), (0, H, 30 * H, H)],
                west=lambda M: np.where(M[:, 1] > H / 2, G.STREAM, G.WALL), east=G.OPEN, south=G.WALL, north=G.WALL)
    h = m.mid[:m.edges, 1] / H - 0.5
    s, r = liquid(out, m, L.Fluid.constant(rho, mu, 0.6, 4180), own=np.where(m.kind[:m.edges] == G.STREAM, 24 * U * h * (0.5 - h), 0), U=U, turb=False, size=H)
    b = L.walls(s)
    low, top = (abs(b["at"][:, 1] - z) < 1e-9 for z in (0, H))
    a, c = (turns(b["at"][q, 0] / H, b["drag"][q, 0]) for q in (low, top))
    a = a[a > 0.5]
    r |= dict(lower=float(a[-1]) if len(a) else None, upper=[float(v) for v in c], curve=dict(x=(b["at"][low, 0] / H).tolist(), cf=(b["drag"][low, 0] / (0.5 * rho * U * U)).tolist()))
    return r


def step_turbulent(out, f):
    """Air at 1/8 the speed of sound over a backward step in a tunnel 8 steps high before it and 9 after (Driver & Seegmiller), as a liquid."""
    H, U, rho = 0.0127, 44.2, 1.2
    mu = rho * U * H / 36000
    y1 = 2.8e-3                                                                   # the first cell's middle at y+ 2 on the coarse mesh, 1 on the next
    x = H * grid([(-110, 0.4), (0, 0.02), (6, 0.12), (12, 0.2), (45, 3)], f, 0.08, 3)
    y = H * grid([(0, y1), (1, y1), (9, y1)], f, 0.2, 0.3)
    m = Blocked(x, y, lambda x, q: (x < 0) & (q < H), [(-110 * H, H, 0, H), (0, 0, 0, H), (0, 0, 45 * H, 0), (-110 * H, 9 * H, 45 * H, 9 * H)],
                west=G.STREAM, east=G.OPEN, south=G.WALL, north=G.WALL)
    s, r = liquid(out, m, L.Fluid.constant(rho, mu, 0.026, 1005), own=np.where(m.kind[:m.edges] == G.STREAM, U * 0.945, 0), U=U, size=H, intensity=0.01)
    b = L.walls(s)
    q = (abs(b["at"][:, 1]) < 1e-9)
    t = turns(b["at"][q, 0] / H, b["drag"][q, 0])
    i = abs(m.at[:, 0] / H + 4)
    i = np.flatnonzero(i < i.min() + 1e-6)
    i = i[np.argsort(m.at[i, 1])]
    v, z = s.v[i, 0], m.at[i, 1] - H
    ref = np.interp(4 * H, z, v)
    e = z < 4 * H
    th = np.trapezoid(np.r_[0, (v / ref * (1 - v / ref))[e]], np.r_[0, z[e]])
    up = q | (abs(b["at"][:, 1] - H) < 1e-9)
    k = np.argmin(abs(b["at"][:, 0] / H + 4) + 9 * (abs(b["at"][:, 1] - H) > 1e-9))
    r |= dict(lands=float(t[-1]) if len(t) else None, U_ref=float(ref), Re_step=float(rho * ref * H / mu), Re_theta=float(rho * ref * th / mu),
              thick=float(np.interp(0.99, np.maximum.accumulate(v[e] / ref), z[e]) / H), cf_before=float(b["shear"][k] / (0.5 * rho * ref ** 2)), yplus=float(np.median(b["yplus"][up])),
              curve=dict(x=(b["at"][q, 0] / H).tolist(), cf=(b["drag"][q, 0] / (0.5 * rho * ref ** 2)).tolist()))
    return r


def orifice(out, f, beta=0.5, Re=1e5):
    """Thin square-edged plate in a 50 mm pipe."""
    D, rho, mu = 0.05, 1000.0, 1e-3
    d, U, e = beta * D, Re * mu / rho / D, 0.02 * D
    x = grid([(-6 * D, 0.2 * D), (0, 0.005 * D), (e, 0.005 * D), (10 * D, 0.4 * D)], f, 0.12)
    q = grid([(0, 0.03 * D), (d / 2, 0.004 * D), (D / 2, 0.003 * D)], f, 0.12)
    m = Blocked(x, q, lambda x, q: (x > 0) & (x < e) & (q > d / 2), [(-6 * D, D / 2, 10 * D, D / 2), (0, d / 2, 0, D / 2), (e, d / 2, e, D / 2), (0, d / 2, e, d / 2)],
                True, west=G.STREAM, east=G.OPEN, south=G.SLIP, north=G.WALL)
    k, n = m.kind[:m.edges], 7
    way = (n + 1) * (2 * n + 1) / (2 * n * n) * np.maximum(1 - m.across(m.mid[:m.edges]) / (D / 2), 0) ** (1 / n)
    s, r = liquid(out, m, L.Fluid.constant(rho, mu, 0.6, 4180), own=np.where(k == G.STREAM, U * way, 0), U=U / beta ** 2, size=D)
    b = L.walls(s)
    pipe = abs(m.across(b["at"]) - D / 2 * np.cos(np.radians(2))) < 1e-3 * D
    X, p = b["at"][pipe, 0], b["p"][pipe]
    o = np.argsort(X)
    X, p = X[o], p[o]
    up, dn = X < 0, X > e
    mdot = s.mass[k == G.OPEN].sum() * ROUND
    C = lambda dp: float(mdot * np.sqrt(1 - beta ** 4) / (np.pi / 4 * d * d * np.sqrt(2 * rho * dp)))
    r |= dict(corner=C(p[up][-1] - p[dn][0]), D_half=C(np.interp(-D, X[up], p[up]) - np.interp(D / 2, X[dn], p[dn])),
              corner_iso=float(iso_orifice(beta, Re, D)), D_half_iso=float(iso_orifice(beta, Re, D, False)), curve=dict(x=(X / D).tolist(), p=((p - p[dn][-1]) / (0.5 * rho * U * U)).tolist()))
    return r


SHORT = dict(d=1e-3, ld=2.0, rho=1000.0, mu=1e-3, dp=0.5 * 1000 * (20 / 0.81) ** 2)    # Re near 20 000, water


def _through(r, mdot):
    d, rho = SHORT["d"], SHORT["rho"]
    A = np.pi / 4 * d * d
    r |= dict(Cd=float(mdot / (A * np.sqrt(2 * rho * SHORT["dp"]))), Re=float(mdot * d / (A * SHORT["mu"])))
    return r | dict(ref=float(short_hole(SHORT["ld"], r["Re"])))


def short(out, f):
    """Square-edged hole two diameters long between two large spaces: cells along the walls, finer at the edges."""
    d, ld, rho, mu, dp = SHORT.values()
    l = ld * d
    x = grid([(-5 * d, d), (0, d / 50), (l, d / 50), (12 * d, 1.2 * d)], f, 0.12)
    q = grid([(0, d / 20), (d / 2, d / 50), (5 * d, d)], f, 0.12)
    m = Blocked(x, q, lambda x, q: (x > 0) & (x < l) & (q > d / 2), [(0, d / 2, 0, 5 * d), (l, d / 2, l, 5 * d), (0, d / 2, l, d / 2)], True,
                west=G.CHAMBER, east=G.OPEN, south=G.SLIP, north=lambda M: np.where(M[:, 0] < 0, G.SLIP, G.OPEN))
    s, r = liquid(out, m, L.Fluid.constant(rho, mu, 0.6, 4180), U=np.sqrt(2 * dp / rho), p0=dp, size=d)
    mdot = -s.mass[m.kind[:m.edges] == G.CHAMBER].sum() * ROUND
    b = L.walls(s)
    b_in = (abs(m.across(b["at"]) - d / 2) < 0.01 * d) & (b["at"][:, 0] > 0) & (b["at"][:, 0] < l)
    o = np.argsort(b["at"][b_in, 0])
    sm = [float(v / d) for v in turns(b["at"][b_in, 0], b["drag"][b_in, 0])]
    return _through(r, mdot) | dict(bubble_end=sm[-1:] or None, curve=dict(x=(b["at"][b_in, 0][o] / d).tolist(), p=(b["p"][b_in][o] / dp).tolist()))


def short_cut(out, f, layers=False):
    """The same hole on cubes cut by its wall: 8 cubes across it, times ``f``; a quarter of it.
    ``layers``: thin cells on the wall too; the mesh maker refuses (cells inside out at the hole's edges)."""
    d, ld, rho, mu, dp = SHORT.values()
    l, cell = ld * d, d / 8 / f
    h, side = 4 * cell, 3 * d
    field = lambda P: np.maximum(np.maximum(-P[:, 0], P[:, 0] - l), d / 2 - np.hypot(P[:, 1], P[:, 2]))
    near = lambda P: np.where((np.hypot(P[:, 1], P[:, 2]) < 0.8 * d) & (P[:, 0] > -0.5 * d) & (P[:, 0] < l + d), cell, h)
    m = G.Cut(field, [-3 * d, 0, 0], [l + 4 * d, side, side], h, 2, size=near, layers=dict(y1=d / 200) if layers else None,
              sides=dict(west=G.CHAMBER, east=G.OPEN, south=G.SLIP, down=G.SLIP, north=lambda M: np.where(M[:, 0] < 0, G.SLIP, G.OPEN), up=lambda M: np.where(M[:, 0] < 0, G.SLIP, G.OPEN)))
    s, r = liquid(out, m, L.Fluid.constant(rho, mu, 0.6, 4180), U=np.sqrt(2 * dp / rho), p0=dp, size=d)
    return _through(r, -4 * s.mass[m.kind[:m.edges] == G.CHAMBER].sum())


def _jet(out, f, ratio, mixing=True):
    """With the turbulence model, as in the air of the tests. Without friction or mixing a ring of flow going backward stays behind the disc and
    pulls it in (``jet20_plain``; that was the first set-up tried)."""
    D, g, R, pa, T0 = 0.01, 1.4, 0.287, 0.1, 0.36
    disc = 0.67 * ratio ** 0.5
    p, T = pa * ratio * (2 / (g + 1)) ** (g / (g - 1)), T0 * 2 / (g + 1)
    x = D * grid([(0, 0.05), (1.4 * disc, 0.06), (4 * disc, 0.5)], f, 0.05)
    q = D * grid([(0, 0.05), (0.5, 0.05), (0.8 * disc, 0.07), (3 * disc, 0.5)], f, 0.05)
    m = G2.Mesh(len(x) - 1, len(q) - 1, lambda i, j: tuple(np.broadcast_arrays(np.interp(i, np.arange(len(x)), x), np.interp(j, np.arange(len(q)), q))),
                dict(west=lambda j: np.where(np.interp(j, np.arange(len(q)), q) < D / 2, G.STREAM, G.SLIP), east=G.OPEN, south=G.SLIP, north=G.OPEN, hole_i=G.SLIP, hole_j=G.SLIP))
    G2.write(out, m, [pa / (R * 0.3), 0, 0, pa], g=g, R=R, viscous=int(mixing), turb=int(mixing), As=4.61e-8, Ts=0.1104, Tw=0.3, k_in=1e-4, w_in=10 * np.sqrt(1e-4) / D, pa=pa, Ta=0.3, fix_r=p / (R * T), fix_u=np.sqrt(g * R * T), fix_v=0.0, fix_p=p)
    end = 60 * disc * D / 0.35                                                    # ms: 60 disc distances at the speed of sound
    G2.run(out, end, end / 4, 0.5)
    r, axis = dict(cells=m.n, ratio=ratio), m.at[:, 1] < q[1]
    at = []
    for j in (-2, -1):
        P = G2.Saved(out, m, j).M[axis, 3]
        X = m.at[axis, 0]
        o = np.argsort(X)
        X, P = X[o] / D, P[o]
        i = np.argmax(np.where(X[:-1] > 0.4 * disc, np.diff(np.log(P)) / np.diff(X), 0))
        half = np.sqrt(P[i - 2 if i > 1 else 0] * P[min(i + 4, len(P) - 1)])
        k = i - 2 + np.argmax(P[i - 2:] > half)
        at.append(float(X[k - 1] + (X[k] - X[k - 1]) * np.log(half / P[k - 1]) / np.log(P[k] / P[k - 1])))
    return r | dict(disc=at[1], before=at[0], ref=disc, curve=dict(x=X.tolist(), p=(P / pa).tolist()))


def jet20(out, f):
    """Sonic jet from a round hole, 20 times the outside pressure behind it."""
    return _jet(out, f, 20)


def jet20_plain(out, f):
    return _jet(out, f, 20, False)


def jet60(out, f):
    return _jet(out, f, 60)


def tunnel(out, f):
    """Mach 3 flow in a duct with a step, at time 4 from a sudden start; no special treatment of the step's corner."""
    n = int(40 * f)
    I, J = np.meshgrid(np.arange(3 * n), np.arange(n))
    m = G2.Mesh(3 * n, n, lambda i, j: tuple(np.broadcast_arrays(np.asarray(i) / n, np.asarray(j) / n)), dict(west=G.STREAM, east=G.OPEN, south=G.SLIP, north=G.SLIP, hole_i=G.SLIP, hole_j=G.SLIP),
                shut=(I >= 0.6 * n) & (J < 0.2 * n), axisym=False)
    G2.write(out, m, [1.4, 3, 0, 1], g=1.4, R=1.0, viscous=0, turb=0, pa=0.01, Ta=1.0, fix_r=1.4, fix_u=3.0, fix_v=0.0, fix_p=1.0)
    G2.run(out, 4.0, 4.0, 0.4)
    s = G2.Saved(out, m)
    W = np.full((n, 3 * n, 4), np.nan)
    W[(m.at[:, 1] * n).astype(int), (m.at[:, 0] * n).astype(int)] = s.W
    P, x, y = W[..., 3], (np.arange(3 * n) + 0.5) / n, (np.arange(n) + 0.5) / n

    def first(j, level=3.0):
        i = int(np.argmax(P[j] > level))
        return x[i - 1] + (level - P[j, i - 1]) / (P[j, i] - P[j, i - 1]) / n
    front = np.array([first(j) for j in range(n)])

    def jump(j, a, b):                                                            # the steepest rise of pressure between a and b
        q = np.flatnonzero((x[:-1] > a) & (x[:-1] < b))
        return float(x[q[np.argmax((P[j, q + 1] - P[j, q]) / P[j, q])]] + 0.5 / n)
    # the triple point: where the front stops leaning and stands upright
    lean = np.gradient(front, y)
    k = np.flatnonzero((y > 0.4) & (lean > 0.35)).max()
    np.save(Path(out) / "density.npy", W[..., 0].astype("f4"))
    j2 = int(0.2 * n)
    return dict(cells=m.n, bow_floor=float(front[0]), triple_x=float(front[k]), triple_y=float(y[k]), step_x=jump(j2, 0.9, 1.8), roof_x=jump(n - 1, 1.6, 2.9))


def cylinder(out, f, deep=1, end=130):
    """Round bar across a stream at Re 100, by the gas solver at Mach 0.2."""
    D, g, R, T, p = 1e-3, 1.4, 0.287, 0.3, 0.1
    rho, c = p / (R * T), np.sqrt(g * R * T)
    U = 0.2 * c
    r, n = D * grid([(0.5, 0.02), (3, 0.12), (50, 4)], f, 0.08), int(80 * f)
    m = G.Bricks(len(r) - 1, n, deep, lambda i, j, k: (np.interp(i, np.arange(len(r)), r) * np.cos(2 * np.pi * j / n), np.interp(i, np.arange(len(r)), r) * np.sin(2 * np.pi * j / n), 0.05 * D * k),
                 dict(west=G.WALL, east=lambda M: np.where(M[:, 0] < 0, G.STREAM, G.OPEN), down=G.SLIP, up=G.SLIP), loop=(False, True, False))
    a = np.arctan2(m.at[:, 1], m.at[:, 0])
    W = np.c_[np.full(m.n, rho), np.full(m.n, U), 0.1 * U * np.exp(-((m.at[:, 0] - 2 * D) ** 2 + m.at[:, 1] ** 2) / D ** 2), 0 * a, np.full(m.n, p)]      # a nudge to start the shedding
    mu = rho * U * D / 100
    G.write(out, m, W, g=g, R=R, viscous=1, turb=0, Pr=0.7, Ts=0.11, As=mu * (T + 0.11) / T ** 1.5, Tw=0.0, pa=p, Ta=T, fix_r=rho, fix_u=U, fix_v=0.0, fix_p=p)
    every = 0.25 * D / U
    G.run(out, end * D / U, every, 0.6)
    F, t, q = [], [], 0.5 * rho * U * U * 1e6 * D * 0.05 * deep * D
    saves = sorted(Path(out).glob("out_*.bin"))
    for j in range(len(saves)):
        s = G.Saved(out, m, 0)
        F.append(G.force(s, p * 1e6)[:2] / q), t.append(s.t * U / D)
        saves[j].unlink()
    t, F = np.array(t), np.array(F)
    late = t > 90
    z = turns(t[late], F[late, 1] - F[late, 1].mean())
    whole = (t >= z[0]) & (t <= z[0::2][-1])
    return dict(cells=m.n, St=float((len(z[0::2]) - 1) / (z[0::2][-1] - z[0])), Cd=float(F[whole, 0].mean()), Cl=float(F[late, 1].max()), curve=dict(t=t.tolist(), lift=F[:, 1].tolist(), drag=F[:, 0].tolist()))


# Back, Massier & Gier, JPL TR 32-415 (1965): test 317, 101 psia and 1510 R. Table B-2: place over 5.925 in, pressure over total. Table B-3: place, wall T [R], h [1e-4 BTU/s/in2/F]
BACK_P = """.107 .997 .222 .991 .3396 .977 .3401 .977 .395 .958 .455 .908 .460 .901 .506 .789 .529 .728 .554 .644 .587 .508 .6018 .455 .642 .339 .691 .207 .706 .200
 .741 .175 .753 .166 .771 .159 .789 .142 .802 .134 .819 .128 .838 .125 .852 .115 .869 .107 .887 .100 .900 .100 .921 .087 .932 .084 .949 .080 .965 .072 .985 .068"""
BACK_Q = """.133 783 1.69 .276 777 1.69 .336 852 2.75 .385 836 2.76 .429 874 3.75 .469 929 4.56 .512 956 5.56 .573 968 6.01 .603 941 5.02 .634 927 4.96 .664 903 4.29 .693 876 3.76
 .717 866 3.90 .750 831 3.62 .782 831 3.05 .825 802 3.00 .864 807 2.78 .864 787 3.15 .905 761 2.05 .938 719 2.26"""



def nozzle(out, f):
    """Hot air through a cooled nozzle, 30 degrees in and 15 out: wall pressure and heat coefficient at every station measured."""
    inch, z = 0.0254, 5.925
    rt, bend, xt = 0.9015, 1.70, 3.583                                            # inches; the bend and the throat's place fitted to the measured areas, to 0.008 in
    a, b = np.radians(30), np.radians(15)

    def wall(x):
        s = x - xt
        c = rt + bend - np.sqrt(bend ** 2 - np.clip(s, -bend * np.sin(a), bend * np.sin(b)) ** 2)
        return np.minimum(c + np.maximum(-s - bend * np.sin(a), 0) * np.tan(a) + np.maximum(s - bend * np.sin(b), 0) * np.tan(b), 2.53)
    x = np.linspace(-0.6, z, 400)
    P, Q = np.array(BACK_P.split(), float).reshape(-1, 2), np.array(BACK_Q.split(), float).reshape(-1, 3)
    Pc, Tc, g, Tw = 101.0 * 6894.757, 1510 / 1.8, 1.35, 480.0                     # one wall temperature, the middle of the 400 to 540 K measured
    m = fitted.solve(out, x * inch, wall(x) * inch, Pc=Pc, Tc=Tc, W=28.96, gamma=g, Pa=2e4, mu=3.68e-5, Pr=0.7, Tw=Tw, across=int(12 * f), refine=0)
    w, s = G2.walls(G2.Saved(out, m)), json.loads((Path(out) / "settle.json").read_text())
    on = (w["x"] < z * inch) & (w["r"] < 2.54 * inch)
    o = np.argsort(w["x"][on])
    X, p, q = w["x"][on][o] / inch / z, w["p"][on][o] / Pc, w["heat"][on][o]
    # the report's coefficient is on the recovery temperature, from the pressure measured; the same here
    Taw = lambda p: Tc * (p ** ((g - 1) / g) + 0.7 ** (1 / 3) * (1 - p ** ((g - 1) / g)))
    h, got = np.interp(Q[:, 0], X, q / (Taw(p) - Tw)), np.interp(P[:, 0], X, p)
    ref = Q[:, 2] * 1e-4 * 1055.056 / 0.0254 ** 2 * 1.8
    i = np.argmax(Q[:, 2])
    return dict(cells=m.n, settled=s["settled"], p_rms=float(np.sqrt(np.mean((got - P[:, 1]) ** 2))), p_worst=float(np.abs(got - P[:, 1]).max()), p_worst_at=float(P[np.argmax(abs(got - P[:, 1])), 0]),
                heat_mean=float(np.mean(h / ref) - 1), heat_worst=float(np.abs(h / ref - 1).max()), heat_peak=float(np.interp(Q[i, 0], X, q / (Taw(p) - Tw)) / ref[i] - 1), yplus=float(np.median(w["yplus"][on])),
                curve=dict(x=X.tolist(), p=p.tolist(), h=(q / (Taw(p) - Tw)).tolist(), xp=P[:, 0].tolist(), pm=P[:, 1].tolist(), xh=Q[:, 0].tolist(), hm=ref.tolist()))


def base(out, f, ahead=7.7, rounds=40000):
    """Round bar pointing along a Mach 2.46 stream, cut off square: the pressure on its end and the backflow behind it. ``ahead``: radii of bar
    before the end, chosen so the slowed layer on it is as thick as measured, 0.10 R."""
    Rb, g, R, M = 0.03175, 1.4, 0.287, 2.46
    t = 1 + 0.2 * M * M
    T, p = 0.296 / t, 0.51504 / t ** 3.5                                          # 532.8 R and 74.7 psia at rest
    rho, U = p / (R * T), M * np.sqrt(g * R * T)
    x = Rb * grid([(-ahead, 0.1), (0, 0.01), (3, 0.05), (10, 0.4)], f, 0.08)
    q = Rb * grid([(0, 0.03), (1, 0.0015), (1.5, 0.05), (5, 0.4)], f, 0.08)
    X, Q = (lambda i: np.interp(i, np.arange(len(x)), x)), (lambda j: np.interp(j, np.arange(len(q)), q))
    I, J = np.meshgrid(0.5 * (x[1:] + x[:-1]), 0.5 * (q[1:] + q[:-1]))
    m = G2.Mesh(len(x) - 1, len(q) - 1, lambda i, j: tuple(np.broadcast_arrays(X(i), Q(j))), dict(west=G.STREAM, east=G.OPEN, south=G.SLIP, north=G.STREAM, hole_i=G.WALL, hole_j=G.WALL),
                shut=(I < 0) & (J < Rb))
    W = np.c_[np.full(m.n, rho), np.where(m.at[:, 1] > Rb, U, 0), np.zeros(m.n), np.full(m.n, p)]
    W[m.at[:, 1] < Rb, 0] = p / (R * 0.278)
    k = 1e-5 * U * U
    G2.write(out, m, W, g=g, R=R, viscous=1, turb=1, As=4.61e-8, Ts=0.1104, Pr=0.72, Tw=T * (1 + 0.89 * (t - 1)), k_in=k, w_in=10 * U / Rb, k_far=k, w_far=10 * U / Rb,
             steady=1, pa=p, Ta=T, fix_r=rho, fix_u=U, fix_v=0.0, fix_p=p)                  # the wall as warm as air slowed on it: no heat to speak of
    G2.run(out, rounds * max(f, 1), rounds * max(f, 1) / 4, 0.5)
    at, axis = m.at / Rb, (m.at[:, 1] < q[1]) & (m.at[:, 0] > 0)
    o = np.flatnonzero(axis)[np.argsort(at[axis, 0])]
    face = (at[:, 0] > 0) & (m.at[:, 0] < x[x > 0][0]) & (at[:, 1] < 0.9)
    r = []
    for j in (-2, -1):
        S = G2.Saved(out, m, j).M
        u, P = S[o, 1] / U, S[o, 3] / p
        z = turns(at[o, 0], u)
        r.append(dict(base=float(np.average(S[face, 3], weights=at[face, 1] * m.S[face]) / p), base_axis=float(P[0]), closes=float(z[-1]) if len(z) else 0.0, back=float(u.min()), back_x=float(at[o, 0][u.argmin()]),
                      axis_peak=float(P.max()), axis_peak_x=float(at[o, 0][P.argmax()])))
    x0 = np.unique(m.at[:, 0]); x0 = x0[x0 < -0.05 * Rb].max()                    # the slowed layer just before the end
    c = np.flatnonzero((m.at[:, 0] == x0) & (at[:, 1] < 1.6))
    c = c[np.argsort(m.at[c, 1])]
    layer = float(np.interp(0.99, S[c, 1] / U, at[c, 1] - 1))
    w = G2.walls(G2.Saved(out, m))
    s = m.at[face, 1].argsort()
    return r[1] | dict(cells=m.n, before=r[0], layer=layer, layer_075=float(np.interp(0.75, S[c, 1] / U, at[c, 1] - 1)), yplus=float(np.median(w["yplus"][w["rough"] & (w["r"] > 0.99 * Rb)])),
                       curve=dict(x=at[o, 0].tolist(), u=u.tolist(), p=P.tolist(), r=at[face, 1][s].tolist(), pb=(S[face, 3][s] / p).tolist()))


def _mix(out, f, ratio, crossing=False, turb=True, n=8192, ease=0.8, share=1.0):
    """A heavy stream (1000 kg/m3) and one ``ratio`` times lighter, of equal push, in a flat duct 10 mm high: side by side, or the heavy one coming up through
    the floor. ``share``: the light stream's push over the heavy one's. The mixture's volume is the sum of its parts'. What leaves of each stream is counted from the mixture leaving."""
    h, cp, rd, U = 0.01, 1000.0, 1000.0, 2.0
    part = lambda e: np.clip(e / (cp * 300.0), 0, 1)                              # the light stream's share by mass, 0 at 300 K, 1 at 600 K
    mu = lambda e: 1e-3 * (1 - part(e)) + 2e-5 * part(e)
    w = L.Fluid(lambda e: (300 + e / cp, 1 / ((1 - part(e)) / rd + part(e) * ratio / rd), mu(e), mu(e) * cp / 0.7, cp), 0.0, 300.0 * cp, n)
    nx, ny = int(96 * f), int(24 * f)
    if crossing:
        sides = dict(west=G.OPEN, south=lambda M: np.where(abs(M[:, 0] - 0.015) < 0.00251, G.STREAM, G.WALL), north=G.WALL)
    else:
        sides = dict(west=lambda M: np.where(M[:, 1] < h / 2, G.STREAM, G.OPEN), south=G.WALL, north=G.WALL)
    m = G.Bricks(nx, ny, 1, lambda i, j, k: tuple(np.broadcast_arrays(0.06 * np.asarray(i) / nx, h * np.asarray(j) / ny, 0.002 * np.asarray(k))), dict(east=G.OPEN, down=G.SLIP, up=G.SLIP) | sides)
    k, x = m.kind[:m.edges], m.mid[:m.edges, 0]
    light = (k == G.OPEN) & (x < 1e-6)
    push = 0.5 * rd * U * U
    own = np.where(k == G.STREAM, U, np.where(light, (2 if crossing else share) * push, 0.0))
    L.write(out, m, w, T_in=300, T_far=600, own=own, U=U * np.sqrt(ratio * share), turb=turb, size=h / 2)
    try:
        said = str(L.run(out, ROUNDS, TOL, ease)).splitlines()[-1]
    except RuntimeError as e:
        return dict(cells=m.n, ratio=ratio, said=str(e)[-120:], settled=False)
    s = L.Saved(out, m, w)
    z = s.heat / (cp * 300.0)                                                     # kg/s of the light stream, out positive
    heavy, st, end = s.mass - z, k == G.STREAM, (k == G.OPEN) & ~light
    return dict(cells=m.n, ratio=ratio, said=said[-120:], settled=f"after {ROUNDS} " not in said, heavy_in=float(-s.mass[st].sum()), light_in=float(-s.mass[light].sum()), back=float(s.mass[light].clip(0).sum() - s.mass[end].clip(None, 0).sum()),
                all_gain=float(s.mass.sum() / -s.mass[st | light].sum()), heavy_gain=float(heavy[end].sum() / -heavy[st | light].sum() - 1), light_gain=float(z[end].sum() / -z[st | light].sum() - 1))


MIX = {f"mix{'_cross' if c else ''}_{r}": (lambda out, f, r=r, c=c: _mix(out, f, r, c)) for r in (1, 5, 10, 20, 50, 100, 500) for c in (False, True)}
CASES = dict(base=base, **MIX, nozzle=nozzle, step800=step800, step_turbulent=step_turbulent, orifice=orifice, short=short, short_cut=short_cut, jet20=jet20, jet20_plain=jet20_plain, jet60=jet60, tunnel=tunnel, cylinder=cylinder)


def do(name, f):
    f = float(f)
    out = WORK / f"{name}_{f:g}"
    t = time.time()
    r = CASES[name](out, f) | dict(seconds=round(time.time() - t))
    book = WORK / "results.json"
    old = json.loads(book.read_text()) if book.exists() else {}
    old.setdefault(name, {})[f"{f:g}"] = r
    book.write_text(json.dumps(old))
    print(name, f, json.dumps({k: v for k, v in r.items() if k != "curve"}), flush=True)
    return r


def picture(to):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    R = json.loads((WORK / "results.json").read_text())
    blue, light = "#257de0", "#a9cbf3"
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 10, "axes.titlelocation": "left"})
    fig, axs = plt.subplots(4, 3, figsize=(13, 13.3), layout="constrained", facecolor="white")
    fig.suptitle("Streamwise (blue; pale: coarser mesh) against published cases (black)", x=0.01, ha="left", fontsize=13)
    A = iter(axs.flat)

    def two(name):
        k = sorted(R[name], key=float)
        return [(R[name][a], c) for a, c in zip(k[-2:], (light, blue))]
    dot = dict(ls="", marker="o", color="k", ms=4, zorder=5)

    a = next(A)
    for r, c in two("step800"):
        a.plot(r["curve"]["x"], 1e3 * np.array(r["curve"]["cf"]), color=c)
    a.axhline(0, color="0.8", lw=0.8, zorder=0), a.plot([STEP800["lower"]], [0], **dot)
    a.set(title="Slow flow over a step: where it lands", xlim=(0, 15), xlabel="Distance behind the step, channel heights", ylabel="Wall friction, thousandths")

    a = next(A)
    for r, c in two("step_turbulent"):
        a.plot(r["curve"]["x"], 1e3 * np.array(r["curve"]["cf"]), color=c)
    a.axhline(0, color="0.8", lw=0.8, zorder=0), a.errorbar([DRIVER], [0], xerr=0.1, **dot)
    a.set(title="Fast flow over a step: where it lands", xlim=(0, 20), xlabel="Distance behind the step, step heights", ylabel="Wall friction, thousandths")

    a = next(A)
    for r, c in two("orifice"):
        a.plot(r["curve"]["x"], r["curve"]["p"], color=c)
    a.text(0.4, 0.75, f"Flow coefficient\nStreamwise {r['corner']:.3f}\nISO 5167 {r['corner_iso']:.3f}", transform=a.transAxes)
    a.set(title="Thin plate in a pipe: pressure on the wall", xlim=(-3, 6), xlabel="Distance from the plate, pipe diameters", ylabel="Pressure, over the pipe flow's own")

    a = next(A)
    for name, mark, label, c in (("short", "s", "Cells along the walls", blue), ("short_cut", "o", "Cubes cut by the wall", blue)):
        if name in R:
            k = sorted(R[name], key=float)
            a.plot([{"short": 50, "short_cut": 8}[name] * float(f) for f in k], [R[name][f]["Cd"] for f in k], marker=mark, ms=5, color=c, mfc="w" if name != "short" else c, label=label)
    ref = R["short"]["1"]["ref"]
    a.axhspan(ref - 0.02, ref + 0.02, color="0.88", lw=0), a.axhline(ref, color="k", lw=1, label="Measured, 1965 (band: its stated scatter)")
    a.set(title="Short square-edged hole: flow coefficient", xscale="log", ylim=(0.7, 1.02), xlabel="Cells for each hole diameter, at the edge", ylabel="Flow coefficient")
    a.set_xticks([8, 16, 25, 50, 100, 200], ["8", "16", "25", "50", "100", "200"]), a.minorticks_off(), a.legend(frameon=False)

    a = next(A)
    for name in ("jet20", "jet60"):
        for r, c in two(name):
            a.semilogy(r["curve"]["x"], r["curve"]["p"], color=c)
        a.axvline(r["ref"], color="k", ls=":", lw=1.2)
        a.text(r["ref"] + 0.08, 12 if name == "jet20" else 25, f"{r['ratio']} times", fontsize=8)
    a.set(title="Jet into still air: pressure on its axis", xlim=(0, 8), xlabel="Distance from the hole, diameters (dotted: measured shock)", ylabel="Pressure, over the air's")

    a = next(A)
    k = sorted(R["tunnel"], key=float)[-1]
    W = np.load(WORK / f"tunnel_{k}" / "density.npy")
    a.contour((np.arange(W.shape[1]) + 0.5) / W.shape[0], (np.arange(W.shape[0]) + 0.5) / W.shape[0], W, 24, colors=blue, linewidths=0.6)
    a.fill([0.6, 3, 3, 0.6], [0, 0, 0.2, 0.2], color="0.85")
    a.plot([TUNNEL["bow_floor"], TUNNEL["triple_x"], TUNNEL["step_x"], TUNNEL["roof_x"]], [0.01, TUNNEL["triple_y"], 0.21, 0.99], **dot)
    a.set(title="Mach 3 duct with a step: lines of equal density", aspect="equal", xlabel="Distance, duct heights", ylabel="Height")

    for key, meas, xs, title, lab in (("p", "pm", "xp", "Rocket-type nozzle: pressure on the wall", "Pressure, over the supply's"), ("h", "hm", "xh", "Rocket-type nozzle: heat into the wall", "Heat coefficient, W/m2/K")):
        a = next(A)
        for r, c in two("nozzle"):
            a.plot(r["curve"]["x"], r["curve"][key], color=c)
        a.plot(r["curve"][xs], r["curve"][meas], **dot)
        a.set(title=title, xlim=(0, 1), xlabel="Distance along the nozzle, over its length", ylabel=lab, ylim=(0, None))

    a = next(A)
    r, c = two("cylinder")[-1]
    a.plot(r["curve"]["t"], r["curve"]["drag"], color=c), a.plot(r["curve"]["t"], r["curve"]["lift"], color=light)
    a.axhline(CYLINDER["Cd"], color="k", ls=":", lw=1.2)
    a.text(0.03, 0.55, f"Drag (dotted: published {CYLINDER['Cd']})\nBeats at {r['St']:.3f} (published {CYLINDER['St']})\nPale: sideways force", transform=a.transAxes)
    a.set(title="Round bar in a slow stream: force on it", ylim=(-0.5, 1.7), xlabel="Time, diameters travelled", ylabel="Force coefficient")

    a = next(A)
    for r, c in two("base"):
        a.plot(r["curve"]["x"], r["curve"]["u"], color=c)
    a.axhline(0, color="0.8", lw=0.8, zorder=0), a.plot(*BASE_U.T, **dot)
    a.set(title="Blunt bar at Mach 2.46: speed on the axis behind it", xlim=(0, 6), ylim=(-0.6, 1), xlabel="Distance behind the end, bar radii", ylabel="Speed, over the stream's")

    a = next(A)
    for r, c in two("base"):
        a.plot(r["curve"]["r"], r["curve"]["pb"], color=c)
    a.plot(np.arange(10) / 10, BASE_P, **dot)
    a.set(title="Blunt bar at Mach 2.46: pressure on its end", xlim=(0, 1), ylim=(0, 0.8), xlabel="Distance from the axis, bar radii", ylabel="Pressure, over the stream's")

    a = next(A)
    for name, mark, label in (("mix", "o", "side by side"), ("mix_cross", "s", "one through the floor")):
        k = sorted((int(n.rsplit("_", 1)[1]) for n in R if n.rsplit("_", 1)[0] == name))
        for i, c in ((0, light), (-1, blue)):
            v = [R[f"{name}_{q}"] for q in k]
            v = [r[sorted(r, key=float)[i]] for r in v]
            k, v = zip(*((q, r) for q, r in zip(k, v) if "heavy_gain" in r))
            a.loglog(k, [max(100 * max(abs(r["heavy_gain"]), abs(r["light_gain"])), 1e-5) for r in v], marker=mark, ms=5, color=c, label=label if i else None)
    a.axhline(100 * LIMIT["mix"], color="k", ls=":", lw=1.2)
    a.set(title="Two mixing streams: mass gained or lost by either", xlabel="Density of one stream over the other", ylabel="Percent of its own (dotted: limit)")
    a.legend(frameon=False)
    fig.savefig(to, dpi=110)


if __name__ == "__main__":
    if sys.argv[1] == "picture":
        picture(Path(__file__).resolve().parents[1] / "docs/classics.png")
    for f in sys.argv[2:]:
        do(sys.argv[1], f)
