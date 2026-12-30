"""A centrifugal impeller in, its head, torque and efficiency out: the whole wheel, solved in a mesh that spins with it.

    import streamwise
    r = streamwise.impeller(r1=8, r2=20, b=2, beta1=30, beta2=40, blades=6, t=0.8, gap=0.3,
                            rpm=20000, mdot=0.5, fluid=streamwise.Fluid())
    print(r); r.head, r.torque, r.efficiency; r.draw("impeller.png")

Blades stand on a flat spinning disc at z = 0, under a flat casing that stands still, and turn anticlockwise seen from above. Liquid comes down
the eye, between the hub and the casing's bore. ``shape=`` takes any other wheel instead of the even blades. Lengths in mm, angles in degrees
from the tangent, the rest SI."""
from __future__ import annotations

import math
import tempfile
import time
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import liquid as L, mesh3 as G

MM = 1e-3


@dataclass
class Impeller:
    """``head``: total head the liquid gains from eye to just past the tip [J/kg], ``rise`` the same as pressure [Pa]; ``given``: what the wheel puts
    in [J/kg]; ``torque`` [N m] and ``power`` [W] of the wheel's front; ``efficiency``: head over what is given; ``slip``: the liquid's swirl at the
    tip over what the blades' angle would give; ``swirl``, ``out``: its mean speeds round and outward just past the tip [m/s]."""
    head: float
    rise: float
    given: float
    torque: float
    power: float
    efficiency: float
    slip: float
    swirl: float
    out: float
    tip: float
    mdot: float
    settled: bool
    lost: float
    cells: int
    rounds: int
    seconds: float
    yplus: float
    mesh: object = field(repr=False)
    saved: object = field(repr=False)
    size: tuple = field(repr=False)
    looks: object = field(repr=False)                       # head, torque, swirl and outward speed each time the run was looked at

    def __str__(self):
        return (f"total pressure rise {self.rise / 1e5:.4g} bar ({self.head:.4g} J/kg) at {self.mdot:.4g} kg/s, torque {self.torque:.4g} N m, {self.power:.4g} W, "
                f"efficiency {self.efficiency:.1%}; slip factor {self.slip:.3f}; {self.cells:,} cells, {'settled' if self.settled else 'NOT settled'} in {self.rounds} rounds, {self.seconds:.0f} s")

    def draw(self, to, up=0.5, across=900):
        """Pressure, and speed against the blades, ``up`` of the blades' height above the disc."""
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from scipy.spatial import cKDTree
        m, s = self.mesh, self.saved
        shape, r3, b = self.size
        x = np.linspace(-r3, r3, across)
        X, Y = np.meshgrid(x, x)
        P = np.c_[X.ravel(), Y.ravel(), np.full(X.size, up * b)]
        near = abs(m.at[:, 2] - up * b * MM) < 0.4 * b * MM
        c = np.flatnonzero(near)[cKDTree(m.at[near] / MM).query(P)[1]]
        hide = (np.hypot(P[:, 0], P[:, 1]) > r3) | (shape(P) < 0)
        rel = np.linalg.norm(s.v - np.cross(s.spin, m.at), axis=1)
        fig, ax = plt.subplots(1, 2, figsize=(13, 6), layout="constrained")
        for a, v, t, cm in zip(ax, ((s.p - np.percentile(s.p, 0.5)) / 1e5, rel), ("Pressure over the lowest, bar", "Speed against the blades, m/s"), ("magma", "viridis")):
            z = np.where(hide, np.nan, v[c])
            lo, hi = np.nanpercentile(z, [1, 99])
            i = a.imshow(z.reshape(X.shape), origin="lower", extent=(-r3, r3, -r3, r3), cmap=cm, vmin=lo, vmax=hi)
            a.set_title(t, loc="left"), a.set_xlabel("mm"), a.set_facecolor("0.85")
            fig.colorbar(i, ax=a, shrink=0.8)
        fig.savefig(to, dpi=120), plt.close(fig)
        return Path(to)


def wheel(*, r1, r2, b, beta1, beta2, blades, t, splitters, hub, lead):
    """Below 0 in the blades and the hub [mm]: blades of even thickness whose angle goes evenly from ``beta1`` at the eye to ``beta2`` at the tip."""
    x = np.linspace(hub, r2, 2000)
    be = np.radians(beta1 + (beta2 - beta1) * np.clip((x - r1) / (r2 - r1), 0, 1))
    f = 1 / (x * np.tan(be))
    turn = -np.r_[0, np.cumsum(0.5 * (f[1:] + f[:-1]) * np.diff(x))]
    pitch, half = 2 * math.pi / blades, 0.5 * (lead + r2)

    def shape(P):
        r = np.hypot(P[:, 0], P[:, 1])
        q = np.arctan2(P[:, 1], P[:, 0]) - np.interp(r, x, turn)
        side = lambda q: np.abs((q + 0.5 * pitch) % pitch - 0.5 * pitch) * r * np.sin(np.interp(r, x, be)) - 0.5 * t
        full = np.maximum(side(q), lead - r)
        if splitters:
            full = np.minimum(full, np.maximum(side(q - 0.5 * pitch), half - r))
        return np.minimum(np.maximum.reduce([0.8 * full, r - r2, P[:, 2] - b]), r - hub)           # 0.8: where the angle changes, the turned distance overstates
    return shape


def impeller(*, r1, r2, b, rpm, mdot, fluid, beta1=None, beta2=None, blades=None, t=None, splitters=False, gap=0.0, hub=None, lead=None, shape=None, outlet=1.25,
             fine=1.0, turbulent=True, friction=True, rounds=3000, keep=None):
    """``r1``: the eye's radius, ``r2``: the tip's, ``hub``: the shaft's in the eye (default 0.4 of the eye); ``b``: the blades' height, ``gap``: between them and the
    still casing; ``beta1``, ``beta2``: the blades' angles from the tangent at the eye and the tip (under 90: swept back); ``blades``: the full ones, ``splitters``: a
    half-length one between each two; ``t``: their thickness; ``lead``: where they start (default a third of the way from hub to eye). ``shape(points)``, in mm and
    below 0 in the metal, or a FluidForm part, takes the blades' and hub's place. The liquid leaves at ``outlet`` times the tip's radius. ``fine``: the one setting of
    accuracy: 2 halves every cell.
    ``friction``: False lets the liquid slide along every wall, for checks against theory."""
    t0, w = time.perf_counter(), 2 * math.pi * rpm / 60
    hub = 0.4 * r1 if hub is None else hub
    lead = hub + 0.35 * (r1 - hub) if lead is None else lead
    if not 0 <= hub < lead < r2 or not hub < r1 < r2:
        raise ValueError("radii must grow: hub, lead, tip; and the eye between hub and tip")
    if shape is None:
        if None in (beta1, beta2, blades, t):
            raise ValueError("give beta1, beta2, blades and t, or a shape")
        shape = wheel(r1=r1, r2=r2, b=b, beta1=beta1, beta2=beta2, blades=blades, t=t, splitters=splitters, hub=hub, lead=lead)
    elif not callable(shape):
        from .shape import field as sdf
        shape = sdf(shape)
    top, r3, high, U = b + gap, outlet * r2, b + gap + 0.6 * r1, w * r2 * MM
    small = high / math.ceil(high / min(b / 12, gap / 2.5 if gap else b) * fine / 2) / 2                  # the smallest cell, a whole number of pairs to the height

    def gas(P):
        r, z = np.hypot(P[:, 0], P[:, 1]), P[:, 2]
        room = np.minimum(np.maximum(r - r3, z - top), r - r1)
        return np.minimum(-room, shape(P))
    side = 2 * small * math.ceil(r3 / small / 2 + 0.6)
    m = G.Cut(lambda P: MM * gas(P / MM), np.array([-side, -side, 0]) * MM, np.array([side, side, high]) * MM, 2 * small * MM, deep=1,
              sides=dict(down=G.WALL, up=G.OPEN, west=G.WALL, east=G.WALL, south=G.WALL, north=G.WALL))
    E = m.edges
    x, n, A = m.mid[:E] / MM, m.normal[:E], m.area[:E]
    r, k = np.hypot(x[:, 0], x[:, 1]), m.kind[:E]
    k[(k == G.WALL) & (abs(r - r3) < 0.5 * small) & (abs(n[:, 2]) < 0.5)] = G.STREAM
    k[(k == G.WALL) & (r > r2 + 0.5 * small)] = G.SLIP                                     # past the wheel no wall slows the turning, or it runs back in from the rim
    i, o = k == G.OPEN, k == G.STREAM                                                     # in at one pressure, drawn off evenly all round
    still = (k == G.WALL) & (x[:, 2] > top - 0.3 * small) & ((abs(n[:, 2]) > 0.7) | (r > r1 - 0.3 * small))
    metal = np.flatnonzero((k == G.WALL) & ~still)
    if not friction:
        k[k == G.WALL] = G.SLIP
    f, start, seen, done, calm = L.Fluid.constant(fluid.rho, fluid.mu, fluid.k, fluid.cp, 300, 60), {}, [], 0, False
    P = m.at / MM
    rr = np.hypot(P[:, 0], P[:, 1])
    ring = np.flatnonzero((rr > 1.02 * r2) & (rr < 1.02 * r2 + 3 * small))                       # just past the tip, weighed by what flows out there

    def tip(s):
        vr, vt = ((P[ring, :2] * s.v[ring, :2]).sum(1), P[ring, 0] * s.v[ring, 1] - P[ring, 1] * s.v[ring, 0]) / rr[ring]
        q = vr * m.V[ring] / rr[ring]
        return (q * (s.p[ring] / fluid.rho + 0.5 * (s.v[ring] ** 2).sum(1))).sum() / q.sum(), (q * vt).sum() / q.sum(), q.sum() / (m.V[ring] / rr[ring]).sum()
    with tempfile.TemporaryDirectory() as d:
        d = keep or d
        while done < rounds and not calm:
            L.write(d, m, f, T_in=300, own=np.where(o, -mdot / fluid.rho / A[o].sum(), 0), U=0.5 * U, turb=turbulent, size=(r1 - hub) * MM, spin=(0, 0, w), still=still, **start)
            said = L.run(d, min(100 if seen else 400, rounds - done), 1e-5)
            s = L.Saved(d, m, f)
            done += int(said.split(" rounds")[0].split()[-1])
            q = -s.mass[i]
            bear = L.walls(s)
            F = np.zeros((E, 3))
            c = m.a[metal]
            F[metal] = n[metal] * (A[metal] * (s.p[c] + (m.slope(s.p)[c] * m.d[metal]).sum(1)))[:, None]
            F[bear["face"]] += bear["drag"] * (A[bear["face"]] * ~still[bear["face"]])[:, None]
            eye = (q * (s.push[i] / fluid.rho + 0.5 * (q / fluid.rho / A[i]) ** 2)).sum() / q.sum()
            total, swirl, out = tip(s)
            seen.append((total - eye, -np.cross(m.mid[:E], F)[:, 2].sum(), swirl, out))
            start, now = dict(W=np.c_[s.v, s.p, s.T], K=s.K), np.array(seen[-3:])        # wakes may sway for ever: three looks that agree, and their mean
            calm = len(now) == 3 and (np.ptp(now[:, :2], axis=0) <= 0.01 * np.abs(now[:, :2].mean(0))).all()
    if not calm:
        warnings.warn(f"head or torque still moving after {done} rounds")
    head, T, swirl, out = (float(v) for v in now.mean(0))
    given, slip = T * w / mdot, float("nan")
    if beta2 is not None and blades:
        way = 2 * math.pi * r2 - blades * (2 if splitters else 1) * t / math.sin(math.radians(beta2))
        slip = (1.02 * swirl + mdot / fluid.rho / (way * b * MM ** 2) / math.tan(math.radians(beta2))) / U    # its swirl falls as 1 / r past the tip
    return Impeller(head, fluid.rho * head, given, T, T * w, head / given, slip, swirl, out, U, float(mdot), bool(calm), float(1 + s.mass[o].sum() / s.mass[i].sum()), m.n, done,
                    time.perf_counter() - t0, float(np.median(bear["yplus"])) if friction else 0.0, m, s, (shape, r3, b), np.array(seen))
