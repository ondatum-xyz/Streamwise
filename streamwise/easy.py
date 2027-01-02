"""A part in, an answer out. Streamwise picks the mesh, the turbulence and when to stop.

    import streamwise
    r = streamwise.flow(part, 3.0, along="y")                    # water at 3 m/s through a FluidForm part, along y
    r = streamwise.flow(void, mdot=0.1, fluid=streamwise.Fluid.of("ethanol", 300, 20e5), void=True)       # or give the fluid's own shape
    print(r); r.drop, r.film, r.at(12.0); r.near(points); r.draw("flow.png")
    s = streamwise.stress(part, case, material); print(s)        # a fluidform.physics LoadCase, solved on the GPU

Lengths are FluidForm's, mm; the rest SI, but N and MPa in stress."""
from __future__ import annotations

import math
import tempfile
import time
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import liquid as L, mesh3 as G, solid as S

MM = 1e-3


@dataclass(frozen=True)
class Fluid:
    """A liquid (or slow gas) of constant properties, SI; ``fluidform.openfoam.Fluid`` does as well."""
    name: str = "water"
    rho: float = 992.2
    mu: float = 0.653e-3
    k: float = 0.631
    cp: float = 4179.0

    @classmethod
    def of(cls, name, T, p):
        """From CoolProp at ``T`` [K] and ``p`` [Pa]."""
        from CoolProp.CoolProp import PropsSI
        return cls(name, *(PropsSI(q, "T", T, "P", p, name) for q in "DVLC"))


def _box(f, shape, box, axis, void):
    """The box to solve in: as given, or the shape's own, the ends cut a hair inside it so that they are open."""
    if box is None:
        parts = shape if isinstance(shape, (list, tuple)) else [shape]
        got = None
        if all(hasattr(s, "to_ir") for s in parts):
            from fluidform.ir.analysis import bounds
            each = [bounds(s.to_ir()) for s in parts]
            got = None if any(b is None for b in each) else (np.min([b[0] for b in each], 0), np.max([b[1] for b in each], 0))
        if got is None:
            raise ValueError("this shape does not say how large it is: give box=((x, y, z), (x, y, z)), mm")
        lo, hi = (np.array(b, float) for b in got)
        lo[axis], hi[axis] = lo[axis] + 0.01 * (hi - lo)[axis], hi[axis] - 0.01 * (hi - lo)[axis]
    else:
        lo, hi = (np.array(b, float) for b in box)
    if np.any(hi <= lo):
        raise ValueError("the box must be (lowest corner, highest corner)")
    if not void:                                                                       # a side lying on the metal's own face would mesh as a film of fluid between them
        hair = 1e-4 * (hi - lo) * (np.arange(3) != axis)
        lo, hi = lo + hair, hi - hair
    return lo, hi


def _width(f, lo, hi):
    """The passage's width, 4 x volume / wall, mm: the walls counted by how much of the box lies near one, less the part's own flat faces along the box's sides."""
    n = np.maximum((np.array(hi - lo) / ((hi - lo).prod() / 4e5) ** (1 / 3)).astype(int), 4)
    d = (hi - lo) / n
    P = lo + (np.stack(np.meshgrid(*map(np.arange, n), indexing="ij"), -1).reshape(-1, 3) + 0.5) * d
    v = f(P)
    if not (v > 0).any():
        raise ValueError("no fluid in the box")
    e = 1.5 * d.max()
    outer = np.abs(v + np.minimum(P - lo, hi - P).min(1)) < 0.02 * e                   # metal whose nearest face is the box's side
    wall = ((np.abs(v) < e) & ~outer).mean() / (2 * e)
    return min(4 * (v > 0).mean() / max(wall, 1e-9), 2 * (hi - lo).min())


def _cubes(lo, hi, cell):
    """The largest cube up to ``cell`` that fits the box best, and the box cut to a whole number of them about its middle."""
    size, few = hi - lo, math.ceil((hi - lo).min() / cell - 1e-9)
    h = np.array([size.min() / n for n in range(few, max(few + 1, int(1.5 * few) + 2))])
    n = np.maximum(np.floor(size / h[:, None] + 1e-6), 1)
    off = (1 - n * h[:, None] / size).max(1)
    i = int(np.flatnonzero(off <= max(off.min(), 0.002) + 1e-12)[0])
    mid = 0.5 * (lo + hi)
    return h[i], mid - 0.5 * n[i] * h[i], mid + 0.5 * n[i] * h[i]


@dataclass
class Flow:
    """``drop`` inlet to outlet [Pa]; ``mdot`` [kg/s]; ``speed`` in [m/s]; ``warm``: how far the fluid came from its own temperature to the walls' (0 to 1);
    ``film``: mean heat transfer coefficient [W/m2/K]; ``area`` of the walls [m2]; ``width`` 4 x volume / wall [mm] and the Reynolds number on it.
    A flow followed in time gives all of these, ``at`` and ``walls`` as means over the last ``span`` ms of it."""
    drop: float
    mdot: float
    speed: float
    warm: float
    film: float
    area: float
    width: float
    reynolds: float
    turbulent: bool
    settled: bool
    lost: float
    cells: int
    rounds: int
    seconds: float
    mesh: object = field(repr=False)
    saved: object = field(repr=False)
    axis: int = field(repr=False)
    hi: np.ndarray = field(repr=False)
    swing: float = 0.0                # the steady solve went round a level, not towards one: how far either side of it, as a share
    cell: float = 0.0                 # the smallest cells, mm: cubes that fit the box, so two values of across can come to the same
    span: float = 0.0                 # followed in time: how long the means are over, ms, once the start had washed out; 0 for a steady solve
    passes: float = 0.0               # the same as a count of how often the fluid in the box was replaced meanwhile
    moved: float = 0.0                # how unsure those means still are, as a share: how far the first and second halves of the span differ, or twice the standard error
    shake: float = 0.0                # how much the speeds come and go about their means (root mean square, as a share); near 0: it holds steady after all
    windows: np.ndarray = field(default=None, repr=False)      # (pressure drop, warm) of each half pass in time, from the start
    _near: tuple = field(default=None, repr=False)

    def __str__(self):
        how = "settled" if self.settled else f"NOT settled, swinging {100 * self.swing:.2g} % either way," if self.swing else "NOT settled"
        if self.span:
            how = (f"means over {self.span:.3g} ms in time ({self.passes:.2g} passes), {'' if self.settled else 'NOT settled, '}sure to {100 * self.moved:.2g} %, "
                   f"speeds {f'shaking {100 * self.shake:.2g} %' if self.shake > 0.01 else 'steady in the end'},")
        return (f"pressure drop {self.drop / 1e5:.4g} bar at {self.mdot:.4g} kg/s, film coefficient {self.film:.4g} W/m2/K; {'turbulent' if self.turbulent else 'laminar'}, "
                f"Reynolds number {self.reynolds:.0f}; {self.cells:,} cells from {self.cell:.3g} mm, {how} in {self.rounds} rounds, {self.seconds:.0f} s")

    def at(self, x):
        """Across the flow at ``x`` [mm]: area [m2], mean pressure ``p`` [Pa] and how ``warm`` the flow is."""
        m, s, ax, f = self.mesh, self.saved, self.axis, self.mesh.h / 2 ** self.mesh.deep
        ij = [d for d in range(3) if d != ax]
        z = (x * MM - m.lo[ax]) / f
        q = np.flatnonzero((m.base[:, ax] <= z) & (z < m.base[:, ax] + np.maximum(m.wide, 1)))
        n = np.round((self.hi - m.lo)[ij] / f).astype(int)
        who = np.full(tuple(n), -1)
        for c in q[m.wide[q] > 0]:
            (a, b), w = m.base[c][ij], m.wide[c]
            who[a:a + w, b:b + w] = c
        P = np.zeros((*n, 3))
        P[..., ij[0]], P[..., ij[1]] = np.meshgrid(*(m.lo[d] + (np.arange(k) + 0.5) * f for d, k in zip(ij, n)), indexing="ij")
        P[..., ax] = x * MM
        P, who = P.reshape(-1, 3), who.ravel()
        open_ = np.clip(0.5 + m.field(P) / f, 0, 1)
        lost = np.flatnonzero((who < 0) & (open_ > 0))
        if len(lost):                                                                # cells joined to another, and wall layers
            from scipy.spatial import cKDTree
            who[lost] = q[cKDTree(m.at[q]).query(P[lost])[1]]
        P, who, open_ = P[open_ > 0], who[open_ > 0], open_[open_ > 0]
        d = P - m.at[who]
        near = lambda v: v[who] + (m.slope(v)[who] * d).sum(1)
        p, u = near(s.p), near(s.v[:, ax])
        if s.carried is not None:                                                    # the mean of heat times speed, not one mean times the other
            hot = float((open_ * near(s.carried[:, ax])).sum() / (open_ * u).sum())
            return dict(x=float(x), area=float(open_.sum() * f * f), p=float(np.average(p, weights=open_)), warm=(float(s.fluid.at(hot)[0]) - 300) / 10)
        u, T = np.maximum(u, 0), np.clip(near(s.T), 300, 310)
        return dict(x=float(x), area=float(open_.sum() * f * f), p=float(np.average(p, weights=open_)), warm=float(np.average(T, weights=open_ * u) - 300) / 10)

    @property
    def box(self):
        """The box that was solved, (lowest corner, highest corner) [mm]."""
        return self.mesh.lo / MM, self.hi / MM

    def near(self, points):
        """The flow at ``points`` [mm], (n, 3): velocity ``v`` [m/s], pressure ``p`` [Pa], how ``warm`` it is (0 to 1) and ``gap``, the distance to the nearest wall
        [mm], below 0 in the metal. Between cells it runs smoothly through the nearest eight; in the metal, more than a cell from the fluid, all but ``gap`` is 0."""
        P, m, s = np.asarray(points, float).reshape(-1, 3) * MM, self.mesh, self.saved
        if self._near is None:
            from scipy.spatial import cKDTree
            U = np.c_[s.v, s.p, (s.T - 300) / 10]
            self._near = cKDTree(m.at), U, m.slopes(U[:, :3]), np.stack([m.slope(U[:, 3]), m.slope(U[:, 4])], 1)
        tree, U, dv, dq = self._near
        gap, out = np.asarray(m.field(P), float), np.zeros((len(P), 5))
        by = np.flatnonzero(gap > -m.h)
        P = P[by]
        far, who = tree.query(P, k=min(9, m.n), workers=2)
        step, far = P[:, None] - m.at[who], np.maximum(far, 1e-6 * m.h)
        w = (1 / far - 1 / far[:, -1:]) ** 2 + 1e-9 / far[:, -1:] ** 2                 # nothing left of a cell by the time another takes its place: no steps
        a = np.concatenate([np.einsum("nkij,nkj->nki", d[who], step) for d in (dv, dq)], 2)
        size = lambda v: np.linalg.norm(v[..., :3], axis=2)                             # a cell's slope can stop its flow, not turn it round: steep at a wall, it would
        a[..., :3] *= np.minimum(1, size(U[who]) / np.maximum(size(a), 1e-30))[..., None]
        out[by] = ((U[who] + a) * (w / w.sum(1, keepdims=True))[..., None]).sum(1)
        return dict(v=out[:, :3], p=out[:, 3], warm=np.clip(out[:, 4], 0, 1), gap=gap / MM)

    def walls(self):
        """The part's walls where the fluid touches them, a row for each face: ``at`` [mm], ``n`` pointing out of the fluid, ``area`` [m2], pressure ``p`` [Pa] and
        ``heat`` into the fluid [W/m2/K], for each degree between the walls and the fluid coming in. The box's own sides are left out."""
        w = L.walls(self.saved)
        on, area = self.saved.own[w["face"]] != 0, np.linalg.norm(w["n"], axis=1)
        return dict(at=w["at"][on] / MM, n=(w["n"] / area[:, None])[on], area=area[on], p=w["p"][on], heat=w["heat"][on] / 10)

    def draw(self, to, axis=None, at=None):
        """Speed, pressure and temperature where the plane ``axis`` = ``at`` [mm] (through the middle of the box, along the flow) meets the cells."""
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        m, s = self.mesh, self.saved
        axis = (2 if self.axis != 2 else 1) if axis is None else axis
        at = 0.5 * (m.lo + self.hi)[axis] + 1e-9 if at is None else at * MM
        fig, ax = plt.subplots(3, 1, figsize=(10, 9), layout="constrained")
        names = [c for i, c in enumerate("xyz") if i != axis]
        for a, v, t, cm in zip(ax, (np.linalg.norm(s.v, axis=1), s.p, (s.T - 300) / 10), ("Speed, m/s", "Pressure, Pa", "How warm: 0 coming in, 1 on the walls"),
                               ("viridis", "magma", "inferno")):
            a.set_facecolor("0.8")
            fig.colorbar(m.show(a, v, axis, at, cmap=cm), ax=a)
            a.set_title(t, loc="left"), a.set_aspect("equal"), a.set_ylabel(f"{names[1]}, mm")
        ax[-1].set_xlabel(f"{names[0]}, mm")
        fig.savefig(to, dpi=120), plt.close(fig)
        return Path(to)


def _swing(seen, looks=8):
    """How a solve that did not settle was moving, from the (pressure drop, warmth) it showed each time it was looked at. A figure that turned back three times or more
    over the last ``looks`` is going round a level, not towards one: a flow that does not hold steady, which more rounds or a finer mesh will not settle. Gives how far
    either side of that level the figures went, as a share of it; 0 if any of them is still on its way, or there were too few looks to say."""
    v = np.array(seen[-looks:], float)
    if len(v) < 6:
        return 0.0
    half = 0.5 * np.ptp(v, axis=0) / np.maximum(np.abs(v.mean(0)), [1e-30, 0.01])
    d = np.diff(v, axis=0)
    turns, moving = (d[1:] * d[:-1] < 0).sum(0), half > 1e-3
    return float(half[moving].max()) if moving.any() and (turns[moving] >= 3).all() else 0.0


def _still(seen):
    """Whether pressure drop and warmth have come to rest: the last three looks within a thousandth of each other. Two can agree by luck while the solve swings."""
    v = np.array(seen[-3:], float)
    return len(v) == 3 and bool((np.ptp(v, axis=0) <= 1e-3 * np.maximum(np.abs(v[-1]), [1e-30, 0.01])).all()) and not _swing(seen)


def _steady(v):
    """How many of the first windows in time to leave out, the start washing out, and how unsure the mean of the rest is, as a share: how far the means of its two halves
    differ, or twice its standard error if that is more, as halves can agree by luck. As many go as leave that error least, but never less than one pass (two windows)
    nor more than half of them."""
    v = np.array(v, float)
    n = len(v)
    if n < 4:
        return min(2, n - 1), np.inf
    v = v / np.maximum(np.abs(v[n // 2:].mean(0)), [1e-30, 0.01])
    error = lambda k: (v[k:].std(0, ddof=1) / math.sqrt(n - k)).max()
    skip = min(range(2, max(n // 2, 2) + 1), key=error)
    rest, half = v[skip:], (n - skip) // 2
    return skip, float(max(np.abs(rest[:half].mean(0) - rest[-half:].mean(0)).max(), 2 * error(skip)))


def flow(shape, speed=None, *, mdot=None, fluid=Fluid(), along="x", box=None, void=False, across=16, sides="slip", turbulent=None, rounds=3000, layers=None, passes=20, keep=None, watch=False):
    """Flow of a liquid through a part, with the walls held at one temperature: steady, or if it does not hold steady, its means over time.

    ``shape``: a FluidForm object, a list of them, or ``f(points) -> sdf`` [mm]: the metal, or with ``void`` the fluid itself. ``speed`` [m/s] or ``mdot`` [kg/s] in at
    the low end of ``along``. ``box`` [mm]: what part of it to solve; by default all. ``across``: the smallest cells to a passage's width, the one setting of accuracy:
    double it and see whether the answer moves. ``sides`` of the box: "slip" (cut from something larger) or "wall". ``turbulent``: by the Reynolds number unless said.
    ``layers``: thin cells along the wall, True or False; by default only where turbulent. A laminar flow at a Reynolds number in the hundreds needs them too: what drags and
    warms it is a film far thinner than the passage. ``keep``: a folder for the case, else none is kept. ``watch``: a page in the browser that shows it settle, live.

    Where the steady solve goes round a level in place of settling, the flow is followed in time from there, for up to ``passes`` times what it takes to replace the fluid in
    the box: until pressure drop and heat, averaged once the start has washed out, are known to 1 %: four passes or more, whose first and second halves agree.
    ``passes=0``: do not, but warn; ``settled`` is then False and ``swing`` says how far the figures went either side of their level."""
    from .shape import field as sdf
    from .watch import Watch
    if (speed is None) == (mdot is None):
        raise ValueError("give speed or mdot, one of them")
    t0, axis, g = time.perf_counter(), "xyz".index(along), sdf(shape)
    f = (lambda P: -np.asarray(g(P), float)) if void else (lambda P: np.asarray(g(P), float))
    lo, hi = _box(f, shape, box, axis, void)
    h, lo, hi = _cubes(lo, hi, 4 * _width(f, lo, hi) / across)
    name = G.SIDES
    side = {n: G.WALL if sides == "wall" else G.SLIP for n in name} | {name[2 * axis]: G.STREAM, name[2 * axis + 1]: G.OPEN}
    mesh = lambda thin=None: G.Cut(lambda P: MM * f(P / MM), lo * MM, hi * MM, h * MM, deep=2, sides=side, layers=thin)
    m = mesh()
    if m.thin:
        warnings.warn(f"{m.thin} walls or gaps are thinner than the smallest cell, {h / 4:.2g} mm: raise across")
    def look(m):
        E, k = m.edges, m.kind[:m.edges]
        x, rim = m.mid[:E], np.zeros(E, bool)                                          # the box's own sides take no heat
        for d in range(3):
            rim |= (np.abs(np.abs(m.normal[:E, d]) - 1) < 1e-6) & (np.minimum(np.abs(x[:, d] - lo[d] * MM), np.abs(x[:, d] - hi[d] * MM)) < 1e-6 * h * MM)
        return k == G.STREAM, k == G.OPEN, (k == G.WALL) & ~rim, k == G.WALL, m.area[:E]
    i, o, wall, solid, A = look(m)
    if not i.any() or not o.any():
        raise ValueError(f"no fluid runs from one end of the box to the other along {along}")
    speed = mdot / fluid.rho / A[i].sum() if speed is None else speed
    mdot, wide = fluid.rho * speed * A[i].sum(), 4 * m.V.sum() / max(A[solid].sum(), 1e-30)
    mean = mdot / fluid.rho * np.ptp(m.mid[:m.edges, axis]) / m.V.sum()
    Re = fluid.rho * mean * wide / fluid.mu
    turbulent = Re > 2300 if turbulent is None else turbulent
    if turbulent if layers is None else layers:                                        # turbulent: the first at y+ of 1; else five, about as deep as one cube
        try:
            m = mesh(dict(y1=2 * fluid.mu / fluid.rho / (mean * math.sqrt(0.079 * Re ** -0.25 / 2))) if turbulent else dict(y1=h / 4 * MM / 12, grow=1.4, n=5))
            i, o, wall, solid, A = look(m)
            speed = mdot / fluid.rho / A[i].sum()
        except ValueError as no:
            warnings.warn(f"no wall layers on this shape ({no}): " + ("pressure drop and heat may be a third high" if turbulent else "pressure drop and heat will move with across"))
    w, start, last, done, still = L.Fluid.constant(fluid.rho, fluid.mu, fluid.k, fluid.cp, 300, 60), {}, None, 0, False
    seen, went, skip, moved, swing, pause = [], [], 0, 0.0, 0.0, fluid.rho * m.V.sum() / mdot * 1e3 / 2     # ms, half a pass
    figures = lambda s: np.array([np.average(s.push[i], weights=A[i]) - np.average(s.push[o], weights=A[o]), (s.through(o)[3] - 300) / 10])
    with tempfile.TemporaryDirectory() as d:
        d = keep or d
        eye = Watch(d) if watch else None
        try:
            while done < rounds and not still:                                             # cells a wall cuts may flicker for ever; drop and heat settle sooner
                L.write(d, m, w, T_in=300, own=np.where(i, speed, 0) + np.where(wall, 310.0, 0), U=mean, turb=turbulent, size=wide, **start)
                said = L.run(d, min(300 if last is None else 200, rounds - done))
                s = L.Saved(d, m, w)
                done += int(said.split(" rounds")[0].split()[-1])
                now = figures(s)
                seen.append(now)
                still = said.startswith("settled") or _still(seen)
                last, start = now, dict(W=np.c_[s.v, s.p, s.T], K=s.K)
                swing = 0.0 if still else _swing(seen)
                if swing and len(seen) >= 8 and passes:                                # more rounds will not settle it
                    break
            if swing and passes:                                                       # so follow it in time, from where that left it
                L.write(d, m, w, T_in=300, own=np.where(i, speed, 0) + np.where(wall, 310.0, 0), U=mean, turb=turbulent, size=wide, **start)
                while len(went) < 2 * passes and not still:
                    L.march(d, (len(went) + 1) * pause, pause, 2.0, rounds=3, carry=bool(went), keen=1)
                    went.append(figures(L.Saved(d, m, w, mean=True)))
                    skip, moved = _steady(went)
                    still = len(went) - skip >= 8 and moved < 0.01
                s = L.Saved(d, m, w, which=slice(skip, None), mean=True)
                now = figures(s)
        finally:
            if eye:
                eye.close(f"averaged over {(len(went) - skip) / 2:g} passes" if went else "stopped, still moving" if not still else "settled" if said.startswith("settled") else "settled, as pressure drop and heat hold steady")
    warm, area = min(max(now[1], 0.0), 1 - 1e-9), A[wall].sum()
    if went and not still:
        warnings.warn(f"followed in time for {len(went) / 2:g} passes, the means of pressure drop or heat are still unsure by {100 * moved:.2g} %: raise passes")
    elif swing and not went:
        warnings.warn(f"the flow does not hold steady: pressure drop and heat swing {100 * swing:.2g} % either side of a level and were still doing so after {done} rounds. "
                      "More rounds or a finer mesh will not settle it, and each mesh gives its own figures: these are the last ones")
    elif not still:
        warnings.warn(f"pressure drop or heat still moving after {done} rounds")
    over = dict(span=(len(went) - skip) * pause, passes=(len(went) - skip) / 2, moved=moved, windows=np.array(went),
                shake=float(np.sqrt(max(1 - np.average((s.v ** 2).sum(1), weights=m.V) / np.average(s.v2, weights=m.V), 0)))) if went else {}
    return Flow(float(now[0]), float(mdot), float(speed), float(warm), float(mdot * fluid.cp * -math.log(1 - warm) / area) if area else 0.0, float(area), float(wide / MM), float(Re),
                bool(turbulent), bool(still), float(1 + s.mass[o].sum() / s.mass[i].sum()), m.n, done, time.perf_counter() - t0, m, s, axis, hi * MM, swing, float(h / 4), **over)


# ---- stress

def stress_grid(grid, loads, material, stiffness=None, tol=1e-6, x0=None):
    """``fluidform.physics.solve`` on the GPU: a ``VoxelGrid``, its ``RasterisedLoads`` and a material in, the same ``FEAResult`` back.
    ``stiffness``: a multiplier of E for every voxel (a topology design's). A grid with fill fractions (``grid.fraction``) has each cube
    carry that share of its stiffness. ``x0``: displacements to start from (an earlier result's ``displacement``)."""
    from fluidform.physics import FEAResult
    from scipy.ndimage import label
    t0, cell = time.perf_counter(), np.broadcast_to(np.asarray(grid.cell, float), 3)
    if np.ptp(cell) > 1e-6 * cell[0]:
        raise ValueError(f"cubes only: these voxels are {cell} mm")
    rel = np.where(grid.solid, 1.0 if stiffness is None else stiffness, 0.0)
    fixed, force = (np.asarray(a).reshape(*grid.node_shape, 3) for a in (loads.fixed.astype(bool), loads.force))
    corner = [np.array(c) for c in np.ndindex(2, 2, 2)]
    at = lambda a, c: a[tuple(slice(o, o + n) for o, n in zip(c, grid.shape))]
    lab, n = label(rel > 0)                                                          # pieces no path of whole faces joins to a support are left out
    held = np.zeros(n + 1, bool)
    for c in corner:
        held[np.unique(lab[at(fixed.any(-1), c) & (rel > 0)])] = True
    loose = (rel > 0) & ~held[lab]
    if not held[1:].any():
        raise ValueError("no supports: the part is free to move")
    if loose.any():
        warnings.warn(f"{loose.sum()} of {(rel > 0).sum()} solid voxels are not joined to a support and are left out: raise the resolution")
    E = np.where(loose, 0, rel) * float(material.youngs_modulus)
    share = getattr(grid, "fraction", None)                                          # how full each cube is, where FluidForm measured it
    nu, s = float(material.poisson_ratio), S.Solid(np.where(E > 0, 1.0 if share is None else share, 0), cell[0], np.asarray(grid.origin, float), 1e-9)
    on = s.id >= 0
    U, said = s.stretch(E, nu, load=force[on], held=fixed[on], tol=tol, most=60000, x0=None if x0 is None else np.asarray(x0, float).reshape(*grid.node_shape, 3)[on])
    left = float(said.split("left ")[1].split(",")[0])
    i, u, sig = tuple(s.cells.T), np.zeros((*grid.node_shape, 3)), np.zeros((*grid.shape, 6))
    u[on], sig[i] = U, s.stress(U, E, nu)[:, [0, 1, 2, 4, 5, 3]]
    vm, energy, e = np.full(grid.shape, np.nan), np.zeros(grid.shape), U[s.ends].reshape(-1, 24)
    vm[i] = S.von_mises(sig[i][:, [0, 1, 2, 5, 3, 4]])
    with np.errstate(all="ignore"):
        energy[i] = 0.5 * E[i] * s.f[i] * cell[0] * ((e @ S._cube(nu)) * e).sum(1)
    return FEAResult(grid=grid, material=material, displacement=u, stress=sig, von_mises=vm, energy=energy, compliance=float((force[on] * U)[~fixed[on]].sum()),
                     iterations=int(said.split(" iterations")[0].split()[-1]), residual=left, converged=left <= tol * 1.01, seconds=time.perf_counter() - t0, unsupported=int(loose.sum()))


_solve = stress_grid


def stress(parts, case, material=None, resolution=96, cell=None, tol=1e-6, partial=False, x0=None):
    """``fluidform.physics.analyse`` on the GPU: a part, a list or a Scene, a ``LoadCase``, and the same ``FEAResult`` back, for ``show_stress`` and the rest.
    ``partial``: cubes the surface crosses carry the share of them the part fills, so a curved surface is no staircase (needs a FluidForm
    whose ``prepare_analysis`` takes it). ``x0``: displacements to start from."""
    from fluidform.physics.fea import prepare_analysis
    a = prepare_analysis(parts, case, material, resolution, cell, **({"partial": True} if partial else {}))
    r = stress_grid(a.grid, a.loads, a.material, a.stiffness, tol, x0)
    r.owner, r.parts, r.yield_strength = a.owner, a.parts, a.yield_strength
    return r
