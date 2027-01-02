"""Liquid flow and heat, steady (``run``) or in time (``march``), on the meshes of ``streamwise.mesh3``: coolant channels, manifolds, feeds.

The fluid is a table over enthalpy at one pressure (``Fluid``), so density, viscosity, conductivity and heat capacity all follow the
temperature, through a boiling plateau too if the two phases move together (no slip, no nucleate boiling, no dry-out). Pressures are gauge,
against whatever ``pa`` is; the table does not see them. Heat made by friction is left out."""
from pathlib import Path

import numpy as np

from . import mesh3 as G

HEATED = G.HEATED


class Fluid:
    """``of(h)`` gives temperature [K], density, viscosity [Pa s], conductivity [W/m/K] and heat capacity [J/kg/K] at enthalpies h [J/kg]."""

    def __init__(self, of, lo, hi, n=1024):
        self.h = np.linspace(lo, hi, n)
        self.tab = np.stack([np.broadcast_to(np.asarray(v, float), n) for v in of(self.h)], 1)
        if not (np.isfinite(self.tab).all() and (self.tab > 0).all() and (np.diff(self.tab[:, 0]) >= -1e-6).all()):
            raise ValueError("the fluid's table has gaps, or cools as it gains heat")

    @classmethod
    def constant(cls, rho, mu, lam, cp, T=300.0, span=500.0):
        return cls(lambda h: (T + h / cp, rho, mu, lam, cp), -min(span, 0.9 * T) * cp, span * cp, 256)

    @classmethod
    def coolprop(cls, name, p, T0, T1, transport=None, n=1024):
        """From CoolProp at pressure ``p`` [Pa] between two temperatures. ``transport(T, rho)`` gives viscosity and conductivity for fluids
        CoolProp has none for."""
        from CoolProp.CoolProp import PropsSI as S
        def of(h):
            T, r, cp = (S(k, "H", h, "P", p, name) for k in ("T", "D", "C"))
            cp = np.where(np.isfinite(cp) & (cp > 0), cp, np.gradient(h) / np.maximum(np.gradient(T), 1e-6))
            mu, lam = transport(T, r) if transport else (S("V", "H", h, "P", p, name), S("L", "H", h, "P", p, name))
            return T, r, mu, lam, cp
        return cls(of, S("H", "T", T0, "P", p, name), S("H", "T", T1, "P", p, name), n)

    def at(self, h):
        return [np.interp(h, self.h, self.tab[:, i]) for i in range(5)]

    def enthalpy(self, T):
        return np.interp(T, self.tab[:, 0], self.h)


class Sponge:
    """The mesh as a sponge, as open as pipes of its size are at speed ``U`` and more so away from the walls: from what enters each cell and
    the pressures outside, the pressures and flows that lose no mass anywhere. One linear solve, factored once."""

    def __init__(self, m, rho, mu, U, ks=0.0, turb=True):
        from scipy import sparse as sp
        from scipy.sparse import linalg
        self.m, E, k, A = m, m.edges, m.kind, m.area
        solid = np.isin(k[:E], (G.WALL, HEATED))
        self.Dh = Dh = min(4 * m.V.sum() / max(A[:E][solid].sum(), 1e-30), np.ptp(m.at, axis=0).max())
        Re = max(rho * U * Dh / mu, 1.0)
        f = max(64 / Re, 0.25 / np.log10(ks / Dh / 3.7 + 5.74 / max(Re, 2500.0) ** 0.9) ** 2 if turb else 0.0)
        K = np.minimum(4 * np.minimum(m.distance(), Dh) / Dh, 1.0) ** (1 / 7 if turb and Re > 2500 else 1.0)
        self.ut = U * np.sqrt(f / 8)                                                        # friction speed
        self.K = K = K * m.V.sum() / (K * m.V).sum() * 2 * Dh / (f * rho * U)            # speed for each Pa/m
        self.i = i = np.flatnonzero(k == G.INNER)
        self.a, self.b, dn = m.a[i], m.b[i], np.maximum((m.d[i] * m.normal[i]).sum(1), 0.3 * np.linalg.norm(m.d[i], axis=1))
        a, b = self.a, self.b
        self.g = g = A[i] / dn * 2 * K[a] * K[b] / (K[a] + K[b])
        self.out = np.flatnonzero((k[:E] == G.OPEN) | (k[:E] == G.CHAMBER))
        self.go = K[m.a[self.out]] * A[self.out] / np.maximum((m.d[self.out] * m.normal[self.out]).sum(1), 1e-30)
        L = sp.csr_matrix((np.r_[-g, -g], (np.r_[a, b], np.r_[b, a])), (m.n, m.n))
        self.L = (L + sp.diags(np.bincount(a, g, m.n) + np.bincount(b, g, m.n) + np.bincount(m.a[self.out], self.go, m.n))).tocsc()
        if m.n < 200_000:
            lu = linalg.spilu(self.L, drop_tol=1e-3, fill_factor=6)
            self.M = linalg.LinearOperator(self.L.shape, lu.solve)
        else:
            self.M = sp.diags(1 / self.L.diagonal())

    def flow(self, into, outside=0.0, ease=1.0):
        """Pressures [Pa] and velocities [m/s] for the volume [m3/s] entering each cell from outside the mesh; ``ease`` times as open."""
        from scipy.sparse import linalg
        m, g, go = self.m, self.g * ease, self.go * ease
        ao = m.a[self.out]
        pb = np.broadcast_to(outside, len(ao))
        rhs = into / ease + np.bincount(ao, self.go * pb, m.n)
        solve, kw = (linalg.gmres, dict(restart=60, maxiter=20)) if m.n < 200_000 else (linalg.cg, dict(maxiter=20000))
        with np.errstate(all="ignore"):
            p, _ = solve(self.L, rhs, M=self.M, rtol=1e-6, **kw)
        q = np.zeros(len(m.a))
        q[self.i], q[self.out] = g * (p[self.a] - p[self.b]), go * (p[ao] - pb)
        return p, q

    def velocity(self, q):
        """Each cell's velocity from what crosses its faces (Perot 2000)."""
        m, i, v = self.m, self.i, np.zeros((self.m.n, 3))
        arm = m.mid[i] - m.at[self.a] - m.d[i]                                       # from the cell beyond to the face, as that cell sees it
        arm = np.where(m.turned[i, None], arm @ m.spin, arm)
        for x in range(3):
            v[:, x] = np.bincount(m.a, q * (m.mid[:, x] - m.at[m.a, x]), m.n) - np.bincount(self.b, q[i] * arm[:, x], m.n)
        return v / m.V[:, None]


def start(m, fluid, *, T_in, own=None, U=0.01, pa=0.0, p0=0.0, ks=0.0, turb=True):
    """A smooth start: no mass is lost anywhere, splits are about right and the pressure falls about as it should, so little is left to settle.
    Turbulence too, as in a pipe, rather than carried in from the inlet. Gives ``W`` and ``K`` for ``write``."""
    E, k = m.edges, m.kind
    own = np.zeros(E) if own is None else np.asarray(own, float) * np.ones(E)
    _, rho, mu, _, _ = fluid.at(fluid.enthalpy(T_in))
    s, inn = Sponge(m, rho, mu, U, ks, turb), np.flatnonzero(k[:E] == G.STREAM)
    p, q = s.flow(np.bincount(m.a[inn], own[inn] * m.area[inn], m.n), own[s.out] + np.where(k[s.out] == G.CHAMBER, p0, pa))
    q[inn] = -own[inn] * m.area[inn]
    y, nu = np.clip(m.distance(), 1e-9, s.Dh / 4), mu / rho
    kin = s.ut ** 2 / 0.3 * np.minimum((y * s.ut / nu / 12) ** 2, 1)
    om = np.hypot(s.ut / (0.3 * 0.41 * y), 6 * nu / (0.075 * y * y))
    v = s.velocity(q)
    if not len(inn):                                                                 # pressure alone drives no faster than this
        v *= min(1, np.sqrt(2 * np.ptp(own[s.out] + np.where(k[s.out] == G.CHAMBER, p0, pa)) / rho) / max(np.linalg.norm(v, axis=1).max(), 1e-30))
    return np.c_[v, p, np.full(m.n, T_in)], np.c_[kin, om]


def write(out, m, fluid, *, T_in, own=None, U=0.01, W=None, K=None, turb=True, pa=0.0, p0=0.0, T_far=None, Tw=0.0, ks=0.0,
          force=(0, 0, 0), loss=0.0, intensity=0.05, size=1e-3, drift=None, spin=(0, 0, 0), still=None):
    """``U``: the flow's typical speed [m/s]. ``own``: a number for each of the mesh's edge faces: speed in [m/s] at STREAM (below 0: drawn off at that speed), extra pressure
    [Pa] at OPEN and CHAMBER, temperature [K] at WALL (0: ``Tw``; that 0 too: no heat), heat into the fluid [W/m2] at HEATED. ``W``: start,
    (velocity [m/s], pressure [Pa], temperature [K]) of every cell, or None for the smooth one; ``K`` its turbulence, k [m2/s2] and omega [1/s]. ``force``: N/m3. ``loss``: a number for each cell, or one for all:
    what a filling such as a swirler or a screen takes from the flow, in dynamic pressures for each metre. ``size``: the passage's width [m], for the turbulence in.
    ``drift``: velocity [m/s] of each edge face's wall, (edges, 3): it drags the liquid along itself. ``spin``: the mesh turns about an axis through the origin [rad/s];
    all walls turn with it but those ``still`` (True for each such edge face), which must be round about that axis. Velocities are the liquid's own, not against the mesh."""
    out, E = Path(out), m.edges
    out.mkdir(parents=True, exist_ok=True)
    if W is None:                                                                      # a new solve, not one carried on: its history starts here
        (out / "rounds.txt").unlink(missing_ok=True)
    (out / "carry.bin").unlink(missing_ok=True)
    for f in out.glob("out_*.bin"):
        f.unlink()
    own = np.zeros(E) if own is None else np.asarray(own, float) * np.ones(E)
    k = m.kind[:E]
    scale = np.select([k == G.STREAM, (k == G.OPEN) | (k == G.CHAMBER), k == G.WALL, k == HEATED], [1e-3, 1e-6, 1e-3, 1e-9], 0.0)
    num = np.zeros(len(m.a), "<f4")
    num[:E] = own * scale
    u = 1e-3 * U
    o = k == G.OPEN
    kin = 1.5 * (intensity * u) ** 2
    h = fluid.h * 1e-6
    spin, frame = np.asarray(spin, float), np.cross(np.asarray(spin, float), m.mid)
    side = np.c_[m.t, 1e-3 * (frame * m.normal).sum(1)]                                  # how fast the mesh moves through each face
    wall = np.isin(k, (G.WALL, HEATED))
    side[:E, :3] = 1e-3 * wall[:, None] * ((0 if drift is None else np.asarray(drift, float)) + frame[:E] * (1 if still is None else ~np.asarray(still, bool)[:, None]))
    p = dict(liquid=1, spin_x=1e-3 * spin[0], spin_y=1e-3 * spin[1], spin_z=1e-3 * spin[2], turb=int(turb), fix_p=p0 * 1e-6, h0=h[0], per_h=1 / (h[1] - h[0]), last=len(h) - 1,
             pa=pa * 1e-6, h_in=1e-6 * fluid.enthalpy(T_in), h_far=1e-6 * fluid.enthalpy(T_far or T_in), Tw=Tw * 1e-3, k_in=kin, w_in=np.sqrt(kin) / (0.09 ** 0.25 * 0.07 * size),
             k_far=kin, w_far=np.sqrt(kin) / (0.09 ** 0.25 * 0.07 * size), ks=ks, **{f"force_{a}": f * 1e-6 for a, f in zip("xyz", force)})
    save = lambda n, a, t="<f4": np.ascontiguousarray(a).astype(t).tofile(out / n)
    pad = lambda a: np.c_[a, np.zeros(len(a))]
    save("cell.bin", np.stack([1 / m.V, m.distance()], 1)), save("start.bin", m.start, "<u4")
    save("link.bin", G.linked(m), "<u4"), save("share.bin", pad(m.share))
    save("pair.bin", np.stack([m.a, np.where(m.kind == G.INNER, m.b, m.a), m.kind, num.view("<u4") + m.level_with + 2 * m.turned], 1), "<u4")
    save("up.bin", np.c_[m.up, np.ones(m.n) * loss])
    save("face.bin", np.c_[m.normal, m.area]), save("reach.bin", np.c_[m.d, m.s]), save("side.bin", side)
    t = fluid.tab
    save("fluid.bin", np.c_[t[:, 0] * 1e-3, t[:, 1], t[:, 2] * 1e-3, t[:, 3] * 1e-6, t[:, 4] * 1e-3, np.zeros((len(t), 3))])
    if W is None:
        W = [0, 0, 0, pa, T_in]
        if (o | (k == G.CHAMBER)).any():
            W, K1 = start(m, fluid, T_in=T_in, own=own, U=U, pa=pa, p0=p0, ks=ks, turb=turb)
            K = K1 if K is None and turb else K
            turns, rim = np.cross(spin, m.at), o | (k == G.CHAMBER)                    # turning with the mesh; its pressure is measured from where it is set
            fling = 0.5 * fluid.at(fluid.enthalpy(T_in))[1]
            W = W + np.c_[turns, fling * ((turns ** 2).sum(1) - np.average((frame[:E][rim] ** 2).sum(1), weights=m.area[:E][rim])), np.zeros(m.n)]
    W = np.ones((m.n, 5)) * np.asarray(W, float)
    K = np.ones((m.n, 2)) * ([kin, p["w_in"]] if K is None else np.asarray(K, float) * [1e-6, 1e-3])
    save("u.bin", np.c_[W[:, 3] * 1e-6, W[:, :3] * 1e-3, 1e-6 * fluid.enthalpy(W[:, 4]), K, 0 * K[:, 0]]), save("e.bin", 1e-3 * (W[m.a, :3] * m.normal).sum(1) - side[:, 3])
    p |= dict(cells=m.n, faces=len(m.a), links=len(m.link), edges=E, turn_x=m.axis[0], turn_y=m.axis[1], turn_z=m.axis[2], turn_a=m.turn)
    (out / "case.txt").write_text("".join(f"{a} {float(v)!r}\n" for a, v in p.items()))
    return p


def run(out, rounds=1000, tol=1e-4, ease=0.8, **more):
    """Solve until neither speeds, pressures nor heat move by more than ``tol`` of their spread in 20 rounds, or for ``rounds``. ``ease``: how far each round goes;
    a run that breaks down starts again with less. ``more``:
    ``sweeps`` (pairs, for speeds, heat and turbulence) and ``inner`` (steps of the pressure's solve) in every round;
    ``snap`` (a multiple of 20) saves every so many rounds from ``snap_from`` on, to average a flow that never settles: ``Saved(..., which=i)`` reads each."""
    if more.get("snap", 0) % 20:
        raise ValueError("snap goes in twenties: 20, 40, 60 ... rounds")
    _set(out, dict(timed=0) | more)
    while True:
        try:
            return G.run(out, rounds, tol, ease)
        except RuntimeError as e:
            if "broke down" not in str(e) or ease < 0.45:
                raise
            ease = round(ease - 0.2, 2)
            for old in Path(out).glob("out_*.bin"):
                old.unlink()
            print(f"{e}; again from the start, at ease {ease}")


def _set(out, more):
    f = Path(out) / "case.txt"
    f.write_text("".join(ln + "\n" for ln in f.read_text().splitlines() if ln.split()[0] not in more) + "".join(f"{k} {float(v)!r}\n" for k, v in more.items()))


def march(out, end, save, cfl=1.0, *, dt=None, rounds=4, carry=False, **more):
    """Follow the flow in time to ``end``, saving every ``save``, both ms: the state then, and its mean since the last save (``Saved(..., mean=True)``).

    Every cell takes the same step, second order in time: ``dt`` [ms], or what lets the flow cross ``cfl`` of a cell, but for the hundredth of the volume it crosses
    soonest; cut a little so that a whole number of steps makes a save. The step is implicit, so a long one blurs what it steps over but does not blow up. ``rounds`` of
    the steady solver's work go into each step, each with its own pressure solve. ``carry``: go on from where the last ``march`` in this folder stopped, as if it
    had not but for the pressure solve's last digits, with its step; ``end`` counts from the very start. ``more``: ``sweeps`` and ``inner`` as in ``run``. Says what share of the mass crossing the cells was astray."""
    _set(out, dict(timed=1, carry=int(carry), rounds=rounds) | ({} if dt is None else dict(dt=dt)) | more)
    return G.run(out, end, save, cfl)


class Saved:
    """A save in plain units: ``v`` [m/s], ``p`` [Pa], ``T`` [K], ``rho``, ``h`` [J/kg], ``K`` (k [m2/s2], omega [1/s]); at the edges ``mass`` [kg/s] and ``heat`` [W] out
    of the fluid with the flow, and ``push`` the pressure [Pa]. After ``march``: ``t`` [ms]; ``mean`` gives the mean since the save before instead, of all the saves in ``which`` if
    that is a slice; ``carried`` is then the mean of enthalpy times velocity [W/m2 over density], and ``v2`` that of speed squared, which hold what comes and goes too."""

    def __init__(self, out, m, fluid, which=-1, mean=False):
        out = Path(out)
        self.m, self.fluid = m, fluid
        self.par = {k: float(v) for k, v in (ln.split() for ln in (out / "case.txt").read_text().splitlines())}
        self.own = np.fromfile(out / "pair.bin", "<u4").reshape(-1, 4)[:m.edges, 3].copy().view("<f4").astype(float)
        files, E = sorted(out.glob("out_*.bin"))[which], 8 * m.edges
        files = files if isinstance(which, slice) else [files]
        if not mean and len(files) != 1 or not files:
            raise ValueError("one save, or the mean of several")
        self.t, a = int(files[-1].stem[4:]) * 1e-6, sum(np.fromfile(f, "<f4").astype(float) for f in files) / len(files)
        timed = len(a) > 16 * m.n + E
        if mean and not timed:
            raise ValueError("no means here: this case was not solved in time")
        c, e = (a[8 * m.n:16 * m.n], a[16 * m.n + E:16 * m.n + 2 * E]) if mean else (a[:8 * m.n], a[16 * m.n:16 * m.n + E])
        c, e = c.reshape(-1, 8), e.reshape(-1, 8)
        self.carried = self.v2 = None
        if mean:
            x = a[16 * m.n + 2 * E:].reshape(-1, 4)
            self.carried, self.v2 = 1e9 * x[:, :3], 1e6 * x[:, 3]
        self.rho, self.v, self.p, self.K, self.h = c[:, 0], 1e3 * c[:, 1:4], 1e6 * c[:, 4], c[:, 5:7] * [1e6, 1e3], 1e6 * c[:, 7]
        self.T, A = fluid.at(self.h)[0], m.area[:m.edges]
        self.drift = 1e3 * np.fromfile(out / "side.bin", "<f4").reshape(-1, 4)[:m.edges, :3].astype(float)
        self.spin = 1e3 * np.array([self.par.get(f"spin_{x}", 0.0) for x in "xyz"])
        flow = ~np.isin(m.kind[:m.edges], (G.WALL, G.SLIP, HEATED))
        self.mass, self.heat, self.push = 1e3 * e[:, 0] * A * flow, 1e9 * e[:, 4] * A * flow, 1e6 * e[:, 5] * flow

    def through(self, on):
        """Mass flow [kg/s], and pressure, total pressure, temperature averaged over it, at the edge faces ``on``."""
        c, w = self.m.a[:self.m.edges][on], np.abs(self.mass[on])
        h = self.heat[on].sum() / self.mass[on].sum()
        un = self.mass[on] / (self.rho[c] * self.m.area[:self.m.edges][on])
        return self.mass[on].sum(), (self.push[on] * w).sum() / w.sum(), ((self.push[on] + 0.5 * self.rho[c] * un ** 2) * w).sum() / w.sum(), float(self.fluid.at(h)[0])


def walls(s):
    """What each wall face bears: place, outward area vector [m2], pressure and friction [Pa], heat into the fluid [W/m2], temperature [K], y+."""
    m, q, F = s.m, s.par, s.fluid
    f = np.flatnonzero(np.isin(m.kind[:m.edges], (G.WALL, HEATED)))
    c, n, own, hot = m.a[f], m.normal[f], s.own[f], m.kind[f] == HEATED
    T, y = s.T[c], np.maximum((m.d[f] * n).sum(1), 1e-9)
    along = s.v[c] - s.drift[f]
    along = along - (along * n).sum(1)[:, None] * n
    sp, cp = np.linalg.norm(along, axis=1) + 1e-9, F.at(s.h[c])[4]
    Tw = np.where(hot, 0, np.where(own != 0, own, q["Tw"])) * 1e3
    _, r, mu, lam, _ = F.at(0.5 * (s.h[c] + np.where(Tw > 0, np.maximum(s.h[c] + cp * (Tw - T), F.h[0]), s.h[c])))
    nu, a, b, yp = mu / r, 1.0, 1.0, 0 * y
    if q["turb"]:
        per, Pr = y / nu, mu * cp / lam
        law = lambda yp, ks: np.maximum(G.uplus(yp) - np.log(1 + 0.3 * ks) / 0.41 * (1 - np.exp(-yp / 11)), 0.2 * G.uplus(yp))
        ut = np.sqrt(sp / per)
        for _ in range(8):
            ut = np.sqrt(ut * sp / law(np.maximum(ut * per, 1e-3), ut * q["ks"] / nu))
        uk = 0.5477 * np.sqrt(s.K[c, 0])
        yp = np.maximum(np.where(uk * per > 11, np.maximum(ut, uk), ut) * per, 1e-3)
        ks, t = yp / per * q["ks"] / nu, G.tplus(yp, Pr)
        grains = law(yp, ks) + 5.19 * np.maximum(ks, 1) ** 0.2 * Pr ** 0.44 - 8.48
        t = t + (np.minimum(t, grains) - t) * np.clip(np.log(np.maximum(ks, 1e-3) / 5) / 2.639, 0, 1)
        a, b = np.maximum(yp / law(yp, ks), 1), np.maximum(Pr * yp / t, 1)
    heat = np.where(hot, own * 1e9, np.where(Tw > 0, lam * b * (Tw - T) / y, 0))
    p = s.p[c] + (m.slope(s.p)[c] * m.d[f]).sum(1)
    drag = (mu * a / y)[:, None] * along
    return dict(face=f, cell=c, at=m.mid[f], n=n * m.area[f, None], p=p, drag=drag, shear=np.linalg.norm(drag, axis=1), heat=heat,
                T=np.where(Tw > 0, Tw, T + heat * y / (lam * b)), yplus=yp)
