"""Cases for the GPU solver: cut an outline into a stretched rectangular grid, write a case, run it, read it back.

A cell the wall passes through keeps the open part of its faces and volume (cut cells); the wall's area vector is what closes the
cell, so gas at rest stays at rest. Cells left with under ``SMALL`` of their volume are given ``SMALL`` of it: that slows only how
fast they fill, not what they settle to. The GPU works in 32-bit numbers, in m, km/s, kg/m3, MPa, ms and 1000 K.
"""
from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np

from . import chem

ROOT = Path(__file__).resolve().parents[1]
SMALL, SHUT = 0.5, 0.02


def build():
    exe = ROOT / "target/release/streamwise"                       # only when out of date: cargo swaps the file even when nothing changed
    if not exe.exists() or exe.stat().st_mtime < max(f.stat().st_mtime for f in [*(ROOT / "src").iterdir(), ROOT / "Cargo.toml"]):
        subprocess.run(["cargo", "build", "--release", "--quiet", "--manifest-path", str(ROOT / "Cargo.toml")], check=True)
        exe.touch()
    return exe


def spaced(a, b, h, lo=None, hi=None, grow=1.02, most=np.inf):
    """Cell faces: even at ``h`` from ``a`` to ``b``, then each cell ``grow`` times the last (at most ``most``) out to ``lo`` and ``hi``."""
    def out(L):
        s, v = [], h
        while sum(s) < L:
            v = min(v * grow, most)
            s.append(v)
        return np.cumsum(s) * (L / sum(s)) if s else np.zeros(0)
    n = max(1, round((b - a) / h))
    mid = np.linspace(a, b, n + 1)
    return np.r_[a - out(a - lo)[::-1] if lo is not None and lo < a else [], mid, b + out(hi - b) if hi is not None and hi > b else []]


def signed(poly, X, Y, near):
    """Distance [m] inside the closed ``poly`` (minus outside), exact within ``near`` of it and just +-``near`` beyond."""
    from matplotlib.path import Path as MP
    P = np.stack([X.ravel(), Y.ravel()], 1)
    d = np.full(len(P), near)
    for a, b in zip(poly, np.roll(poly, -1, axis=0)):
        lo, hi = np.minimum(a, b) - near, np.maximum(a, b) + near
        i = np.flatnonzero((P[:, 0] >= lo[0]) & (P[:, 0] <= hi[0]) & (P[:, 1] >= lo[1]) & (P[:, 1] <= hi[1]))
        e = b - a
        t = np.clip(((P[i] - a) * e).sum(1) / max((e * e).sum(), 1e-30), 0.0, 1.0)
        d[i] = np.minimum(d[i], np.hypot(*(P[i] - a - t[:, None] * e).T))
    return np.where(MP(poly).contains_points(P), d, -d).reshape(X.shape)


def cut(xf, rf, poly=None, axisym=True, shut=None):
    """Open face areas, volume, hoop area and wall vectors of every cell for the gas inside ``poly`` (all of it if None). ``shut``:
    a mask of cells closed whatever the outline says. Areas are per radian (axisymmetric) or per metre of depth."""
    nx, nr = len(xf) - 1, len(rf) - 1
    dx, dr = np.diff(xf), np.diff(rf)
    h = max(dx.min(), dr.min())
    ph = np.ones((nr + 1, nx + 1)) if poly is None else signed(np.asarray(poly, float), *np.meshgrid(xf, rf), 4 * h)
    ph = np.where(np.abs(ph) < 1e-4 * h, 1e-4 * h, ph)
    k = ph > 0.0

    def span(a, b):                                          # the open stretch of an edge between two corners, as fractions of it
        t = a / np.where(a == b, 1.0, a - b)
        return np.where(a > 0, 0.0, np.where(b > 0, t, 0.0)), np.where(b > 0, 1.0, np.where(a > 0, t, 0.0))
    lo, hi = span(ph[:-1], ph[1:])                           # upright faces
    r0 = rf[:-1, None]
    a, b = r0 + lo * dr[:, None], r0 + hi * dr[:, None]
    Ax = 0.5 * (b * b - a * a) if axisym else b - a
    lo, hi = span(ph[:, :-1], ph[:, 1:])                     # level faces
    Ar = (hi - lo) * dx * (rf[:, None] if axisym else 1.0)
    corners = k[:-1, :-1].astype(int) + k[1:, :-1] + k[:-1, 1:] + k[1:, 1:]
    full = dx * dr[:, None]
    S = np.where(corners == 4, full, 0.0)
    V = S * (0.5 * (rf[1:] + rf[:-1])[:, None] if axisym else 1.0)
    whole = full * (0.5 * (rf[1:] + rf[:-1])[:, None] if axisym else 1.0)
    for j, i in zip(*np.nonzero((corners > 0) & (corners < 4))):
        q = [(xf[i], rf[j], ph[j, i]), (xf[i + 1], rf[j], ph[j, i + 1]), (xf[i + 1], rf[j + 1], ph[j + 1, i + 1]), (xf[i], rf[j + 1], ph[j + 1, i])]
        o = []
        for (x0, y0, p0), (x1, y1, p1) in zip(q, q[1:] + q[:1]):
            if p0 > 0:
                o.append((x0, y0))
            if (p0 > 0) != (p1 > 0):
                t = p0 / (p0 - p1)
                o.append((x0 + t * (x1 - x0), y0 + t * (y1 - y0)))
        o = np.array(o)
        x, y = o[:, 0] - xf[i], o[:, 1]
        c = x * np.roll(y, -1) - np.roll(x, -1) * y
        S[j, i] = 0.5 * c.sum()
        V[j, i] = (c * (y + np.roll(y, -1))).sum() / 6.0 if axisym else S[j, i]
    gas = V > SHUT * whole
    if shut is not None:
        gas &= ~shut
    aw, ae, as_, an = Ax[:, :-1].copy(), Ax[:, 1:].copy(), Ar[:-1].copy(), Ar[1:].copy()
    aw[:, 1:] *= gas[:, :-1]
    ae[:, :-1] *= gas[:, 1:]
    as_[1:] *= gas[:-1]
    an[:-1] *= gas[1:]
    A = np.stack([aw, ae, as_, an], -1) * gas[..., None]
    hoop = S * gas if axisym else np.zeros_like(S)
    # out of the gas into the metal; rounding on a cell with no wall is not a wall
    wall = np.stack([A[..., 0] - A[..., 1], A[..., 2] - A[..., 3] + hoop], -1)
    wall[np.hypot(*np.moveaxis(wall, -1, 0)) < 1e-9 * (A.sum(-1) + 1e-30)] = 0.0
    if poly is not None:                                     # beside the axis the gas's own area is what counts, not its whole ring's
        wall[(corners == 4) & (A > 0).all(-1)] = 0.0
    return dict(A=A, V=np.where(gas, np.maximum(V, SMALL * whole), 1.0), S=hoop, wall=wall, gas=gas, V_open=V)


BASE = dict(viscous=0, turb=0, g=1.4, R=0.287, As=0.0, Ts=0.1104, Pr=0.72, pa=0.1, Ta=0.3, Tw=0.3, m_in=0.0, T_in=1.0, k_in=1e-9, w_in=1e-3,
            k_far=1e-9, w_far=1e-3, left_fixed=0, fix_r=1.0, fix_u=0.0, fix_v=0.0, fix_p=0.1, t0=0.0, p_in=0.0,
            hush=0.0, cold=0, stag=0, chem=0, react=1, nz=0, nc=0, ne=0, nd=0, lr0=0.0, dlr=1.0, elo0=0.0, elo1=0.0, ehi0=1.0, ehi1=1.0)


def write(out, xf, rf, c, W, K=None, dist=None, keep=None, inlet=None, tables=None, S=None, s_in=(1.0, 0.0), s_far=(0.0, 0.0), **par):
    """Write a case: grid, cut cells, the start ``W`` (rho, u, v, p in the GPU's units) and ``K`` (k, omega). With ``tables``
    (``chem.table``) the gas reacts: ``S`` holds its start's Z and Yc, ``s_in`` and ``s_far`` the inlet's and the still air's."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for f in out.glob("out_*.bin"):
        f.unlink()
    nx, nr = len(xf) - 1, len(rf) - 1
    p = BASE | par
    if tables is not None:
        p |= chem.save(out, tables)
    mid = lambda f: np.stack([0.5 * (f[1:] + f[:-1]), np.diff(f)], -1)
    gas = c["gas"]
    save = lambda n, a: np.ascontiguousarray(a, "<f4").tofile(out / n)
    save("x.bin", mid(xf)), save("y.bin", mid(rf)), save("a.bin", c["A"])
    save("b.bin", np.concatenate([1.0 / c["V"][..., None], c["S"][..., None], c["wall"]], -1))
    kind = gas.astype(float) + (0.0 if inlet is None else inlet & gas)
    save("c.bin", np.stack([np.ones(gas.shape) if dist is None else dist, np.ones(gas.shape) if keep is None else keep, kind, np.hypot(*np.moveaxis(c["wall"], -1, 0))], -1))
    r, u, v, q = np.moveaxis(np.asarray(W, float), -1, 0)
    save("e.bin", np.concatenate([-u[:, 0], u[:, -1], v[-1]]))
    if tables is None:
        S, gs = np.zeros((nr, nx, 2)), np.stack([np.full(r.shape, p["g"]), 0 * r, q / (r * p["R"]), np.full(r.shape, p["R"])], -1)
        g_in, g_far = ((p["g"], 0.0, T, p["R"]) for T in (p["T_in"], p["Ta"]))
        e = q / ((p["g"] - 1.0) * r)
    else:
        S = np.broadcast_to(np.asarray(S, float), (nr, nx, 2))
        flat, back = np.unique(np.stack([S[..., 0], S[..., 1], r, q], -1).reshape(-1, 4), axis=0, return_inverse=True)
        *gs, e = (v[back].reshape(nr, nx) for v in chem.thermo(tables, *flat.T))
        gs = np.stack(gs, -1)
        g_in, g_far = ([float(v) for v in chem.thermo(tables, *s, chem.density(tables, *s, T, P), P)[:4]]
                       for s, T, P in ((s_in, p["T_in"], p["p_in"] or p["pa"]), (s_far, p["Ta"], p["pa"])))
    save("s.bin", S * r[..., None]), save("g.bin", gs)
    p |= {f"{n}_{k}": v for n, w in (("gin", g_in), ("gfar", g_far)) for k, v in zip(("g", "e", "T", "R"), w)}
    p |= dict(sin_z=s_in[0], sin_y=s_in[1], sfar_z=s_far[0], sfar_y=s_far[1])
    save("u.bin", np.stack([r, r * u, r * v, r * (e + 0.5 * (u * u + v * v))], -1))
    save("k.bin", (np.ones((nr, nx, 2)) * [p["k_far"], p["w_far"]] if K is None else np.asarray(K)) * r[..., None])
    (out / "case.txt").write_text(f"nx {nx}\nnr {nr}\n" + "".join(f"{k} {float(v)!r}\n" for k, v in p.items()))
    np.savez_compressed(out / "grid.npz", xf=xf, rf=rf, gas=gas, wall=c["wall"], S=c["S"], A=c["A"], V=c["V"], dist=np.ones(gas.shape) if dist is None else dist)


def walls(s, W=None, K=None):
    """What each wall cell of the save ``s`` bears, as the solver sees it: its place, area vector (out of the gas; per radian or per
    metre of depth), pressure [Pa], friction [Pa] along the flow and heat into the wall [W/m2]."""
    q, g = s.par, s.grid
    j, i = np.nonzero(g["gas"] & (np.hypot(*np.moveaxis(g["wall"], -1, 0)) > 0))
    W, K = (s.W if W is None else W)[j, i], (s.K if K is None else K)[j, i]
    n = g["wall"][j, i]
    n1 = n / np.hypot(*n.T)[:, None]
    r, u, v, p = W.T
    T, R, gam = p / (r * q["R"]), q["R"], q["g"]
    un = u * n1[:, 0] + v * n1[:, 1]
    out = dict(j=j, i=i, x=s.x[i], r=s.r[j], n=n, p=1e6 * np.maximum(p + r * np.sqrt(gam * p / r) * un, 0.2 * p))
    if q["viscous"]:
        y, visc = g["dist"][j, i], lambda T: q["As"] * T ** 1.5 / (T + q["Ts"])
        mu, fac = visc(T), np.ones(len(T))
        if q["turb"]:
            mu, d = visc(q["Tw"]), T / q["Tw"]
            d = np.where(np.abs(d - 1) < 1e-2, 1.01, d)
            per = y * r * (d if q["cold"] else d * np.log(d) / (d - 1)) / mu
            yp = 0.5477 * np.sqrt(K[:, 0]) * per
            if not q["cold"]:
                sp = np.hypot(u - un * n1[:, 0], v - un * n1[:, 1])
                ys = lam = np.sqrt(sp * per)
                for _ in range(6):
                    ys = np.where(lam > 11.53, sp * per * 0.41 / np.log(9.8 * np.maximum(ys, 11.53)), lam)
                yp = np.maximum(yp, ys)
            fac = np.where(yp > 11.53, yp * 0.41 / np.log(9.8 * np.maximum(yp, 1.0)), 1.0)
            out["yplus"] = yp
        out["shear"] = 1e6 * mu * fac * np.hypot(u - un * n1[:, 0], v - un * n1[:, 1]) / y
        out["heat"] = 1e9 * gam * R / (gam - 1) * mu * (1 / q["Pr"] + (fac - 1) / 0.85) * (T - q["Tw"]) / y
    return out


def run(out, end, save, cfl=0.4):
    subprocess.run([str(build()), str(out), str(end), str(save), str(cfl)], check=True)


def resume(out):
    """Make the last save the start of the next run (a run always starts from the case's own files)."""
    out = Path(out)
    s = Saved(out)
    q, W, K = s.par, np.nan_to_num(s.W, nan=1.0), np.nan_to_num(s.K, nan=1e-6)
    r, u, v, p = np.moveaxis(W, -1, 0)
    e = p / ((q["g"] - 1.0) * r)
    np.stack([r, r * u, r * v, r * (e + 0.5 * (u * u + v * v))], -1).astype("<f4").tofile(out / "u.bin")
    (K * r[..., None]).astype("<f4").tofile(out / "k.bin")
    np.concatenate([-u[:, 0], u[:, -1], v[-1]]).astype("<f4").tofile(out / "e.bin")
    t = (out / "case.txt").read_text().splitlines()
    (out / "case.txt").write_text("\n".join(f"t0 {s.t!r}" if k.startswith("t0 ") else k for k in t) + "\n")


class Saved:
    """A saved time: ``t`` [ms] and the fields ``W`` (rho, u, v, p), ``K`` (k, omega), ``M`` (W's mean since the last save), ``S``
    (Z, Yc) and ``G`` (gamma, e0, T, R) on the grid ``x``, ``r``; NaN in the metal."""

    def __init__(self, out, which=-1):
        out = Path(out)
        self.grid = g = dict(np.load(out / "grid.npz"))
        self.x, self.r = (0.5 * (g[k][1:] + g[k][:-1]) for k in ("xf", "rf"))
        self.par = {k: float(v) for k, v in (ln.split() for ln in (out / "case.txt").read_text().splitlines())}
        f = sorted(out.glob("out_*.bin"))[which]
        self.t = int(f.stem[4:]) * 1e-6
        a, n, i = np.fromfile(f, "<f4").astype(float), g["gas"].size, 0
        for name, m in (("W", 4), ("K", 2), ("M", 4), ("S", 2), ("G", 4)):
            v = a[i:i + m * n].reshape(*g["gas"].shape, m)
            v[~g["gas"]] = np.nan
            setattr(self, name, v)
            i += m * n
        self.tables = dict(np.load(out / "chem.npz")) if self.par["chem"] else None

    def on(self, F, x, r):
        """``F`` at the points ``(x, r)`` between the cell centres."""
        from scipy.interpolate import RegularGridInterpolator as RG
        return RG((self.r, self.x), F, bounds_error=False, fill_value=None)(np.stack(np.broadcast_arrays(r, x), -1))

    def species(self, *names):
        """Mass fractions of ``names``."""
        gas = self.grid["gas"]
        out = [np.full(gas.shape, np.nan) for _ in names]
        W, S, G = self.W[gas], self.S[gas], self.G[gas]
        e = W[:, 3] / (W[:, 0] * (G[:, 0] - 1)) + G[:, 1]
        for o, v in zip(out, chem.species(self.tables, S[:, 0], S[:, 1], W[:, 0], e, *names)):
            o[gas] = v
        return out
