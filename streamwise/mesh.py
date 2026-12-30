"""Meshes that follow the wall: thin layers on it, cells split where the flow needs them, and a smooth start.

A ``Mesh`` is a grid of base cells in plain index space (i along the wall, j away from it), carried to the real shape by ``place``. Any
cell may be split in four, up to ``deep`` times; one in the wall layers (``rows``: row numbers, or a mask over the base cells) is split only along the wall, so the layers stay whole.
Where little happens, blocks of base cells may be merged, 2 x 2 at a time and up to ``coarse`` times (layers again only along the wall):
levels below zero. A split cell's neighbour simply has more faces. The solver (``src/mesh.wgsl``) sees only polygons.

    m = Mesh(nx, nr, place, sides, shut=None, rows=(), axisym=True)
    write(out, m, W, K, steady=1, ...); run(out, 20000, 5000)
    m2 = m.refined(want(m, Saved(out).W)); W2 = m.carry(m2, W)            # or `adapt`, which does this and writes the next case

Units as in ``case``: m, km/s, kg/m3, MPa, ms, 1000 K.
"""
from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np

from . import case as C

INNER, CHAMBER, OPEN, WALL, SLIP, STREAM = range(6)


class Mesh:
    """``place(i, j)`` gives x, r at (fractional) base indices. ``sides``: kinds for west, east, south, north, and for faces on the
    ``shut`` base cells met along i (``hole_i``) and along j (``hole_j``); a kind may be a function of the base index along the side.
    ``level``: how many times each spot is split (merged, below zero), on the finest lattice. ``zone``: a number for each base cell;
    merged cells never reach over from one zone, or layer, to another."""

    def __init__(self, nx, nr, place, sides, shut=None, rows=(), axisym=True, deep=0, level=None, coarse=0, zone=None):
        self.nx, self.nr, self.place, self.sides, self.axisym, self.deep, self.coarse = nx, nr, place, sides, axisym, deep, coarse
        lay = np.asarray(rows)
        self.rows = lay if lay.dtype == bool and lay.ndim == 2 else np.isin(np.arange(nr), lay)[:, None] & np.ones(nx, bool)
        self.shut = np.zeros((nr, nx), bool) if shut is None else shut
        self.zone = np.zeros((nr, nx), int) if zone is None else zone
        f = self.f = 2 ** deep
        level = np.zeros((nr * f, nx * f), int) if level is None else level
        self.level = level = self._tidy(level)
        J, I = np.mgrid[:nr * f, :nx * f]
        s = (f << coarse) >> (level + coarse)                                                            # a cell's width in lattice steps
        layer = self.rows[J // f, I // f]
        h = np.where(layer, f, s)
        i0, j0 = I // s * s, J // h * h
        key = (j0 * (nx * f) + i0).astype(np.int64)
        solid = self.shut[J // f, I // f]
        key[solid] = -1
        u, first, own = np.unique(key, return_index=True, return_inverse=True)
        own = own.reshape(key.shape)
        if u[0] < 0:
            own, first = own - 1, first[1:]
        self.own, self.n = own, len(first)
        pick = lambda a: a.ravel()[first]
        self.i0, self.j0, self.wi, self.wj = pick(i0), pick(j0), pick(s), pick(h)
        self._faces()

    def _tidy(self, level):
        """No cell more than twice as fine as its neighbour, and one level over the whole of each cell."""
        f, low = self.f, -self.coarse
        big = lambda a: np.repeat(np.repeat(a, f, 0), f, 1)
        open_, lay = big(~self.shut), big(self.rows)
        kind = big((np.unique(self.zone, return_inverse=True)[1].reshape(self.zone.shape) * 2 + self.rows) * 2 + self.shut)
        D = np.where(open_, np.clip(level, low, self.deep), low)

        def blocks(A, h, w, fill, f_):
            """The largest (or smallest) in each h x w block; a block over the grid's edge counts ``fill`` too."""
            A = np.pad(A, ((0, -A.shape[0] % h), (0, -A.shape[1] % w)), constant_values=fill)
            return f_(A.reshape(A.shape[0] // h, h, -1, w), axis=(1, 3))
        spread = lambda a, h, w: np.repeat(np.repeat(a, h, 0), w, 1)[:D.shape[0], :D.shape[1]]
        size = lambda l: (f << self.coarse) >> (l + self.coarse)
        mixed = {l: [blocks(kind, h, size(l), -1, np.max) != blocks(kind, h, size(l), -1, np.min) for h in (size(l), f)] for l in range(low, 0)}

        def whole(D):                                                             # a layer is split along the wall over its full depth
            return np.where(lay, np.repeat(D.reshape(self.nr, f, -1).max(1), f, 0), D)
        D = whole(D)
        while True:
            N = np.full_like(D, low)
            for l in range(low, self.deep):
                b = size(l)
                more = [(blocks(D, h, b, self.deep, np.max) > l) | (mixed[l][k] if l < 0 else False) for k, h in enumerate((b, f))]
                N = np.maximum(N, np.where(np.where(lay, spread(more[1], f, b), spread(more[0], b, b)), l + 1, low))
            N = whole(N)
            M = N.copy()
            for ax in (0, 1):
                a, b = (np.s_[1:], np.s_[:-1]) if ax == 0 else (np.s_[:, 1:], np.s_[:, :-1])
                M[a] = np.maximum(M[a], N[b] - 1)
                M[b] = np.maximum(M[b], N[a] - 1)
            M = np.where(open_, M, low)
            if (M == D).all():
                return D
            D = M

    def _faces(self):
        nx, nr, f, own = self.nx, self.nr, self.f, self.own
        out = []
        kind = lambda k, at: np.array([k(q) for q in at]) if callable(k) else np.full(len(at), k)
        for d in (0, 1):                                                          # faces met going along i, then along j
            O = own if d == 0 else own.T
            m, n = O.shape
            lo, hi = ("west", "east") if d == 0 else ("south", "north")
            P = np.full((m, n + 2), -1)
            P[:, 1:-1] = O
            a, b = P[:, :-1], P[:, 1:]
            t, q = np.nonzero((a != b) & ((a >= 0) | (b >= 0)))
            a, b = a[t, q].copy(), b[t, q].copy()
            hole = kind(self.sides.get("hole_i" if d == 0 else "hole_j", SLIP), t // f)
            k = np.where((a >= 0) & (b >= 0), INNER, hole)
            k = np.where(q == 0, kind(self.sides[lo], t // f), k)
            k = np.where(q == n, kind(self.sides[hi], t // f), k)
            part = np.zeros(len(t), int)
            if self.coarse and d == 1:                                            # merged cells keep the wall's own outline, and the layers'
                lay = np.pad(np.repeat(np.repeat(self.rows, f, 0), f, 1), ((1, 1), (0, 0)))
                part = np.where((k != INNER) | lay[q, t] | lay[q + 1, t], t // f, 0)
            key = np.stack([q, a, b, part], 1)
            _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
            end = np.zeros(len(first), int)
            np.maximum.at(end, inv.ravel(), t)
            t0, t1, q = t[first], end + 1, q[first]
            out.append((a[first], b[first], k[first], *((q, t0, q, t1) if d == 0 else (t0, q, t1, q)), np.full(len(first), d)))
        a, b, k, i0, j0, i1, j1, d = (np.concatenate(v) for v in zip(*out))
        x0, r0 = (np.asarray(v, float) for v in self.place(i0 / f, j0 / f))
        x1, r1 = (np.asarray(v, float) for v in self.place(i1 / f, j1 / f))
        L = np.hypot(x1 - x0, r1 - r0)
        ring = 0.5 * (r0 + r1) if self.axisym else np.ones_like(r0)
        keep = L * ring > 1e-14
        n = np.stack([r1 - r0, x0 - x1], 1) / np.maximum(L, 1e-300)[:, None]
        n[d == 1] *= -1                                                           # along increasing i or j
        turn = a < 0                                                              # an edge face's cell is always a, the normal always outward
        a, b, n = np.where(turn, b, a), np.where(turn, a, b), np.where(turn[:, None], -n, n)
        self.a, self.b, self.kind, self.normal, self.area = a[keep], b[keep], k[keep], n[keep], (L * ring)[keep]
        self.across, self.line = d[keep] == 0, np.where(d == 0, i0, j0)[keep]          # met going along i (else j), and at which lattice line
        self.p0, self.p1 = np.stack([x0, r0], 1)[keep], np.stack([x1, r1], 1)[keep]
        self.mid = 0.5 * (self.p0 + self.p1)
        c = [np.stack(self.place((self.i0 + u * self.wi) / f, (self.j0 + v * self.wj) / f), 1) for u, v in ((0, 0), (1, 0), (1, 1), (0, 1))]
        self.at = sum(c) / 4
        # flat area and volume, the triangles from the centre to each face
        inner = (a >= 0) & (b >= 0) & (k == INNER)
        flat = lambda p, q, s: (p[:, 0] - s[:, 0]) * (q[:, 1] - s[:, 1]) - (p[:, 1] - s[:, 1]) * (q[:, 0] - s[:, 0])
        F0, F1 = np.stack([x0, r0], 1), np.stack([x1, r1], 1)
        S2, m1 = np.zeros(self.n), np.zeros(self.n)
        for cc, ok in ((a, a >= 0), (b, inner)):
            w = 0.5 * np.abs(flat(F0[ok], F1[ok], self.at[cc[ok]]))
            np.add.at(S2, cc[ok], w)
            np.add.at(m1, cc[ok], w * (r0[ok] + r1[ok] + self.at[cc[ok], 1]) / 3)
        self.S, self.V = S2, m1 if self.axisym else S2
        # each cell's slopes: least squares over its neighbours in index space, carried to x, r by the cell's own shape
        ci, cj = (self.i0 + 0.5 * self.wi) / f, (self.j0 + 0.5 * self.wj) / f
        inn = np.flatnonzero(self.kind == INNER)
        cell = np.concatenate([self.a, self.b[inn]])
        face = np.concatenate([np.arange(len(self.a)), inn])
        other = np.concatenate([np.where(self.kind == INNER, self.b, -1), self.a[inn]])
        o = np.argsort(cell, kind="stable")
        cell, face, other = cell[o], face[o], other[o]
        self.start = np.searchsorted(cell, np.arange(self.n + 1))
        self.link = np.stack([face, other], 1)
        ok = other >= 0
        di = np.where(ok, ci[other] - ci[cell], 0.0)
        dj = np.where(ok, cj[other] - cj[cell], 0.0)
        A = np.zeros((self.n, 2, 2))
        for (u, v, w) in ((0, 0, di * di), (0, 1, di * dj), (1, 0, di * dj), (1, 1, dj * dj)):
            np.add.at(A[:, u, v], cell, w)
        G = np.linalg.pinv(A, rcond=1e-6, hermitian=True)
        sh = np.einsum("nab,nb->na", G[cell], np.stack([di, dj], 1))
        e_i = 0.5 * (c[1] - c[0] + c[2] - c[3]) / (self.wi / f)[:, None]
        e_j = 0.5 * (c[3] - c[0] + c[2] - c[1]) / (self.wj / f)[:, None]
        det = e_i[:, 0] * e_j[:, 1] - e_i[:, 1] * e_j[:, 0]
        self.share = np.stack([sh[:, 0] * e_j[cell, 1] - sh[:, 1] * e_i[cell, 1], sh[:, 1] * e_i[cell, 0] - sh[:, 0] * e_j[cell, 0]], 1) / det[cell, None] * ok[:, None]
        edge = self.kind != INNER
        self.d = np.where(edge[:, None], self.mid, self.at[self.b]) - self.at[self.a]
        dn = (self.d * self.normal).sum(1)
        self.s = np.where(edge, 1.0, np.clip(((self.mid - self.at[self.a]) * self.normal).sum(1) / dn, 0.05, 0.95))
        self.t = np.where(edge[:, None], 0.0, self.mid - self.at[self.a] - self.s[:, None] * self.d)

    def distance(self, most=1e3):
        """Each cell's distance to the nearest friction wall [m]."""
        w = np.flatnonzero(self.kind == WALL)
        if not len(w):
            return np.full(self.n, most)
        from scipy.spatial import cKDTree
        _, q = cKDTree(self.mid[w]).query(self.at, k=min(6, len(w)), workers=2)
        p0, e = self.p0[w[q]], (self.p1 - self.p0)[w[q]]
        v = self.at[:, None] - p0
        u = np.clip((v * e).sum(-1) / (e * e).sum(-1), 0, 1)
        return np.hypot(*np.moveaxis(v - u[..., None] * e, -1, 0)).min(1)

    def refined(self, level):
        """The mesh with ``level`` splits at each spot of the finest lattice."""
        while True:
            m = Mesh(self.nx, self.nr, self.place, self.sides, self.shut, self.rows, self.axisym, self.deep, level, self.coarse, self.zone)
            bad = m.folded() & (m.level[m.j0, m.i0] < 0)                          # merged over too sharp a bend: give those back
            if not bad.any():
                return m
            level = np.where((m.own >= 0) & bad[m.own], m.level + 1, m.level)

    def folded(self):
        """Cells whose own centre lies outside one of their faces."""
        q = self.kind == INNER
        arm = lambda c: ((self.mid - self.at[c]) * self.normal).sum(1)
        out = np.zeros(self.n, bool)
        out[self.a[arm(self.a) <= 0]] = True
        out[self.b[q & (arm(self.b) >= 0)]] = True
        return out

    def carry(self, new, *fields):
        """``fields`` moved to the mesh ``new`` over the same base grid: the mean of what a cell covers, sloped where it is finer."""
        f, ok = self.f, new.own >= 0
        J, I = np.nonzero(ok)
        old, now = self.own[J, I], new.own[J, I]
        part = (self.V / (self.wi * self.wj))[old]                                # each lattice step's share of its old cell's volume
        n = np.bincount(now, part, new.n)
        u = (I + 0.5 - self.i0[old]) / self.wi[old] - 0.5
        v = (J + 0.5 - self.j0[old]) / self.wj[old] - 0.5
        out = []
        for F in fields:
            G = [np.zeros_like(F), np.zeros_like(F)]                              # limited change across the old cell, along i and along j
            for ax, (c0, w) in enumerate(((self.i0 + 0.5 * self.wi, self.wi), (self.j0 + 0.5 * self.wj, self.wj))):
                a, b = self.a[self.kind == INNER], self.b[self.kind == INNER]
                go = np.abs(c0[b] - c0[a]) > 0.5 * np.minimum(w[a], w[b])
                other = (self.j0, self.wj) if ax == 0 else (self.i0, self.wi)
                go &= (other[0][a] < other[0][b] + other[1][b]) & (other[0][b] < other[0][a] + other[1][a])
                a, b = a[go], b[go]
                s = (F[b] - F[a]) / (c0[b] - c0[a])[:, None]
                hi, lo = np.full_like(F, -np.inf), np.full_like(F, np.inf)
                for q in (a, b):
                    np.maximum.at(hi, q, s), np.minimum.at(lo, q, s)
                two = np.bincount(np.r_[a, b], minlength=self.n) > 1
                G[ax] = np.where((lo > 0) & two[:, None], lo, np.where((hi < 0) & two[:, None], hi, 0.0)) * w[:, None]
            val = F[old] + G[0][old] * u[:, None] + G[1][old] * v[:, None]
            out.append(np.stack([np.bincount(now, val[:, q] * part, new.n) / n for q in range(F.shape[1])], 1))
        return out[0] if len(out) == 1 else out

    def show(self, ax, v, lines=False, scale=1e3, flip=False, **kw):
        """Paint one value per cell; ``lines`` draws the cells too."""
        j, i = np.mgrid[:self.nr * self.f + 1, :self.nx * self.f + 1] / self.f
        x, r = self.place(i, j)
        pic = np.where(self.own >= 0, np.asarray(v, float)[self.own], np.nan)
        h = ax.pcolormesh(x * scale, r * (-scale if flip else scale), pic, rasterized=True, **kw)
        if lines:
            from matplotlib.collections import LineCollection
            ax.add_collection(LineCollection(np.stack([self.p0, self.p1], 1) * [scale, -scale if flip else scale], colors="k", linewidths=0.25, alpha=0.6))
        return h


BASE = dict(viscous=0, turb=0, steady=0, g=1.4, R=0.287, As=0.0, Ts=0.1104, Pr=0.72, pa=0.1, Ta=0.3, Tw=0.3, k_in=1e-9, w_in=1e-3, k_far=1e-9, w_far=1e-3,
            fix_r=1.0, fix_u=0.0, fix_v=0.0, fix_p=0.1, hush=0.0, t0=0.0, ease=400)


def write(out, m, W, K=None, **par):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for f in out.glob("out_*.bin"):
        f.unlink()
    p = BASE | par
    dist = m.distance()
    save = lambda n, a, t="<f4": np.ascontiguousarray(a).astype(t).tofile(out / n)
    ri = np.where(m.axisym, 1.0 / m.at[:, 1], 0.0)
    save("cell.bin", np.stack([1 / m.V, m.S if m.axisym else 0 * m.S, dist, ri], 1))
    save("start.bin", m.start, "<u4"), save("link.bin", np.where(m.link < 0, 0xffffffff, m.link), "<u4"), save("share.bin", m.share)
    save("pair.bin", np.stack([m.a, np.where(m.kind == INNER, m.b, m.a), m.kind, 0 * m.a], 1), "<u4")
    save("face.bin", np.c_[m.normal, m.area, m.s]), save("reach.bin", np.c_[m.d, m.t])
    W = np.asarray(W, float) * np.ones((m.n, 4))
    K = (np.ones((m.n, 2)) * [p["k_far"], p["w_far"]]) if K is None else np.asarray(K, float) * np.ones((m.n, 2))
    r, u, v, q = W.T
    save("u.bin", np.stack([r, r * u, r * v, q / (p["g"] - 1) + 0.5 * r * (u * u + v * v)], 1)), save("k.bin", K * r[:, None])
    save("e.bin", (W[m.a, 1:3] * m.normal).sum(1))
    p |= dict(cells=m.n, faces=len(m.a), links=len(m.link))
    (out / "case.txt").write_text("".join(f"{k} {float(v)!r}\n" for k, v in p.items()))
    return p


def run(out, end, save, cfl=0.6):
    """March to ``end``, saving every ``save``: ms, or steps when the case is ``steady``."""
    subprocess.run([str(C.build()), str(out), str(end), str(save), str(cfl)], check=True)


class Saved:
    def __init__(self, out, m, which=-1):
        out = Path(out)
        self.m, self.par = m, {k: float(v) for k, v in (ln.split() for ln in (out / "case.txt").read_text().splitlines())}
        f = sorted(out.glob("out_*.bin"))[which]
        self.t = int(f.stem[4:]) * 1e-6
        a = np.fromfile(f, "<f4").astype(float)
        self.W, self.K, self.M = a[:4 * m.n].reshape(-1, 4), a[4 * m.n:6 * m.n].reshape(-1, 2), a[6 * m.n:10 * m.n].reshape(-1, 4)
        F = a[10 * m.n:].reshape(2, -1, 4)
        self.F, self.push = F[0], F[1, :, 2]                                      # what crossed each face: mass, momentum less pressure, energy; pressure

    @property
    def T(self):
        return self.W[:, 3] / (self.W[:, 0] * self.par["R"])

    @property
    def mach(self):
        return np.hypot(self.W[:, 1], self.W[:, 2]) / np.sqrt(self.par["g"] * self.W[:, 3] / self.W[:, 0])


def uplus(y):
    return np.log(1 + 0.41 * y) / 0.41 + 7.8 * (1 - np.exp(-y / 11) - y / 11 * np.exp(-y / 3))


def tplus(y, Pr):
    g = 0.01 * (Pr * y) ** 4 / (1 + 5 * Pr ** 3 * y)
    return Pr * y * np.exp(-g) + (2.12 * np.log(1 + y) + (3.85 * Pr ** (1 / 3) - 1.3) ** 2 + 2.12 * np.log(Pr)) * np.exp(-1 / np.maximum(g, 1e-6))


def walls(s, W=None):
    """What each wall face bears, as the solver sees it: place, outward area vector, pressure [Pa], friction [Pa], heat [W/m2], y+."""
    m, q = s.m, s.par
    f = np.flatnonzero((m.kind == WALL) | (m.kind == SLIP))
    f = f[np.argsort(m.mid[f, 0], kind="stable")]
    c, n = m.a[f], m.normal[f]
    w = (s.W if W is None else W)[c]
    r, u, v, p = w.T
    un = u * n[:, 0] + v * n[:, 1]
    out = dict(face=f, cell=c, x=m.mid[f, 0], r=m.mid[f, 1], n=n * m.area[f, None], rough=m.kind[f] == WALL,
               p=1e6 * np.maximum(p + r * np.sqrt(q["g"] * p / r) * un, 0.2 * p))
    if q["viscous"]:
        y, T = (m.d[f] * n).sum(1), p / (r * q["R"])
        visc = lambda T: q["As"] * T ** 1.5 / (T + q["Ts"])
        sp = np.hypot(u - un * n[:, 0], v - un * n[:, 1]) + 1e-9
        mu, a, b = visc(T), 1.0, 1.0
        if q["turb"]:
            mu, d = visc(q["Tw"]), T / q["Tw"]
            d = np.where(np.abs(d - 1) < 1e-2, 1.01, d)
            per = y * r * d * np.log(d) / (d - 1) / mu
            ut = np.sqrt(sp / per)
            for _ in range(8):
                ut = np.sqrt(ut * sp / uplus(np.maximum(ut * per, 1e-3)))
            uk = 0.5477 * np.sqrt(s.K[c, 0])
            yp = np.maximum(np.where(uk * per > 11, np.maximum(ut, uk), ut) * per, 1e-3)
            a, b = np.maximum(yp / uplus(yp), 1), np.maximum(q["Pr"] * yp / tplus(yp, q["Pr"]), 1)
            out["yplus"] = yp
        out["shear"] = 1e6 * mu * a * sp / y * out["rough"]
        out["heat"] = 1e9 * q["g"] * q["R"] / (q["g"] - 1) * mu / q["Pr"] * b * (T - q["Tw"]) / y * out["rough"] * (q["Tw"] > 0)
    return out


def smooth(m, fixed, value, weight=1.0):
    """Laplace's equation on the mesh: the smoothest field that takes ``value`` (cells, or cells x fields) in the ``fixed`` cells, with
    no slope across any edge. ``weight``: each cell's conductivity."""
    import scipy.sparse as sp
    from scipy.sparse.linalg import splu
    q = m.kind == INNER
    a, b = m.a[q], m.b[q]
    w = np.ones(m.n) * weight
    g = m.area[q] / np.maximum((m.d[q] * m.normal[q]).sum(1), 1e-30) * 2 * w[a] * w[b] / (w[a] + w[b])
    A = sp.coo_matrix((np.r_[-g, -g], (np.r_[a, b], np.r_[b, a])), (m.n, m.n)).tocsr()
    A = A + sp.diags(-np.asarray(A.sum(1)).ravel())
    v = np.array(value, float).reshape(m.n, -1)
    free = np.flatnonzero(~fixed)
    if len(free):
        v[free] = splu(A[free][:, free].tocsc()).solve(-(A[free][:, np.flatnonzero(fixed)] @ v[fixed]))
    return v.reshape(np.shape(value))


def potential(m, into, out):
    """Flow without friction or compression that enters by the faces ``into`` and leaves by ``out`` (masks over edge faces): the
    potential, 1 to 0, and the velocity it gives each cell. Its speed goes as one over the local passage's area."""
    import scipy.sparse as sp
    from scipy.sparse.linalg import splu
    q = m.kind == INNER
    a, b = m.a[q], m.b[q]
    dn = np.maximum((m.d * m.normal).sum(1), 1e-30)
    g = m.area / dn
    A = sp.coo_matrix((np.r_[-g[q], -g[q]], (np.r_[a, b], np.r_[b, a])), (m.n, m.n)).tocsr()
    D = -np.asarray(A.sum(1)).ravel()
    ends = np.flatnonzero(into | out)
    np.add.at(D, m.a[ends], g[ends])
    rhs = np.bincount(m.a[into], g[into], m.n)
    phi = splu((A + sp.diags(D + 1e-30)).tocsc()).solve(rhs)
    F = np.zeros(len(m.a))
    F[q] = -(phi[b] - phi[a]) * g[q]
    F[ends] = -(into[ends] - phi[m.a[ends]]) * g[ends]
    vel = np.zeros((m.n, 2))                                                      # from the flow through the faces: sum of flux times arm, over the volume
    for c, sg, ok in ((m.a, 1.0, np.ones(len(m.a), bool)), (m.b, -1.0, q)):
        np.add.at(vel, c[ok], sg * F[ok, None] * (m.mid[ok] - m.at[c[ok]]))
    return phi, vel / m.V[:, None]


def want(m, W, g=1.4, share=0.08, most=None, drop=0.25, skip=None, keep=None, calm=0.1):
    """Splits wanted at each spot: one more where the flow changes most from cell to cell (pressure, density and Mach number, each step
    against its size), one fewer where it changes little (under ``drop`` of the least split; ``calm`` to merge base cells). ``share`` of the cells (of the base cells, if merging has left fewer) are split each time; ``skip`` cells are never split,
    ``keep`` cells never merged below the base grid."""
    M = np.hypot(W[:, 1], W[:, 2]) / np.sqrt(g * W[:, 3] / W[:, 0])
    V = np.stack([np.log(W[:, 3]), np.log(W[:, 0]), M], 1)
    q = m.kind == INNER
    a, b = m.a[q], m.b[q]
    lay = m.rows[m.j0 // m.f, m.i0 // m.f]
    along = np.abs((m.i0 + 0.5 * m.wi)[b] - (m.i0 + 0.5 * m.wi)[a]) > 0
    use = ~(lay[a] | lay[b]) | along                                              # change across the layers is the layers' own business
    jump = np.abs(V[b] - V[a])[use].max(1)
    e = np.zeros(m.n)
    np.maximum.at(e, a[use], jump), np.maximum.at(e, b[use], jump)
    lv = m.level[m.j0, m.i0]
    can = lv < (m.deep if most is None else most)
    if skip is not None:
        can &= ~skip
    order = np.sort(e[can])[::-1]
    cut = max(order[min(int(share * max(m.n, (~m.shut).sum())), len(order) - 1)], 0.02) if len(order) else np.inf
    floor = -m.coarse if keep is None else np.where(keep, 0, -m.coarse)
    new = lv + (can & (e > cut)) - ((e < np.where(lv > 0, drop, calm) * cut) & (lv > floor))
    D = np.where(m.own >= 0, new[m.own], -m.coarse)
    hot = np.where((m.own >= 0) & (can & (e > cut))[m.own], new[m.own], -m.coarse)            # a border two of the new cells wide, so a front stays inside
    w = max(m.f // 2, 1)
    for _ in range(w):
        H = hot.copy()
        H[1:], H[:-1] = np.maximum(H[1:], hot[:-1]), np.maximum(H[:-1], hot[1:])
        G = H.copy()
        G[:, 1:], G[:, :-1] = np.maximum(G[:, 1:], H[:, :-1]), np.maximum(G[:, :-1], H[:, 1:])
        hot = G
    return np.maximum(D, hot)


def thin(m, W, K, g=1.4, share=0.08, keep=lambda m: None):
    """The mesh with cells merged, as far as ``coarse`` lets them, wherever ``W`` changes little, and the answer on it. For the start."""
    for _ in range(m.coarse):
        new = m.refined(np.minimum(want(m, W, g, share, keep=keep(m)), m.level))
        (W, K), m = m.carry(new, W, K), new
    return m, W, K


def layers(y1, depth, core, n, most=1.6):
    """Heights of ``n`` wall cells, first ``y1``, each a fixed ratio on the last, that meet ``core`` even cells filling the rest of
    ``depth`` at their size. Arrays over stations; returns distances from the wall, (stations, n + core + 1)."""
    y1, depth = np.broadcast_arrays(np.asarray(y1, float), np.asarray(depth, float))
    lo, hi = np.full(y1.shape, 1.0), np.full(y1.shape, most)
    total = lambda q: y1 * np.where(q > 1 + 1e-9, (q ** n - 1) / np.maximum(q - 1, 1e-12), n)
    for _ in range(60):
        q = 0.5 * (lo + hi)
        big = y1 * q ** (n - 1) * core > depth - total(q)
        lo, hi = np.where(big, lo, q), np.where(big, q, hi)
    k = np.arange(n + 1)
    near = y1[..., None] * np.where(q[..., None] > 1 + 1e-9, (q[..., None] ** k - 1) / np.maximum(q[..., None] - 1, 1e-12), k)
    rest = near[..., -1:] + (depth - near[..., -1])[..., None] * np.arange(1, core + 1) / core
    return np.concatenate([near, rest], -1)
