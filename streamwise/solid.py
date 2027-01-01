"""Heat conduction and elastic stress in solids, on a regular grid of cubes, on the GPU.

    s = Solid(fraction, h, lo)                                    # share of metal in every cube (0..1): fractions(field, lo, hi, h)
    T, info = s.conduct(lam, film=[(where, coefficient, temperature), ...])
    U, info = s.stretch(E, nu, load=s.pressure(wet, p), held=mask, alpha=, T=)
    vm = von_mises(s.stress(U, E, nu, alpha=, T=))

Units are the caller's if they agree with each other: SI, or mm, N and MPa (with W/mm/K). A cube part full carries that share of its
stiffness (finite cell method), so a curved surface costs no staircase in the stiffness, though the stress in the surface's own cubes
is still rough: read it averaged over a small window. The cubes are eight-cornered with three bending modes folded in (Wilson; Taylor 1976),
so walls two or three cubes thick bend as they should. Small strains, linear material (its values may differ from cube to cube)."""
import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from . import case as C

CORNERS = np.array([[i & 1, i >> 1 & 1, i >> 2] for i in range(8)], float)               # x fastest
QUIET = np.errstate(divide="ignore", over="ignore", invalid="ignore")                    # numpy on Apple silicon raises these falsely in @
G2 = [(x, y, z) for x in (-3 ** -0.5, 3 ** -0.5) for y in (-3 ** -0.5, 3 ** -0.5) for z in (-3 ** -0.5, 3 ** -0.5)]


def _slopes(x):
    """d(shape)/d(x, y, z) of the unit cube's corners at ``x`` in -1..1."""
    s = 2 * CORNERS - 1
    v = 1 + s * x
    return np.stack([s[:, 0] * v[:, 1] * v[:, 2], v[:, 0] * s[:, 1] * v[:, 2], v[:, 0] * v[:, 1] * s[:, 2]], 1) / 4


def _strain(g):
    """Strain (xx, yy, zz, xy, yz, zx) from the displacements whose shapes have slopes ``g (n, 3)``."""
    B = np.zeros((6, 3 * len(g)))
    for i, (a, b, c) in enumerate(g):
        B[:, 3 * i:3 * i + 3] = [[a, 0, 0], [0, b, 0], [0, 0, c], [b, a, 0], [0, c, b], [c, 0, a]]
    return B


@QUIET
def hooke(nu):
    """Stress from strain for a stiffness of 1."""
    l, m = nu / ((1 + nu) * (1 - 2 * nu)), 0.5 / (1 + nu)
    D = np.diag([2 * m] * 3 + [m] * 3)
    D[:3, :3] += l
    return D


@QUIET
def _cube(nu=None):
    """The unit cube's matrix, 24 x 24: elastic, or (``nu`` None) conduction for three temperatures at once."""
    if nu is None:
        return np.kron(sum(_slopes(np.array(x)) @ _slopes(np.array(x)).T for x in G2) / 8, np.eye(3))
    D, K = hooke(nu), np.zeros((33, 33))
    for x in G2:
        B = _strain(np.r_[_slopes(np.array(x)), np.diag(-4.0 * np.array(x))])                # and 1 - x^2, 1 - y^2, 1 - z^2, free in each cube
        K += B.T @ D @ B / 8
    return K[:24, :24] - K[:24, 24:] @ np.linalg.solve(K[24:, 24:], K[24:, :24])


def fractions(field, lo, hi, h, fine=4):
    """Share of each cube where ``field(P)`` < 0 (metal inside, by default), from ``fine``^3 points in the cubes the surface may cross."""
    lo, n = np.asarray(lo, float), np.round((np.asarray(hi, float) - lo) / h).astype(int)
    at = lambda i: lo + (i + 0.5) * h
    out = np.zeros(n)
    for k in range(n[2]):                                                                # a slice at a time
        I = np.stack(np.meshgrid(np.arange(n[0]), np.arange(n[1]), [k], indexing="ij"), -1).reshape(-1, 3)
        f = np.asarray(field(at(I)), float)
        v = (f < 0).astype(float)
        near = np.flatnonzero(np.abs(f) < 1.8 * h)                                       # a field that is no true distance may need care here
        if len(near):
            o = (np.stack(np.meshgrid(*[(np.arange(fine) + 0.5) / fine] * 3, indexing="ij"), -1).reshape(-1, 3) - 0.5) * h
            g = np.asarray(field((at(I[near])[:, None] + o).reshape(-1, 3)), float).reshape(len(near), -1)
            v[near] = np.clip(0.5 - g / (h / fine), 0, 1).mean(1)
        out[:, :, k] = v.reshape(n[0], n[1])
    return out


class Solid:
    def __init__(self, fraction, h, lo=(0, 0, 0), least=0.02):
        """Cubes with less than ``least`` metal are left out."""
        f = np.asarray(fraction, float)
        self.f, self.h, self.lo = np.where(f >= least, f, 0), float(h), np.asarray(lo, float)
        self.N = np.array(f.shape)
        self.cells = np.argwhere(self.f > 0)
        on = np.zeros(self.N + 1, bool)
        for c in CORNERS.astype(int):
            on[tuple((self.cells + c).T)] = True
        self.id = np.full(self.N + 1, -1, np.int64)
        self.id[on] = np.arange(on.sum())
        self.at = self.lo + np.argwhere(on) * self.h                                     # the corners' places
        self.n = len(self.at)
        self.ends = np.stack([self.id[tuple((self.cells + c).T)] for c in CORNERS.astype(int)], 1)

    @property
    def middles(self):
        return self.lo + (self.cells + 0.5) * self.h

    def _each(self, v):
        """A number a cube: given as a scalar, a grid, or one for each cube of ``cells``."""
        v = np.asarray(v, float)
        return v[tuple(self.cells.T)] if v.shape == tuple(self.N) else np.broadcast_to(v, len(self.cells)).astype(float)

    def pressure(self, wet, p=1.0):
        """Push [force] on every corner from pressure ``p`` in the cubes' share ``wet`` of fluid (a grid): the integral of p div(shape) over
        the fluid, so the push of any closed volume balances to nothing, and a staircase adds no area. Fluid that ends at the grid's edge pushes
        on that end too: hold the corners there, or keep the grid's edge off the fluid."""
        w = np.zeros(self.N + 2)
        w[1:-1, 1:-1, 1:-1] = np.asarray(wet, float) * p
        F = np.zeros((self.n, 3))
        I = np.argwhere(self.id >= 0)
        for c in range(8):                                                               # the eight cubes round a corner
            o = np.array([c & 1, c >> 1 & 1, c >> 2])
            F += w[tuple((I + o).T)][:, None] * np.where(o, -1.0, 1.0)
        return F * self.h ** 2 / 4

    def area(self, wet):
        """Wall area each corner shares with the fluid ``wet`` (a grid of shares), from how fast the share changes, not from cube faces:
        measured along the wall's direction thereabouts, or cubes that are wholly in or out would count their steps too."""
        from scipy.ndimage import uniform_filter
        w, inside = np.pad(np.asarray(wet, np.float32), 1, mode="edge"), np.pad(np.ones(self.N, np.float32), 1)  # nothing is known past the grid's edge
        half = lambda g, ax, sign: (np.take(g, range(1, g.shape[ax]), ax) + sign * np.take(g, range(g.shape[ax] - 1), ax)) / 2
        share, i = half(half(half(inside, 0, 1), 1, 1), 2, 1), self.id >= 0
        dot = own = wide = 0
        for ax in range(3):
            g = w
            for b in range(3):
                g = half(g, b, -1 if b == ax else 1)
            g = 2 * g
            n = uniform_filter(g, 3, mode="nearest")[i]
            dot, own, wide = dot + g[i] * n, own + g[i] ** 2, wide + n * n
        own, wide = np.sqrt(own), np.sqrt(wide)
        a = np.where(wide > 0.2 * own, dot / np.maximum(wide, 1e-30), own)               # no one direction across a slit: each corner's own
        return np.maximum(a, 0).astype(float) * share[i] * self.h ** 2

    def _solve(self, K, each, hold, load, x0, free, tol, most, keep, by_load=False):
        with tempfile.TemporaryDirectory(dir=keep) as d:
            d = Path(d)
            save = lambda n, a, t: np.ascontiguousarray(a).astype(t).tofile(d / n)
            E, ids, big, names = np.zeros(self.N), self.id, None, []
            E[tuple(self.cells.T)] = each
            while True:                                                                  # the part itself, then in cubes twice as large, and so on
                l, I = len(names), np.argwhere(ids >= 0)
                pad = np.pad(ids, 1, constant_values=-1)
                near = np.stack([pad[tuple((I + [i, j, k]).T)] for k in range(3) for j in range(3) for i in range(3)], 1)
                g = np.pad(E, 1)
                cube = np.stack([g[tuple((I + [e & 1, e >> 1 & 1, e >> 2]).T)] for e in range(8)], 1)
                diag = cube.sum(1)[:, None] * K[0, 0] + hold
                inv = np.where(free & (diag > 0), 1 / np.maximum(diag, 1e-300), 0)
                big = big or 1 / np.median(diag[diag > 0])                               # near 1 for 32 bits
                save(f"near{l}.bin", near & 0xffffffff, "<u4"), save(f"cube{l}.bin", cube * big, "<f4"), save(f"hold{l}.bin", np.c_[hold * big, 0 * hold[:, 0]], "<f4")
                save(f"inv{l}.bin", np.c_[inv / big, 0 * inv[:, 0]], "<f4")
                names.append(len(I))
                if len(I) < 1500 or len(names) == 8:
                    break
                e = np.pad(E, [(0, n % 2) for n in E.shape])
                E = sum(e[a::2, b::2, c::2] for a in (0, 1) for b in (0, 1) for c in (0, 1)) / 4      # E h of eight cubes as one
                on = np.zeros(np.array(E.shape) + 1, bool)
                w = np.argwhere(E > 0)
                for c in CORNERS.astype(int):
                    on[tuple((w + c).T)] = True
                less = np.full(on.shape, -1, np.int64)
                less[on] = np.arange(on.sum())
                odd, half = I % 2, I // 2
                save(f"parents{l}.bin", np.stack([np.where((odd >= c).all(1), less[tuple((half + np.where(odd >= c, c, 0)).T)], -1) for c in CORNERS.astype(int)], 1) & 0xffffffff, "<u4")
                J = np.argwhere(on)
                reach = lambda i, j, k: np.minimum(2 * J + [i, j, k], np.array(pad.shape) - 1)
                kids = np.stack([pad[tuple(reach(i, j, k).T)] for k in range(3) for j in range(3) for i in range(3)], 1)
                save(f"children{l}.bin", kids & 0xffffffff, "<u4")
                same = kids[:, 13]
                free, hold = np.where((same >= 0)[:, None], free[same], True), sum(
                    0.5 ** (abs(i - 1) + abs(j - 1) + abs(k - 1)) * np.where((q >= 0)[:, None], hold[q], 0)
                    for (k, j, i), q in zip(np.ndindex(3, 3, 3), kids.T))
                ids = less
            save("k.bin", K, "<f8"), save("load.bin", load * big, "<f8"), save("x0.bin", x0, "<f8")
            top = np.linalg.eigvalsh(K / K[0, 0]).max()                                  # no level's diagonal-scaled stiffness goes past its cube's
            (d / "case.txt").write_text(f"corners {self.n}\nlevels {len(names)}\nmost {float(top)!r}\n" + "by_load 1\n" * by_load + "".join(f"corners{i} {n}\n" for i, n in enumerate(names)))
            r = subprocess.run([str(C.build()), str(d), str(most), str(tol)], stdout=subprocess.PIPE, stderr=None if os.environ.get("STREAMWISE_TALK") else subprocess.PIPE, text=True)
            if r.returncode:
                raise RuntimeError((r.stderr or "").strip()[-400:])
            return np.fromfile(d / "x.bin", "<f8").reshape(-1, 3), r.stdout.strip()

    def conduct(self, lam, film=(), heat=None, fixed=None, tol=1e-6, most=40000, keep=None):
        """Temperatures at the corners. ``lam``: conductivity, one or one a cube. ``film``: (share of fluid in every cube, heat transfer
        coefficient, fluid temperature), the last two numbers or one a corner. ``heat``: power into each corner. ``fixed``: (mask of
        corners, temperature)."""
        hold, load = np.zeros(self.n), np.zeros(self.n) if heat is None else np.array(heat, float)
        for wet, a, T in film:
            hA = self.area(wet) * a
            hold += hA
            load += hA * T
        free, x0 = np.ones(self.n, bool), np.zeros(self.n)
        if len(film):
            x0[:] = (load.sum() / hold.sum()) if hold.sum() else 0
        if fixed is not None:
            free = ~fixed[0]
            x0[:] = np.mean(np.broadcast_to(fixed[1], self.n)[~free])
            x0[~free] = np.broadcast_to(fixed[1], self.n)[~free]
        three = lambda v: np.repeat(v[:, None], 3, 1)
        X, info = self._solve(_cube(), self._each(lam) * self.f[tuple(self.cells.T)] * self.h, three(hold), three(load), three(x0), three(free), tol, most, keep)
        self.film_heat = hold * X[:, 0]
        return X[:, 0], info

    def stretch(self, E, nu, load=0.0, held=None, alpha=0.0, T=None, spring=0.0, tol=1e-6, most=60000, keep=None, x0=None):
        """Displacement of the corners. ``E``: one or one a cube. ``held``: mask, (corners,) or (corners, 3), of what cannot move: hold planes of
        symmetry where the part has them, for one held at a few points is all but free, and a large one may stall. ``alpha``,
        ``T``: thermal strain is alpha (one or one a cube) times ``T`` (at the corners, measured from the unstressed state).
        ``x0``: displacements (corners, 3) to start from, such as those of a part or load a little different; what is held starts at rest."""
        E = self._each(E)
        F = np.zeros((self.n, 3)) + load
        if T is not None:
            s = E * self._each(alpha) * np.asarray(T)[self.ends].mean(1) / (1 - 2 * nu) * self.f[tuple(self.cells.T)] * self.h ** 2 / 4
            for c in range(8):
                for d in range(3):
                    F[:, d] += np.bincount(self.ends[:, c], s * (2 * CORNERS[c, d] - 1), self.n)
        held = np.zeros((self.n, 3), bool) if held is None else np.broadcast_to(held if np.ndim(held) == 2 else np.asarray(held)[:, None], (self.n, 3))
        x0 = np.zeros((self.n, 3)) if x0 is None else np.where(held, 0.0, np.asarray(x0, float))
        return self._solve(_cube(nu), E * self.f[tuple(self.cells.T)] * self.h, np.zeros((self.n, 3)) + spring, F, x0, ~held, tol, most, keep, by_load=True)

    @QUIET
    def stress(self, U, E, nu, alpha=0.0, T=None):
        """Stress in the metal at each cube's middle: (cells, 6), xx yy zz xy yz zx."""
        e = np.einsum("ij,nj->ni", _strain(_slopes(np.zeros(3))), U[self.ends].reshape(-1, 24)) / self.h
        if T is not None:
            e[:, :3] -= (self._each(alpha) * np.asarray(T)[self.ends].mean(1))[:, None]
        return self._each(E)[:, None] * (e @ hooke(nu))

    def window(self, s, width):
        """Averages of ``s`` (cells, ...) over the metal within a cube of side ``width`` about each cell."""
        from scipy.ndimage import correlate1d
        m = int(np.ceil(0.5 * width / self.h - 0.5 - 1e-9))
        w = np.clip(0.5 * width / self.h + 0.5 - np.abs(np.arange(-m, m + 1)), 0, 1)        # the end cubes by their share, so the width holds on any grid

        def mean(g):
            for ax in range(3):
                g = correlate1d(g, w, ax, mode="constant")
            return g[i]
        i = tuple(self.cells.T)
        full, out = mean(self.f), np.empty_like(s)
        for k in np.ndindex(s.shape[1:]):
            g = np.zeros(self.N)
            g[i] = s[(slice(None), *k)] * self.f[i]
            out[(slice(None), *k)] = mean(g) / full
        return out

    def pieces(self, held):
        """The same solid without the pieces that no held corner (mask) is part of."""
        from scipy.ndimage import label
        lab, _ = label(self.f > 0, np.ones((3, 3, 3)))
        c = lab[tuple(self.cells.T)]
        good = np.unique(c[np.asarray(held)[self.ends].any(1)])
        return Solid(np.where(np.isin(lab, good), self.f, 0), self.h, self.lo, 1e-9)


def von_mises(s):
    x, y, z, a, b, c = np.moveaxis(np.asarray(s), -1, 0)
    return np.sqrt(0.5 * ((x - y) ** 2 + (y - z) ** 2 + (z - x) ** 2) + 3 * (a * a + b * b + c * c))
