"""Three-dimensional meshes for `src/mesh3.wgsl`, and their cases.

    m = Bricks(ni, nj, nk, place, sides, loop=(False, False, False))     # six-sided cells mapped by place(i, j, k), for wall layers
    m = Cut(field, lo, hi, h, deep=2, sides=..., wall=WALL)              # an octree of cubes, cut where field(P) crosses zero
    write(out, m, W, K, **par); run(out, end, save); s = Saved(out, m)

Both give one kind of mesh: cells that meet at faces. Every face is one record shared by the two cells it joins, and a cut cell's wall is
whatever closes its other faces, so each cell closes to round-off and a uniform gas stays uniform whatever the shape.

``Cut``: ``field`` is a signed distance in metres, positive in the gas (a FluidForm solid's own field, for the gas round it). ``h`` is the
largest cube; it halves ``deep`` times toward the wall, the smallest level holding every cut cell, and neighbours never differ by more than
one level. The wall inside a cut cube is one flat facet through the points where the field changes sign along its edges. Cut cells under
``SMALL`` of a cube are joined to a neighbour. ``thin`` counts places where a wall is thinner than the smallest cube and would leak or vanish.
"""
from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np

from . import case as C
from .mesh import BASE, CHAMBER, INNER, OPEN, SLIP, STREAM, WALL, tplus, uplus  # noqa: F401  (one set of names for both solvers)

HEATED = 6                                                                             # a friction wall with a set heat, for liquids (streamwise.liquid)

SMALL = 0.4
SIDES = ("west", "east", "south", "north", "down", "up")


def _fan(P):
    """Quads ``(n, 4, 3)`` as four triangles about their mean point: vector area, centroid, and the triangles."""
    c = P.mean(1)
    a, b = P, np.roll(P, -1, 1)
    s = 0.5 * np.cross(a - c[:, None], b - c[:, None])
    w, g = np.linalg.norm(s, axis=2), (a + b + c[:, None]) / 3
    S, tot = s.sum(1), w.sum(1)
    return S, np.where(tot[:, None] > 0, (w[..., None] * g).sum(1) / np.maximum(tot, 1e-300)[:, None], c), s, g


class Mesh:
    """Cells and the faces between them. ``a`` and ``b`` are a face's cells (``b`` -1 at an edge), ``S`` its area vector from a to b."""

    axis, turn, spin = (1.0, 0.0, 0.0), 0.0, np.eye(3)                              # two sides joined by a turn: about what, how far, its matrix

    def _finish(self, a, b, kind, S, mid, V, at, ref=None, J=None, shift=None, dref=None, layer=None, off=None, up=None, shut=None, rise=None,
                turned=None):
        """``ref``: cell places in the coordinates slopes are fitted in, ``J`` their derivative d(place)/d(ref); ``shift``: what to add to b's place.
        ``layer``: each cell's wall layer (-1: none), ``off`` its distance from the wall and ``up`` the way out from it. Two cells side by side
        in one layer of a curved wall stand further out of line than the layer is thick; what lies between them is taken along the wall, by each cell along its own (``self.up``, faces ``self.level_with``). ``shut``: the faces that are the wall itself;
        ``rise``: how far from the wall a face between two layers lies (nan: not one)."""
        o = np.argsort(kind == INNER, kind="stable")                                  # the mesh's edges first
        self.a, self.b, self.kind, S, self.mid = a[o], b[o], kind[o].astype(int), S[o], mid[o]
        self.V, self.at, self.n = V, at, len(V)
        self.up, self.level_with = np.zeros((self.n, 3)), np.zeros(len(a), bool)
        self.area = np.linalg.norm(S, axis=1)
        self.normal = S / self.area[:, None]
        self.edges = int((self.kind != INNER).sum())
        edge = self.kind != INNER
        shift = np.zeros((len(a), 3)) if shift is None else shift[o]
        self.turned = np.zeros(len(a), bool) if turned is None else turned[o]
        far = np.where(self.turned[:, None], at[self.b] @ self.spin.T, at[self.b] + shift)
        self.d = np.where(edge[:, None], self.mid, far) - at[self.a]
        if layer is not None:
            j = np.flatnonzero(~edge)
            j = j[(layer[self.a[j]] >= 0) & (layer[self.a[j]] == layer[self.b[j]])]
            u = up[self.a[j]] + up[self.b[j]]
            u /= np.maximum(np.linalg.norm(u, axis=1), 1e-300)[:, None]
            self.up = np.where(layer[:, None] >= 0, up / np.maximum(np.linalg.norm(up, axis=1), 1e-300)[:, None], 0.0)
            self.level_with[j] = True
            self.d[j] += (off[self.b[j]] - off[self.a[j]] - (self.d[j] * u).sum(1))[:, None] * u
            e = np.flatnonzero(edge)
            e = e[layer[self.a[e]] >= 0]
            v, own = up[self.a[e]], shut[o][e]                                       # the wall lies straight below; a side of the box, level
            v = v / np.maximum(np.linalg.norm(v, axis=1), 1e-300)[:, None]
            self.d[e] = np.where(own[:, None], -off[self.a[e], None] * v, self.d[e] - (self.d[e] * v).sum(1)[:, None] * v)
        dn = (self.d * self.normal).sum(1)
        self.s = np.where(edge, 1.0, np.clip(((self.mid - at[self.a]) * self.normal).sum(1) / np.where(np.abs(dn) > 1e-300, dn, 1e-300), 0.05, 0.95))
        self.t = np.where(edge[:, None], 0.0, self.mid - at[self.a] - self.s[:, None] * self.d)
        if layer is not None:
            self.t[j] -= (self.t[j] * u).sum(1)[:, None] * u
            e = np.flatnonzero(np.isfinite(rise[o]) & ~edge)                         # one over the other: only their heights count along the way out
            u = up[self.a[e]] + up[self.b[e]]
            u /= np.maximum(np.linalg.norm(u, axis=1), 1e-300)[:, None]
            tall = off[self.b[e]] - off[self.a[e]]
            self.d[e] += (tall - (self.d[e] * u).sum(1))[:, None] * u
            self.s[e] = np.clip((rise[o][e] - off[self.a[e]]) / tall, 0.05, 0.95)
            self.t[e] = self.mid[e] - at[self.a[e]] - self.s[e, None] * self.d[e]
            self.t[e] -= (self.t[e] * u).sum(1)[:, None] * u
        inn = np.flatnonzero(~edge)
        cell = np.concatenate([self.a, self.b[inn]])
        face = np.concatenate([np.arange(len(self.a)), inn])
        other = np.concatenate([np.where(edge, -1, self.b), self.a[inn]])
        first = np.arange(len(cell)) < len(self.a)
        q = np.argsort(cell, kind="stable")
        cell, face, other = cell[q], face[q], other[q]
        self.start, self.link = np.searchsorted(cell, np.arange(self.n + 1)), np.stack([face, other], 1)
        ok = other >= 0
        self.far = np.where(self.turned[face], np.where(first[q], 1, -1), 0)              # 1: what lies beyond is turned by the angle; -1: back
        step = (self.d if dref is None else dref[o])[face] * np.where(first[q], 1.0, -1.0)[:, None] * ok[:, None]
        if dref is None:
            step[self.far < 0] = step[self.far < 0] @ self.spin                       # as the cell itself sees it
        step -= (self.level_with[face] * (step * self.up[cell]).sum(1))[:, None] * self.up[cell]     # each sees the others along its own wall
        w = ok / np.maximum((step * step).sum(1), 1e-300)
        del o, q, first, inn, dn, far, edge, other, ok, shift
        A = np.stack([np.bincount(cell, w * step[:, i] * step[:, j], self.n) for i in range(3) for j in range(3)], 1).reshape(-1, 3, 3)
        A, sh = np.linalg.pinv(A, rcond=0.02, hermitian=True), np.empty_like(step)
        for i in range(0, len(cell), 1_000_000):
            g = slice(i, i + 1_000_000)
            sh[g] = np.einsum("nab,nb->na", A[cell[g]], w[g, None] * step[g])
        self.share = sh if J is None else np.einsum("nba,nb->na", np.linalg.inv(J)[cell], sh)

    def gap(self):
        """How far each cell's faces are from closing, over its largest face."""
        q, S = self.kind == INNER, self.normal * self.area[:, None]
        T = np.where(self.turned[:, None], S @ self.spin, S)
        out = np.stack([np.bincount(self.a, S[:, i], self.n) - np.bincount(self.b[q], T[q, i], self.n) for i in range(3)], 1)
        big = np.zeros(self.n)
        np.maximum.at(big, self.a, self.area)
        np.maximum.at(big, self.b[q], self.area[q])
        return np.linalg.norm(out, axis=1) / big

    def slope(self, v):
        """Slopes of the cell values ``v``, as the solver takes them."""
        cell, ok = np.repeat(np.arange(self.n), np.diff(self.start)), self.link[:, 1] >= 0
        d = np.where(ok, v[self.link[:, 1]] - v[cell], 0.0)
        return np.stack([np.bincount(cell, self.share[:, i] * d, self.n) for i in range(3)], 1)

    def slopes(self, U):
        """Slopes of a vector: ``[cell, component, direction]``, what lies beyond a turned side turned first."""
        cell, ok = np.repeat(np.arange(self.n), np.diff(self.start)), self.link[:, 1] >= 0
        far = U[self.link[:, 1]]
        far = np.where((self.far > 0)[:, None], far @ self.spin.T, np.where((self.far < 0)[:, None], far @ self.spin, far))
        d = np.where(ok[:, None], far - U[cell], 0.0)
        return np.stack([np.stack([np.bincount(cell, self.share[:, i] * d[:, j], self.n) for i in range(3)], 1) for j in range(3)], 1)

    def distance(self, most=1e3):
        """Each cell's distance to the nearest friction wall [m]."""
        w = np.flatnonzero(np.isin(self.kind, (WALL, HEATED)))
        if not len(w):
            return np.full(self.n, most)
        from scipy.spatial import cKDTree
        T = self.tiles[w]                                                            # each wall face as four triangles
        _, q = cKDTree(self.mid[w]).query(self.at, k=min(9, len(w)), workers=2)
        q, best = q.reshape(self.n, -1), np.full(self.n, np.inf)
        for i in range(q.shape[1]):
            for t in range(4):
                best = np.minimum(best, _off(self.at, T[q[:, i], t]))
        return best


def _off(P, T):
    """Distance from each point to its own triangle ``T (n, 3, 3)``."""
    n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
    n /= np.maximum(np.linalg.norm(n, axis=1), 1e-300)[:, None]
    inside, near = np.ones(len(P), bool), np.full(len(P), np.inf)
    for i in range(3):
        a, e = T[:, i], T[:, (i + 1) % 3] - T[:, i]
        v = P - a
        inside &= (np.cross(e, v) * n).sum(1) >= 0
        u = np.clip((v * e).sum(1) / np.maximum((e * e).sum(1), 1e-300), 0, 1)
        near = np.minimum(near, np.linalg.norm(v - u[:, None] * e, axis=1))
    return np.where(inside, np.abs(((P - T[:, 0]) * n).sum(1)), near)


class Bricks(Mesh):
    def __init__(self, ni, nj, nk, place, sides, loop=(False, False, False), turn=None):
        """``place(i, j, k)`` gives x, y, z of the lattice points; ``sides`` the kind of each of ``SIDES`` (a number, or a function of the
        faces' middles). ``loop``: directions whose two ends are joined, the mesh repeating there.
        ``turn``: ``(axis, angle)`` where the last looped direction's far end is its near one turned by ``angle`` [rad] about ``axis``
        (through the origin), not moved: one blade, element or hole of a ring, swirl and all."""
        spun = max((d for d in range(3) if loop[d]), default=-1) if turn else -1
        if turn:
            k = np.asarray(turn[0], float) / np.linalg.norm(turn[0])
            X = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
            self.axis, self.turn = tuple(k), float(turn[1])
            self.spin = np.eye(3) + np.sin(turn[1]) * X + (1 - np.cos(turn[1])) * X @ X
        N = np.array([ni, nj, nk])
        P = np.stack(np.broadcast_arrays(*place(*np.meshgrid(*(np.arange(n + 1.0) for n in N), indexing="ij"))), -1).astype(float)
        self.N, self.P, self.loop = N, P, loop
        cid = np.arange(N.prod()).reshape(N)
        out, V, M = [], np.zeros(N.prod()), np.zeros((N.prod(), 3))
        c = sum(P[i:ni + i, j:nj + j, k:nk + k] for i in (0, 1) for j in (0, 1) for k in (0, 1)).reshape(-1, 3) / 8
        cut = lambda A, ax, sl: A[tuple(sl if d == ax else slice(None) for d in range(A.ndim))]
        for ax in range(3):
            u, v = (ax + 1) % 3, (ax + 2) % 3
            q = lambda du, dv: P[tuple(slice(None) if d == ax else slice(du, N[u] + du) if d == u else slice(dv, N[v] + dv) for d in range(3))]
            Q = np.stack([q(0, 0), q(1, 0), q(1, 1), q(0, 1)], -2)                  # quads on every lattice plane, normal along +ax
            S, mid, s, g = (z.reshape(Q.shape[:3] + z.shape[1:]) for z in _fan(Q.reshape(-1, 4, 3)))
            for side, sign in ((slice(1, None), 1.0), (slice(0, -1), -1.0)):        # each cell's two faces along ax: tetrahedra to its middle
                ts, tg = cut(s, ax, side).reshape(-1, 4, 3), cut(g, ax, side).reshape(-1, 4, 3)
                v4 = sign * ((tg - c[:, None]) * ts).sum(-1) / 3
                V += v4.sum(1)
                M += (v4[..., None] * (0.75 * tg + 0.25 * c[:, None])).sum(1)
            e = np.eye(3)[ax]
            C4 = Q.mean(-2, keepdims=True)
            Tr = np.stack([Q, np.roll(Q, -1, -2), np.broadcast_to(C4, Q.shape)], -2)
            put = lambda a, b, kind, S, mid, sh, tr=None, on=False: out.append((np.zeros((a.size, 4, 3, 3)) if tr is None else tr.reshape(-1, 4, 3, 3), a.ravel(), b.ravel(), np.broadcast_to(kind, a.shape).ravel(), S.reshape(-1, 3), mid.reshape(-1, 3), sh.reshape(-1, 3), np.broadcast_to(e, (a.size, 3)), np.full(a.size, on)))
            put(cut(cid, ax, slice(0, -1)), cut(cid, ax, slice(1, None)), INNER, cut(S, ax, slice(1, -1)), cut(mid, ax, slice(1, -1)), np.zeros(cut(S, ax, slice(1, -1)).shape))
            lo, hi = cut(cid, ax, slice(0, 1)), cut(cid, ax, slice(-1, None))
            Slo, Shi, mlo, mhi = cut(S, ax, slice(0, 1)), cut(S, ax, slice(-1, None)), cut(mid, ax, slice(0, 1)), cut(mid, ax, slice(-1, None))
            if loop[ax]:
                R = self.spin if ax == spun else np.eye(3)
                assert np.allclose(Slo @ R.T, Shi, atol=1e-9 * np.abs(Shi).max()), "the two ends of a looped direction must be the same shape"
                put(hi, lo, INNER, Shi, mhi, mhi - mlo, on=ax == spun)
            else:
                for cells, sgn, SS, mm, tr, name in ((lo, -1, Slo, mlo, cut(Tr, ax, slice(0, 1)), SIDES[2 * ax]), (hi, 1, Shi, mhi, cut(Tr, ax, slice(-1, None)), SIDES[2 * ax + 1])):
                    k = sides[name]
                    put(cells, np.full(cells.shape, -1), k(mm.reshape(-1, 3)).reshape(cells.shape) if callable(k) else k, sgn * SS, mm, np.zeros(SS.shape), tr)
        tiles, a, b, kind, S, mid, shift, dref, turned = (np.concatenate(z) for z in zip(*out))
        if (V <= 0).any():
            raise ValueError(f"{(V <= 0).sum()} cells are inside out: place(i, j, k) must be right-handed and not fold")
        keep = np.linalg.norm(S, axis=1) > 1e-9 * np.abs(S).max()                    # faces squeezed to a line, as at an axis, carry nothing
        d = lambda ax: (sum(P[tuple(slice(1, None) if e == ax else slice(z[e], N[e] + z[e]) for e in range(3))] - P[tuple(slice(0, -1) if e == ax else slice(z[e], N[e] + z[e]) for e in range(3))]
                            for z in np.ndindex(*(1 if e == ax else 2 for e in range(3)))) / 4).reshape(-1, 3)
        J = np.stack([d(0), d(1), d(2)], 2)                                          # d(place)/d(i, j, k)
        self._finish(a[keep], b[keep], kind[keep], S[keep], mid[keep], V, M / V[:, None], J=J, shift=shift[keep], dref=dref[keep], turned=turned[keep])
        self.tiles = tiles[keep][np.argsort(kind[keep] == INNER, kind="stable")]


def _clip(P, f):
    """Triangles ``P (n, 3, 3)`` with ``f`` at their corners: area share where f > 0, and that part's centroid."""
    up = (f > 0).sum(1)
    lone = np.where(up == 1, np.argmax(f, 1), np.argmin(f, 1))                       # the corner alone on its side
    r = np.arange(len(P))
    o, i, j = P[r, lone], P[r, (lone + 1) % 3], P[r, (lone + 2) % 3]
    fo, fi, fj = f[r, lone], f[r, (lone + 1) % 3], f[r, (lone + 2) % 3]
    mix = (up == 1) | (up == 2)
    safe = lambda x: np.where(mix, x, 1.0)
    u, v = np.where(mix, fo / safe(fo - fi), 0), np.where(mix, fo / safe(fo - fj), 0)
    tip, ctip, call = u * v, o + (u[:, None] * (i - o) + v[:, None] * (j - o)) / 3, P.mean(1)
    share = np.where(up == 3, 1.0, np.where(up == 0, 0.0, np.where(up == 1, tip, 1 - tip)))
    cen = np.where((up == 1)[:, None], ctip, np.where((up == 2)[:, None], (call - tip[:, None] * ctip) / np.maximum(1 - tip, 1e-300)[:, None], call))
    return share, cen


def _edge(P, f, t):
    """Where triangles' ``f`` changes sign: the pieces p to q, with the part f > 0 on their left, and which of ``t`` each came from."""
    up = (f > 0).sum(1)
    m = np.flatnonzero((up == 1) | (up == 2))
    P, f, up = P[m], f[m], up[m]
    r, k = np.arange(len(m)), np.where(up == 1, np.argmax(f, 1), np.argmin(f, 1))
    o, fo = P[r, k], f[r, k]
    x = [o + (fo / (fo - f[r, (k + i) % 3]))[:, None] * (P[r, (k + i) % 3] - o) for i in (1, 2)]
    one = (up == 1)[:, None]
    return t[m], np.where(one, x[0], x[1]), np.where(one, x[1], x[0])


CORNER = np.array(list(np.ndindex(2, 2, 2)))


class Cut(Mesh):
    def __init__(self, field, lo, hi, h, deep=2, sides=None, wall=WALL, size=None, inside=None, margin=2.0, chunk=400_000, layers=None, spots=None, near=None, sharp=0):
        """``size(P)``: largest cell wanted at a point, for refinement away from walls; ``spots``: the same as
        ``(points, sizes)``, as ``want`` finds them from an answer. ``sides``: kind of the box's ``SIDES``, SLIP unless
        said, a number or a function of the faces' middles. ``wall``: likewise for the shape's own surface. ``inside``: points whose
        regions of gas are kept (by default every region that reaches an open side, or all if none does). ``margin``: cells of each
        size between the wall and the next larger size.

        ``near(P)``: largest cell wanted where the wall passes a point; the smallest everywhere unless said. It is asked at cubes' middles, from the
        largest down, so let it grow with the distance from what must be fine (``fine + 0.3 * distance``), not jump. Not with ``layers``.

        ``sharp``: 4 or so reads the wall that finely over the faces it does not cross in a straight line, so that a sharp edge is bevelled
        less; small cubes there (``size``) help more. Not with ``layers``.

        ``layers``: ``dict(y1=...)`` lays prisms on the wall, the first ``y1`` thick (a number, or a function of points), each ``grow`` (1.25)
        times the last until they are half a smallest cube, or ``n`` of them. The cubes then stop short of the wall by the layers' whole
        ``depth``, and the prisms run from there to the wall itself. A gap under twice the depth closes: ``missing`` says what share of the gas
        was lost that way or gained."""
        got = self._cut(field, lo, hi, h, deep, sides, wall, size, inside, margin, chunk, layers, spots, near, sharp)       # its working arrays go with it
        self._finish(**got)

    def _cut(self, field, lo, hi, h, deep, sides, wall, size, inside, margin, chunk, layers, spots, near, sharp):
        lo, hi = np.asarray(lo, float), np.asarray(hi, float)
        n0 = np.maximum(np.round((hi - lo) / h).astype(int), 1)
        if np.abs(n0 * h - (hi - lo)).max() > 1e-6 * h:
            raise ValueError("the box must be a whole number of h along each side")
        if layers and near is not None:
            raise ValueError("wall layers need one size of cube along the whole wall: give layers or near, not both")
        if layers and sharp:
            raise ValueError("give layers or sharp, not both")
        self.lo, self.h, self.deep, self.field = lo, h, deep, field
        fine = h / 2 ** deep
        F0 = lambda P: np.concatenate([np.asarray(field(P[i:i + chunk]), float) for i in range(0, len(P), chunk)]) if len(P) else np.zeros(0)
        depth = 0.0
        if layers:
            y1, grow = layers["y1"], layers.get("grow", 1.25)
            if callable(y1):
                P = lo + (np.stack(np.meshgrid(*(np.arange(2 * n) for n in n0), indexing="ij"), -1).reshape(-1, 3) + 0.5) * h / 2
                P = P[np.abs(F0(P)) < h]
                thin = float(np.min(y1(P)))
            else:
                thin, y1 = float(y1), (lambda P, v=float(y1): np.full(len(P), v))
            nl = layers.get("n") or max(int(np.ceil(np.log(max(0.5 * fine / thin, 1.0)) / np.log(grow))) + 1, 1)
            depth = layers.get("depth") or thin * (grow ** nl - 1) / (grow - 1)
        self.depth, self.layers = depth, nl if layers else 0
        F = (lambda P: F0(P) - depth) if layers else F0
        top = (n0 * 2 ** deep + 1).astype(np.int64)
        key = lambda I: (I[:, 0] * top[1] + I[:, 1]) * top[2] + I[:, 2]
        back = lambda k: np.stack([k // (top[1] * top[2]), k // top[2] % top[1], k % top[2]], 1)
        # which cubes split, level by level: near the wall down to the last, elsewhere as ``size`` asks
        cells, split = np.stack(np.meshgrid(*(np.arange(n) for n in n0), indexing="ij"), -1).reshape(-1, 3), []
        for lv in range(deep):
            hl = h / 2 ** lv
            P = lo + (cells + 0.5) * hl
            f = F(P)
            s = np.abs(f) < (0.5 * 3 ** 0.5 + margin) * hl if lv < deep - 1 else np.abs(f) < (0.5 * 3 ** 0.5 + margin * 0.5) * hl
            if near is not None:
                s[s] = np.asarray(near(P[s])) < 0.99 * hl
            if size is not None:
                s |= (f > -0.87 * hl) & (np.asarray(size(P)) < 0.99 * hl)
            if spots is not None:
                fine_here = np.floor((np.asarray(spots[0])[np.asarray(spots[1]) < 0.99 * hl] - lo) / hl).astype(np.int64)
                s |= np.isin(key(cells), key(fine_here))
            split.append(np.unique(key(cells[s])))
            cells = (2 * cells[s][:, None] + CORNER).reshape(-1, 3)
        for lv in range(deep - 1, 0, -1):                                            # a cube's neighbours are at most one level coarser
            I = back(split[lv])
            near = (I[:, None] + np.array(list(np.ndindex(3, 3, 3))) - 1).reshape(-1, 3)
            near = near[((near >= 0) & (near < n0 * 2 ** lv)).all(1)]
            split[lv - 1] = np.unique(np.r_[split[lv - 1], key(np.unique(near // 2, axis=0))])
        cells, I, L = np.stack(np.meshgrid(*(np.arange(n) for n in n0), indexing="ij"), -1).reshape(-1, 3), [], []
        for lv in range(deep + 1):
            s = np.isin(key(cells), split[lv]) if lv < deep else np.zeros(len(cells), bool)
            I.append(cells[~s]), L.append(np.full((~s).sum(), lv))
            cells = (2 * cells[s][:, None] + CORNER).reshape(-1, 3)
        # what is gas: whole cubes and the cut ones
        keep, part, self.thin, gas_ = [], [], 0, 0.0
        for lv in range(deep + 1):
            f = F(lo + (I[lv] + 0.5) * h / 2 ** lv)
            whole = f > 0
            cut = np.abs(f) < 0.87 * h / 2 ** lv * (1 + 1e-6) if lv == deep or near is not None else np.zeros(len(f), bool)
            keep.append(whole | cut), part.append(cut)
            gas_ += (np.clip((f + depth) * 2 ** lv / h + 0.5, 0, 1)).sum() * (h / 2 ** lv) ** 3
        I, L, part = np.concatenate([i[k] for i, k in zip(I, keep)]), np.concatenate([i[k] for i, k in zip(L, keep)]), np.concatenate([i[k] for i, k in zip(part, keep)])
        base, wide = I * 2 ** (deep - L)[:, None], 2 ** (deep - L)                   # in the smallest cube's units
        q = np.flatnonzero(part)
        def corners(k):                                                              # the field at corners; one on the wall counts as just inside the gas
            v = F(lo + back(k) * fine)
            return np.where(np.abs(v) < 1e-6 * fine, 1e-6 * fine, v)
        pts, inv = np.unique(key((base[q][:, None] + wide[q, None, None] * CORNER).reshape(-1, 3)), return_inverse=True)
        fp = corners(pts)
        f8 = fp[inv.reshape(-1, 8)]
        wq = wide[q] * fine
        steep = max((np.abs(np.diff(f8.reshape(-1, 2, 2, 2), axis=i + 1)).max((1, 2, 3)) / wq).max() for i in range(3)) if len(q) else 0.0
        if steep > 1.05:                                                             # overstated distances would let a wall slip past the test above
            raise ValueError(f"the field climbs {steep:.2f} m per metre: divide it by that, a distance must never be overstated")
        mid_f = F(lo + base[q] * fine + 0.5 * wq[:, None])
        self.thin = int(((f8 > 0).all(1) & (mid_f < -0.05 * wq)).sum() + ((f8 < 0).all(1) & (mid_f > 0.05 * wq)).sum())
        cutc, gone = np.zeros(len(I), bool), np.zeros(len(I), bool)
        cutc[q], gone[q] = (f8 > 0).any(1) & (f8 < 0).any(1), (f8 < 0).all(1)
        o = np.flatnonzero(~gone)
        o = o[np.argsort(_morton(base[o]), kind="stable")]
        I, L, base, wide, cutc = I[o], L[o], base[o], wide[o], cutc[o]
        n = len(I)
        # faces, each once: the smaller cube of a pair owns it; between equals, the one below
        kb, ob = (lambda k: (np.sort(k), np.argsort(k)))(key(base) * (deep + 1) + L)
        def find(B, lv):                                                             # the cell of level lv whose lowest corner is B
            k = key(B) * (deep + 1) + lv
            i = np.minimum(np.searchsorted(kb, k), n - 1)
            return np.where(kb[i] == k, ob[i], -1)
        A, Bc, Ax, Sg, Lo = [], [], [], [], []
        span = n0 * 2 ** deep
        for ax in range(3):
            for sg in (-1, 1):
                step = np.zeros((n, 3), np.int64)
                step[:, ax] = wide if sg > 0 else -wide
                nb = base + step
                out = (nb[:, ax] < 0) | (nb[:, ax] >= span[ax])
                same = np.where(out, -1, find(np.where(out[:, None], 0, nb), L))
                w2 = 2 * wide
                big = np.where(out | (L == 0) | (same >= 0), -1, find(np.where(out[:, None], 0, nb) // w2[:, None] * w2[:, None], L - 1))
                other = np.where(same >= 0, same, big)
                own = (other >= 0) & ((big >= 0) | (sg > 0))
                w = np.flatnonzero(own | out)                                        # the rest: a finer cube owns it, or solid lies beyond
                corner = base[w].copy()
                corner[:, ax] += wide[w] if sg > 0 else 0
                A.append(w), Bc.append(np.where(out[w], -1, other[w])), Ax.append(np.full(len(w), ax)), Sg.append(np.full(len(w), sg)), Lo.append(corner)
        A, Bc, Ax, Sg, Lo = (np.concatenate(z) for z in (A, Bc, Ax, Sg, Lo))
        w = wide[A] * fine
        eu, ev = np.eye(3)[(Ax + 1) % 3], np.eye(3)[(Ax + 2) % 3]
        P0 = lo + Lo * fine
        area, mid = w * w, P0 + 0.5 * w[:, None] * (eu + ev)
        lookup = lambda B: fp[np.minimum(np.searchsorted(pts, key(B)), len(pts) - 1)] if len(pts) else np.ones(len(B))
        t = np.flatnonzero(cutc[A] | (cutc[Bc] & (Bc >= 0)))                         # faces a wall may cross: the field at their corners settles it
        iu, iv, wt = eu[t].astype(np.int64) * wide[A[t]][:, None], ev[t].astype(np.int64) * wide[A[t]][:, None], w[t]
        if near is not None and len(t):                                              # a small cube's corners on a larger cut one's side are new
            more = np.setdiff1d(key(np.concatenate([Lo[t], Lo[t] + iu, Lo[t] + iu + iv, Lo[t] + iv])), pts)
            o = np.argsort(np.r_[pts, more], kind="stable")
            pts, fp = np.r_[pts, more][o], np.r_[fp, corners(more)][o]
        fq = np.stack([lookup(Lo[t]), lookup(Lo[t] + iu), lookup(Lo[t] + iu + iv), lookup(Lo[t] + iv)], 1)
        du, dv = wt[:, None] * eu[t], wt[:, None] * ev[t]
        Q = np.stack([P0[t], P0[t] + du, P0[t] + du + dv, P0[t] + dv], 1)
        fc, qc = fq.mean(1), Q.mean(1)
        sh, cen, seg = np.zeros(len(t)), np.zeros((len(t), 3)), []
        for i in range(4):
            j = (i + 1) % 4
            u, g = _clip(np.stack([Q[:, i], Q[:, j], qc], 1), np.stack([fq[:, i], fq[:, j], fc], 1))
            if layers:
                seg.append(_edge(np.stack([Q[:, i], Q[:, j], qc], 1), np.stack([fq[:, i], fq[:, j], fc], 1), t))
            sh += 0.25 * u
            cen += 0.25 * u[:, None] * g
        if sharp and len(t):
            z = np.flatnonzero((np.abs(fq) < 1.5 * wt[:, None]).any(1))
            z = z[np.abs(F(qc[z]) - fc[z]) > 0.02 * wt[z]]                           # where the wall bends within the face
            for i in range(0, len(z), 100_000):
                c, g = z[i:i + 100_000], np.arange(sharp + 1) / sharp
                X = P0[t[c], None, None] + g[:, None, None] * du[c, None, None] + g[:, None] * dv[c, None, None]
                f = F(X.reshape(-1, 3)).reshape(X.shape[:3])
                f = np.where(np.abs(f) < 1e-6 * fine, 1e-6 * fine, f)
                s_, c_ = np.zeros(len(c)), np.zeros((len(c), 3))
                for j in range(sharp):
                    for k in range(sharp):
                        q = [(j, k), (j + 1, k), (j + 1, k + 1), (j, k + 1)]
                        xc, fm = sum(X[:, a, b] for a, b in q) / 4, sum(f[:, a, b] for a, b in q) / 4
                        for a, b in zip(q, q[1:] + q[:1]):
                            u, v = _clip(np.stack([X[(slice(None), *a)], X[(slice(None), *b)], xc], 1), np.stack([f[(slice(None), *a)], f[(slice(None), *b)], fm], 1))
                            s_ += u / (4 * sharp ** 2)
                            c_ += u[:, None] * v / (4 * sharp ** 2)
                sh[c], cen[c] = s_, c_
        area[t], mid[t] = sh * wt * wt, np.where((sh > 0)[:, None], cen / np.maximum(sh, 1e-300)[:, None], qc)
        S = np.eye(3)[Ax] * (Sg * area)[:, None]
        nick = np.zeros(n, bool)
        if near is not None or sharp:                                                # a wall that small cubes see and the large one beside them does not
            q = t[(sh < 1 - 1e-9) & (Bc[t] >= 0)]
            nick[A[q]], nick[Bc[q]] = True, True
            nick &= ~cutc
        ok = area > 1e-10 * fine * fine
        if layers:
            f_, p_, q_ = (np.concatenate(z) for z in zip(*seg))
            seg = A[f_], Bc[f_], Ax[f_], Sg[f_], p_, q_
        A, Bc, S, mid, Ax, Sg = A[ok], Bc[ok], S[ok], mid[ok], Ax[ok], Sg[ok]
        del area, w, eu, ev, P0, Lo, iu, iv, Q, fq, fc, qc, du, dv, cen, ok, nb, corner, kb, ob, inv        # some GB on a large mesh
        # cells: whole cubes, or for a cut one pyramids from a point on its wall to its other faces
        V, at = (wide * fine) ** 3, lo + (base + 0.5 * wide[:, None]) * fine
        z = np.flatnonzero(cutc)
        f8 = lookup((base[z][:, None] + wide[z, None, None] * CORNER).reshape(-1, 3)).reshape(-1, 8)
        hit, cnt = np.zeros((len(z), 3)), np.zeros(len(z))
        for i in range(8):
            for j in range(i + 1, 8):
                if np.abs(CORNER[i] - CORNER[j]).sum() == 1:
                    x = f8[:, i] * f8[:, j] < 0
                    u = np.where(x, f8[:, i] / np.where(x, f8[:, i] - f8[:, j], 1), 0)[:, None]
                    hit += x[:, None] * (CORNER[i] + u * (CORNER[j] - CORNER[i]))
                    cnt += x
        xw = np.full((n, 3), np.nan)
        xw[z] = lo + (base[z] + wide[z, None] * hit / cnt[:, None]) * fine
        if nick.any():                                          # its place on the wall: the cube's nearest point to it
            z, e = np.flatnonzero(nick), 1e-3 * fine
            g = np.stack([F(at[z] + e * np.eye(3)[i]) - F(at[z] - e * np.eye(3)[i]) for i in range(3)], 1) / (2 * e)
            xw[z] = np.clip(at[z] - F(at[z])[:, None] * g, lo + base[z] * fine, lo + (base[z] + wide[z, None]) * fine)
            cutc = cutc | nick
        Vc, Mc, Sc = np.zeros(n), np.zeros((n, 3)), np.zeros((n, 3))
        for cell, sign in ((A, 1.0), (np.where(Bc >= 0, Bc, 0), -1.0)):
            u = cutc[cell] & ((Bc >= 0) | (sign > 0))
            r = mid[u] - xw[cell[u]]
            v = sign * (r * S[u]).sum(1) / 3
            np.add.at(Vc, cell[u], v), np.add.at(Mc, cell[u], v[:, None] * (xw[cell[u]] + 0.75 * r)), np.add.at(Sc, cell[u], sign * S[u])
        V, wv = np.where(cutc, Vc, V), -Sc
        rise = np.full(len(A), np.nan)
        good = cutc & (Vc > 1e-9 * fine ** 3)
        at[good] = np.clip(Mc[good] / Vc[good, None], lo + base[good] * fine, lo + (base[good] + wide[good, None]) * fine)
        ww = np.flatnonzero(cutc & (np.linalg.norm(wv, axis=1) > 1e-10 * fine * fine))
        # small cells join the neighbour they share most face with, of those larger than themselves
        V = np.maximum(V, 0)
        inn = np.flatnonzero(Bc >= 0)
        best, to = np.zeros(n), np.arange(n)
        for x, y in ((A[inn], Bc[inn]), (Bc[inn], A[inn])):
            m = (V[x] < SMALL * (wide[x] * fine) ** 3) & cutc[x] & (V[y] > V[x])
            i = np.argsort(np.linalg.norm(S[inn][m], axis=1), kind="stable")
            x, y, s = x[m][i], y[m][i], np.linalg.norm(S[inn][m], axis=1)[i]
            last = np.zeros(n)
            last[x] = s
            tt = np.arange(n)
            tt[x] = y
            new = last > best
            best, to = np.where(new, last, best), np.where(new, tt, to)
        while (to[to] != to).any():
            to = to[to]
        lone = (to == np.arange(n)) & (V < 1e-3 * (wide * fine) ** 3) & cutc                  # specks with nothing larger to join: dropped, their openings walled
        self.joined, self.specks = int((to != np.arange(n)).sum()), int(lone.sum())
        lone = lone[to]
        wS, wm, layer, off, up = wv[ww], xw[ww], np.full(n, -1), np.zeros(n), np.zeros((n, 3))
        if layers:
            c = self._prisms(F0, seg, n, nl, y1, to, lone, fine, lo, hi, depth)
            A, Bc, Ax, Sg, S, mid = (np.concatenate(z) for z in ((A, c["A"]), (Bc, c["B"]), (Ax, c["Ax"]), (Sg, c["Sg"]), (S, c["S"]), (mid, c["mid"])))
            rise = np.r_[rise, c["rise"]]
            V, at, to, lone = np.r_[V, c["V"]], np.r_[at, c["at"]], np.r_[to, c["to"]], np.r_[lone, c["lone"]]
            ww, wS, wm = c["ww"], c["wS"], c["wm"]
            layer, off, up = np.r_[layer, c["layer"]], np.r_[off, c["off"]], np.r_[up, c["up"]]
            L, base, wide = np.r_[L, np.full(len(c["V"]), -1)], np.r_[base, base[c["core"]]], np.r_[wide, np.zeros(len(c["V"]), wide.dtype)]
            n = len(V)
        del Vc, Mc, Sc, xw, wv, f8, hit, cell, u, v, r, x, y
        A2, B2 = to[A], np.where(Bc >= 0, to[Bc], -1)
        gone_b = (B2 >= 0) & lone[B2]
        stay = (A2 != B2) & ~lone[A2] & ~gone_b
        flip, turn = gone_b & ~lone[A2], lone[A2] & (B2 >= 0) & ~gone_b
        W2 = to[ww]
        ow = ~lone[W2]
        kind = np.full(len(A), INNER)
        for i, name in enumerate(SIDES):
            e = (Bc < 0) & (2 * Ax + (Sg > 0) == i)
            kd = (sides or {}).get(name, SLIP)
            kind[e] = kd(mid[e]) if callable(kd) else kd
        a = np.r_[A2[stay], W2[ow], A2[flip], B2[turn]]
        b = np.r_[B2[stay], np.full(ow.sum() + flip.sum() + turn.sum(), -1)]
        S, mw = np.r_[S[stay], wS[ow], S[flip], -S[turn]], wm[ow]
        mid = np.r_[mid[stay], mw, mid[flip], mid[turn]]
        kind = np.r_[kind[stay], np.asarray(wall(mw) if callable(wall) else np.full(ow.sum(), wall)), np.full(flip.sum() + turn.sum(), SLIP)]
        rise = np.r_[rise[stay], np.full(len(a) - stay.sum(), np.nan)]
        shut = np.zeros(len(a), bool)
        shut[stay.sum():stay.sum() + ow.sum()] = True
        del A, Bc, Ax, Sg, A2, B2, stay, flip, turn, gone_b, wS, wm
        big = np.linalg.norm(S, axis=1) > 1e-12 * fine * min(fine, thin if layers else fine)
        a, b, S, mid, kind, shut = a[big], b[big], S[big], mid[big], kind[big], shut[big]
        rise = rise[big]
        if layers:                                                                    # one face between any two cells of the layers, one wall each:
            swap = (b >= 0) & (a > b)                                                 # several, tilted, would stir what runs along them
            a, b, S = np.where(swap, b, a), np.where(swap, a, b), np.where(swap[:, None], -S, S)
            some = shut | ((b >= 0) & ((layer[a] >= 0) | (layer[b] >= 0)))
            who = np.where(some, a * (n + 1) + np.where(shut, n, b), (n + 1) ** 2 + np.arange(len(a)))
            _, i, g = np.unique(who, return_index=True, return_inverse=True)
            w = np.maximum(np.linalg.norm(S, axis=1), 1e-300)
            add = lambda x: np.stack([np.bincount(g, x[:, d]) for d in range(3)], 1)
            mid, S = add(w[:, None] * mid) / np.bincount(g, w)[:, None], add(S)
            a, b, kind, shut, rise = a[i], b[i], kind[i], shut[i], rise[i]
        Vt = np.bincount(to, V, n)
        mean = lambda x: np.bincount(to, V * x, n) / np.maximum(Vt, 1e-300)
        at = np.stack([mean(at[:, i]) for i in range(3)], 1)
        off, up = mean(off), np.stack([mean(up[:, i]) for i in range(3)], 1)
        live = (to == np.arange(n)) & ~lone
        self.missing = 1 - Vt[live].sum() / gas_
        if (Vt[live] <= 0).any():
            raise ValueError(f"{(Vt[live] <= 0).sum()} wall cells are inside out: the layers are too deep for this shape's corners")
        # regions of gas nobody asked for go
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components
        q = b >= 0
        _, lab = connected_components(coo_matrix((np.ones(q.sum()), (a[q], b[q])), (n, n)), directed=False)
        if inside is not None:
            from scipy.spatial import cKDTree
            al = np.flatnonzero(live)
            want = np.unique(lab[al[cKDTree(at[al]).query(np.atleast_2d(inside))[1]]])
        else:
            want = np.unique(lab[a[~np.isin(kind, (INNER, WALL, SLIP, HEATED))]])
            want = want if len(want) else np.unique(lab[live])
        self.dropped = int((live & ~np.isin(lab, want)).sum())
        live &= np.isin(lab, want)
        new = np.cumsum(live) - 1
        q = live[a]
        self.level, self.base, self.wide = L[live], base[live], wide[live]
        self.layer, self.off = layer[live], off[live]
        more = dict(layer=self.layer, off=self.off, up=up[live], shut=shut[q], rise=rise[q]) if layers else {}
        return dict(a=new[a[q]], b=np.where(b[q] >= 0, new[b[q]], -1), kind=kind[q], S=S[q], mid=mid[q], V=Vt[live], at=at[live], **more)

    def _prisms(self, F, seg, n, nl, y1, core_to, core_lone, fine, lo, hi, depth):
        """The wall layers: every opening the cubes leave, carried to the wall. ``seg``: the openings' outline as pieces p to q on the cubes'
        faces, each with the cells either side. All a prism needs is its outline, so the openings may have any number of corners."""
        a, b, ax, sg, p, q = seg
        col = np.unique(np.r_[a, b[b >= 0]])
        num = np.full(n, -1)
        num[col] = np.arange(len(col))
        a, b, nc, M = num[a], np.where(b >= 0, num[b], -1), len(col), len(a)
        # each corner's own place on the wall: straight on, in the direction the field falls over the layers' whole depth, so that an inside
        # corner is entered along its diagonal. A corner on a side of the box keeps to it if the wall meets that side about squarely.
        ends, inv = np.unique(np.round(np.r_[p, q] / (1e-7 * fine)).astype(np.int64), axis=0, return_index=True, return_inverse=True)[1:]
        P = np.r_[p, q][ends]
        inv = inv.ravel()
        side = (np.abs(P - lo) < 1e-6 * fine) | (np.abs(P - hi) < 1e-6 * fine)
        fall = lambda X, e: np.stack([(F(X - e * np.eye(3)[i]) - F(X + e * np.eye(3)[i])) / (2 * e) for i in range(3)], 1)
        unit = lambda g: g / np.maximum(np.linalg.norm(g, axis=1), 1e-300)[:, None]
        way = unit(fall(P, depth))
        way = unit(np.where(side & (np.abs(way) < 0.05), 0.0, way))
        f0 = F(P)
        t0, t = np.zeros(len(P)), f0.copy()
        for turn in range(40):                                                        # secant steps, never past where the wall could be
            f1 = F(P + t[:, None] * way)
            if np.abs(f1).max() < 1e-7 * fine:
                break
            rate = np.clip((f0 - f1) / np.where(np.abs(t - t0) > 1e-300, t - t0, 1e-300), 0.3, 1.2)
            t0, f0, t = t, f1, t + f1 / rate
        X = P + t[:, None] * way
        lost = np.abs(F(X)) > 1e-3 * fine                                             # no wall that way: down the field itself
        if lost.any():
            Y = P[lost]
            for turn in range(20):
                g = fall(Y, 1e-3 * fine)
                Y = Y + (F(Y) / np.maximum((g * g).sum(1), 0.05))[:, None] * g
            X[lost] = Y
        self.stray = float(np.abs(F(X)).max())                                        # how far the worst corner ended from the wall [m]
        H = np.linalg.norm(P - X, axis=1)
        first = np.minimum(np.asarray(y1(X), float), H / nl)
        r0, r1 = np.ones(len(H)), np.full(len(H), 4.0)
        for _ in range(60):
            r = 0.5 * (r0 + r1)
            more = first * (r ** nl - 1) / np.maximum(r - 1, 1e-12) < H
            r0, r1 = np.where(more, r, r0), np.where(more, r1, r)
        k = np.arange(nl + 1)
        t = np.where((r > 1 + 1e-7)[:, None], (r[:, None] ** k - 1) / np.maximum(r[:, None] ** nl - 1, 1e-300), k / nl)
        lines = X[:, None] + t[..., None] * (P - X)[:, None]                         # corners by levels, from the wall out
        p, q = lines[inv[:M]], lines[inv[M:]]
        e = b < 0                                                                     # where layers meet the box's sides, for pictures
        self.seen = 2 * ax[e] + (sg[e] > 0), p[e], q[e]
        # levels: outline pieces fanned from each opening's middle
        both = [(a, sg.astype(float), np.arange(M)), (b[b >= 0], -sg[b >= 0].astype(float), np.flatnonzero(b >= 0))]
        ci, si, mi = (np.concatenate(z) for z in zip(*both))
        w = np.bincount(ci, minlength=nc).astype(float)
        add = lambda i, x, m=nc: np.stack([np.bincount(i, x[..., d], m) for d in range(3)], -1)
        cen = np.stack([add(ci, 0.5 * (p[mi, l] + q[mi, l])) / w[:, None] for l in range(nl + 1)], 1)
        T, cm, flat = np.zeros((nc, nl + 1, 3)), np.zeros((nc, nl + 1, 3)), np.zeros((nc, nl + 1))
        vol, mom = np.zeros((nc, nl)), np.zeros((nc, nl, 3))
        ref = 0.5 * (cen[:, 1:] + cen[:, :-1])
        def solid(c, l, s, g):                                                       # tetrahedra from the cell's middle to pieces of its faces
            v = ((g - ref[c, l]) * s).sum(-1) / 3
            vol[:, l] += np.bincount(c, v, nc)
            mom[:, l] += add(c, v[:, None] * (ref[c, l] + 0.75 * (g - ref[c, l])))
        for l in range(nl + 1):
            pc, qc, cc = p[mi, l], q[mi, l], cen[ci, l]
            s, g = 0.5 * si[:, None] * np.cross(pc - cc, qc - cc), (pc + qc + cc) / 3
            m = np.linalg.norm(s, axis=1)
            T[:, l], flat[:, l] = add(ci, s), np.bincount(ci, m, nc)
            cm[:, l] = np.where(flat[:, l, None] > 1e-14 * fine ** 2, add(ci, m[:, None] * g) / np.maximum(flat[:, l, None], 1e-300), cen[:, l])
            if l > 0:
                solid(ci, l - 1, s, g)
            if l < nl:
                solid(ci, l, -s, g)
        cid = lambda c, l: n + c * nl + l
        out, stack = [], []
        for l in range(nl):
            S, mid, s, g = _fan(np.stack([p[:, l], q[:, l], q[:, l + 1], p[:, l + 1]], 1))
            for z in range(4):
                solid(ci, l, si[:, None] * s[mi, z], g[mi, z])
            out.append((cid(a, l), np.where(b >= 0, cid(b, l), -1), ax, sg, sg[:, None] * S, mid))
            c = np.arange(nc)
            out.append((cid(c, l), cid(c, l + 1) if l + 1 < nl else col, np.full(nc, 9), np.ones(nc, int), T[:, l + 1], cm[:, l + 1]))
            stack += [(np.full(M, 0), np.zeros(M, bool)), (np.arange(nc) * (nl + 1) + l + 1, np.full(nc, l + 1 < nl))]
        A, B, Ax, Sg, S, mid = (np.concatenate(z) for z in zip(*out))
        # small or folded columns join the one beside them that they share most wall with
        lone = core_lone[core_to[col]]
        size = np.linalg.norm(T[:, nl], axis=1)
        poor = (size < 0.25 * fine * fine) | (vol <= 0).any(1) | (np.linalg.norm(T[:, 0], axis=1) < 0.05 * size)
        inn, run = np.flatnonzero(b >= 0), np.linalg.norm(p[:, nl] - q[:, nl], axis=1)
        x, y, ln = np.r_[a[inn], b[inn]], np.r_[b[inn], a[inn]], np.r_[run[inn], run[inn]]
        good = poor[x] & ~lone[y] & ~lone[x] & ((size[y] > size[x]) | ((size[y] == size[x]) & (y > x)))
        o = np.argsort(ln[good], kind="stable")
        ct = np.arange(nc)
        ct[x[good][o]] = y[good][o]
        while (ct[ct] != ct).any():
            ct = ct[ct]
        self.columns, self.folded = nc, int((vol <= 0).any(1).sum())
        # distance from the wall, along the way out: layers of a bent column share the bend, so heights are taken from their thickness
        up = -T[:, 0] + 0.0
        weak = np.linalg.norm(up, axis=1) < 1e-3 * size
        way = cen[:, nl] - cen[:, 0]
        way /= np.maximum(np.linalg.norm(way, axis=1), 1e-300)[:, None]
        tn = T[:, 0] / np.maximum(np.linalg.norm(T[:, 0], axis=1), 1e-300)[:, None]
        up = np.where(weak[:, None], way, tn)
        up = np.stack([np.bincount(ct, size * up[:, d], nc) for d in range(3)], 1)[ct]
        up /= np.maximum(np.linalg.norm(up, axis=1), 1e-300)[:, None]
        at = np.where((vol > 0)[..., None], mom / np.where(vol > 0, vol, 1)[..., None], ref)
        big = np.linalg.norm(T, axis=2)
        thick = np.where(vol > 0, vol, 0) / np.maximum(0.5 * (big[:, 1:] + big[:, :-1]), 1e-300)
        high = np.concatenate([np.zeros((nc, 1)), np.cumsum(thick, 1)], 1)
        # joined columns are one: their heights are shared, by size
        wt = np.maximum(size, 1e-300)
        high = (np.stack([np.bincount(ct, wt * high[:, l], nc) for l in range(nl + 1)], 1) / np.maximum(np.bincount(ct, wt, nc), 1e-300)[:, None])[ct]
        off = 0.5 * (high[:, 1:] + high[:, :-1])
        at_h, isf = (np.concatenate(z) for z in zip(*stack))
        rise = np.where(isf, high.ravel()[at_h], np.nan)
        lay = np.tile(np.arange(nl), nc)
        return dict(rise=rise, A=A, B=B, Ax=Ax, Sg=Sg, S=S, mid=mid, V=vol.ravel(), at=at.reshape(-1, 3), to=(n + ct[:, None] * nl + np.arange(nl)).ravel(),
                    lone=np.repeat(lone, nl), ww=cid(np.arange(nc), 0), wS=-T[:, 0], wm=cm[:, 0], layer=lay, off=off.ravel(), up=np.repeat(up, nl, 0), core=np.repeat(col, nl))

    def distance(self, most=1e3):
        if not np.isin(self.kind, (WALL, HEATED)).any():
            return np.full(self.n, most)
        y = np.maximum(np.asarray(self.field(self.at), float), 0.05 * np.maximum(self.wide, 1) * self.h / 2 ** self.deep)
        return np.where(self.layer >= 0, self.off, y)

    def draw(self, ax, side="down", scale=1e3, order=(0, 1), metal="0.55", cube="#dfe9f5", layer="#ffd9a8", line=0.25):
        """The mesh itself where it meets a side of the box: cubes, wall layers over them, and metal."""
        from matplotlib.collections import PolyCollection
        k = SIDES.index(side)
        axis, f, ij = k // 2, self.h / 2 ** self.deep, [d for d in range(3) if d != k // 2]
        ij = [ij[o] for o in order]
        z = self.base[:, axis] == 0 if k % 2 == 0 else self.base[:, axis] + self.wide == (self.base[:, axis] + self.wide).max()
        c = np.flatnonzero(z & (self.wide > 0))
        lo, w = self.lo[ij] + self.base[c][:, ij] * f, self.wide[c] * f
        at = np.stack([lo + w[:, None] * np.array(o) for o in ((0, 0), (1, 0), (1, 1), (0, 1))], 1)
        ax.add_collection(PolyCollection(at * scale, facecolor=cube, edgecolor="k", linewidth=line))
        a, b = at.min((0, 1)), at.max((0, 1))
        ax.set_facecolor(cube)                                                        # what joined cells leave undrawn
        if self.layers:
            q = self.seen[0] == k
            P, Q = self.seen[1][q][..., ij], self.seen[2][q][..., ij]
            ax.add_collection(PolyCollection((np.stack([P[:, :-1], Q[:, :-1], Q[:, 1:], P[:, 1:]], 2) * scale).reshape(-1, 4, 2), facecolor=layer, edgecolor="k", linewidth=line))
            X = np.stack([P[:, 0], Q[:, 0]], 1)                                       # metal from the wall's own pieces outward
            back = X + (X - np.stack([P[:, -1], Q[:, -1]], 1)) / max(self.depth, 1e-300) * 12 * f
            ax.add_collection(PolyCollection(np.concatenate([X, back[:, ::-1]], 1) * scale, facecolor=metal, edgecolor=metal, linewidth=line))
        ax.set_xlim(a[0] * scale, b[0] * scale), ax.set_ylim(a[1] * scale, b[1] * scale), ax.set_aspect("equal")

    def show(self, ax, v, axis=2, at=None, lines=False, scale=1e3, flip=False, **kw):
        """The cells met by the plane ``axis`` = ``at`` (the box's low side unless said), coloured by ``v``; ``flip`` mirrors the picture
        in the second direction. Cut cells are drawn as whole cubes."""
        f, (i, j) = self.h / 2 ** self.deep, [d for d in range(3) if d != axis]
        z = 0.5 if at is None else (at - self.lo[axis]) / f
        q = np.flatnonzero((self.base[:, axis] <= z) & (z < self.base[:, axis] + self.wide))
        lo, w = self.base[q][:, [i, j]], self.wide[q]
        pic = np.full(tuple((lo + w[:, None]).max(0)), np.nan)
        for c, (a, b), n in zip(q, lo, w):
            pic[a:a + n, b:b + n] = v[c]
        X, Y = ((self.lo[d] + np.arange(n + 1) * f) * scale for d, n in ((i, pic.shape[0]), (j, pic.shape[1])))
        s = -1 if flip else 1
        h = ax.pcolormesh(X, s * Y, pic.T, rasterized=True, **kw)
        if lines:
            from matplotlib.collections import PatchCollection
            from matplotlib.patches import Rectangle
            box = lambda a, b, n: Rectangle((X[a], min(s * Y[b], s * Y[b + n])), n * f * scale, n * f * scale)
            ax.add_collection(PatchCollection([box(a, b, n) for (a, b), n in zip(lo, w)], facecolor="none", edgecolor="k", linewidth=0.2, alpha=0.6))
        return h


def want(m, V, share=0.1, drop=0.25, border=1, most=1_000_000):
    """Where a ``Cut`` mesh should be finer, for ``Cut(..., spots=)``: cells one level smaller where the flow changes most from cell to cell,
    one larger where it changes little (under ``drop`` of the least that splits). ``V``: what to watch, cells x fields, each change against its size
    (``watch`` for gas). ``share`` of the cells that still can split each time, and ``border`` cells round them, so a front stays inside; fewer
    if the mesh would pass ``most`` cells."""
    q = m.kind == INNER
    a, b = m.a[q], m.b[q]
    cube = m.layer < 0
    use = cube[a] & cube[b]                                                          # change across wall layers is the layers' own business
    a, b = a[use], b[use]
    jump, e = np.abs(np.reshape(V, (m.n, -1))[b] - np.reshape(V, (m.n, -1))[a]).max(1), np.zeros(m.n)
    np.maximum.at(e, a, jump), np.maximum.at(e, b, jump)
    can = cube & (m.level < m.deep)
    order, e = np.sort(e[can])[::-1], np.where(cube, e, 0)
    for _ in range(12):
        cut = max(order[min(int(share * len(order)), len(order) - 1)], 0.02) if len(order) else np.inf
        new = np.where(can & (e > cut), m.level + 1, np.where((e < drop * cut) & (m.level > 0), m.level - 1, m.level))
        hot = np.where(e > cut, new, 0)
        for _ in range(border):
            H = hot.copy()
            np.maximum.at(H, a, hot[b]), np.maximum.at(H, b, hot[a])
            hot = H
        new = np.maximum(new, hot)
        if (8.0 ** (new - m.level))[cube].sum() + (~cube).sum() <= most:
            break
        share /= 2
    return m.at[cube], (m.h / 2.0 ** new)[cube]


def watch(W, g=1.4):
    """What ``want`` watches in a gas: pressure and density by ratio, and Mach number."""
    return np.stack([np.log(W[:, 4]), np.log(W[:, 0]), np.linalg.norm(W[:, 1:4], axis=1) / np.sqrt(g * W[:, 4] / W[:, 0])], 1)


def carry(m, V, new):
    """Cell values ``V`` of the mesh ``m`` on the mesh ``new``: along each cell's slopes, no further than its neighbours' values, and the mean of what joined."""
    from scipy.spatial import cKDTree
    V = np.reshape(np.asarray(V, float), (m.n, -1))
    _, i = cKDTree(m.at).query(new.at, workers=2)
    cell, ok = np.repeat(np.arange(m.n), np.diff(m.start)), m.link[:, 1] >= 0
    lo, hi = V.copy(), V.copy()
    np.minimum.at(lo, cell[ok], V[m.link[ok, 1]]), np.maximum.at(hi, cell[ok], V[m.link[ok, 1]])
    out = np.stack([np.clip(V[i, k] + (m.slope(V[:, k])[i] * (new.at - m.at[i])).sum(1), lo[i, k], hi[i, k]) for k in range(V.shape[1])], 1)
    _, j = cKDTree(new.at).query(m.at, workers=2)
    big = np.bincount(j, new.V[j] > 1.5 * m.V, new.n) > 1                            # several old cells in one
    vol = np.maximum(np.bincount(j, m.V, new.n), 1e-300)
    for k in range(V.shape[1]):
        out[:, k] = np.where(big, np.bincount(j, m.V * V[:, k], new.n) / vol, out[:, k])
    return out


def adapt(out, build, m, W, K=None, times=3, steps=4000, last=None, cfl=0.6, share=0.1, border=1, most=1_000_000, g=1.4, **par):
    """A steady gas flow on a ``Cut`` mesh that follows it: run ``steps``, move the cells to where the flow changes most, carry the answer
    over, ``times`` over (with ``share``, ``border`` and ``most`` as ``want`` takes them), then ``last`` steps. ``build(spots)`` makes the mesh, as ``lambda spots: Cut(..., spots=spots)``. The smallest cube
    stays the walls' own (``deep``). Gives the last mesh and its save."""
    for i in range(times + 1):
        write(out, m, W, K, steady=1, g=g, **par)
        n = steps if i < times else last or steps
        run(out, n, n, cfl)
        s = Saved(out, m)
        if i == times:
            return m, s
        new = build(want(m, watch(s.W, g), share, border=border, most=most))
        W, K, m = carry(m, s.W, new), np.exp(carry(m, np.log(np.maximum(s.K, 1e-30)), new)), new


def potential(m, into, out):
    """Flow without friction or compression from the edge faces ``into`` to ``out`` (masks): the potential, 1 to 0, and each cell's velocity."""
    from scipy import sparse as sp
    from scipy.sparse import linalg
    q = np.flatnonzero(m.kind == INNER)
    a, b = m.a[q], m.b[q]
    c = m.area / np.maximum((m.d * m.normal).sum(1), 0.3 * np.linalg.norm(m.d, axis=1))
    ends = np.flatnonzero(into | out)
    D = np.bincount(a, c[q], m.n) + np.bincount(b, c[q], m.n) + np.bincount(m.a[ends], c[ends], m.n)
    A = sp.csr_matrix((np.r_[-c[q], -c[q]], (np.r_[a, b], np.r_[b, a])), (m.n, m.n)) + sp.diags(D)
    with np.errstate(all="ignore"):
        phi, _ = linalg.cg(A, np.bincount(m.a[into], c[into], m.n), M=sp.diags(1 / D), rtol=1e-7, maxiter=20000)
    F = np.zeros(len(m.a))
    F[q], F[ends] = c[q] * (phi[a] - phi[b]), c[ends] * (phi[m.a[ends]] - into[ends])
    arm = m.mid[q] - m.at[a] - m.d[q]
    arm = np.where(m.turned[q, None], arm @ m.spin, arm)
    v = np.stack([np.bincount(m.a, F * (m.mid - m.at[m.a])[:, i], m.n) - np.bincount(b, F[q] * arm[:, i], m.n) for i in range(3)], 1)
    return phi, v / m.V[:, None]


def start(m, P, T, g=1.2, R=8.314462618 / 25, supersonic=True, bands=200):
    """A smooth start for gas run from chambers at ``P`` [MPa] and ``T`` [1000 K] through any passage to its open sides: Laplace's equation finds
    the way through, how it speeds up tells each cell its share of the passage's area, and that its Mach number, pressure and temperature.
    The throat is where the way is narrowest; past it the flow is ``supersonic`` or falls back. Gives ``W`` for ``write``."""
    from .fitted import _mach
    phi, v = potential(m, m.kind == CHAMBER, m.kind == OPEN)
    sp = np.linalg.norm(v, axis=1)
    o = np.argsort(-phi)                                                             # bands across the way through, each the same share of the gas
    band = np.empty(m.n, int)
    band[o] = np.minimum(np.cumsum(m.V[o]) / m.V.sum() * bands, bands - 1).astype(int)
    vol = np.maximum(np.bincount(band, m.V, bands), 1e-300)
    mean = np.bincount(band, m.V * sp, bands) / vol
    at = int(np.argmax(mean))
    way = np.bincount(band, m.V * phi, bands) / vol
    M = _mach(np.clip(mean[at] / np.maximum(sp, 1e-9 * mean[at]), 1, 1e3), g, (phi < way[at]) & supersonic)
    f = 1 + (g - 1) / 2 * M * M
    p, t = P * f ** (-g / (g - 1)), T / f
    return np.c_[p / (R * t), (M * np.sqrt(g * R * t) / np.maximum(sp, 1e-300))[:, None] * v, p]


def gas(wall, mm=1e-3):
    """The gas round a FluidForm solid (or list of them), as ``Cut`` wants it: metres in, metres of clear gas out, the model's own axes."""
    from .shape import field
    f = field(wall)
    return lambda P: mm * np.asarray(f(P / mm), float)


def _morton(I):
    I, out = I.astype(np.uint64), np.zeros(len(I), np.uint64)
    for b in range(21):
        for d in range(3):
            out |= ((I[:, d] >> np.uint64(b)) & np.uint64(1)) << np.uint64(3 * b + d)
    return out


def linked(m):
    """The cells' faces and neighbours for the solvers, a neighbour beyond a turned side marked with which way it turns."""
    f, b = m.link.T
    return np.stack([f, np.where(b < 0, 0xffffffff, b + (m.far > 0) * 0x80000000 + (m.far < 0) * 0x40000000)], 1)


def write(out, m, W, K=None, Tw=None, **par):
    """``W``: density, velocity x, y, z and pressure of every cell; the rest as ``streamwise.mesh.write``, with ``fix_w`` besides.
    ``Tw`` may be an array: the temperature [1000 K] of each of the mesh's edge faces, 0 where the walls' common one holds."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for f in out.glob("out_*.bin"):
        f.unlink()
    own = np.zeros(len(m.a), "<f4")
    if Tw is not None and np.ndim(Tw):
        own[:m.edges], Tw = Tw, float(np.max(Tw))
    p = BASE | dict(fix_w=0.0) | par | ({} if Tw is None else dict(Tw=Tw))
    save = lambda n, a, t="<f4": np.ascontiguousarray(a).astype(t).tofile(out / n)
    pad = lambda a: np.c_[a, np.zeros(len(a))]
    save("cell.bin", np.stack([1 / m.V, m.distance()], 1)), save("start.bin", m.start, "<u4")
    save("link.bin", linked(m), "<u4"), save("share.bin", pad(m.share))
    save("pair.bin", np.stack([m.a, np.where(m.kind == INNER, m.b, m.a), m.kind, own.view("<u4") + m.level_with + 2 * m.turned], 1), "<u4")
    save("up.bin", pad(m.up))
    save("face.bin", np.c_[m.normal, m.area]), save("reach.bin", np.c_[m.d, m.s]), save("side.bin", pad(m.t))
    W = np.asarray(W, float) * np.ones((m.n, 5))
    K = np.ones((m.n, 2)) * ([p["k_far"], p["w_far"]] if K is None else np.asarray(K, float))
    r, v, q = W[:, 0], W[:, 1:4], W[:, 4]
    save("u.bin", np.c_[r, r[:, None] * v, q / (p["g"] - 1) + 0.5 * r * (v * v).sum(1), r[:, None] * K, 0 * r])
    save("e.bin", (v[m.a] * m.normal).sum(1))
    p |= dict(cells=m.n, faces=len(m.a), links=len(m.link), edges=m.edges, turn_x=m.axis[0], turn_y=m.axis[1], turn_z=m.axis[2], turn_a=m.turn)
    (out / "case.txt").write_text("".join(f"{k} {float(v)!r}\n" for k, v in p.items()))
    return p


def run(out, end, save, cfl=0.6):
    """March to ``end``, saving every ``save``: ms, or steps when the case is ``steady``."""
    r = subprocess.run([str(C.build()), str(out), str(end), str(save), str(cfl)], capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(r.stderr.strip()[-400:])
    return r.stdout.strip()


class Saved:
    """A save: ``W`` (density, velocity, pressure), ``K`` (k, omega), ``M`` the mean of W since the last save, and at the mesh's edges ``F``
    (mass, momentum without pressure, energy, out of the gas) and ``push`` the pressure there."""

    def __init__(self, out, m, which=-1):
        out = Path(out)
        self.m, self.par = m, {k: float(v) for k, v in (ln.split() for ln in (out / "case.txt").read_text().splitlines())}
        f = sorted(out.glob("out_*.bin"))[which]
        self.t = int(f.stem[4:]) * 1e-6
        self.own = np.fromfile(out / "pair.bin", "<u4").reshape(-1, 4)[:m.edges, 3].copy().view("<f4").astype(float)
        a = np.fromfile(f, "<f4").astype(float)
        c, e = a[:16 * m.n].reshape(2, -1, 8), a[16 * m.n:].reshape(-1, 8)
        self.W, self.K, self.M, self.F, self.push = c[0, :, :5], c[0, :, 5:7], c[1, :, :5], e[:, :5], e[:, 5]

    @property
    def T(self):
        return self.W[:, 4] / (self.W[:, 0] * self.par["R"])

    @property
    def mach(self):
        return np.linalg.norm(self.W[:, 1:4], axis=1) / np.sqrt(self.par["g"] * self.W[:, 4] / self.W[:, 0])


def walls(s, W=None):
    """What each wall face bears, as the solver sees it: place, outward area vector [m2], pressure [Pa], friction [Pa], heat [W/m2], y+."""
    m, q = s.m, s.par
    f = np.flatnonzero((m.kind == WALL) | (m.kind == SLIP))
    c, n, w = m.a[f], m.normal[f], (s.W if W is None else W)[m.a[f]]
    Tw = np.where(s.own[f] != 0, s.own[f], q["Tw"])
    r, v, p = w[:, 0], w[:, 1:4], w[:, 4]
    un = (v * n).sum(1)
    V = s.W if W is None else W
    turn = np.einsum("nij,nj,ni->n", m.slopes(V[:, 1:4])[c], m.d[f], n)
    hit = np.clip(un + turn, np.minimum(un, 0), np.maximum(un, 0))                    # as the solver's `step`
    out = dict(face=f, cell=c, at=m.mid[f], n=n * m.area[f, None], rough=m.kind[f] == WALL,
               p=1e6 * np.maximum(p + r * np.sqrt(q["g"] * p / r) * hit, 0.2 * p))
    if q["viscous"]:
        y, T = np.maximum((m.d[f] * n).sum(1), 1e-9), p / (r * q["R"])
        visc = lambda T: q["As"] * T ** 1.5 / (T + q["Ts"])
        along = v - un[:, None] * n
        sp = np.linalg.norm(along, axis=1) + 1e-9
        mu, a, b, yp = visc(T), 1.0, 1.0, 0 * T
        if q["turb"]:
            mu, d = visc(Tw), T / Tw
            d = np.where(np.abs(d - 1) < 1e-2, 1.01, d)
            per = y * r * d * np.log(d) / (d - 1) / mu
            ut = np.sqrt(sp / per)
            for _ in range(8):
                ut = np.sqrt(ut * sp / uplus(np.maximum(ut * per, 1e-3)))
            uk = 0.5477 * np.sqrt(s.K[c, 0])
            yp = np.maximum(np.where(uk * per > 11, np.maximum(ut, uk), ut) * per, 1e-3)
            a, b = np.maximum(yp / uplus(yp), 1), np.maximum(q["Pr"] * yp / tplus(yp, q["Pr"]), 1)
        rub = 1e6 * (mu * a / y)[:, None] * along * out["rough"][:, None]             # km/s, kg/m3 and MPa ms: pressure units are 1e6 Pa
        out |= dict(drag=rub, shear=np.linalg.norm(rub, axis=1), yplus=yp * out["rough"],
                    heat=1e9 * q["g"] * q["R"] / (q["g"] - 1) * mu / q["Pr"] * b * (T - Tw) / y * out["rough"] * (Tw > 0))
    return out


def force(s, pa=0.0, on=None):
    """Pressure and friction on the walls [N], along x, y and z, less an outside pressure ``pa`` [Pa]; ``on(at)`` picks the faces."""
    b = walls(s)
    q = slice(None) if on is None else on(b["at"])
    F = ((b["p"] - pa)[:, None] * b["n"])[q].sum(0)
    return F + (b["drag"] * np.linalg.norm(b["n"], axis=1)[:, None])[q].sum(0) if "drag" in b else F
