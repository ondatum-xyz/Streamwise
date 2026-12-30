"""An OpenFOAM case's own cells, whole or split between processors, for the solvers of ``streamwise.mesh3`` and ``streamwise.liquid``; and its fields."""
import re
from pathlib import Path

import numpy as np

from . import mesh3 as G


def _body(f):
    """A file's contents after its header, and whether they are binary."""
    raw = Path(f).read_bytes()
    a = raw.index(b"FoamFile")
    b = raw.index(b"}", a) + 1
    if b"binary" in raw[a:b] and not re.search(rb"label=32;\s*scalar=64", raw[a:b]):
        raise ValueError(f"{f}: only 32-bit labels and 64-bit numbers are read")
    return raw[b:], b"binary" in raw[a:b]


def _list(raw, binary, at, t, wide=1):
    """The list that starts at or after ``at``: its numbers, and where it ends."""
    m = re.compile(rb"(\d+)\s*\(").search(raw, at)
    n = int(m[1])
    if binary:
        size = n * wide * np.dtype(t).itemsize
        return np.frombuffer(raw[m.end():m.end() + size], t), m.end() + size + 1
    # an ascii list of vectors has brackets of its own
    end = re.compile(rb"\)\s*\)" if wide > 1 else rb"\)").search(raw, m.end()).end() if n else m.end() + 1
    return np.array(raw[m.end():end].replace(b"(", b" ").replace(b")", b" ").split(), t), end


def _faces(f):
    """Faces as the start of each one's points in one long list, and that list."""
    raw, binary = _body(f)
    if binary:
        start, at = _list(raw, True, 0, "<i4")
        return start, _list(raw, True, at, "<i4")[0]
    loops = [np.array(q.split(), int) for q in re.findall(rb"\d+\(([\d\s]+)\)", raw)]
    return np.r_[0, np.cumsum([len(q) for q in loops])], np.concatenate(loops)


def _patches(f):
    raw = re.sub(rb"//.*", b"", _body(f)[0]).decode()
    out = []
    for name, body in re.findall(r"([\w.:]+)\s*\{([^{}]*)\}", raw):
        of = dict(re.findall(r"(\w+)\s+([^;]+);", body))
        out.append((name, of["type"].strip(), int(of["startFace"]), int(of["nFaces"])))
    return out


class Foam(G.Mesh):
    """``kinds``: patch name (or a pattern for it) to the kind of its faces, WALL unless said. ``patch`` names every edge face's patch
    (a number into ``names``), and ``parts`` how many cells came from each processor, in the fields' order. Lengths stay in metres."""

    def __init__(self, case, kinds=None, region="constant/polyMesh"):
        case = Path(case)
        self.dirs = sorted(case.glob("processor[0-9]*"), key=lambda p: int(p.name[9:])) or [case]
        a, b, name, start, points, loops, join = [], [], [], [], [], [], {}
        cells = at_p = at_f = at_l = 0
        self.names, self.parts = [], []
        for d in self.dirs:
            d = d / region
            own, nb = (_list(*_body(d / n), 0, "<i4")[0] for n in ("owner", "neighbour"))
            P = _list(*_body(d / "points"), 0, "<f8", 3)[0].reshape(-1, 3)
            s, q = _faces(d / "faces")
            tag, other = np.full(len(own), -1), np.full(len(own), -1)
            other[:len(nb)] = nb + cells
            for p, kind, i, n in _patches(d / "boundary"):
                to = re.match(r"procBoundary(\d+)to(\d+)$", p)
                if to:
                    join[int(to[1]), int(to[2])] = np.arange(i, i + n) + at_f
                    tag[i:i + n] = -2
                    continue
                if p not in self.names:
                    self.names.append(p)
                tag[i:i + n] = self.names.index(p)
            a.append(own + cells), b.append(other), name.append(tag), points.append(P), loops.append(q + at_p), start.append(s[:-1] + at_l)
            n = int(max(own.max(), nb.max() if len(nb) else 0)) + 1
            self.parts.append(n)
            cells, at_p, at_f, at_l = cells + n, at_p + len(P), at_f + len(own), at_l + len(q)
        a, b, name, P, q = (np.concatenate(v) for v in (a, b, name, points, loops))
        start = np.r_[np.concatenate(start), len(q)]
        keep = np.ones(len(a), bool)
        for (i, j), f in join.items():                                                   # a face two processors share, listed by both in one order
            if i < j:
                b[f] = a[join[j, i]]
                keep[join[j, i]] = False
        # each face as triangles round the mean of its points
        n = np.diff(start)
        face, last = np.repeat(np.arange(len(n)), n), np.zeros(len(q), bool)
        last[start[1:] - 1] = True
        nxt = np.arange(len(q)) + 1
        nxt[last] = start[:-1]
        over = lambda v: np.stack([np.bincount(face, v[:, i], len(n)) for i in range(3)], 1)
        c = over(P[q]) / n[:, None]
        A, B = P[q], P[q[nxt]]
        s, g = 0.5 * np.cross(B - A, c[face] - A), (A + B + c[face]) / 3
        S = over(s)
        unit = S / np.maximum(np.linalg.norm(S, axis=1), 1e-300)[:, None]
        w = np.maximum((s * unit[face]).sum(1), 0)
        mid = over(w[:, None] * g) / np.maximum(np.bincount(face, w, len(n)), 1e-300)[:, None]
        # a cell's volume and middle, from cones to the mean of its faces' middles
        inn = b >= 0
        a, b, S, mid, name = a[keep], b[keep], S[keep], mid[keep], name[keep]
        inn = b >= 0
        cell, sign, f = np.r_[a, b[inn]], np.r_[np.ones(len(a)), -np.ones(inn.sum())], np.r_[np.arange(len(a)), np.flatnonzero(inn)]
        total = lambda v: np.bincount(cell, v, cells)
        near = np.stack([total(mid[f, i]) for i in range(3)], 1) / total(np.ones(len(f)))[:, None]
        cone = sign * ((mid[f] - near[cell]) * S[f]).sum(1) / 3
        V = total(cone)
        if V.min() <= 0:
            raise ValueError(f"{(V <= 0).sum()} cells are turned inside out")
        place = 0.75 * mid[f] + 0.25 * near[cell]
        at = np.stack([total(cone * place[:, i]) for i in range(3)], 1) / V[:, None]
        kind = np.where(inn, G.INNER, G.WALL)
        for want, k in (kinds or {}).items():
            on = [i for i, p in enumerate(self.names) if re.fullmatch(want, p)]
            if not on:
                raise ValueError(f"no patch called {want}: there are {', '.join(self.names)}")
            kind[np.isin(name, on)] = k
        o = np.argsort(kind == G.INNER, kind="stable")
        self.patch = name[o][:int((kind != G.INNER).sum())]
        wall = np.isin(kind, (G.WALL, G.HEATED))
        full = np.zeros(len(n), bool)
        full[np.flatnonzero(keep)[wall]] = True
        t = full[face]
        self.skin = np.stack([A[t], B[t], c[face][t]], 1)
        self._finish(a, b, kind, S, mid, V, at)

    def on(self, name):
        """The edge faces of patches called ``name`` (or a pattern)."""
        return np.isin(self.patch, [i for i, p in enumerate(self.names) if re.fullmatch(name, p)])

    def distance(self, most=1e3):
        if not len(self.skin):
            return np.full(self.n, most)
        from scipy.spatial import cKDTree
        _, q = cKDTree(self.skin.mean(1)).query(self.at, k=min(12, len(self.skin)), workers=2)
        q, best = q.reshape(self.n, -1), np.full(self.n, np.inf)
        for i in range(q.shape[1]):
            best = np.minimum(best, G._off(self.at, self.skin[q[:, i]]))
        return best

    def field(self, time, name):
        """A saved field's cell values, in this mesh's order of cells."""
        out = []
        for d, n in zip(self.dirs, self.parts):
            raw, binary = _body(d / str(time) / name)
            i = raw.index(b"internalField")
            head = raw[i:i + 80]
            wide = 3 if b"vector" in head else 1
            if re.match(rb"internalField\s+uniform", head):
                v = np.array(re.search(rb"uniform\s+\(?([^;)]+)", head)[1].split(), float)
                out.append(np.broadcast_to(v, (n, len(v))))
            else:
                out.append(_list(raw, binary, i, "<f8", wide)[0].reshape(n, wide))
        return np.concatenate(out).squeeze()
