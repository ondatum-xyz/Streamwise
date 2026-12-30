"""Moving walls and a spinning mesh against exact answers and tables: python -m tests.moving NAME"""
import json, sys, tempfile
import numpy as np
from streamwise import liquid as L, mesh3 as G

RHO, W, S, O, IN = 1000.0, G.WALL, G.SLIP, G.OPEN, G.STREAM


def solve(m, mu, U, turb=False, rounds=3000, tol=1e-5, ease=0.9, **kw):
    f = L.Fluid.constant(RHO, mu, 0.6, 4000.0, 290, 20)
    with tempfile.TemporaryDirectory() as d:
        L.write(d, m, f, T_in=300, U=U, turb=turb, **kw)
        said = L.run(d, rounds, tol, ease)
        return L.Saved(d, m, f), said


def ring(nr, nt, nz, r1, r2, b, z, sides, grade=0.0, swirl=None):
    """One of ``z`` equal sectors of a ring: i outward, j round, k up."""
    a = 2 * np.pi / z
    def place(i, j, k):
        x = i / nr
        r = r1 + (r2 - r1) * (0.5 + 0.5 * np.tanh(grade * (2 * x - 1)) / np.tanh(grade) if grade else x)
        t = a * j / nt + (swirl(r) if swirl else 0)
        return r * np.cos(t), r * np.sin(t), b * k / nz
    return G.Bricks(nr, nt, nz, place, sides, loop=(False, True, False), turn=((0, 0, 1), a))


def polar(m, v, P=None):
    P = m.at if P is None else P
    r = np.hypot(P[:, 0], P[:, 1])
    return r, (v[:, 0] * P[:, 0] + v[:, 1] * P[:, 1]) / r, (v[:, 1] * P[:, 0] - v[:, 0] * P[:, 1]) / r


def torque(m, s, on):
    b = L.walls(s)
    q = np.isin(b["face"], np.flatnonzero(on))
    F = b["n"] * b["p"][:, None] + b["drag"] * np.linalg.norm(b["n"], axis=1)[:, None]
    return np.cross(b["at"], F)[q, 2].sum()


def lid():
    """Ghia, Ghia & Shin 1982, Re 1000."""
    n, out = 96, {}
    x = lambda i: 0.5 + 0.5 * np.tanh(1.6 * (2 * i / n - 1)) / np.tanh(1.6)
    m = G.Bricks(n, n, 1, lambda i, j, k: (x(i), x(j), 0.05 * k), dict(west=W, east=W, south=W, north=W, down=S, up=S))
    d = np.zeros((m.edges, 3)); d[m.normal[:m.edges, 1] > 0.5, 0] = 1.0
    s, said = solve(m, 1.0, 1.0, drift=d, rounds=2500)
    X, u, v = m.at[:, 0].reshape(n, n), s.v[:, 0].reshape(n, n), s.v[:, 1].reshape(n, n)
    c = X[:, 0]
    um, vm = [np.interp(0.5, c, u[:, j]) for j in range(n)], [np.interp(0.5, c, v[i]) for i in range(n)]
    gy, gu = [.0547, .0625, .0703, .1016, .1719, .2813, .4531, .5, .6172, .7344, .8516, .9531, .9609, .9688, .9766], [-.18109, -.20196, -.22220, -.29730, -.38289, -.27805, -.10648, -.06080, .05702, .18719, .33304, .46604, .51117, .57492, .65928]
    e = np.interp(gy, c, um) - gu
    return dict(least_u=min(um), table=-.38289, most_v=max(vm), table_v=.37095, least_v=min(vm), table_least_v=-.51550, worst=float(abs(e).max()), said=said)


def couette(spun):
    """Liquid between two cylinders, the inner one turning; ``spun``: seen from it."""
    r1, r2, b, w, mu, z = 0.01, 0.02, 0.002, 5.0, 0.1, 8
    m = ring(40, 12, 1, r1, r2, b, z, dict(west=W, east=W, down=S, up=S))
    n = m.normal[:m.edges]; r, un, _ = polar(m, n, m.mid[:m.edges]); inner, outer = un < -0.5, un > 0.5
    if spun: s, said = solve(m, mu, w * r1, rounds=800, spin=(0, 0, w), still=outer)
    else: s, said = solve(m, mu, w * r1, rounds=800, drift=np.cross([0, 0, w], m.mid[:m.edges]) * inner[:, None])
    B = w * r1 ** 2 * r2 ** 2 / (r2 ** 2 - r1 ** 2); A = -w * r1 ** 2 / (r2 ** 2 - r1 ** 2)
    r, _, vt = polar(m, s.v)
    T = 4 * np.pi * mu * b * B / z
    P = lambda r: RHO * (A * A * r * r / 2 + 2 * A * B * np.log(r) - B * B / (2 * r * r))
    o = np.argsort(r)
    return dict(speed_error=float(abs(vt - (A * r + B / r)).max() / (w * r1)), torque=torque(m, s, inner) / T, other=torque(m, s, outer) / T,
                rise=(s.p[o[-12:]].mean() - s.p[o[:12]].mean()) / (P(r[o[-1]]) - P(r[o[0]])), said=said)


def still():
    """Liquid that does not turn, flowing out through a spinning mesh with no walls: it must stay unturned."""
    r1, r2, b, w, U = 0.01, 0.02, 0.002, 1000.0, 2.0
    m = ring(40, 12, 1, r1, r2, b, 8, dict(west=IN, east=O, down=S, up=S), swirl=lambda r: 60 * (r - r1))
    own = np.where(m.kind[:m.edges] == IN, U, 0)
    s, said = solve(m, 1e-3, U, own=own, rounds=800, spin=(0, 0, w))
    r, vr, vt = polar(m, s.v)
    o = np.argsort(r)
    return dict(turning=float(abs(vt).max() / U), out=float(abs(vr * r / (U * r1) - 1).max()), rise=float((s.p[o[-12:]].mean() - s.p[o[:12]].mean()) / (RHO / 2 * U ** 2 * r1 ** 2 * (r[o[0]] ** -2 - r[o[-1]] ** -2))), said=said)


NAMES = dict(lid=lid, couette=lambda: couette(False), couette_spun=lambda: couette(True), still=still)
if __name__ == "__main__":
    r = NAMES[sys.argv[1]]()
    print(sys.argv[1], json.dumps({k: v if isinstance(v, str) else round(float(v), 5) for k, v in r.items()}))
