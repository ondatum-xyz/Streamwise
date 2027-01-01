"""Liquids followed in time (``liquid.march``): against an exact flow, a published one, and themselves."""
import numpy as np
import pytest

from streamwise import liquid as L, mesh3 as G
from tests.classics import grid, turns
from tests.test_flow import pytestmark  # noqa: F401

pytestmark = [pytestmark, pytest.mark.filterwarnings("ignore:.*encountered in matmul")]


def vortices(out, n, steps, **kw):
    """Rows of vortices (Taylor & Green) that a stream carries across half of a looped box as they die away: how far the speeds end from the exact ones, over the
    vortices' own speed."""
    X, nu, rho, T = 2e-3 * np.pi, 2e-5, 1000.0, np.pi                                          # T in ms, at 1 m/s
    k, w = 2 * np.pi / X, L.Fluid.constant(rho, rho * nu, 0.6, 4180.0)
    m = G.Bricks(n, n, 1, lambda i, j, l: (i * X / n, j * X / n, l * X / n), dict(west=0, east=0, south=0, north=0, down=G.SLIP, up=G.SLIP), loop=(True, True, False))
    x, y = m.at[:, 0], m.at[:, 1]

    def exact(t):
        q, a, b = np.exp(-2 * nu * k * k * t) * np.sinc(1 / n) ** 2, k * (x - t), k * (y - 0.5 * t)
        return np.c_[1 + q * np.sin(a) * np.cos(b), 0.5 - q * np.cos(a) * np.sin(b), 0 * x]
    L.write(out, m, w, T_in=300, U=1, turb=False, W=np.c_[exact(0), rho / 4 * (np.cos(2 * k * x) + np.cos(2 * k * y)), 0 * x + 300])
    L.march(out, T, T, dt=T / steps, **kw)
    return float(np.sqrt(((L.Saved(out, m, w).v - exact(T * 1e-3)) ** 2).sum(1).mean()))


@pytest.mark.parametrize("keen", [0, 1])
def test_vortices(tmp_path, keen):
    """Half the step and half the cells leave a quarter of the error or so: second order in both."""
    e = [vortices(tmp_path / str(n), n, 2 * n, keen=keen) for n in (16, 32, 64)]
    print("errors", e)
    assert e[1] < e[0] / 3 and e[2] < e[1] / 3 and e[2] < (0.002 if keen else 0.006)


def duct():
    m = G.Bricks(20, 6, 6, lambda i, j, k: (i * 1e-4, j * 1e-4, k * 1e-4), dict(west=G.STREAM, east=G.OPEN, south=G.WALL, north=G.WALL, down=G.WALL, up=G.WALL))
    k = m.kind[:m.edges]
    return m, L.Fluid.constant(1000.0, 1e-3, 0.6, 4180.0), np.where(k == G.STREAM, 0.1, 0) + np.where(k == G.WALL, 310.0, 0)


def test_carry(tmp_path):
    """Stopped half way and carried on, a flow goes where it does in one go; and the means of its saves average to the mean of the whole."""
    m, w, own = duct()
    got = []
    for ends in ((8,), (4, 8)):
        L.write(tmp_path, m, w, T_in=300, own=own, U=0.1, turb=False, W=[0.1, 0, 0, 0, 300])
        for i, end in enumerate(ends):
            L.march(tmp_path, end, 2, dt=0.25, carry=i > 0)
        got.append([L.Saved(tmp_path, m, w), L.Saved(tmp_path, m, w, which=slice(None), mean=True)])
    (a, b), (c, d) = got
    assert a.t == c.t == 8
    for x, y in ((a.v, c.v), (a.p, c.p), (a.h, c.h), (b.carried, d.carried), (b.heat, d.heat)):
        assert np.abs(x - y).max() < 2e-5 * np.ptp(x)
    one = [L.Saved(tmp_path, m, w, which=i, mean=True) for i in range(4)]
    assert np.allclose(d.v, np.mean([s.v for s in one], 0), atol=1e-9) and (d.v2 >= (d.v ** 2).sum(1) * (1 - 1e-5)).all()


def test_comes_to_rest(tmp_path):
    """A flow that does hold steady, followed in time, ends where the steady solve does: speeds, pressure and heat."""
    m, w, own = duct()
    L.write(tmp_path / "a", m, w, T_in=300, own=own, U=0.1, turb=False)
    L.run(tmp_path / "a", 1000, 1e-6)
    L.write(tmp_path / "b", m, w, T_in=300, own=own, U=0.1, turb=False, W=[0.1, 0, 0, 0, 300])
    L.march(tmp_path / "b", 400, 100, dt=2)
    a, b, e = L.Saved(tmp_path / "a", m, w), L.Saved(tmp_path / "b", m, w), L.Saved(tmp_path / "b", m, w, mean=True)
    o = m.kind[:m.edges] == G.OPEN
    for s in (b, e):
        print(np.abs(s.v - a.v).max() / 0.1, np.ptp(s.p) / np.ptp(a.p) - 1, s.through(o)[3] - a.through(o)[3])
        assert np.abs(s.v - a.v).max() < 1e-3 * 0.1 and np.ptp(s.p) == pytest.approx(np.ptp(a.p), rel=1e-3) and s.through(o)[3] == pytest.approx(a.through(o)[3], abs=0.01)
    with pytest.raises(ValueError, match="no means"):
        L.Saved(tmp_path / "a", m, w, mean=True)


def test_round_bar(tmp_path):
    """A round bar across a stream at Reynolds number 100 sheds vortices to a beat: 0.165 of speed over diameter, drag 1.33 to 1.35, side push up to 0.33 (published).
    The outer edge is square and 30 diameters off; the speed is 1 m/s and the bar 1 mm, so time in ms counts diameters gone by."""
    D, rho, n = 1e-3, 1000.0, 80
    r = D * grid([(0.5, 0.02), (3, 0.12), (30, 3)], 1, 0.08)

    def place(i, j, k):
        a, q = 2 * np.pi * j / n, np.interp(i, np.arange(len(r)), r)
        c, s, t = np.cos(a), np.sin(a), (q - r[0]) / (r[-1] - r[0])
        q = q * (1 - t + t / np.maximum(abs(c), abs(s)))
        return q * c, q * s, 0.05 * D * k
    far = lambda M: np.where(M[:, 0] < -0.9999 * r[-1], G.STREAM, np.where(M[:, 0] > 0.9999 * r[-1], G.OPEN, G.SLIP))
    m = G.Bricks(len(r) - 1, n, 1, place, dict(west=G.WALL, east=far, down=G.SLIP, up=G.SLIP), loop=(False, True, False))
    k, x, w = m.kind[:m.edges], m.at, L.Fluid.constant(rho, 1e-2, 0.6, 4180.0)
    W = np.c_[np.ones(m.n), 0.1 * np.exp(-((x[:, 0] - 2 * D) ** 2 + x[:, 1] ** 2) / D ** 2), 0 * x[:, 0], 0 * x[:, 0], 0 * x[:, 0] + 300]     # a nudge to one side
    L.write(tmp_path, m, w, T_in=300, own=np.where(k == G.STREAM, -m.normal[:m.edges, 0], 0), U=1, turb=False, W=W)
    L.march(tmp_path, 90, 0.25, dt=0.05, rounds=3)
    t, F = [], []
    for i in range(200, 360):
        s = L.Saved(tmp_path, m, w, i)
        b = L.walls(s)
        t.append(s.t), F.append((b["p"][:, None] * b["n"] + b["drag"] * np.linalg.norm(b["n"], axis=1)[:, None]).sum(0)[:2] / (0.5 * rho * 0.05 * D * D))
    t, F = np.array(t), np.array(F)
    z = turns(t, F[:, 1] - F[:, 1].mean())[0::2]
    beat, drag, push = (len(z) - 1) / (z[-1] - z[0]), F[(t >= z[0]) & (t <= z[-1]), 0].mean(), np.abs(F[:, 1]).max()
    print(f"{m.n} cells: beats {beat:.4f} (0.165), drag {drag:.3f} (1.33 to 1.35), side push {push:.3f} (0.33)")
    assert beat == pytest.approx(0.165, rel=0.03) and drag == pytest.approx(1.34, rel=0.03) and push == pytest.approx(0.33, rel=0.12)
