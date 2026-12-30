"""The polygon solver: wall layers, split cells and the smooth start, against answers known exactly."""
import numpy as np
import pytest

from streamwise import mesh as G
from tests.test_benchmarks import sod, van_driest
from tests.test_flow import cone_pressure, pytestmark  # noqa: F401

BOX = dict(west=G.SLIP, east=G.SLIP, south=G.SLIP, north=G.SLIP)


def spotted(m, seed=1):
    """``m`` with blobs of it split at random, the rest merged as far as it may be."""
    r = np.random.default_rng(seed)
    D = np.full((m.nr * m.f, m.nx * m.f), -m.coarse)
    for _ in range(6):
        j, i, w = r.integers(D.shape[0]), r.integers(D.shape[1]), r.integers(3, 12)
        D[max(j - w, 0):j + w, max(i - w, 0):i + w] = r.integers(1, m.deep + 1)
    return m.refined(D)


def wavy(i, j):
    x = 0.01 * np.asarray(i, float)
    return x, (0.2 + 0.05 * np.sin(12 * x)) * np.asarray(j, float) / 20


@pytest.mark.parametrize("axisym, coarse", [(True, 0), (False, 0), (True, 2), (False, 2)])
def test_shape(axisym, coarse):
    """Every cell closes, volumes add up, slopes of straight-line fields come out right, however the mesh is split."""
    m = spotted(G.Mesh(50, 20, wavy, BOX, rows=(18, 19), axisym=axisym, deep=2, coarse=coarse))
    close = np.zeros((m.n, 2))
    np.add.at(close, m.a, m.area[:, None] * m.normal)
    q = m.kind == G.INNER
    np.add.at(close, m.b[q], -m.area[q, None] * m.normal[q])
    close[:, 1] -= m.S * axisym
    assert np.abs(close).max() < 1e-12
    x = np.linspace(0, 0.5, 200001)
    r = 0.2 + 0.05 * np.sin(12 * x)
    assert m.V.sum() == pytest.approx(np.trapezoid(r * r / 2 if axisym else r, x), rel=1e-3)
    assert len(np.unique(m.level)) == 3 + coarse and not m.folded().any()
    lin = 3 * m.at[:, 0] - 2 * m.at[:, 1]
    cell = np.repeat(np.arange(m.n), np.diff(m.start))
    ok = m.link[:, 1] >= 0
    g = np.zeros((m.n, 2))
    np.add.at(g, cell[ok], m.share[ok] * (lin[m.link[ok, 1]] - lin[cell[ok]])[:, None])
    print("cells", m.n, "slope error, median and worst", np.median(np.abs(g - [3, -2])), np.abs(g - [3, -2]).max())
    assert np.median(np.abs(g - [3, -2])) < 0.02


@pytest.mark.parametrize("coarse", [0, 2])
def test_still(tmp_path, coarse):
    """Gas at rest on a split, wavy, axisymmetric mesh stays at rest."""
    m = spotted(G.Mesh(50, 20, wavy, BOX, rows=(18, 19), deep=2, coarse=coarse))
    G.write(tmp_path, m, [0.1 / (0.287 * 0.3), 0, 0, 0.1])
    G.run(tmp_path, 0.3, 0.3)
    s = G.Saved(tmp_path, m)
    assert np.hypot(s.W[:, 1], s.W[:, 2]).max() < 1e-4 and np.abs(s.W[:, 3] / 0.1 - 1).max() < 3e-4


def test_carry():
    """Moved to a finer mesh and back, a smooth field keeps its shape; constants stay exact."""
    m = G.Mesh(50, 20, wavy, BOX, deep=2)
    n = spotted(m)
    F = np.stack([np.sin(9 * m.at[:, 0]) + m.at[:, 1], np.ones(m.n)], 1)
    H = m.carry(n, F)
    assert np.abs(H[:, 1] - 1).max() < 1e-12
    assert np.abs(H[:, 0] - np.sin(9 * n.at[:, 0]) - n.at[:, 1]).max() < 0.02
    assert np.abs(n.carry(m, H) - F).max() < 0.01


@pytest.mark.parametrize("split", [False, True])
def test_sod(tmp_path, split):
    m = G.Mesh(200, 4, lambda i, j: (np.asarray(i) / 200, np.asarray(j) / 200), BOX, axisym=False, deep=1)
    if split:
        D = np.zeros_like(m.level)
        D[:, 240:360] = 1
        m = m.refined(D)
    x = m.at[:, 0]
    G.write(tmp_path, m, np.where(x[:, None] < 0.5, [1.0, 0, 0, 1.0], [0.125, 0, 0, 0.1]))
    G.run(tmp_path, 0.2, 0.2, 0.4)
    w = G.Saved(tmp_path, m).W
    exact, p = sod(x, 0.2)
    err = (np.abs(w[:, 0] - exact) * m.V).sum() / m.V.sum()
    print(f"Sod, split={split}: density error {err:.4f}, plateau {w[(x > 0.55) & (x < 0.62), 3].mean() / p - 1:+.3%}")
    assert err < 0.005 and w[(x > 0.55) & (x < 0.62), 3].mean() == pytest.approx(p, rel=2e-3)


def ramp(n, half, axisym, deep):
    """Flat to x = 0.2, then a slope of ``half`` degrees; for a cone the flat is the axis."""
    def place(i, j):
        x = 1.2 * np.asarray(i, float) / n
        lo = np.maximum(x - 0.2, 0) * np.tan(np.radians(half))
        return x, lo + (0.9 - lo) * np.asarray(j, float) / (0.75 * n)
    return G.Mesh(n, int(0.75 * n), place, dict(west=G.STREAM, east=G.OPEN, south=G.SLIP, north=G.OPEN), axisym=axisym, deep=deep)


@pytest.mark.parametrize("cone", [False, True])
def test_refined_shock(tmp_path, cone):
    """Mach 2.5 on a 15 degree wedge and cone, coarse, then split where the flow asks: the shock gets thin, for a fraction of the cells
    a fine mesh takes, and the wall pressure stays right."""
    p, r = 0.1, 0.1 / (0.287 * 0.3)
    u = 2.5 * np.sqrt(1.4 * p / r)
    exact = cone_pressure(2.5, np.radians(15.0)) if cone else 2.468
    m = ramp(80, 15.0, cone, 2)
    W, seen = np.ones((m.n, 4)) * [r, u, 0, p], []
    for turn in range(4):
        G.write(tmp_path, m, W, steady=1, fix_r=r, fix_u=u, fix_p=p)
        G.run(tmp_path, 3000, 3000)
        s = G.Saved(tmp_path, m)
        b = G.walls(s)
        on = (b["x"] > 0.5) & (b["x"] < 1.0) & (np.abs(b["n"][:, 0]) > 0)
        at = b["p"][on].mean() / 1e5
        # the shock's width at x = 0.9: how far the pressure takes to climb the middle of its jump
        i = np.argmin(np.abs(m.place(np.arange(m.nx * m.f) / m.f, 0)[0] - 0.9))
        c = m.own[:, i]
        y, q = m.at[c, 1], s.W[c, 3] / p
        top = q[y < y[np.argmax(q < 1.05 * 1)]].max() if (q < 1.05).any() else q.max()
        k = np.argmin(np.diff(q) / np.maximum(np.diff(y), 1e-9))
        wide = (q.max() - 1) / np.abs(np.diff(q) / np.maximum(np.diff(y), 1e-9)).max()
        seen.append((m.n, at, wide))
        if turn < 3:
            n = m.refined(G.want(m, s.W, share=0.12))
            W, m = m.carry(n, s.W), n
    print(f"cone={cone}, exact {exact:.4f}:", *(f"{n} cells {a:.4f} ({a / exact - 1:+.2%}) shock {1e3 * w:.1f} mm;" for n, a, w in seen))
    assert seen[-1][1] == pytest.approx(exact, rel=0.01)
    assert seen[-1][2] < 0.4 * seen[0][2] and seen[-1][0] < 0.35 * 16 * seen[0][0]


def _plate(out, M, f, yp, grow=1.25, steps=40000):
    """NASA's flat plates, with wall layers whose first cell is at y+ ``yp``, each ``grow`` times the last."""
    p, T, R, Ts, L = 0.02, 0.3, 0.287, 0.1104, 1.6
    r = p / (R * T)
    u = M * np.sqrt(1.4 * R * T)
    mu = lambda t: (t * T) ** 1.5 / (t * T + Ts)
    As = r * u / 15e6 / mu(1.0)
    cf = van_driest(M, f, 1e4, mu)
    ut = u * np.sqrt(cf / 2 * f)                                                    # friction speed in the wall's own density
    y1 = 2 * yp * As * mu(f) * (f) / (r * ut)
    n = max(int(np.ceil(np.log(10e-3 * (grow - 1) / y1) / np.log(grow))) + 1, 3)
    y = np.r_[G.layers(y1, 0.03, round(2.75 / (grow - 1)), n)[:]]
    while y[-1] < 0.7:
        y = np.r_[y, y[-1] + 1.15 * (y[-1] - y[-2])]
    N = 100
    place = lambda i, j: (L * np.asarray(i, float) / N, np.interp(j, np.arange(len(y)), y))
    m = G.Mesh(N, len(y) - 1, place, dict(west=G.STREAM, east=G.OPEN, south=G.WALL, north=G.OPEN), rows=range(n), axisym=False)
    k = 1e-5 * u * u
    w = 1e-5 * r * u * u / (0.01 * r * u / 15e6)
    G.write(out, m, [r, u, 0, p], [k, w], viscous=1, turb=1, steady=1, As=As, Ts=Ts, Tw=f * T, fix_r=r, fix_u=u, fix_p=p, pa=p, Ta=T, k_in=k, w_in=w, k_far=k, w_far=w)
    G.run(out, steps, steps // 2, 0.8)
    return m, y, n, mu, N, L


@pytest.mark.parametrize("M,f,yp", [(2.0, 1.712, 1.0), (2.0, 1.712, 10.0), (2.0, 1.712, 40.0), (5.0, 1.09, 1.0), (5.0, 1.09, 10.0)])
def test_layers(tmp_path, M, f, yp):
    """NASA's flat plates with wall layers whose first cell is at y+ ``yp``: friction against Van Driest II."""
    m, y, n, mu, N, L = _plate(tmp_path, M, f, yp)
    off = []
    for which, at in ((-2, 1.3), (-1, 0.8), (-1, 1.3)):
        s = G.Saved(tmp_path, m, which)
        b = G.walls(s)
        q = np.argmin(np.abs(np.where(b["rough"], b["x"], 9) - at))
        c = m.own[:, int(at / L * N)]
        e = m.at[c, 1] < 0.025                                                      # the layer, short of the front edge's shock
        c = c[e]
        dy = np.diff(y)[:len(c)]
        ue, re = s.W[c[-1], 1], s.W[c[-1], 0]
        Rt = 15e6 * (s.W[c, 0] * s.W[c, 1] / (re * ue) * (1 - s.W[c, 1] / ue) * dy).sum()
        got, ref = b["shear"][q] / (0.5e6 * re * ue * ue), van_driest(M, f, Rt, mu)
        off.append(got / ref - 1)
        print(f"Layers, Mach {M:g}, wall {f:g} T, {n} layers, x {at}: friction {got:.5f}, Van Driest II {ref:.5f} ({got / ref - 1:+.1%}); Re_theta {Rt:.0f}, y+ {b['yplus'][q]:.1f}")
    assert abs(off[-1]) < (0.18 if 5 < yp < 30 else 0.08) and abs(off[1]) < 0.15 and abs(off[-1] - off[0]) < 0.01     # early on, the front edge still tells


@pytest.mark.parametrize("M,f", [(2.0, 1.4), (5.0, 1.09)])
def test_first_cell(tmp_path, M, f):
    """Friction must not hang on the wall's first cell: y+ 2 against 0.3 with slower growth. Straight lines for omega read 5 to 7 % low here."""
    got = []
    for yp, grow, steps in ((2.0, 1.25, 40000), (0.3, 1.12, 80000)):
        m, *_ = _plate(tmp_path / str(yp), M, f, yp, grow, steps)
        b = G.walls(G.Saved(tmp_path / str(yp), m))
        got.append(b["shear"][np.argmin(np.abs(np.where(b["rough"], b["x"], 9) - 1.3))])
    print(f"First cell, Mach {M:g}: friction at y+ 2 is {got[0] / got[1] - 1:+.1%} from that at 0.3")
    assert got[0] == pytest.approx(got[1], rel=0.03)


def test_start():
    """The smooth start's speed goes as one over the passage's area, and Laplace's equation joins two values by a straight line."""
    place = lambda i, j: (0.01 * np.asarray(i, float), (0.2 - 0.1 * np.exp(-((0.01 * np.asarray(i, float) - 0.5) / 0.15) ** 2)) * np.asarray(j, float) / 20)
    m = spotted(G.Mesh(100, 20, place, dict(west=G.CHAMBER, east=G.OPEN, south=G.SLIP, north=G.WALL), deep=1))
    phi, v = G.potential(m, m.kind == G.CHAMBER, m.kind == G.OPEN)
    at = lambda x: np.average(v[np.abs(m.at[:, 0] - x) < 0.006, 0], weights=m.V[np.abs(m.at[:, 0] - x) < 0.006])
    assert at(0.5) / at(0.02) == pytest.approx((0.2 / 0.1) ** 2, rel=0.03)
    x = m.at[:, 0]
    fix = (x < 0.01) | (x > 0.99)
    flat = G.Mesh(100, 5, lambda i, j: (np.asarray(i) / 100, np.asarray(j) / 100), BOX, axisym=False)
    x = flat.at[:, 0]
    assert np.abs(G.smooth(flat, (x < 0.01) | (x > 0.99), x) - x).max() < 1e-9
