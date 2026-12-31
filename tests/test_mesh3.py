"""The three-dimensional solver and its two meshes, against answers known exactly and against the two-dimensional solver."""
import numpy as np
import pytest

from streamwise import fitted as F, mesh as G2, mesh3 as G
from tests.test_benchmarks import sod
from tests.test_flow import cone_pressure, pytestmark  # noqa: F401
from tests.test_nozzle import contour

pytestmark = [pytestmark, pytest.mark.filterwarnings("ignore:.*encountered in matmul")]
SHUT, STREAM = dict.fromkeys(G.SIDES, G.SLIP), dict.fromkeys(G.SIDES, G.STREAM)
R, D = 0.287, np.array([0.8, 0.48, 0.36]) / np.linalg.norm([0.8, 0.48, 0.36])
GAS = dict(Pc=2e6, Tc=3000.0, W=25.0, gamma=1.2, Pa=0.0)


def ball(P):
    return np.linalg.norm(P - [0.01, 0.02, 0.03], axis=1) - 0.3


def tube(P):
    return 0.3 - np.linalg.norm(P - (P @ D)[:, None] * D, axis=1)


def test_cut_shape():
    """Every cell closes, straight-line fields have their own slope in every cell, and volume and area go as the cube size squared."""
    err = []
    for deep in (2, 3):
        m = G.Cut(ball, [-1] * 3, [1] * 3, 0.2, deep, sides=SHUT)
        assert m.gap().max() < 1e-12 and np.abs(m.slope(m.at @ [3.0, -2, 5]) - [3, -2, 5]).max() < 1e-9
        assert m.V.min() > 0.39 * (0.2 / 2 ** deep) ** 3 and not (m.thin or m.specks or m.dropped)
        w = m.kind == G.WALL
        err.append([m.V.sum() / (8 - 4 / 3 * np.pi * 0.027) - 1, m.area[w].sum() / (0.36 * np.pi) - 1])
    err = np.abs(err)
    print("volume and area errors", err)
    assert (err[1] < 0.3 * err[0]).all() and err[1, 0] < 1e-4


def test_near():
    """Wall cells of four sizes on one shape: all closed, straight-line fields exact, a flat wall exact, and a ball's volume between those of its sizes."""
    tilt = np.array([0.3, 0.8, 0.52]) / np.linalg.norm([0.3, 0.8, 0.52])
    flat, grow = lambda P: (P - 0.013) @ tilt, lambda P: 0.03 + 0.4 * np.abs(P[:, 0])
    whole, m = (G.Cut(flat, [-1] * 3, [1] * 3, 0.25, 3, near=q) for q in (None, grow))
    on = m.kind[:m.edges] == G.WALL
    assert m.n < 0.6 * whole.n and len(np.unique(m.level[m.a[:m.edges][on]])) == 4
    assert m.gap().max() < 1e-12 and np.abs(m.slope(m.at @ [3.0, -2, 5]) - [3, -2, 5]).max() < 1e-9
    assert m.V.sum() == pytest.approx(whole.V.sum(), rel=1e-12) and np.abs(m.normal[:m.edges][on] + tilt).max() < 1e-9
    ball, V = lambda P: 1 - np.linalg.norm(P, axis=1), []
    for q in (lambda P: np.full(len(P), 9.0), lambda P: np.where(P[:, 0] > 0.1, 0.03, 9.0), lambda P: 0.03 + 0.3 * np.maximum(-P[:, 0], 0), None):
        m = G.Cut(ball, [-1.25] * 3, [1.25] * 3, 0.25, 3, near=q)                      # the second jumps from the largest to the smallest
        assert m.gap().max() < 1e-12 and m.V.min() > 0
        V.append(m.V.sum() / (4 * np.pi / 3))
    assert V[0] < V[1] < V[2] < V[3] < 1 and V[3] > 0.999
    with pytest.raises(ValueError, match="layers or near"):
        G.Cut(ball, [-1.25] * 3, [1.25] * 3, 0.25, 2, near=grow, layers=dict(y1=1e-3))


def test_cut_guards():
    """An overstated distance is refused; a plate thinner than the cubes is counted; a sealed pocket of gas is left out."""
    with pytest.raises(ValueError, match="overstated"):
        G.Cut(lambda P: 3 * ball(P), [-1] * 3, [1] * 3, 0.2, 2)
    assert G.Cut(lambda P: np.abs(P[:, 0] - 0.025) - 0.01, [-1] * 3, [1] * 3, 0.2, 2, sides=SHUT).thin > 100
    shell = lambda P: np.abs(np.linalg.norm(P, axis=1) - 0.5) - 0.1
    m = G.Cut(shell, [-1] * 3, [1] * 3, 0.2, 2, sides=STREAM)
    assert m.dropped > 0 and np.linalg.norm(m.at, axis=1).min() > 0.55


def test_still_and_stream(tmp_path):
    """Gas at rest round a sphere stays at rest; a stream along a tilted flat wall that cuts every cube it meets stays uniform."""
    m = G.Cut(ball, [-1] * 3, [1] * 3, 0.2, 2, sides=SHUT)
    G.write(tmp_path, m, [1.16, 0, 0, 0, 0.1])
    G.run(tmp_path, 0.5, 0.5)
    s = G.Saved(tmp_path, m)
    assert np.abs(s.W[:, 1:4]).max() < 1e-5 and np.abs(s.W[:, 4] / 0.1 - 1).max() < 1e-5
    e, u = np.cross(D, [0, 0, 1.0]) / np.linalg.norm(np.cross(D, [0, 0, 1.0])), 0.9 * D
    m = G.Cut(lambda P: 0.31 - P @ e, [-1] * 3, [1] * 3, 0.2, 2, sides=STREAM)
    G.write(tmp_path, m, [1.0, *u, 0.1], fix_r=1, fix_u=u[0], fix_v=u[1], fix_w=u[2], fix_p=0.1)
    G.run(tmp_path, 1, 1)
    s = G.Saved(tmp_path, m)
    assert np.abs(s.W[:, 1:4] - u).max() < 1e-5 and np.abs(s.W[:, 4] / 0.1 - 1).max() < 1e-5


def test_sod(tmp_path):
    """A shock tube tilted against all three axes of its cubes."""
    m = G.Cut(tube, [-1] * 3, [1] * 3, 0.2, 3, sides=SHUT)
    x = m.at @ D
    G.write(tmp_path, m, np.where(x[:, None] < 0, [1, 0, 0, 0, 1.0], [0.125, 0, 0, 0, 0.1]))
    G.run(tmp_path, 0.2, 0.2, 0.4)
    w, q, on = G.Saved(tmp_path, m).W, np.abs(x) < 0.6, (x > 0.05) & (x < 0.12)
    exact, p = sod(x[q] + 0.5, 0.2)
    err, flat = np.average(np.abs(w[q, 0] - exact), weights=m.V[q]), np.average(w[on, 4], weights=m.V[on]) / p - 1
    print(f"tilted Sod: density error {err:.4f}, plateau {flat:+.2%}")
    assert err < 0.018 and abs(flat) < 0.005


def test_order(tmp_path):
    """A vortex carried once round a looped, wavy box: the error falls as the square of the cell size."""
    def vortex(P):
        dx, dy = P[:, 0] - 5, P[:, 1] - 5
        r2, b = dx * dx + dy * dy, 5.0
        e, T = b / (2 * np.pi) * np.exp(0.5 * (1 - r2)), 1 - 0.4 * b * b / (8 * 1.4 * np.pi ** 2) * np.exp(1 - r2)
        return np.c_[T ** 2.5, 1 - dy * e, 1 + dx * e, 0.5 + 0 * dx, T ** 3.5]
    err = []
    for n in (32, 64):
        a, w = 1.2 / n, 2 * np.pi
        place = lambda i, j, k: (i * 10 / n + a * np.sin(w * (j / n * 3 + k / 8)), j * 10 / n + a * np.sin(w * (i / n * 3 + k / 8)), k * 10 / n + a * np.sin(w * (i + j) / n * 3))
        m = G.Bricks(n, n, 8, place, SHUT, loop=(True,) * 3)
        assert m.gap().max() < 1e-12
        W = vortex(m.at)
        G.write(tmp_path, m, W)
        G.run(tmp_path, 10, 10, 0.5)
        err.append(np.average(np.abs(G.Saved(tmp_path, m).W[:, 0] - W[:, 0]), weights=m.V))
    print("vortex: density errors", err, "order", np.log2(err[0] / err[1]))
    assert np.log2(err[0] / err[1]) > 1.8


@pytest.mark.parametrize("cone", [False, True])
def test_shock(tmp_path, cone):
    """Mach 2.5 on a 15 degree wedge and cone cut out of cubes: the wall pressure."""
    p, r, t = 0.1, 0.1 / (R * 0.3), np.radians(15)
    u, h = 2.5 * np.sqrt(1.4 * p / r), 0.075 if cone else 0.025
    f = (lambda P: np.hypot(P[:, 1], P[:, 2]) * np.cos(t) - (P[:, 0] - 0.2) * np.sin(t)) if cone else (lambda P: P[:, 2] * np.cos(t) - (P[:, 0] - 0.2) * np.sin(t))
    m = G.Cut(f, [0, 0, 0], [1.2, 0.9 if cone else 0.05, 0.9], h, 2 if cone else 1,
              sides=dict(west=G.STREAM, east=G.OPEN, south=G.SLIP, north=G.OPEN if cone else G.SLIP, down=G.SLIP, up=G.OPEN))
    G.write(tmp_path, m, [r, u, 0, 0, p], steady=1, fix_r=r, fix_u=u, fix_p=p)
    G.run(tmp_path, 4000, 4000)
    b = G.walls(G.Saved(tmp_path, m))
    on = (b["at"][:, 0] > 0.5) & (b["at"][:, 0] < 1) & (b["n"][:, 0] > 0)
    at, exact = np.average(b["p"][on], weights=np.linalg.norm(b["n"][on], axis=1)) / 1e5, cone_pressure(2.5, t) if cone else 2.4675
    print(f"cone={cone}: {m.n} cells, wall {at:.4f}, exact {exact:.4f} ({at / exact - 1:+.2%})")
    assert at == pytest.approx(exact, rel=0.005 if cone else 0.002)


def test_sphere(tmp_path):
    """A blunt body at Mach 2.5: the nose pressure climbs to Rayleigh's as the shock layer gets more cells, and nothing favours y over z."""
    p, r = 0.1, 0.1 / (R * 0.3)
    u, got = 2.5 * np.sqrt(1.4 * p / r), []
    for deep in (2, 3):
        fine = 0.05 / 2 ** deep
        m = G.Cut(lambda P: np.linalg.norm(P, axis=1) - 0.1, [-0.2, 0, 0], [0.2, 0.3, 0.3], 0.05, deep, wall=G.SLIP,
                  sides=dict(west=G.STREAM, east=G.OPEN, south=G.SLIP, north=G.STREAM, down=G.SLIP, up=G.STREAM),
                  size=lambda P: np.where((P[:, 0] < 0.06) & (np.linalg.norm(P - [0.02, 0, 0], axis=1) < 0.19), fine, 0.05))
        G.write(tmp_path, m, [r, u, 0, 0, p], steady=1, fix_r=r, fix_u=u, fix_p=p)
        G.run(tmp_path, 6000, 6000, 0.5)
        s = G.Saved(tmp_path, m)
        b, f = G.walls(s), G.force(s, 1e5)
        got.append(b["p"][np.linalg.norm(b["at"] + [0.1, 0, 0], axis=1) < 0.012].mean() / 1e5)
        assert f[1] == pytest.approx(f[2], rel=5e-3)
    print("nose pressure over the stream's", got, "Rayleigh 8.526")
    assert got[0] < got[1] < 8.55 and got[1] == pytest.approx(8.526, rel=0.09)


def test_nozzle_against_2d(tmp_path):
    """Friction, turbulence, the wall law and heat: a 6 degree slice of a nozzle with wall layers at y+ 1, against the axisymmetric solver
    on the same cells."""
    full, q, rec = F.setup(*contour(), across=12, deep=0, **GAS)
    ni, jw, n = rec["ni"], rec["jw"], 80000
    q |= dict(hush=0.0)
    m2 = G2.Mesh(ni, jw, full.place, dict(west=G2.CHAMBER, east=G2.OPEN, south=G2.SLIP, north=G2.WALL), rows=range(jw - rec["layers"], jw), deep=0)
    W, K = F.start(m2, q, rec, True)
    G2.write(tmp_path / "2", m2, W, K, steady=1, **q)
    G2.run(tmp_path / "2", n, n)
    s2 = G2.Saved(tmp_path / "2", m2)
    b2 = G2.walls(s2)

    def place(i, j, k):
        x, r = full.place(i, j)
        a = np.radians(3) * (k - 1)
        return x, r * np.cos(a), r * np.sin(a)
    m = G.Bricks(ni, jw, 2, place, dict(west=G.CHAMBER, east=G.OPEN, south=G.SLIP, north=G.WALL, down=G.SLIP, up=G.SLIP))
    look = np.zeros((ni, jw), int)
    look[m2.i0, m2.j0] = np.arange(m2.n)
    c = np.repeat(look.ravel(), 2)
    out = m.at[:, 1:] / np.linalg.norm(m.at[:, 1:], axis=1)[:, None]
    G.write(tmp_path / "3", m, np.c_[W[c, :2], W[c, 2, None] * out, W[c, 3]], K[c], steady=1, **q)
    G.run(tmp_path / "3", n, n)
    s = G.Saved(tmp_path / "3", m)
    b, e = G.walls(s), m.kind[:m.edges] == G.OPEN
    flow = 60 * (s.F[e, 0] * m.area[:m.edges][e]).sum() / (2 * np.pi * (s2.F[:, 0] * m2.area)[m2.kind == G2.OPEN].sum()) - 1
    on = np.flatnonzero(b["rough"])
    on = on[np.argsort(b["at"][on, 0], kind="stable")]
    off = {k: np.median(np.abs(b[k][on].reshape(-1, 2).mean(1) / b2[k][b2["rough"]] - 1)) for k in ("p", "shear", "heat", "yplus")}
    print(f"3D slice against 2D: flow {flow:+.2%}, typical differences", {k: f"{v:.2%}" for k, v in off.items()})
    assert abs(flow) < 1e-3 and off["p"] < 1e-3 and off["shear"] < 5e-3 and off["heat"] < 5e-3


def test_cut_nozzle(tmp_path):
    """A quarter of a nozzle cut out of cubes from its distance field alone: mass flow and thrust of the fitted mesh (0.4054 kg/s, 991.6 N)."""
    x, r = contour()
    X, Y = np.r_[x[0] - 0.05, x, x[-1] + 0.05], np.r_[r[0], r, r[-1] + 0.05 * np.tan(np.radians(15))]

    def wall(P):                                                                      # a FluidForm-like field: mm, axis on y, negative in metal
        q, d = np.c_[P[:, 1], np.hypot(P[:, 0], P[:, 2])] * 1e-3, np.inf
        for i in range(len(X) - 1):
            a, e = np.array([X[i], Y[i]]), np.array([X[i + 1] - X[i], Y[i + 1] - Y[i]])
            d = np.minimum(d, np.linalg.norm(q - a - np.clip((q - a) @ e / (e @ e), 0, 1)[:, None] * e, axis=1))
        return 1e3 * np.where(q[:, 1] > np.interp(q[:, 0], X, Y), -d, d)
    h = (x[-1] - x[0]) / 20
    k = int(np.ceil(0.0262 / h))
    m = G.Cut(G.gas(wall), [0, x[0], 0], [k * h, x[0] + 20 * h, k * h], h, 2, wall=G.SLIP, sides=SHUT | dict(south=G.CHAMBER, north=G.OPEN),
              size=lambda P: np.where(np.abs(P[:, 1]) < 0.01, h / 2, h))
    g, Rg = 1.2, 8.314462618 / 25
    y = m.at[:, 1]
    M = F._mach((np.interp(y, x, r) / 0.01) ** 2, g, y > 0)
    f = 1 + 0.1 * M * M
    p, T = 2 * f ** -6, 3 / f
    G.write(tmp_path, m, np.c_[p / (Rg * T), 0 * p, M * np.sqrt(g * Rg * T), 0 * p, p], steady=1, g=g, R=Rg, fix_r=2 / (Rg * 3), fix_p=2.0, pa=1e-3)
    G.run(tmp_path, 8000, 8000)
    s = G.Saved(tmp_path, m)
    e, i, A = m.kind[:m.edges] == G.OPEN, m.kind[:m.edges] == G.CHAMBER, 4 * m.area[:m.edges]
    flow, back, push = 1e3 * (s.F[e, 0] * A[e]).sum(), -1e3 * (s.F[i, 0] * A[i]).sum(), 1e6 * ((s.F[e, 2] + s.push[e]) * A[e]).sum()
    print(f"cut nozzle, {m.n} cells: {flow:.4f} kg/s out, {back:.4f} in, thrust {push:.1f} N")
    assert flow == pytest.approx(0.4054, rel=0.006) and back == pytest.approx(flow, rel=2e-3) and push == pytest.approx(991.6, rel=0.006)


def _turned(whole, kinds):
    n, ang = (48, 2 * np.pi) if whole else (8, np.pi / 3)

    def place(i, j, k):
        r, a = 0.01 + 0.01 * j / 16, ang * k / n
        return 0.03 * i / 12 + 0 * r, r * np.cos(a), r * np.sin(a)
    return G.Bricks(12, 16, n, place, kinds, loop=(False, False, True), turn=None if whole else ((1, 0, 0), ang))


def test_turned(tmp_path):
    """A sixth of a ring whose two sides are joined by a turn, against the whole ring: swirling gas crossing the join, and a lobed liquid flow."""
    from streamwise import liquid as L
    gas, wet = [], []
    fluid = L.Fluid.constant(1000.0, 1e-3, 0.6, 4180.0)
    for whole in (True, False):
        m = _turned(whole, dict(west=G.SLIP, east=G.SLIP, south=G.SLIP, north=G.SLIP, down=0, up=0))
        assert m.gap().max() < 1e-12
        r, t, w = np.hypot(m.at[:, 1], m.at[:, 2]), np.arctan2(m.at[:, 2], m.at[:, 1]), 20.0
        p = 0.1 * np.exp(w * w * r * r / (2 * R * 0.3)) * (1 + 0.02 * np.cos(6 * t) * np.sin(np.pi * (r - 0.01) / 0.01))
        G.write(tmp_path / f"g{whole}", m, np.c_[p / (R * 0.3), 0 * r, -w * m.at[:, 2], w * m.at[:, 1], p], viscous=1, turb=0, As=1e-3)
        G.run(tmp_path / f"g{whole}", 0.05, 0.05)
        gas.append((m, G.Saved(tmp_path / f"g{whole}", m).W, p))
        m = _turned(whole, dict(west=G.STREAM, east=G.OPEN, south=G.WALL, north=G.WALL, down=0, up=0))
        t = np.arctan2(m.mid[:m.edges, 2], m.mid[:m.edges, 1])
        L.write(tmp_path / f"l{whole}", m, fluid, T_in=300, own=np.where(m.kind[:m.edges] == G.STREAM, 0.1 * (1 + 0.5 * np.cos(6 * t + 0.7)), 0), U=0.1, turb=False)
        L.run(tmp_path / f"l{whole}", 1500, 1e-5)
        wet.append((m, L.Saved(tmp_path / f"l{whole}", m, fluid)))
    from scipy.spatial import cKDTree
    d, i = cKDTree(gas[0][0].at).query(gas[1][0].at)
    assert d.max() < 1e-9
    off, moved = np.abs(gas[0][1][i, 4] - gas[1][1][:, 4]).max(), np.abs(gas[0][1][:, 4] - gas[0][2]).max()
    a, b = wet[0][1], wet[1][1]
    dv, across = np.abs(a.v[i] - b.v).max() / np.abs(a.v).max(), np.abs(b.v[:, 1:]).max() / np.abs(a.v).max()
    print(f"turned slice against the ring: gas pressure {off / 0.1:.2e} (it moved {moved / 0.1:.2e}); liquid speed {dv:.1e} (sideways {across:.1e})")
    assert off < 0.06 * moved and dv < 3e-4 < across


def test_adapt(tmp_path):
    """A blunt body's shock found by the mesh itself: the pressure at the nose and the drag of a mesh with twice the cells; and moving
    cells away from the wall leaves the wall layers' own answer alone."""
    p, r = 0.1, 0.1 / (R * 0.3)
    u, got = 2.5 * np.sqrt(1.4 * p / r), []
    sides = dict(west=G.STREAM, east=G.OPEN, south=G.SLIP, north=G.STREAM, down=G.SLIP, up=G.STREAM)
    box = lambda **k: G.Cut(lambda P: np.linalg.norm(P, axis=1) - 0.1, [-0.2, 0, 0], [0.2, 0.3, 0.3], 0.05, 3, sides=sides, **k)
    fix = dict(cfl=0.5, fix_r=r, fix_u=u, fix_p=p)
    for most, times in ((200_000, 5), (40_000, 4)):
        m, s = G.adapt(tmp_path, lambda q: box(wall=G.SLIP, spots=q), box(wall=G.SLIP), [r, u, 0, 0, p], times=times, steps=1500, last=5000, most=most, share=0.4 if most > 1e5 else 0.1, **fix)
        b = G.walls(s)
        got.append((m.n, b["p"][np.linalg.norm(b["at"] + [0.1, 0, 0], axis=1) < 0.012].mean() / 1e5, G.force(s, 1e5)[0]))
    print("cells, nose pressure, drag:", got)
    assert got[1][0] < 0.5 * got[0][0] and got[1][1] == pytest.approx(got[0][1], rel=5e-3) and got[1][2] == pytest.approx(got[0][2], rel=0.015)
    a = box(layers=dict(y1=4e-4))
    b = box(layers=dict(y1=4e-4), spots=([[-0.16, 0.05, 0.05]], [0.05 / 8]))
    f = lambda m: np.c_[m.at @ [3.0, -2, 5], np.where(m.layer >= 0, m.off, 0)]
    V = G.carry(a, f(a), b)
    w = b.layer >= 0
    assert b.n > a.n and np.abs(V - f(b))[w].max() < 1e-9 and np.abs(V - f(b))[:, 0].max() < 0.05


def test_smooth_start():
    """Laplace's equation finds a nozzle's throat and its one-dimensional flow without being told the shape."""
    ar = lambda x: 0.01 * (1 + 8 * (x / 0.1) ** 2) ** 0.5
    m = G.Cut(lambda P: 0.55 * (ar(P[:, 0]) - np.hypot(P[:, 1], P[:, 2])), [-0.08, 0, 0], [0.08, 0.04, 0.04], 0.004, 1, wall=G.SLIP,
              sides=dict(west=G.CHAMBER, east=G.OPEN))
    W, x = G.start(m, 2.0, 3.0), m.at[:, 0]
    M = np.linalg.norm(W[:, 1:4], axis=1) / np.sqrt(1.2 * W[:, 4] / W[:, 0])
    exact = 2 * (1 + 0.1 * F._mach((ar(x) / 0.01) ** 2, 1.2, x > 0) ** 2) ** -6
    q = np.abs(x) > 0.02
    print("smooth start: typical pressure error", np.median(np.abs(W[q, 4] / exact[q] - 1)), "sonic at", np.average(x[np.abs(M - 1) < 0.08]))
    assert np.median(np.abs(W[q, 4] / exact[q] - 1)) < 0.01 and abs(np.average(x[np.abs(M - 1) < 0.08])) < 0.004 and (W[x > 0.02, 1] > 0).all()


def test_sharp():
    """A square bar standing askew in the cubes: ``sharp`` wins back a third of what bevelled edges lose, and the cells still close."""
    a, b = np.radians(29), np.radians(17)
    R = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]]) @ np.array([[1, 0, 0], [0, np.cos(b), -np.sin(b)], [0, np.sin(b), np.cos(b)]])
    half = np.array([0.31, 0.23, 0.27])
    bar = lambda P: (half - np.abs(P @ R)).min(1)
    err = []
    for sharp in (0, 4):
        m = G.Cut(bar, [-0.6] * 3, [0.6] * 3, 0.1, deep=0, inside=[0, 0, 0], sharp=sharp)
        assert m.gap().max() < 1e-9
        err.append(abs(m.V.sum() / (8 * half.prod()) - 1))
    assert err[1] < 0.7 * err[0]
    with pytest.raises(ValueError):
        G.Cut(bar, [-0.6] * 3, [0.6] * 3, 0.1, deep=0, inside=[0, 0, 0], sharp=4, layers=dict(y1=1e-3))
