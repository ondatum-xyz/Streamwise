"""Steady liquids in pipes against exact answers and measured laws."""
import numpy as np
import pytest

from streamwise import foam as F, liquid as L, mesh as G2, mesh3 as G
from tests.test_flow import pytestmark  # noqa: F401

pytestmark = [pytestmark, pytest.mark.filterwarnings("ignore:.*encountered in matmul")]
R, RHO, MU, CP = 1e-3, 1000.0, 1e-3, 4180.0


def pipe(out, Re, Pr, r, N, length, north=G.WALL, warm=0.0, **kw):
    """A wedge of pipe: friction factor and Nusselt number near its end, from the pressure and the heat it takes."""
    U, lam = Re * MU / RHO / (2 * R), MU * CP / Pr
    w = L.Fluid.constant(RHO, MU, lam, CP, 300, 60)

    def place(i, j, k):
        a, q = np.radians(4) * (k - 1), np.interp(j, np.arange(len(r)), r)
        return i * length / N, q * np.cos(a), q * np.sin(a)
    m = G.Bricks(N, len(r) - 1, 2, place, dict(west=G.STREAM, east=G.OPEN, south=G.SLIP, north=north, down=G.SLIP, up=G.SLIP))
    k = m.kind[:m.edges]
    way = 2 * (1 - (np.hypot(*m.mid[:m.edges, 1:].T) / R) ** 2) if not kw.get("turb", True) else 1.0
    L.write(out, m, w, T_in=300, own=np.where(k == G.STREAM, U * way, 0) + np.where(k == L.HEATED, warm, 0), U=U, Tw=320, size=2 * R, **kw)
    print(L.run(out, 2500))
    s = L.Saved(out, m, w)
    b, x, dx = L.walls(s), m.at[:, 0], 0.51 * length / N
    i, j = np.sort(x)[[int(0.55 * m.n), int(0.92 * m.n)]]
    p = [np.average(s.p[abs(x - z) < dx], weights=m.V[abs(x - z) < dx]) for z in (i, j)]
    c, z = abs(x - j) < dx, abs(b["at"][:, 0] - j) < dx
    Nu = (b["heat"][z] / (b["T"][z] - np.average(s.T[c], weights=(m.V * s.v[:, 0])[c]))).mean() * 2 * R / lam
    e = k == G.OPEN
    return (p[0] - p[1]) / (j - i) * 4 * R / (RHO * U * U), Nu, s.mass[e].sum() / -s.mass[k == G.STREAM].sum() - 1


def test_laminar(tmp_path):
    """Friction 64 / Re, and heat after 5 diameters as Graetz has it."""
    f, Nu, lost = pipe(tmp_path, 200, 7.0, np.linspace(0, R, 13), 60, 0.06, turb=False)
    print(f"f Re {f * 200:.2f} (64), Nu {Nu:.2f}, mass {lost:+.2%}")
    assert f * 200 == pytest.approx(64, rel=0.02) and 3.66 < Nu < 4.4 and abs(lost) < 2e-3


def test_snap(tmp_path):
    """Saves on the way, for averages, change nothing in the answer."""
    m = G.Bricks(20, 6, 6, lambda i, j, k: (i * 1e-4, j * 1e-4, k * 1e-4), dict(west=G.STREAM, east=G.OPEN, south=G.WALL, north=G.WALL, down=G.WALL, up=G.WALL))
    w, own = L.Fluid.constant(RHO, MU, 0.6, CP), np.where(m.kind[:m.edges] == G.STREAM, 0.1, 0)
    ends = []
    for more in ({}, dict(snap=40, snap_from=60)):
        L.write(tmp_path, m, w, T_in=300, own=own, U=0.1, turb=False)
        L.run(tmp_path, 200, 1e-12, inner=8, **more)
        names = sorted(int(f.stem[4:]) for f in tmp_path.glob("out_*.bin"))
        assert names == ([80, 120, 160, 200] if more else [200])
        ends.append(L.Saved(tmp_path, m, w).v)
    assert np.abs(ends[0] - ends[1]).max() < 1e-6 * np.abs(ends[0]).max()
    with pytest.raises(ValueError):
        L.run(tmp_path, 200, snap=50)


@pytest.mark.parametrize("Pr,ks,north", [(7.0, 0.0, G.WALL), (1.0, 0.0, L.HEATED), (7.0, 2e-5, G.WALL)])
def test_turbulent(tmp_path, Pr, ks, north):
    """Smooth pipes against Petukhov and Gnielinski, a rough one against Colebrook and Dipprey-Sabersky, on wall laws."""
    Re = 1e5 if ks else 2e4
    f = (0.79 * np.log(Re) - 1.64) ** -2
    for _ in range(30 if ks else 0):
        f = (-2 * np.log10(ks / (2 * R) / 3.7 + 2.51 / Re / np.sqrt(f))) ** -2
    g = np.sqrt(f / 8)
    Nu = g * g * (Re - 1000) * Pr / (1 + 12.7 * g * (Pr ** (2 / 3) - 1))
    if ks:
        Nu = g * g * Re * Pr / (1 + g * (5.19 * (ks * RHO * Re * MU / RHO / (2 * R) * g / MU) ** 0.2 * Pr ** 0.44 - 8.48))
    # the first cell must hold the grains, 69 wall units here
    y = G2.layers(2 * (120 if ks else 30) * MU / (RHO * Re * MU / RHO / (2 * R) * g), R, 14 if ks else 8, 2)[::-1]
    r = R - y
    r[0] = 0
    f1, Nu1, lost = pipe(tmp_path, Re, Pr, r, 150, 0.12, north, warm=MU * CP / Pr * Nu * 5 / (2 * R), ks=ks)
    print(f"f {f1 / f - 1:+.1%}, Nu {Nu1 / Nu - 1:+.1%}, mass {lost:+.2%}")
    assert abs(f1 / f - 1) < (0.10 if ks else 0.04) and abs(Nu1 / Nu - 1) < 0.08


@pytest.mark.parametrize("y1", [1.0, 2.0, 4.0])
def test_first_cell(tmp_path, y1):
    """A slice of long pipe pushed at friction Reynolds number 560: its bulk speed is 17.045 friction speeds by the same SST solved in one dimension
    on 300 cells, however thick the first cell (``y1``, in wall units; 2 is what ``flow`` lays). Straight lines between omegas gave 7 % more at 2."""
    Rt = 560
    d = [y1]
    while d[-1] * 1.25 < 40:
        d.append(d[-1] * 1.25)
    more = int(np.ceil((Rt - sum(d)) / 40))
    y = np.r_[0, np.cumsum(d + [(Rt - sum(d)) / more] * more)]
    r, ut = (R * (1 - y / Rt))[::-1].clip(0), Rt * MU / RHO / R

    def place(i, j, k):
        a, q = np.radians(4) * (k - 1), np.interp(j, np.arange(len(r)), r)
        return i * 2e-4, q * np.cos(a), q * np.sin(a)
    m = G.Bricks(3, len(r) - 1, 2, place, dict(west=0, east=0, south=G.SLIP, north=G.WALL, down=G.SLIP, up=G.SLIP), loop=(True, False, False))
    yp = Rt * (1 - np.hypot(*m.at[:, 1:].T) / R)
    u = G.uplus(yp)
    u *= ut * 17.045 / np.average(u, weights=m.V)                                     # friction then tells at once where the speed is heading
    K = np.c_[3 * ut ** 2 * np.minimum(1, (yp / 10) ** 2) + 1e-9, ut ** 2 * RHO / MU * np.hypot(6 / (0.075 * yp ** 2), 1 / (0.3 * 0.41 * yp))]
    w = L.Fluid.constant(RHO, MU, 0.6, CP, 300, 60)
    L.write(tmp_path, m, w, T_in=300, U=15 * ut, W=np.c_[u, 0 * u, 0 * u, 0 * u, 0 * u + 300], K=K, force=(2 * RHO * ut ** 2 / R, 0, 0), size=2 * R)
    print(L.run(tmp_path, 600, 1e-6))
    s = L.Saved(tmp_path, m, w)
    shear = L.walls(s)["shear"].mean() / (RHO * ut ** 2)
    got = np.average(s.v[:, 0], weights=m.V) / ut / np.sqrt(shear)
    print(f"first cell {y1}: bulk speed {got:.3f} (17.045), wall friction against the push {shear:.4f}")
    assert shear == pytest.approx(1, abs=0.03) and got == pytest.approx(17.045, rel=0.015)


@pytest.mark.parametrize("pitch", [0.0, 0.008])
def test_twisted_mesh(tmp_path, pitch):
    """A round pipe does not care that its mesh twists: friction and heat must stay as they were. (OpenFOAM 2312 with a limited scheme for heat gains 4 % here.)"""
    r, v, ns, nq = 0.4e-3, 7.32, 120, 24
    mu, lam, cp = 0.645e-3, 0.17, 2866.0
    y = G2.layers(2e-6, r, 6, 14)[::-1]
    q = r - y
    q[0] = 0

    def place(i, j, k):
        a, s = 2 * np.pi * (k / nq + (i * 0.03 / ns / pitch if pitch else 0)), np.interp(j, np.arange(len(q)), q)
        return i * 0.03 / ns, s * np.cos(a), s * np.sin(a)
    m = G.Bricks(ns, len(q) - 1, nq, place, dict(west=G.STREAM, east=G.OPEN, south=G.SLIP, north=G.WALL, down=G.SLIP, up=G.SLIP), loop=(False, False, True))
    k = m.kind[:m.edges]
    w = L.Fluid.constant(886.0, mu, lam, cp, 300, 50)
    L.write(tmp_path, m, w, T_in=300, own=np.where(k == G.STREAM, v, 0) + np.where(k == G.WALL, 310, 0), U=v, size=2 * r)
    print(L.run(tmp_path, 1500))
    s = L.Saved(tmp_path, m, w)
    heat = L.walls(s)
    got = (heat["heat"] * np.linalg.norm(heat["n"], axis=1)).sum(), s.p[m.at[:, 0] < 0.002].mean()
    print(pitch, got, np.abs(s.v[:, 1:]).max() / v)
    test_twisted_mesh.got[pitch] = got
    assert (s.mass[:m.edges] * (s.T[m.a[:m.edges]] - 300))[k == G.OPEN].sum() * cp / got[0] == pytest.approx(1, abs=0.01)     # heat out is heat in
    if pitch:
        a, b = (np.array(test_twisted_mesh.got[z]) for z in (0.0, pitch))
        assert np.abs(b / a - 1).max() < 0.03


test_twisted_mesh.got = {}


@pytest.mark.parametrize("loss", [0.0, 40.0])
def test_drawn_in(tmp_path, loss):
    """An open duct that a pressure pushes liquid through from rest outside: all of the pressure becomes speed, less what a filling takes."""
    n, X, W, p = 24, 0.024, 0.002, 7e5
    m = G.Bricks(n, 4, 4, lambda i, j, k: (i * X / n, j * W / 4, k * W / 4), dict(west=G.OPEN, east=G.OPEN, south=G.SLIP, north=G.SLIP, down=G.SLIP, up=G.SLIP))
    w, k = L.Fluid.constant(RHO, MU, 0.6, CP, 300, 60), m.kind[:m.edges]
    west = (k == G.OPEN) & (m.mid[:m.edges, 0] < 1e-6)
    full = (m.at[:, 0] > 0.25 * X) & (m.at[:, 0] < 0.75 * X)
    L.write(tmp_path, m, w, T_in=300, own=np.where(west, p, 0), U=1.0, turb=False, loss=np.where(full, loss, 0))
    print(L.run(tmp_path, 1500))
    s = L.Saved(tmp_path, m, w)
    U = np.sqrt(2 * p / RHO / (1 + loss * X / 2))
    print(f"speed {s.v[:, 0].mean():.2f} m/s ({U:.2f})")
    assert s.v[:, 0].mean() == pytest.approx(U, rel=0.01)


def _foam(d, names, points, faces, owner, neighbour, patches):
    d.mkdir(parents=True)
    head = "FoamFile { version 2.0; format ascii; }\n"
    (d / "points").write_text(head + f"{len(points)}\n(\n" + "\n".join("(%r %r %r)" % tuple(map(float, p)) for p in points) + "\n)\n")
    (d / "faces").write_text(head + f"{len(faces)}\n(\n" + "\n".join(f"{len(f)}({' '.join(map(str, f))})" for f in faces) + "\n)\n")
    for n, v in (("owner", owner), ("neighbour", neighbour)):
        (d / n).write_text(head + f"{len(v)}\n(\n" + "\n".join(map(str, v)) + "\n)\n")
    (d / "boundary").write_text(head + f"{len(patches)}\n(\n" + "\n".join(f"{n} {{ type {t}; nFaces {c}; startFace {s}; }}" for n, t, s, c in patches) + "\n)\n")


def test_openfoam_cells(tmp_path):
    """Two boxes side by side, whole and split between two processors, read as the same mesh."""
    P = [(x, y, z) for x in (0, 1, 3) for y in (0, 1) for z in (0, 1)]
    q = lambda i: [4 * i, 4 * i + 2, 4 * i + 3, 4 * i + 1]                                  # the wall across x, pointing along it
    side = lambda i: [[4 * i, 4 * i + 4, 4 * i + 5, 4 * i + 1], [4 * i + 2, 4 * i + 3, 4 * i + 7, 4 * i + 6],
                      [4 * i, 4 * i + 2, 4 * i + 6, 4 * i + 4], [4 * i + 1, 4 * i + 5, 4 * i + 7, 4 * i + 3]]
    _foam(tmp_path / "one/constant/polyMesh", None, P, [q(1), q(0)[::-1], q(2), *side(0), *side(1)], [0, 0, 1] + [0] * 4 + [1] * 4, [1],
          [("inlet", "patch", 1, 1), ("outlet", "patch", 2, 1), ("walls", "wall", 3, 8)])
    two = tmp_path / "two"
    _foam(two / "processor0/constant/polyMesh", None, P[:8], [q(0)[::-1], *side(0), q(1)], [0] * 6, [],
          [("inlet", "patch", 0, 1), ("outlet", "patch", 1, 0), ("walls", "wall", 1, 4), ("procBoundary0to1", "processor", 5, 1)])
    _foam(two / "processor1/constant/polyMesh", None, P[4:], [q(1), *side(0), q(0)[::-1]], [0] * 6, [],
          [("inlet", "patch", 0, 0), ("outlet", "patch", 0, 1), ("walls", "wall", 1, 4), ("procBoundary1to0", "processor", 5, 1)])
    for c in ("one", "two"):
        m = F.Foam(tmp_path / c, {"inlet": G.STREAM, "out.*": G.OPEN})
        assert m.n == 2 and len(m.a) == 11 and m.gap().max() < 1e-12
        assert np.allclose(m.V, [1, 2]) and np.allclose(m.at, [[.5, .5, .5], [2, .5, .5]]) and np.allclose(m.distance(), 0.5)
        assert np.allclose(m.normal[:m.edges][m.on("outlet")], [[1, 0, 0]]) and m.on("walls").sum() == 8
