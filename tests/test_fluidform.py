"""One call from a part to an answer: ``streamwise.flow`` and ``streamwise.stress``, against exact answers and FluidForm's own solver."""
import numpy as np
import pytest

import streamwise
from streamwise import easy as E
from tests.test_flow import pytestmark  # noqa: F401

OIL = streamwise.Fluid("oil", 1000.0, 1e-2, 0.5, 100.0)                                    # Prandtl number 2


def bore(P):
    """Metal all round a 2 mm hole along x."""
    return 1 - np.hypot(P[:, 1], P[:, 2])


def test_pipe():
    """A hole through a block: friction 64 / Re and Nusselt number 3.66, far enough in."""
    r = streamwise.flow(bore, 0.25, fluid=OIL, box=((0, -1.2, -1.2), (24, 1.2, 1.2)))
    a, b, Re = r.at(13), r.at(18), 50
    f, Nu = (a["p"] - b["p"]) / 5e-3 * 2e-3 / 31.25, np.log((1 - a["warm"]) / (1 - b["warm"])) * Re * 2 * 2 / 4 / 5
    print(r), print(f"f Re {f * Re:.2f} (64), Nu {Nu:.3f} (3.66), area {a['area'] * 1e6:.4f} (3.1416)")
    assert r.settled and not r.turbulent and abs(r.lost) < 1e-3 and r.reynolds == pytest.approx(50, rel=0.02)
    assert f * Re == pytest.approx(64, rel=0.04) and Nu == pytest.approx(3.66, rel=0.05) and a["area"] == pytest.approx(np.pi * 1e-6, rel=0.01)
    t, R = np.random.default_rng(0).uniform(0, 2 * np.pi, 4000), np.sqrt(np.linspace(0, 0.98, 4000))
    q = r.near(np.c_[np.full(4000, 15.0), R * np.cos(t), R * np.sin(t)])                    # the speed's parabola, and pressure even across the hole
    off = q["v"][:, 0] - 0.5 * (1 - R ** 2)
    print(f"near: speed off by {np.abs(off).max():.4f} at most of 0.5 m/s, across {np.abs(q['v'][:, 1:]).max():.1e}, pressure {np.ptp(q['p']):.3f} of {r.drop:.1f} Pa")
    v = r.near(np.c_[np.full(4000, 15.03), np.linspace(-0.95, 0.95, 4000), np.full(4000, 0.03)])["v"][:, 0]
    assert np.abs(np.diff(v)).max() < 0.002                                                   # no steps from cell to cell (0.0005 is the parabola's own)
    assert np.abs(off).max() < 0.02 and np.abs(q["v"][:, 1:]).max() < 0.01 and q["p"].mean() == pytest.approx(r.at(15)["p"], rel=0.01)
    assert np.abs(q["gap"] - (1 - R)).max() < 1e-9 and np.allclose(r.box, ((0, -1.2, -1.2), (24, 1.2, 1.2)), atol=0.1)


def test_void(tmp_path):
    """The fluid's own shape, a FluidForm cylinder, with no box given and nothing else said."""
    ff = pytest.importorskip("fluidform")
    r = streamwise.flow(ff.Cylinder(1.0, 12.0), mdot=OIL.rho * 0.25 * np.pi * 1e-6, fluid=OIL, along="y", void=True, across=10)
    print(r), r.draw(tmp_path / "void.png")
    assert r.settled and r.speed == pytest.approx(0.25, rel=0.02) and (tmp_path / "void.png").stat().st_size > 1e4


def test_block():
    """A drilled FluidForm block with no box given: the box's sides then lie on the block's own faces, and no fluid may be found between them."""
    ff = pytest.importorskip("fluidform")
    part = ff.Box((0, 0, 0), (2, 12, 2))                                              # half sizes
    part.subtraction(ff.Cylinder(1.0, 30.0))
    r = streamwise.flow(part, 0.25, fluid=OIL, along="y")
    a, b = r.at(1), r.at(7)
    f = (a["p"] - b["p"]) / 6e-3 * 2e-3 / 31.25
    print(r), print(f"f Re {f * 50:.2f} (64)")
    assert np.hypot(*r.mesh.at.T[[0, 2]]).max() < 1.05e-3 and r.settled
    assert r.width == pytest.approx(2, rel=0.03) and f * 50 == pytest.approx(64, rel=0.03)
    w = r.walls()
    assert w["area"].sum() == pytest.approx(r.area) and np.abs(np.hypot(*w["at"].T[[0, 2]]) - 1).max() < 0.01
    assert (w["area"] * w["heat"]).sum() == pytest.approx(r.mdot * OIL.cp * r.warm, rel=0.01)
    assert (w["n"][:, [0, 2]] * w["at"][:, [0, 2]]).sum(1).min() > 0.9


def test_turbulent():
    """Water at Reynolds number 20,000 in a round hole, far enough in: friction against Petukhov, heat against Gnielinski."""
    water, Re = streamwise.Fluid(), 2e4
    U, Pr = Re * water.mu / water.rho / 2e-3, water.mu * water.cp / water.k
    r = streamwise.flow(bore, U, box=((0, -1.2, -1.2), (40, 1.2, 1.2)), across=10)
    a, b = r.at(24), r.at(36)
    f = (a["p"] - b["p"]) / 12e-3 * 2e-3 / (0.5 * water.rho * U * U)
    Nu = np.log((1 - a["warm"]) / (1 - b["warm"])) * Re * Pr * 2 / 4 / 12
    f0 = (0.79 * np.log(Re) - 1.64) ** -2
    Nu0 = f0 / 8 * (Re - 1000) * Pr / (1 + 12.7 * (f0 / 8) ** 0.5 * (Pr ** (2 / 3) - 1))
    print(r), print(f"friction {f:.4f} ({f0:.4f}), Nu {Nu:.0f} ({Nu0:.0f})")
    assert r.turbulent and r.mesh.layers and f == pytest.approx(f0, rel=0.1) and Nu == pytest.approx(Nu0, rel=0.1)
    P = np.random.default_rng(0).random((60000, 3)) * (40, 2, 2) - (0, 1, 1)
    q = r.near(P[np.hypot(P[:, 1], P[:, 2]) < 1])                                             # the thin cells at the wall, steep as they are, throw nothing past the cells' own range
    v, most = q["v"][:, 0], r.saved.v[:, 0].max()
    print(f"near: speed {v.min():.2f} to {v.max():.2f} m/s, the cells' own at most {most:.2f}, mean {v.mean():.2f} of {U:.2f}")
    assert v.max() < 1.02 * most and v.min() > -0.05 * U and v.mean() == pytest.approx(U, rel=0.03)


def gyroid(P, cell=7.0, level=0.32, x0=5.0, x1=26.0):
    """The metal round one of a gyroid's two labyrinths, 7 mm cells, three of them between open ends: the section of FluidForm's printed heat exchanger that it
    checks in OpenFOAM (Examples/Advanced/example_heat_exchanger.py). The other labyrinth and the wall between are metal here."""
    f = 2 * np.pi / cell
    x, y, z = (P * f).T
    g = np.sin(x) * np.cos(y) + np.sin(y) * np.cos(z) + np.sin(z) * np.cos(x)
    return np.maximum((-level - g) / (1.5 * f), np.maximum(x0 - P[:, 0], P[:, 0] - x1))


GYROID = dict(box=((0, 0, 0), (31, 14, 14)), along="x")
SPEED = 0.027358                                                                           # that exchanger's 2 L/min, over the section's whole face


def test_gyroid_slow():
    """A gyroid at a tenth of the exchanger's speed, where the flow holds steady (Reynolds number 50; a tenth of water's conductivity, so that it warms as much as at
    the full speed): it settles, and a mesh with cells two thirds the size gives the same pressure drop and nearly the same heat."""
    thick = streamwise.Fluid("water, a tenth as conductive", 992.2, 0.653e-3, 0.0631, 4179.0)
    got = []
    for across in (24, 32):                                                            # the open ends count toward the width: 0.30 and 0.22 mm cells on the wall
        r = streamwise.flow(gyroid, SPEED / 10, fluid=thick, across=across, **GYROID)
        a, b = r.at(8.5), r.at(22.5)
        got.append((a["p"] - b["p"], np.log((1 - a["warm"]) / (1 - b["warm"]))))
        print(r), print(f"across {across}: {got[-1][0]:.4f} Pa and {got[-1][1]:.4f} transfer units over two cells, wall {r.area * 1e6:.0f} mm2 (2011 in OpenFOAM's mesh)")
        assert r.settled and not r.swing and not r.turbulent and abs(r.lost) < 1e-3 and r.area == pytest.approx(2.011e-3, rel=0.02)
    assert got[1][0] == pytest.approx(got[0][0], rel=0.01) and got[1][1] == pytest.approx(got[0][1], rel=0.06)


def test_gyroid_swings():
    """The same gyroid at the exchanger's own speed (Reynolds number 500 on the gyroid's own width) does not hold steady. Followed in time on thin wall cells, its means
    agree between two meshes. Three whole cells without the open ends, whose sharp rims take no wall layers; the same mass flow. FluidForm's steady OpenFOAM case, with
    the ends, reads 35.6 Pa and 0.342 transfer units between these planes."""
    got = []
    for across in (9, 11):                                                             # 0.35 and 0.29 mm cells, the first at the wall a twelfth of that: 98,000 and 159,000
        r = streamwise.flow(lambda P: gyroid(P, x0=-99, x1=99), mdot=992.2 * SPEED * 1.4e-2 ** 2, across=across, layers=True, box=((5, 0, 0), (26, 14, 14)), along="x")
        a, b = r.at(8.5), r.at(22.5)
        got.append((a["p"] - b["p"], np.log((1 - a["warm"]) / (1 - b["warm"]))))
        print(r), print(f"across {across}: {got[-1][0]:.2f} Pa and {got[-1][1]:.4f} transfer units over two cells")
        assert r.settled and r.swing and r.mesh.layers == 5 and r.passes >= 4 and r.moved < 0.01 and r.shake > 0.1 and abs(r.lost) < 2e-3
    assert got[1][0] == pytest.approx(got[0][0], rel=0.03) and got[1][1] == pytest.approx(got[0][1], rel=0.04)


def test_gyroid_left():
    """Told not to follow it in time, flow says that the flow does not hold steady in place of an answer to trust."""
    with pytest.warns(UserWarning, match="does not hold steady"):
        r = streamwise.flow(gyroid, SPEED, across=24, passes=0, rounds=1900, **GYROID)
    print(r)
    assert not r.settled and 0.002 < r.swing < 0.1 and "swinging" in str(r) and not r.span


def test_swing():
    """Told apart from what was looked at: round a level, on its way to one, and too few looks to say."""
    t = np.arange(12)
    assert E._swing(np.c_[30 + 0.4 * (-1.0) ** t, 0.4 + 0.004 * np.sin(2.0 * t)]) == pytest.approx(0.4 / 30, rel=0.01)
    assert E._swing(np.c_[30 + 0.4 * t, 0.4 + 0.004 * np.sin(2.0 * t)]) == 0                 # the drop still climbing
    assert E._swing(np.c_[30 + 0.4 * (-1.0) ** t, 0.4 * (1 + 1e-5 * t)]) == pytest.approx(0.4 / 30, rel=0.01)     # the heat at rest counts for nothing either way
    assert E._swing(np.c_[30 + 0.4 * (-1.0) ** t, 0.4 + 0 * t][:5]) == 0


def test_still():
    """Two looks that agree by luck do not make a swinging solve a settled one."""
    swing = np.c_[60 + np.array([0, 1.2, -1, 0.9, -1.1, 1, -1, -1.01]), np.full(8, 0.38)]
    assert not E._still(swing) and not E._still(swing[:2]) and not E._still(np.r_[swing[:4], swing[3:4]])
    assert E._still(np.c_[[50, 60, 60.01, 60.02], np.full(4, 0.38)]) and not E._still(np.c_[[60, 60.05, 60.1], np.full(3, 0.38)])


def test_steady_means():
    """What goes of the first windows in time, and how unsure the means of the rest are said to be."""
    rng = np.random.default_rng(0)
    level, start = np.array([36.0, 0.31]), np.exp(-np.arange(24) / 2)[:, None]
    v = level * (1 + 0.01 * rng.standard_normal((24, 2)) - 0.4 * start)
    skip, unsure = E._steady(v)
    assert 4 <= skip <= 12 and unsure < 0.02 and np.abs(v[skip:].mean(0) / level - 1).max() < unsure + 0.005
    assert E._steady(v[:3])[1] == np.inf and E._steady(level + 0 * v) == (2, 0)
    assert E._steady(level * (1 + 0.02 * np.arange(24)[:, None]))[1] > 0.05                      # still climbing


def test_refusals():
    with pytest.raises(ValueError, match="no fluid runs"):
        streamwise.flow(lambda P: P[:, 0] - 2.0, 1.0, box=((0, 0, 0), (6, 2, 2)))
    with pytest.raises(ValueError, match="how large"):
        streamwise.flow(bore, 1.0)
    with pytest.raises(ValueError, match="one of them"):
        streamwise.flow(bore)


def bar(P, n, push):
    """A bar held at one end and loaded at the other, on voxels of 0.5 / n mm."""
    grid = P.VoxelGrid(np.ones((40 * n, 8 * n, 8 * n), bool), (0.0, 0.0, 0.0), 0.5 / n)
    end = lambda x: (lambda Q: np.abs(Q[:, 0] - x) - 0.01)
    return grid, P.LoadCase().add(P.FixedSupport(end(0.0)), P.Force(end(20.0), push)).rasterise(grid)


@pytest.mark.parametrize("push", [(100.0, 0, 0), (0, -20.0, 0)])
def test_stress_against_fluidform(push):
    """The same voxels and loads through FluidForm's solver and this one; how far the end moves, against FluidForm's own on voxels a third the size."""
    P = pytest.importorskip("fluidform.physics")
    (grid, loads), (g3, l3), ax = bar(P, 1, push), bar(P, 3, push), int(np.argmax(np.abs(push)))
    a, b, fine = P.solve(grid, loads, P.PLA), E._solve(grid, loads, P.PLA, None, 1e-6), P.solve(g3, l3, P.PLA)
    moved = [r.displacement[-1, :, :, ax].mean() for r in (a, b, fine)]
    print(a), print(b), print("end moves", moved)
    assert b.converged and moved[1] == pytest.approx(moved[2], rel=0.005)
    mid = np.s_[10:30]
    assert np.nanmax(np.abs(a.von_mises[mid] - b.von_mises[mid])) < 0.05 * np.nanmax(a.von_mises[mid])
    assert np.nanmax(np.abs(a.stress[mid] - b.stress[mid])) < 0.05 * np.nanmax(a.von_mises[mid])
    assert b.energy.sum() == pytest.approx(b.compliance / 2, rel=1e-3) and b.compliance == pytest.approx(fine.compliance, rel=0.005)


def test_stress_part():
    """A FluidForm part straight through: a plate with a hole, pulled, with a speck held by nothing left out."""
    P, ff = pytest.importorskip("fluidform.physics"), pytest.importorskip("fluidform")
    part = ff.Box((0, 0, 0), (20, 10, 1.5))                                          # half sizes
    part.subtraction(ff.Cylinder(4.0, 10.0, orientation=(2 ** -0.5, 0, 0, 2 ** -0.5)))
    part.union(ff.Cylinder(1.2, 1.0))
    case = P.LoadCase().add(P.FixedSupport(lambda Q: Q[:, 0] + 19.6), P.Force(lambda Q: 19.6 - Q[:, 0], (300.0, 0, 0)))
    with pytest.warns(UserWarning, match="not joined"):
        b = streamwise.stress(part, case, P.PLA, cell=0.5)
    a = P.analyse(part, case, P.PLA, cell=0.5)
    print(a), print(b)
    assert a.unsupported == b.unsupported > 0 and b.max_displacement == pytest.approx(a.max_displacement, rel=0.03)
    assert b.percentile_von_mises() == pytest.approx(a.percentile_von_mises(), rel=0.05) and (b.owner == a.owner).all()


def test_stress_warm_start():
    """A start from the answer to a problem a little different stops at the same place sooner; from the answer itself, at once."""
    P = pytest.importorskip("fluidform.physics")
    grid, loads = bar(P, 2, (0, -20.0, 0))
    softer = np.ones(grid.shape)
    softer[20:40, :, 8:] = 0.98
    first = E.stress_grid(grid, loads, P.PLA)
    cold, warm = E.stress_grid(grid, loads, P.PLA, softer), E.stress_grid(grid, loads, P.PLA, softer, x0=first.displacement)
    again = E.stress_grid(grid, loads, P.PLA, softer, x0=cold.displacement)
    print(cold), print(warm), print(again)
    assert warm.converged and warm.iterations < cold.iterations and again.iterations == 0
    assert warm.compliance == pytest.approx(cold.compliance, rel=1e-5) and np.abs(warm.displacement - cold.displacement).max() < 1e-5 * cold.max_displacement


def test_stress_partial():
    """A round bar, bent: cubes that carry their share of metal are nearer beam theory than a staircase, here and in FluidForm's solver alike."""
    P, ff = pytest.importorskip("fluidform.physics"), pytest.importorskip("fluidform")
    R, H, mat = 2.0, 20.0, pytest.importorskip("fluidform.physics").PLA
    case = P.LoadCase().add(P.FixedSupport(lambda Q: Q[:, 1] + H / 2 - 0.01), P.Force(lambda Q: H / 2 - 0.01 - Q[:, 1], (0, 0, -5.0)))
    exact = 5 * H ** 3 / (3 * mat.youngs_modulus * np.pi * R ** 4 / 4) + 5 * H / (0.9 * mat.youngs_modulus / (2 * (1 + mat.poisson_ratio)) * np.pi * R * R)
    off = {}
    for partial in (False, True):
        r = streamwise.stress(ff.Cylinder(R, H), case, mat, cell=0.5, partial=partial)
        off[partial] = -r.displacement[:, -1, :, 2][r.grid.solid[:, -1, :].nonzero()].mean() / exact - 1
        assert r.energy.sum() == pytest.approx(r.compliance / 2, rel=1e-3)
    print(f"end moves {off[True]:+.1%} off with shares, {off[False]:+.1%} as a staircase")
    assert abs(off[True]) < 0.07 and abs(off[True]) < 0.7 * abs(off[False])


def test_topology():
    """FluidForm's topology optimisation with this solver in place of its own: the same design, about as stiff."""
    P, ff = pytest.importorskip("fluidform.physics"), pytest.importorskip("fluidform")
    space = ff.Box(center=(0, 0, 0), bounds=(12.0, 4.0, 2.0))
    case = P.LoadCase().add(P.FixedSupport(lambda Q: Q[:, 0] + 11.9), P.Force(lambda Q: np.abs(Q[:, 0] - 12) - 0.1, (0, -50, 0)))
    a, b = (P.optimise_topology(space, case, P.PLA, volume_fraction=0.4, resolution=32, iterations=20, solver=s) for s in ("cpu", "streamwise"))
    differ = ((a.density > 0.5) != (b.density > 0.5)).mean()
    print(a), print(b), print(f"{differ:.2%} of the voxels differ")
    assert b.compliance == pytest.approx(a.compliance, rel=0.05) and differ < 0.03
