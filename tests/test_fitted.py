"""The nozzle on a fitted mesh: cone theory without friction, and with wall layers its own balance, whichever start it had."""
import json

import numpy as np
import pytest

from streamwise import fitted as F
from tests.test_flow import pytestmark  # noqa: F401
from tests.test_nozzle import contour

GAS = dict(Pc=2e6, Tc=3000.0, W=25.0, gamma=1.2, Pa=0.0)


def test_cone(tmp_path):
    m = F.solve(tmp_path, *contour(), across=12, inviscid=True, **GAS)
    a = F.report(tmp_path, m)
    cone = 0.5 * (1 + np.cos(np.radians(15)))
    gain, end = a["Cf_vac_ideal"] - a["exit_p_ideal"] / 2e6 * a["eps"], a["exit_p_ideal"] / 2e6 * a["eps"]
    print({k: a[k] for k in ("cells", "steps", "Cd", "mdot", "mdot_in", "thrust_vac", "thrust_from_walls_vac", "Cf_efficiency_vac")})
    assert a["settled"] and a["Cd"] == pytest.approx(0.985, abs=0.015)
    assert a["mdot"] == pytest.approx(a["mdot_in"], rel=1e-3) and a["thrust_from_walls_vac"] == pytest.approx(a["thrust_vac"], rel=1e-3)
    assert a["Cf_efficiency_vac"] == pytest.approx((gain * cone + end) / a["Cf_vac_ideal"], abs=0.01)


def test_field(tmp_path):
    """The answer read back in space: the same mass flow through every station, no swirl, the still axis, and metal where the wall is."""
    x, r = contour()
    m = F.solve(tmp_path, x, r, across=12, refine=1, yplus=40, **GAS | dict(Pa=101325.0))
    f = F.Field(tmp_path, m, along="z")
    R = 8314.462618 / GAS["W"]
    for at in np.linspace(x[0], x[-1], 7)[1:-1] * 1e3:
        end = np.interp(at, x * 1e3, r * 1e3)
        s = (np.arange(2000) + 0.5) / 2000 * end
        q = f.near(np.c_[0.6 * s, 0.8 * s, 0 * s + at])
        flow = (q["p"] * 1e5 / (R * q["temperature"]) * q["v"][:, 2] * 2 * np.pi * s).sum() * end / 2000 * 1e-6
        assert flow == pytest.approx(f.report["mdot"], rel=0.01) and (q["gap"] > 0).all()
        assert np.allclose(q["v"][:, 0] * 0.8, q["v"][:, 1] * 0.6)
        assert (f.near([[0, end + 0.5, at]])["gap"] < 0).all()
    axis = f.near(np.c_[np.zeros((50, 2)), np.linspace(f.box[0][2], f.box[1][2], 52)[1:-1]])
    assert (axis["mach"] > 0.01).all() and np.allclose(axis["v"][:, :2], 0) and axis["mach"].max() > 2
    assert "Mach" in str(f) and f.settled


def test_layers_and_start(tmp_path):
    """Wall layers at y+ 1: in balance, settled, and the same whichever way it began, the better starts sooner."""
    got = {}
    for begin in ("climb", "smooth", "line"):
        out = tmp_path / begin
        m = F.solve(out, *contour(), refine=1, begin=begin, **GAS)
        a = F.report(out, m)
        got[begin] = a | dict(work=sum(s["steps"] for s in json.loads((out / "stages.json").read_text())))
        print(begin, {k: got[begin][k] for k in ("cells", "work", "settled", "Cd", "thrust_vac", "thrust_from_walls_vac", "heat_throat", "yplus_throat")})
        assert a["settled"] and a["thrust_from_walls_vac"] == pytest.approx(a["thrust_vac"], rel=1e-3)
        assert a["mdot"] == pytest.approx(a["mdot_in"], rel=2e-3) and 0.7 < a["yplus_throat"] < 1.4
    for k in ("climb", "smooth"):
        assert got[k]["thrust_vac"] == pytest.approx(got["line"]["thrust_vac"], rel=1e-3)
        assert got[k]["heat_throat"] == pytest.approx(got["line"]["heat_throat"], rel=0.02)
    cost = lambda k: sum(s["steps"] * s["cells"] for s in json.loads((tmp_path / k / "stages.json").read_text()))
    print("cell steps, millions:", {k: round(cost(k) / 1e6) for k in got})
    assert cost("climb") < cost("smooth") < cost("line")


def test_merged(tmp_path):
    """A long domain with cells merged past the exit: under half the cells, the same thrust and throat heat."""
    got = {}
    for c in (0, 2):
        m = F.solve(tmp_path / str(c), *contour(), refine=1, coarse=c, yplus=40, across=12, plume=20, **GAS | dict(Pa=101325.0))
        got[c] = F.report(tmp_path / str(c), m)
        print("merges", c, {k: got[c][k] for k in ("cells", "settled", "mdot", "thrust", "heat_throat")})
    a, b = got[0], got[2]
    assert a["settled"] and b["settled"] and b["cells"] < 0.6 * a["cells"]
    assert b["thrust"] == pytest.approx(a["thrust"], rel=5e-4) and b["heat_throat"] == pytest.approx(a["heat_throat"], rel=0.01)
