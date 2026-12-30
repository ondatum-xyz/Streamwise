"""The nozzle tool against one-dimensional theory (a slender cone without friction) and its own momentum balance."""
import numpy as np
import pytest

from streamwise import nozzle as N
from tests.test_flow import pytestmark  # noqa: F401


def contour(rt=0.01, eps=4.0, half=15.0, cr=6.0):
    """Cylinder, 30 degree approach, arcs of 1.5 and 0.4 throat radii, straight cone."""
    a, b = np.radians(30), np.radians(half)
    t = np.linspace(-a, 0, 20)
    x, r = 1.5 * rt * np.sin(t), rt + 1.5 * rt * (1 - np.cos(t))
    rc, re = rt * np.sqrt(cr), rt * np.sqrt(eps)
    x0 = x[0] - (rc - r[0]) / np.tan(a)
    s = np.linspace(0, b, 10)[1:]
    x2, r2 = 0.4 * rt * np.sin(s), rt + 0.4 * rt * (1 - np.cos(s))
    xe = x2[-1] + (re - r2[-1]) / np.tan(b)
    return np.r_[x0 - 2 * rt, x0, x, x2, xe], np.r_[rc, rc, r, r2, re]


@pytest.mark.parametrize("Pa", [0.0, 101325.0])
def test_cone(tmp_path, Pa):
    x, r = contour()
    N.write(tmp_path, x, r, Pc=2e6, Tc=3000.0, W=25.0, gamma=1.2, Pa=Pa, across=24, inviscid=True)
    assert N.settle(tmp_path)
    m = N.report(tmp_path)
    print({k: (round(v, 5) if isinstance(v, float) else v) for k, v in m.items()})
    cone = 0.5 * (1 + np.cos(np.radians(15)))                     # the thrust a cone loses by spreading
    assert m["Cd"] == pytest.approx(0.985, abs=0.015)               # curved throats pass 1 to 2 % less than flat ones
    assert m["mdot"] == pytest.approx(m["mdot_in"], rel=0.003)
    assert m["thrust_from_walls_vac"] == pytest.approx(m["thrust_vac"], rel=0.01)
    gain = m["Cf_vac_ideal"] - m["exit_p_ideal"] / 2e6 * m["eps"]
    want = (gain * cone + m["exit_p_ideal"] / 2e6 * m["eps"]) / m["Cf_vac_ideal"]
    assert m["Cf_efficiency_vac"] == pytest.approx(want, abs=0.01)
    assert m["separation_x"] is None
