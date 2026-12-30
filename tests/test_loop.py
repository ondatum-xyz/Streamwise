"""The design loop: with friction off and the area ratio fixed, a cone's thrust falls with its angle as (1 + cos a) / 2."""
import numpy as np

from streamwise.shape_loop import scan
from tests.test_flow import pytestmark  # noqa: F401
from tests.test_nozzle import contour
from tests.test_shape import tube


def test_scan_ranks_cone_angles(tmp_path):
    at = {a: contour(half=a) for a in (10.0, 25.0)}
    kw = dict(Pc=2e6, Tc=3000.0, W=25.0, gamma=1.2, Pa=0.0, across=16, inviscid=True)
    go = lambda: scan(lambda half: tube(*at[half]), dict(half=[25.0, 10.0]), tmp_path, lambda half: (at[half][0][0] * 1e3 + 1e-6, at[half][0][-1] * 1e3 - 1e-6), r_max=60.0, **kw)
    rows = go()
    print([(r["half"], round(r["isp_vac"], 2)) for r in rows])
    assert [r["half"] for r in rows] == [10.0, 25.0] and all(r["settled"] for r in rows)
    lam = lambda a: 0.5 * (1 + np.cos(np.radians(a)))
    push = 1 - 87026.7 / 2e6 * 4 / 1.60717                      # the share of thrust that is momentum, the only part spreading costs
    want = 1 - push * (1 - lam(25.0) / lam(10.0))
    # the formula is for a perfectly radial flow; this short, sharp-shouldered 25 deg cone loses 1.7 % more at 16 cells across the throat and
    # 1.4 % more at 32, where the thrust from the walls and from the exit plane agree to 0.1 %
    assert 0 < want - rows[1]["isp_vac"] / rows[0]["isp_vac"] < 0.025
    assert go()[0]["run"] == rows[0]["run"]                      # read back, not run again
