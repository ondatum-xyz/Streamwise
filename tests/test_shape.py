"""The bridge to FluidForm: a wall read off a distance field, a moved wall noticed, results painted back."""
import numpy as np
import pytest

from streamwise import shape as S
from tests.test_nozzle import contour


def tube(x, r, port=False):
    """Metal outside the contour (model units mm), deliberately not a true distance; ``port`` drills one hole through it."""
    def f(P):
        q = np.hypot(P[:, 0], P[:, 2])
        d = 3.0 * (np.interp(P[:, 1], x * 1e3, r * 1e3) - q)
        return np.maximum(d, 2.0 - np.hypot(P[:, 1] - 5.0, P[:, 0])) if port else d
    return f


def test_bore_reads_the_wall_and_ignores_a_port():
    x, r = contour()
    for port in (False, True):
        X, R, spread = S.bore(tube(x, r, port), x[0] * 1e3, x[-1] * 1e3, r_max=60.0)
        np.testing.assert_allclose(R, np.interp(X, x, r), atol=1e-8)
        assert (spread.max() > 1e-3) == port


def test_gap_notices_a_moved_wall():
    x, r = contour()
    assert np.abs(S.gap(tube(x, r), x, r)).max() < 1e-9
    assert S.gap(tube(x, r + 1e-4), x, r).min() == pytest.approx(3e-4, rel=1e-6)      # this field reads three times the distance
    assert S.gap(tube(x, r - 1e-4), x, r).max() < 0


def test_fluidform_object_and_skin():
    ff = pytest.importorskip("fluidform")
    x, r = contour()

    class Wall(ff.CustomSDF):
        WGSL = "return 0.0;"

        def sdf_numpy(self, p, k):
            return tube(x, r)(p)

        def sdf_bounds(self):
            return (-60, -60, -60), (60, 60, 60)
    X, R, _ = S.bore(Wall(), x[0] * 1e3, x[-1] * 1e3, n=60, r_max=60.0)
    np.testing.assert_allclose(R, np.interp(X, x, r), atol=1e-8)
    objs = S.skin(X, R, X, levels=5, cut=(0.0, 90.0))
    assert len(objs) == 5 and objs[0].range[1] == pytest.approx(objs[1].range[0])
    P = S.around(X * 1e3, R * 1e3, 200.0)
    d = np.array([o.evaluate(P) for o in objs])
    assert (d.min(0) < 0).all()                                                       # the whole line is painted
    np.testing.assert_allclose(d, np.array([o.evaluate(P, backend="wgsl") for o in objs]), atol=2e-3)
