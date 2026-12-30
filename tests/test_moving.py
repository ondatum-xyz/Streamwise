"""Moving walls and a spinning mesh: `tests/moving.py` against exact answers and a table."""
import pytest

from tests import moving as M
from tests.test_flow import pytestmark as gpu

pytestmark = [gpu, pytest.mark.filterwarnings("ignore:.*encountered in matmul")]


def test_sliding_lid():
    r = M.lid()
    assert r["worst"] < 0.01
    assert r["least_u"] == pytest.approx(r["table"], rel=0.01) and r["most_v"] == pytest.approx(r["table_v"], rel=0.02)


@pytest.mark.parametrize("spun", [False, True])
def test_turning_cylinder(spun):
    """The same flow with the wall moving, and seen from the wall."""
    r = M.couette(spun)
    assert r["speed_error"] < 0.02
    assert r["torque"] == pytest.approx(-1, abs=0.03) and r["other"] == pytest.approx(1, abs=0.03) and r["rise"] == pytest.approx(1, abs=0.05)


def test_unturned_liquid_stays_unturned():
    r = M.still()
    assert r["turning"] < 0.02 and r["out"] < 0.02 and r["rise"] == pytest.approx(1, abs=0.05)
