"""`streamwise.impeller`: without friction against Wiesner's fit of the exact slip, where what the wheel puts in must all come out as head."""
import math

import pytest

import streamwise
from tests.test_flow import pytestmark as gpu

pytestmark = [gpu, pytest.mark.filterwarnings("ignore:.*encountered in matmul")]


@pytest.fixture(scope="module")
def wheel():
    z, beta, t, r2, w = 6, 40.0, 0.3, 10.0, 1000.0
    way = (2 * math.pi * r2 - z * t / math.sin(math.radians(beta))) * 1e-6
    return streamwise.impeller(r1=4, r2=r2, b=1, beta1=beta, beta2=beta, blades=z, t=t, hub=2, rpm=30 * w / math.pi, mdot=1000 * 0.1 * w * r2 * 1e-3 * way, fluid=streamwise.Fluid(),
                               turbulent=False, friction=False, fine=0.3)


def test_slip_without_friction(wheel):
    print(wheel)
    assert wheel.settled and abs(wheel.lost) < 0.005
    assert wheel.slip == pytest.approx(1 - math.sqrt(math.sin(math.radians(40))) / 6 ** 0.7, abs=0.04)


def test_no_head_is_lost_without_friction(wheel):
    assert wheel.efficiency == pytest.approx(1, abs=0.07)


def test_wrong_radii_are_refused():
    with pytest.raises(ValueError, match="radii"):
        streamwise.impeller(r1=12, r2=10, b=1, beta1=30, beta2=30, blades=5, t=0.5, rpm=1000, mdot=0.1, fluid=streamwise.Fluid())
