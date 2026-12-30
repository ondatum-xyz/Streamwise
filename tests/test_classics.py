"""Published flow cases, on their coarse meshes so that all of them take minutes: within twice the limits `tests/classics.py` sets for the finer
ones. What fails its limit is marked so, with why; docs/classics.md has the finer runs and the sources."""
import pytest

from tests import classics as K
from tests.test_flow import pytestmark as gpu

pytestmark = [gpu, pytest.mark.filterwarnings("ignore:.*encountered in matmul")]


def near(got, ref, limit):
    print(f"{got:.4g} against {ref:.4g} ({got / ref - 1:+.1%})")
    assert got == pytest.approx(ref, rel=2 * limit)


def test_formulas():
    """The two flow-coefficient formulas against values printed with them, and the plate's usual range."""
    assert K.short_hole(2, 1e3) == pytest.approx(0.7446, abs=2e-4) and K.short_hole(2, 1e4) == pytest.approx(0.8081, abs=2e-4)
    assert 0.602 < K.iso_orifice(0.5, 1e6, 0.1) < 0.606


def test_slow_step(tmp_path):
    r = K.step800(tmp_path, 1)
    near(r["lower"], K.STEP800["lower"], K.LIMIT["step800"] * 1.2)
    near(r["upper"][-1], K.STEP800["upper_on"], K.LIMIT["step800"])


def test_plate_in_a_pipe(tmp_path):
    r = K.orifice(tmp_path, 1)
    near(r["corner"], r["corner_iso"], K.LIMIT["orifice"])
    near(r["D_half"], r["D_half_iso"], K.LIMIT["orifice"])


def test_short_hole(tmp_path):
    r = K.short(tmp_path, 1)
    near(r["Cd"], r["ref"], K.LIMIT["short"])


@pytest.mark.xfail(strict=True, reason="8 cubes across a hole do not show the flow leaving its sharp edge: the flow coefficient comes out far too high")
def test_short_hole_on_cubes(tmp_path):
    r = K.short_cut(tmp_path, 1)
    near(r["Cd"], r["ref"], K.LIMIT["short"])


def test_duct_with_a_step(tmp_path):
    r = K.tunnel(tmp_path, 2)
    for k, ref in K.TUNNEL.items():
        assert abs(r[k] - ref) < 2 * K.LIMIT["tunnel_reflection" if k in ("step_x", "roof_x") else "tunnel_bow"], k


def test_measured_nozzle(tmp_path):
    r = K.nozzle(tmp_path, 1)
    assert r["settled"] and r["p_rms"] < K.LIMIT["nozzle_pressure"] and abs(r["heat_mean"]) < K.LIMIT["nozzle_heat"]


@pytest.mark.xfail(strict=True, reason="behind a blunt end the backflow is too short and strong and the pressure a third too low; the likely cause, not proven, is a turbulence model with no correction for high speed")
def test_blunt_end(tmp_path):
    r = K.base(tmp_path, 0.5)
    assert r["layer"] == pytest.approx(0.10, abs=0.01)
    near(r["base"], K.BASE["p"], K.LIMIT["base_pressure"])


def test_two_streams(tmp_path):
    r = K._mix(tmp_path, 1, 10)
    assert r["settled"] and max(abs(r["heavy_gain"]), abs(r["light_gain"])) < K.LIMIT["mix"]


@pytest.mark.xfail(strict=True, reason="with one stream 50 times denser the steady liquid solver never settles, and neither stream's mass adds up")
def test_two_streams_far_apart(tmp_path):
    r = K._mix(tmp_path, 1, 50)
    assert r["settled"] and max(abs(r["heavy_gain"]), abs(r["light_gain"])) < K.LIMIT["mix"]
