"""The scripts in examples/ run and say what their page says."""
import importlib.util
from pathlib import Path

import pytest

from tests.test_flow import pytestmark as gpu

pytestmark = [gpu, pytest.mark.filterwarnings("ignore:.*encountered in matmul")]


def run(name, to):
    spec = importlib.util.spec_from_file_location("example_" + name, Path(__file__).parents[1] / "examples" / f"{name}.py")
    it = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(it)
    it.OUT = to / "out"
    got = it.main()
    assert list(it.OUT.glob("*.png"))
    return got


def test_pipe(tmp_path):
    assert run("pipe", tmp_path) == pytest.approx(1, abs=0.04)


def test_plate(tmp_path):
    assert run("plate", tmp_path) == pytest.approx(3.14, rel=0.03)


def test_nozzle(tmp_path):
    r = run("nozzle", tmp_path)
    assert r["settled"] and r["exit_mach_mean"] == pytest.approx(r["exit_mach_ideal"], rel=0.04)


def test_impeller(tmp_path):
    r = run("impeller", tmp_path)
    assert r.settled and r.slip == pytest.approx(0.771, abs=0.04)


def test_cooling_passage(tmp_path):
    drop, film = run("cooling_passage", tmp_path)
    assert drop > film > 1.1


def test_gyroid(tmp_path):
    a, b, c = run("gyroid", tmp_path)
    assert a < b < c and b < 1.3 * a
