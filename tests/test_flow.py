"""The Rust GPU flow solver against answers known exactly. Skipped where there is no Rust or no GPU."""
import shutil
import sys

import numpy as np
import pytest

from streamwise import case as G

pytestmark = pytest.mark.skipif(not shutil.which("cargo") or sys.platform != "darwin", reason="needs Rust and a GPU")


def still(nr, nx, r=1.0, u=0.0, v=0.0, p=0.1):
    return np.ones((nr, nx, 4)) * [r, u, v, p]


@pytest.mark.parametrize("along", ["x", "r"])
def test_shock_tube(tmp_path, along):
    """Sod's tube: the plateau pressures and the shock's place, along either direction."""
    f, s = np.linspace(0, 1, 401), np.linspace(0, 0.02, 9)
    xf, rf = (f, s) if along == "x" else (s, f)
    m = 0.5 * (f[1:] + f[:-1]) < 0.5
    line = np.where(m[:, None], [1.0, 0, 0, 1.0], [0.125, 0, 0, 0.1])
    W = np.broadcast_to(line[None] if along == "x" else line[:, None], (len(rf) - 1, len(xf) - 1, 4))
    G.write(tmp_path, xf, rf, G.cut(xf, rf, axisym=False), W)
    c = {k: v for k, v in np.load(tmp_path / "grid.npz").items()}
    # shut the long sides: what is tested is one-dimensional
    A = c["A"].copy()
    if along == "x":
        A[0, :, 2], A[-1, :, 3] = 0, 0
    else:
        A[:, 0, 0], A[:, -1, 1] = 0, 0
    A.astype("<f4").tofile(tmp_path / "a.bin")
    b = np.fromfile(tmp_path / "b.bin", "<f4").reshape(*A.shape[:2], 4)
    b[..., 2], b[..., 3] = A[..., 0] - A[..., 1], A[..., 2] - A[..., 3]
    b[..., 2:][np.abs(b[..., 2:]) < 1e-7] = 0
    b.tofile(tmp_path / "b.bin")
    cc = np.fromfile(tmp_path / "c.bin", "<f4").reshape(*A.shape[:2], 4)
    cc[..., 3] = np.hypot(b[..., 2], b[..., 3])
    cc.tofile(tmp_path / "c.bin")
    G.run(tmp_path, 0.2, 0.2)
    w = G.Saved(tmp_path).W
    w = w[4] if along == "x" else w[:, 4]
    x = 0.5 * (f[1:] + f[:-1])
    p = w[:, 3]
    assert np.interp(0.6, x, p) == pytest.approx(0.30313, rel=0.005)
    assert np.interp(0.75, x, w[:, 0]) == pytest.approx(0.26557, rel=0.01)
    assert np.interp(0.62, x, w[:, 0]) == pytest.approx(0.42632, rel=0.01)
    assert x[np.flatnonzero(p > 0.2)[-1]] == pytest.approx(0.85, abs=0.006)


def test_still_gas_stays_still(tmp_path):
    """Gas at rest round a cone and in the open, axisymmetric: the cut cells push nothing."""
    xf, rf = np.linspace(0, 0.1, 101), np.linspace(0, 0.05, 51)
    poly = [(-0.01, 0.0203), (0.031, 0.0203), (0.0707, -0.01), (0.2, -0.01), (0.2, 0.2), (-0.01, 0.2)]
    G.write(tmp_path, xf, rf, G.cut(xf, rf, poly), still(50, 100, 0.1 / (0.287 * 0.3)))
    G.run(tmp_path, 0.3, 0.3)
    w = G.Saved(tmp_path).W
    assert np.nanmax(np.hypot(w[..., 1], w[..., 2])) < 1e-4           # km/s, sound is 0.347
    assert np.nanmax(np.abs(w[..., 3] / 0.1 - 1)) < 3e-4


def cone_pressure(M, half, g=1.4):
    """Surface over free-stream pressure on a cone at Mach ``M``: the Taylor-Maccoll equation marched in from the shock."""
    from scipy.integrate import solve_ivp
    from scipy.optimize import brentq

    def surface(b):
        n = M * np.sin(b)
        turn = np.arctan(2 / np.tan(b) * (n * n - 1) / (M * M * (g + np.cos(2 * b)) + 2))
        m2 = np.sqrt((1 + (g - 1) / 2 * n * n) / (g * n * n - (g - 1) / 2)) / np.sin(b - turn)
        V = 1 / np.sqrt(2 / ((g - 1) * m2 * m2) + 1)
        def f(th, y):
            vr, vt = y
            a = (g - 1) / 2 * (1 - vr * vr - vt * vt)
            return [vt, (vt * vt * vr - a * (2 * vr + vt / np.tan(th))) / (a - vt * vt)]
        hit = lambda th, y: y[1]
        hit.terminal = True
        s = solve_ivp(f, (b, 1e-3), [V * np.cos(b - turn), -V * np.sin(b - turn)], events=hit, rtol=1e-9, atol=1e-11)
        return s.t[-1], s.y[0, -1], m2, 1 + 2 * g / (g + 1) * (n * n - 1)
    b = brentq(lambda b: surface(b)[0] - half, np.arcsin(1 / M) + 0.005, 1.0)
    _, v, m2, p2 = surface(b)
    ms = np.sqrt(2 / (g - 1) / (1 / v ** 2 - 1))
    return p2 * ((1 + (g - 1) / 2 * m2 * m2) / (1 + (g - 1) / 2 * ms * ms)) ** (g / (g - 1))


@pytest.mark.parametrize("cone", [False, True])
def test_oblique_shock(tmp_path, cone):
    """Mach 2.5 on a 15 degree wedge (pressure ratio 2.468, exact) and cone (Taylor-Maccoll): the cut wall turns the gas."""
    h = 1.0 / 400
    xf, rf = np.arange(0, 1.0 + h / 2, h), np.arange(0, 0.7 + h / 2, h)
    a = 0.2
    poly = [(-0.1, 0.0), (a, 0.0), (1.2, (1.2 - a) * np.tan(np.radians(15.0))), (1.2, 1.0), (-0.1, 1.0)]
    if cone:
        poly = [(-0.1, -0.05)] + [(a - 0.05 / np.tan(np.radians(15.0)), -0.05)] + poly[2:]
    c = G.cut(xf, rf, poly, axisym=cone)
    if not cone:                                             # the line ahead of the wedge is a wall, not open
        c["A"][0, :, 2] = 0
        c["wall"] = np.stack([c["A"][..., 0] - c["A"][..., 1], c["A"][..., 2] - c["A"][..., 3]], -1)
        c["wall"][np.abs(c["wall"]) < 1e-9] = 0
    r, p = 0.1 / (0.287 * 0.3), 0.1
    u = 2.5 * np.sqrt(1.4 * p / r)
    G.write(tmp_path, xf, rf, c, still(len(rf) - 1, len(xf) - 1, r, u), left_fixed=1, fix_r=r, fix_u=u, fix_p=p)
    G.run(tmp_path, 4.0, 4.0)
    w = G.Saved(tmp_path).W
    x = 0.5 * (xf[1:] + xf[:-1])
    at = [w[np.flatnonzero(np.isfinite(w[:, i, 3]))[:3], i, 3].mean() / p for i in np.flatnonzero((x > 0.6) & (x < 0.9))]
    print("surface pressure ratio", np.mean(at), np.std(at))
    assert np.mean(at) == pytest.approx(cone_pressure(2.5, np.radians(15.0)) if cone else 2.468, rel=0.02)
