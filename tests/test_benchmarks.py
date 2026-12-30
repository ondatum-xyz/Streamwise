"""The benchmark cases Fluidcraft (github.com/Assistance-Systems/Fluidcraft) publishes for its density-based solver, set up from
their descriptions and run here. Its published figures stand beside ours; the exact answers are what both are held to."""
import numpy as np
import pytest

from streamwise import case as G
from tests.test_flow import pytestmark  # noqa: F401


def sod(x, t, g=1.4):
    """Density of Sod's tube, exact, and the pressure between the fan and the shock."""
    from scipy.optimize import brentq
    rl, pl, rr, pr = 1.0, 1.0, 0.125, 0.1
    al, ar = np.sqrt(g * pl / rl), np.sqrt(g * pr / rr)
    fl = lambda p: 2 * al / (g - 1) * ((p / pl) ** ((g - 1) / 2 / g) - 1)
    fr = lambda p: (p - pr) * np.sqrt(2 / (g + 1) / rr / (p + (g - 1) / (g + 1) * pr))
    p = brentq(lambda q: fl(q) + fr(q), 0.1, 1.0)
    u, k = fr(p), (g - 1) / (g + 1)
    r1, r2 = rl * (p / pl) ** (1 / g), rr * (p / pr + k) / (k * p / pr + 1)
    s = ar * np.sqrt((g + 1) / 2 / g * p / pr + (g - 1) / 2 / g)
    z = (x - 0.5) / t
    fan = rl * (2 / (g + 1) - k / al * z) ** (2 / (g - 1))
    return np.select([z < -al, z < u - al * (p / pl) ** ((g - 1) / 2 / g), z < u, z < s], [rl, fan, r1, r2], rr), p


@pytest.mark.parametrize("n,theirs", [(200, 0.0034), (400, 0.0018)])
def test_sod(tmp_path, n, theirs):
    xf, rf = np.linspace(0, 1, n + 3), np.arange(7) / n
    shut = np.zeros((6, n + 2), bool)
    shut[[0, -1]] = shut[:, [0, -1]] = True
    x = 0.5 * (xf[1:] + xf[:-1])
    W = np.broadcast_to(np.where(x[:, None] < 0.5, [1.0, 0, 0, 1.0], [0.125, 0, 0, 0.1]), (6, n + 2, 4))
    G.write(tmp_path, xf, rf, G.cut(xf, rf, axisym=False, shut=shut), W)
    G.run(tmp_path, 0.2, 0.2)
    w = G.Saved(tmp_path).W[2, 1:-1]
    # cells astride the start's jump hold one side or the other, so the membrane is where the last left cell ends
    at = xf[1:][x < 0.5].max()
    x = x[1:-1]
    exact, p = sod(x + 0.5 - at, 0.2)
    err = np.abs(w[:, 0] - exact).mean()
    mid = w[(x > 0.55) & (x < 0.62), 3].mean()
    print(f"Sod, {n} cells: density error {err:.4f} (Fluidcraft {theirs}), plateau pressure {mid / p - 1:+.3%}")
    assert err < 1.5 * theirs and mid == pytest.approx(p, rel=2e-3)


@pytest.mark.parametrize("n", [90, 360])
def test_ramp(tmp_path, n):
    """Mach 2 on a 10 degree ramp: pressure ratio 1.7066, exact. Fluidcraft, whose cells follow the ramp: 1.7067 at 90 x 60."""
    h = 1.5 / n
    xf, rf = np.arange(n + 1) * h, np.arange(2 * n // 3 + 1) * h
    c = G.cut(xf, rf, [(-0.1, 0.0), (0.5, 0.0), (1.7, 1.2 * np.tan(np.radians(10.0))), (1.7, 1.2), (-0.1, 1.2)], axisym=False)
    c["A"][0, :, 2] = 0
    c["wall"] = np.stack([c["A"][..., 0] - c["A"][..., 1], c["A"][..., 2] - c["A"][..., 3]], -1)
    c["wall"][np.abs(c["wall"]) < 1e-9] = 0
    p = 0.1
    r = p / (0.287 * 0.3)
    u = 2 * np.sqrt(1.4 * p / r)
    G.write(tmp_path, xf, rf, c, np.ones((len(rf) - 1, n, 4)) * [r, u, 0, p], left_fixed=1, fix_r=r, fix_u=u, fix_p=p)
    G.run(tmp_path, 8.0, 8.0)
    w, x = G.Saved(tmp_path).W, 0.5 * (xf[1:] + xf[:-1])
    got = np.mean([w[np.flatnonzero(np.isfinite(w[:, i, 3]))[:3], i, 3].mean() / p for i in np.flatnonzero((x > 0.8) & (x < 1.4))])
    off = np.mean([w[np.flatnonzero(np.isfinite(w[:, i, 3]))[4:7], i, 3].mean() / p for i in np.flatnonzero((x > 1.0) & (x < 1.4))])
    print(f"Ramp, {n} cells long: pressure ratio at the wall {got:.4f} ({got / 1.7066 - 1:+.2%}), just off it {off:.4f} ({off / 1.7066 - 1:+.2%}); "
          "exact 1.7066, Fluidcraft at the wall 1.7067")
    assert got == pytest.approx(1.7066, rel=0.01)


def van_driest(M, f, Rt, mu, g=1.4, r=0.9):
    """Skin friction on a flat plate from Van Driest II with Karman and Schoenherr's low-speed law, at momentum Reynolds number Rt."""
    m = r * (g - 1) / 2 * M * M
    a, b = np.sqrt(m / f), (1 + m - f) / f
    s = np.sqrt(b * b + 4 * a * a)
    Fc = m / (np.arcsin((2 * a * a - b) / s) + np.arcsin(b / s)) ** 2
    L = np.log10(Rt * mu(1.0) / mu(f))
    return 1 / (17.08 * L * L + 25.11 * L + 6.012) / Fc


@pytest.mark.parametrize("M,f", [(2.0, 1.712), (5.0, 5.45), (5.0, 1.09)])
@pytest.mark.parametrize("cold", [0, 1])
def test_plate(tmp_path, M, f, cold):
    """NASA's supersonic flat plates (15 million per metre, 300 K; wall at f times that) against Van Driest II. The last has a cold
    wall, where the density taken in the wall law matters most."""
    xf, rf = np.linspace(0, 1.6, 161), G.spaced(0, 0.024, 4e-4, None, 0.7, 1.12)      # so tall that the front edge's shock leaves for good
    c = G.cut(xf, rf, axisym=False)
    c["A"][0, :, 2] = 0
    c["wall"][0, :, 1] = -c["A"][0, :, 3]
    c["wall"][..., 0] = 0
    c["wall"][1:] = 0
    y = 0.5 * (rf[1:] + rf[:-1])
    p, T, R, Ts = 0.02, 0.3, 0.287, 0.1104
    r = p / (R * T)
    u = M * np.sqrt(1.4 * R * T)
    mu = lambda t: (t * T) ** 1.5 / (t * T + Ts)
    k, w = 1e-5 * u * u, 1e-5 * r * u * u / (0.01 * r * u / 15e6)
    shape = c["gas"].shape
    G.write(tmp_path, xf, rf, c, np.ones((*shape, 4)) * [r, u, 0, p], np.ones((*shape, 2)) * [k, w], dist=np.broadcast_to(y[:, None], shape),
            viscous=1, turb=1, cold=cold, As=r * u / 15e6 / mu(1.0), Ts=Ts, Tw=f * T, left_fixed=1, fix_r=r, fix_u=u, fix_p=p, pa=p, Ta=T, k_far=k, w_far=w)
    end = 5 * 1.6 / u
    G.run(tmp_path, end, end / 5)
    off = []
    for which, at in ((-2, 1.3), (-1, 0.8), (-1, 1.3)):
        s = G.Saved(tmp_path, which)
        b = G.walls(s)
        i = int(np.argmin(np.abs(s.x - at)))
        n = 60
        ue, re = s.W[n, i, 1], s.W[n, i, 0]
        e = s.W[:n, i, 0] * s.W[:n, i, 1] / (re * ue) * (1 - s.W[:n, i, 1] / ue)
        Rt = 15e6 * (e * np.diff(rf)[:n]).sum()
        cf, ref = b["shear"][b["i"] == i][0] / (0.5e6 * re * ue * ue), van_driest(M, f, Rt, mu)
        off.append(cf / ref - 1)
        print(f"Plate, Mach {M:g}, wall {f:g} T, cold={cold}, t {s.t * u / 1.6:.0f} x {at}: friction {cf:.5f}, Van Driest II {ref:.5f} ({cf / ref - 1:+.1%}); Re_theta {Rt:.0f}, y+ {b['yplus'][i]:.0f}")
    if not cold:                                             # a first cell under y+ 30 sits where neither law holds
        assert np.abs(off).max() < (0.12 if b["yplus"].min() > 30 else 0.25)


def test_edge_lets_sound_out(tmp_path):
    """A pressure pulse meets an outer edge: held at ambient it all comes back, upside down; hushed, almost none does."""
    back = {}
    for hush in (0.0, 3.0):
        xf, rf = np.linspace(0, 1, 401), np.linspace(0, 0.02, 9)
        shut = np.zeros((8, 400), bool)
        shut[[0, -1]] = True
        x = 0.5 * (xf[1:] + xf[:-1])
        d = 0.02 * np.exp(-((x - 0.6) / 0.05) ** 2)               # a wave going right
        r0 = 0.1 / (0.287 * 0.3)
        a = np.sqrt(1.4 * 0.1 / r0)
        line = np.stack([r0 * (1 + d / 1.4), a * d / 1.4, 0 * x, 0.1 * (1 + d)], -1)
        G.write(tmp_path, xf, rf, G.cut(xf, rf, axisym=False, shut=shut), np.broadcast_to(line, (8, 400, 4)), hush=hush)
        G.run(tmp_path, 0.8 / a, 0.8 / a)
        back[hush] = np.abs(G.Saved(tmp_path).W[4, :, 3] / 0.1 - 1).max() / 0.02
    print("share of a sound wave thrown back:", back)
    assert back[0.0] > 0.7 and back[3.0] < 0.05
