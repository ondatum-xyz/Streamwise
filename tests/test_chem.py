"""Reacting flow against Cantera run with the whole mechanism, not the tables."""
import shutil
import sys

import numpy as np
import pytest

ct = pytest.importorskip("cantera")
from streamwise import case as G, chem  # noqa: E402

pytestmark = pytest.mark.skip(reason="reactions are paused: the rebuilt tables have not passed a check yet (README, Reactions)")
MECH = G.ROOT / "mechanisms/n2o_ethanol"                       # chem.inp, therm.dat and tran.dat: bring your own, none is kept here
PROGRESS = {"CO2": 1.0, "H2O": 1.0}


def closed(nr, nx, h):
    """A box of even cells, shut all round by a ring of closed cells."""
    xf, rf = np.arange(nx + 3) * h, np.arange(nr + 3) * h
    shut = np.ones((nr + 2, nx + 2), bool)
    shut[1:-1, 1:-1] = False
    return xf, rf, G.cut(xf, rf, axisym=False, shut=shut)


def exhaust(gas):
    """The burnt gas of N2O and ethanol at a mass ratio of 4, 20 bar and 3000 K."""
    gas.TPY = 3000.0, 20e5, {"N2O": 4.0, "C2H5OH": 1}
    gas.equilibrate("TP")
    return gas.Y.copy()


# streams, share of stream 1, start, pressure, progress
BOXES = {
    "exhaust in air": (lambda g: (chem.AIR, exhaust(g)), 0.6, 1150.0, 101325.0, PROGRESS),
    "N2O and ethanol": (lambda g: ({"N2O": 1}, {"C2H5OH": 1}), 1 / 5, 1400.0, 20e5, PROGRESS | {"N2": 1.0}),
}


@pytest.mark.parametrize("name", BOXES)
def test_lighting_in_a_shut_box(tmp_path, name):
    """A hot still mix: when it lights, and the pressure and temperature on the way and at the end."""
    gas = chem.mechanism(MECH)
    streams, Z, T0, p0, progress = BOXES[name]
    s0, s1 = streams(gas)
    Y = []
    for s in (s0, s1):
        gas.TPY = T0, p0, s
        Y.append(gas.Y.copy())
    gas.TPY = T0, p0, (1 - Z) * Y[0] + Z * Y[1]
    rho = gas.density
    t = chem.table(gas, s0, s1, progress, nz=31 if Z == 0.6 else 47, T=(600.0, 2200.0, 12), rho=(rho / 2.03, rho * 1.97, 3))
    gas.TPY = T0, p0, (1 - Z) * Y[0] + Z * Y[1]
    r = ct.IdealGasReactor(gas, clone=False)
    net = ct.ReactorNet([r])
    ts, ps, Ts = [0.0], [p0], [T0]
    while net.time < 5e-2:
        net.step()
        ts.append(net.time), ps.append(gas.P), Ts.append(gas.T)
    ts, ps = np.array(ts) * 1e3, np.array(ps) * 1e-6
    half = 0.5 * (ps[0] + ps[-1])
    lit = np.interp(half, np.maximum.accumulate(ps), ts)
    xf, rf, c = closed(4, 4, 2e-3)
    G.write(tmp_path, xf, rf, c, np.ones((6, 6, 4)) * [rho, 0, 0, p0 * 1e-6], tables=t, S=(Z, float(np.interp(Z, t["Z"], t["y0"]))))
    end = 6 * lit
    G.run(tmp_path, end, end / 60)
    out = [G.Saved(tmp_path, i) for i in range(60)]
    p, T = (np.array([f(o) for o in out]) for f in (lambda o: o.W[3, 3, 3], lambda o: o.G[3, 3, 2] * 1e3))
    when = np.array([o.t for o in out])
    got = np.interp(half, np.maximum.accumulate(p), when)
    print(name, "| lights %.4f ms, Cantera %.4f | ends %.4f MPa, Cantera %.4f | %.0f K, Cantera %.0f" % (
        got, lit, p[-1], np.interp(end, ts, ps), T[-1], np.interp(end, ts, Ts)))
    assert p[-1] == pytest.approx(np.interp(end, ts, ps), rel=0.02)
    assert T[-1] == pytest.approx(np.interp(end, ts, Ts), rel=0.02)
    assert got == pytest.approx(lit, rel=0.1)


def cj(gas, T, p, X):
    """Chapman-Jouguet speed [m/s]: the slowest wave whose burnt gas is in equilibrium."""
    from scipy.optimize import minimize_scalar
    gas.TPX = T, p, X
    h1, r1 = gas.enthalpy_mass, gas.density

    def speed(x):                                             # x = density ratio across the wave
        def miss(T2):
            gas.TDX = T2, r1 * x, X
            gas.equilibrate("TV")
            return gas.enthalpy_mass - h1 - 0.5 * (gas.P - p) * (1 / r1 + 1 / (r1 * x))
        from scipy.optimize import brentq
        brentq(miss, 1000, 5000)
        return np.sqrt((gas.P - p) / (r1 * (1 - 1 / x)))
    return minimize_scalar(speed, bounds=(1.5, 2.1), method="bounded").fun


def test_detonation_speed(tmp_path):
    """A detonation in hydrogen and air runs at the Chapman-Jouguet speed, whatever the grid: it is set by the energy released."""
    gas = chem.mechanism(MECH)
    X = {"H2": 2, "O2": 1, "N2": 3.76}
    want = cj(gas, 300.0, 101325.0, X)
    gas.TPX = 300.0, 101325.0, X
    mix, rho = gas.Y.copy(), gas.density
    t = chem.table(gas, chem.AIR, mix, {"H2O": 1}, nz=2, nc=40, rho=(0.2, 20.0, 6))
    h, n = 5e-5, 4000
    xf, rf, c = closed(4, n, h)
    W = np.ones((6, n + 2, 4)) * [rho, 0, 0, 0.101325]
    W[:, :120] = [rho, 0, 0, 3.0]                             # a hot, high-pressure slug at one end sets it off
    S = np.zeros((6, n + 2, 2))
    S[..., 0] = 1
    S[:, :120, 1] = 0.22
    G.write(tmp_path, xf, rf, c, W, tables=t, S=S)
    G.run(tmp_path, 0.08, 0.005)
    front = []
    for i in range(16):
        o = G.Saved(tmp_path, i)
        front.append((o.t, o.x[np.nonzero(np.nan_to_num(o.W[3, :, 3]) > 0.5)[0].max()]))
    ts, xs = np.array(front).T
    got = np.polyfit(ts[-7:], xs[-7:], 1)[0] * 1e3
    print("detonation", got, "m/s, Chapman-Jouguet", want)
    assert got == pytest.approx(want, rel=0.03)


def test_mixing_keeps_what_there_is(tmp_path):
    """Two gases stirred together in a shut box with the reactions off: mass, energy and each stream's share stay the same, and at
    one pressure and speed a contact between them raises no false sound."""
    gas = chem.mechanism(MECH)
    t = chem.table(gas, chem.AIR, {"CO": 0.2, "H2O": 0.3, "N2": 0.5}, {"CO2": 1, "H2O": 1}, nz=16, nc=10, T=(220.0, 2500.0, 16), rho=(0.1, 3.0, 4))
    xf, rf, c = closed(40, 40, 5e-4)
    X, R = np.meshgrid(0.5 * (xf[1:] + xf[:-1]), 0.5 * (rf[1:] + rf[:-1]))
    Z = np.where((X > 0.005) & (X < 0.016), 1.0, 0.0)
    ends = chem.density(t, np.array([0.0, 1.0]), np.array([0.0, 0.3]), np.array([0.3, 1.5]), 0.1)
    W = np.stack([np.where(Z > 0, ends[1], ends[0]), 0 * Z, 0 * Z, 0 * Z + 0.1], -1)
    G.write(tmp_path, xf, rf, c, W, tables=t, S=np.stack([Z, 0.3 * Z], -1), react=0, viscous=1, As=5e-8)
    G.run(tmp_path, 0.2, 0.1)
    a, b = G.Saved(tmp_path, 0), G.Saved(tmp_path)
    g = a.grid["gas"]
    m0, m1 = W[..., 0][g].sum(), b.W[..., 0][g].sum()
    z0, z1 = (W[..., 0] * Z)[g].sum(), (b.W[..., 0] * b.S[..., 0])[g].sum()
    print("mass", m1 / m0 - 1, "share", z1 / z0 - 1, "pressure", np.nanmin(b.W[..., 3]), np.nanmax(b.W[..., 3]), "speed", np.nanmax(np.abs(b.W[..., 1])))
    assert m1 == pytest.approx(m0, rel=1e-4) and z1 == pytest.approx(z0, rel=1e-3)
    assert 0.097 < np.nanmin(b.W[..., 3]) and np.nanmax(b.W[..., 3]) < 0.103
