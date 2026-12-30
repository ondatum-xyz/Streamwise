"""Reactions worked out ahead of a run: a Chemkin mechanism in, look-up tables for the GPU out.

The flow carries two numbers for its make-up instead of every species:

* ``Z``, the share of the gas that came from stream 1 (the rest came from stream 0);
* ``Yc``, the progress of the reactions: a weighted sum of product mass fractions, made with the reactions' own rate.

For each Z, density and energy the two streams are mixed without reacting and burnt in a shut reactor with the full mechanism. Its
density and energy stay put while it burns, so the whole burn, from the bare mix to equilibrium, belongs to that one place in the
table: temperature, gas constant, heat capacity and the rate of Yc along it are the table's, and the flow, which carries density and
energy, reads them without a search. Energy includes the heat of formation, so burning needs no source of energy. A mix too cold to
light by itself is seeded with just enough of its own burnt gas, which is how a flame lights it.

Where the flow has more Yc than equilibrium allows (gas heated until it dissociates) it is drawn back at the rate measured there.

What this leaves out: make-ups off those burns (a third stream, another history), species that lag them (NO, soot), and the effect
of turbulent fluctuations on the mean rate (rates are taken at the mean state).
"""
from __future__ import annotations

import hashlib
import subprocess
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

AIR = {"O2": 0.2329, "N2": 0.7671}
RATE0 = 1e-3                                                 # rates are stored as sign * log(1 + |rate| / RATE0), 1/ms


def mechanism(inp, therm=None, tran=None):
    """A Cantera gas from Chemkin files (or a Cantera yaml). The conversion is kept by the files' content."""
    import cantera as ct
    inp = Path(inp)
    if inp.suffix in (".yaml", ".yml"):
        return ct.Solution(str(inp))
    if inp.is_dir():
        inp, therm, tran = inp / "chem.inp", inp / "therm.dat", inp / "tran.dat"
    files = [Path(f) for f in (inp, therm, tran) if f and Path(f).exists()]
    key = hashlib.sha256(b"".join(f.read_bytes() for f in files)).hexdigest()[:16]
    out = Path(tempfile.gettempdir()) / f"streamwise_{key}.yaml"
    if not out.exists():
        cmd = [sys.executable, "-m", "cantera.ck2yaml", f"--input={inp}", f"--output={out}", "--permissive", "--quiet"]
        cmd += [f"--thermo={therm}"] if therm and Path(therm).exists() else []
        cmd += [f"--transport={tran}"] if tran and Path(tran).exists() else []
        subprocess.run(cmd, check=True)
    return ct.Solution(str(out))


def mixed(gas, s0, s1, Z, p):
    """Set ``gas`` to the unburnt mix of two streams ``(T, Y)`` at share ``Z`` of stream 1; both must be at pressure ``p`` [Pa]."""
    h, Y = [], []
    for T, y in (s0, s1):
        gas.TPY = T, p, y
        h.append(gas.enthalpy_mass), Y.append(gas.Y.copy())
    gas.HPY = (1 - Z) * h[0] + Z * h[1], p, (1 - Z) * Y[0] + Z * Y[1]


def burn(gas, Yu, rho, e, w, nc, t_end=0.1):
    """Burn the mix ``Yu`` at density ``rho`` and energy ``e`` (SI): ``(y1, k, D, Y)`` with the equilibrium's progress, how fast the last
    of the way is made [1/ms], and at ``nc`` steps of progress, packed toward the start as squares, T, R, cv and rate (the solver's
    units), and the make-up."""
    import cantera as ct
    y0 = float(Yu @ w)

    def state():
        return np.r_[gas.T * 1e-3, ct.gas_constant / gas.mean_molecular_weight * 1e-3, gas.cv_mass * 1e-3,
                     (gas.net_production_rates * gas.molecular_weights * w).sum() / gas.density * 1e-3, gas.Y]

    gas.UVY = e, 1 / rho, Yu
    gas.equilibrate("UV", rtol=1e-8, max_steps=5000)
    end = state()
    end[3] = 0.0
    y1 = float(end[4:] @ w)
    span = y1 - y0

    def go(share):
        gas.UVY = e, 1 / rho, (1 - share) * Yu + share * end[4:]
        net = ct.ReactorNet([ct.IdealGasReactor(gas, clone=False)])
        net.rtol, net.atol = 1e-6, 1e-13
        ts, out = [0.0], [state()]
        while net.time < t_end and len(ts) < 4000:
            net.step()
            ts.append(net.time), out.append(state())
            if abs(out[-1][4:] @ w - y1) < 1e-3 * max(abs(span), 1e-4) and len(ts) > 20:
                break
        return np.array(ts) * 1e3, np.array(out)

    if span < 1e-3:                                          # nothing to burn: it only dissociates, or is there already
        ts, A = go(0.0)
        off = np.abs(A[:, 4:] @ w - y1)
        area = float(((off[1:] + off[:-1]) * np.diff(ts)).sum() / 2)
        return y1, (off[0] / area if area > 0 and off[0] > 1e-7 else 0.0), np.repeat(end[None, :4], nc, 0), np.repeat(end[None, 4:], nc, 0)
    for share in (0.0, 0.05, 0.1, 0.2, 0.3, 0.45, 0.6, 0.8):
        ts, A = go(share)
        c = (A[:, 4:] @ w - y0) / span
        if c.max() > 0.5 + 0.5 * share:
            break
    if c.max() > 1.03:
        raise ValueError(f"the progress passes its end by {c.max() - 1:.0%} and falls back: weigh in another product, such as N2 where "
                         "N2O is the oxidiser")
    late = c > 0.8
    k = float(np.median(A[late, 3] / (span * np.maximum(1 - c[late], 1e-3)))) if late.any() else 0.0
    A = A[np.r_[True, c[1:] > np.maximum.accumulate(c)[:-1] + 1e-7]]
    if share:                                                # the way up to the seeded mix is mixing alone
        first = []
        for s in np.linspace(0, share, 6)[:-1]:
            gas.UVY = e, 1 / rho, (1 - s) * Yu + s * end[4:]
            first.append(state())
        A = np.vstack([first, A])
    c = (A[:, 4:] @ w - y0) / span
    A = np.vstack([A[c < 0.999], end])
    c = np.r_[c[c < 0.999], 1.0]
    A[:, 3] = np.log1p(np.maximum(A[:, 3], 0) / RATE0)
    at = np.linspace(0, 1, nc) ** 2
    i = np.clip(np.searchsorted(c, at) - 1, 0, len(c) - 2)
    f = np.clip((at - c[i]) / np.maximum(c[i + 1] - c[i], 1e-12), 0, 1)[:, None]
    A = (1 - f) * A[i] + f * A[i + 1]
    A[:, 3] = RATE0 * np.expm1(A[:, 3])
    return y1, max(k, 0.0), A[:, :4], A[:, 4:]


def _share(job):
    import cantera as ct
    src, Yu, rhos, es, w, nc = job
    gas = ct.Solution(src)
    return [[burn(gas, Yu, r, e, w, nc) for e in es] for r in rhos]


def table(gas, s0, s1, progress, nz=31, nc=32, T=(220.0, 3400.0, 22), rho=(0.02, 20.0, 7), workers=4):
    """Tables for the mix of the make-ups ``s0`` and ``s1`` (by mass), in the solver's units. ``progress``: the species whose mass
    fractions, by weight, make Yc; it must grow all the way as the mix burns. ``T``: the coldest and hottest the two streams are met
    at before burning [K] and the number of energies between; ``rho``: the density likewise [kg/m3], by equal ratios."""
    w = np.zeros(gas.n_species)
    for k, v in progress.items():
        w[gas.species_index(k)] = v
    Y, ends = [], []
    for y in (s0, s1):
        gas.TPY = 300.0, 1e5, y
        Y.append(gas.Y.copy())
        ends.append([])
        for q in T[:2]:
            gas.TPY = q, 1e5, Y[-1]
            ends[-1].append(gas.int_energy_mass)
    ends = np.array(ends)                                    # [stream, lowest or highest]
    Z, rhos = np.linspace(0, 1, nz), np.geomspace(*rho)
    jobs = []
    for z in Z:
        lo, hi = (1 - z) * ends[0] + z * ends[1]
        jobs.append((gas.source, (1 - z) * Y[0] + z * Y[1], rhos, np.linspace(lo, hi, T[2]), w, nc))
    with ProcessPoolExecutor(workers) as ex:
        got = list(ex.map(_share, jobs))
    pick = lambda n: np.array([[[c[n] for c in b] for b in a] for a in got])
    return dict(Z=Z, rho=rhos, ends=ends * 1e-6, y0=(1 - Z) * (Y[0] @ w) + Z * (Y[1] @ w), y1=pick(0), k=pick(1), D=pick(2),
                Y=pick(3).astype("f4"), species=np.array(gas.species_names), weight=w)


def save(out, t):
    """Write the tables as the solver reads them; returns the ``case.txt`` entries."""
    D = t["D"].copy()
    D[..., 3] = np.log1p(D[..., 3] / RATE0)
    end = np.stack([t["y1"], np.log1p(t["k"])], -1)
    np.concatenate([t["y0"], end.ravel(), D.ravel()]).astype("<f4").tofile(Path(out) / "chem.bin")
    np.savez_compressed(Path(out) / "chem.npz", **t)
    nz, nd, ne, nc, _ = D.shape
    lr = np.log(t["rho"])
    return dict(chem=1, nz=nz, nc=nc, ne=ne, nd=nd, lr0=float(lr[0]), dlr=float(lr[1] - lr[0]), elo0=t["ends"][0, 0], elo1=t["ends"][1, 0],
                ehi0=t["ends"][0, 1], ehi1=t["ends"][1, 1])


def look(t, Z, Yc, rho, e):
    """``(at, c)``: ``at(array)`` interpolates an array whose first four axes are Z, density, energy and progress; ``c`` is the progress
    made, 0 to 1. The same steps as the shader's."""
    Z, Yc, rho, e = np.broadcast_arrays(*(np.asarray(v, float) for v in (Z, Yc, rho, e)))
    nz, nd, ne, nc = t["D"].shape[:4]

    def split(q, n):
        q = np.clip(q, 0, n - 1)
        i = np.clip(q.astype(int), 0, n - 2)
        return i, q - i
    z = np.clip(Z, 0, 1)
    lo, hi = ((1 - z) * t["ends"][0, n] + z * t["ends"][1, n] for n in (0, 1))
    lr = np.log(t["rho"])
    parts = [split(z * (nz - 1), nz), split((np.log(rho) - lr[0]) / (lr[1] - lr[0]), nd), split((e - lo) / (hi - lo) * (ne - 1), ne)]
    corner = []
    for n in range(8):
        i, wt = [], 1.0
        for b, (j, f) in enumerate(parts):
            up = n >> b & 1
            i.append(j + up)
            wt = wt * (f if up else 1 - f)
        corner.append((*i, wt))
    y0 = np.interp(z, t["Z"], t["y0"])
    y1 = sum(wt * t["y1"][a, b, d] for a, b, d, wt in corner)
    span = y1 - y0
    c = np.where(span > 1e-4, np.clip((Yc - y0) / np.maximum(span, 1e-4), 0, 1), 1.0)
    j = np.clip((np.sqrt(c) * (nc - 1)).astype(int), 0, nc - 2)
    g = (c * (nc - 1) ** 2 - j * j) / (2 * j + 1)

    def at(A):
        s = (...,) + (None,) * (A.ndim - 4)
        return sum(wt[s] * ((1 - g[s]) * A[a, b, d, j] + g[s] * A[a, b, d, j + 1]) for a, b, d, wt in corner)
    return at, c


def thermo(t, Z, Yc, rho, p):
    """``(gamma, e0, T, R, e)`` at density and pressure (solver's units): near there, energy = p / (rho (gamma - 1)) + e0."""
    Z, Yc, rho, p = np.broadcast_arrays(*(np.asarray(v, float) for v in (Z, Yc, rho, p)))
    z = np.clip(Z, 0, 1)
    e = ((1 - z) * t["ends"][0].mean() + z * t["ends"][1].mean())
    for _ in range(25):
        T, R, cv = np.moveaxis(look(t, Z, Yc, rho, e)[0](t["D"][..., :3]), -1, 0)
        step = (p / (rho * R) - T) * cv
        e = e + step
        if np.abs(step).max() < 1e-7:
            break
    return 1 + R / cv, e - cv * T, T, R, e


def density(t, Z, Yc, T, p):
    """Density at temperature ``T`` [1000 K] and pressure ``p``."""
    Z, Yc, T, p = np.broadcast_arrays(*(np.asarray(v, float) for v in (Z, Yc, T, p)))
    rho = p / (0.29 * T)
    for _ in range(25):
        rho = rho * (thermo(t, Z, Yc, rho, p)[2] / T)
    return rho


def species(t, Z, Yc, rho, e, *names):
    """Mass fractions of ``names`` in the flow, from the table's make-ups."""
    at, _ = look(t, Z, Yc, rho, e)
    n = list(t["species"])
    return [at(t["Y"][..., n.index(k)]) for k in names]
