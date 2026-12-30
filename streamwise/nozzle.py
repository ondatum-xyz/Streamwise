"""Flow through a chamber and nozzle, and out into still air: Mach number, thrust, separation and heat, from the wall's outline.

    from streamwise import nozzle
    case = nozzle.write(out, x, r, Pc=2e6, Tc=3000, W=25, gamma=1.2, Pa=101325)      # x, r [m]: inner wall, chamber to exit
    nozzle.settle(out)                                                                      # marches until the thrust stops moving
    print(nozzle.report(out)); nozzle.draw(out, "mach.png")

The gas is ideal and does not react: gamma is one number, so give the value that suits the expansion, not only the chamber. Viscous with
k-omega SST and log-law walls by default (``laminar=True`` for throats at low Reynolds number, ``inviscid=True`` to compare with
one-dimensional theory). The gas enters at the chamber's stagnation state through the first upright face, so mass flow is a result.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import case as C

RU, G0 = 8314.462618, 9.80665


def ideal(gamma, eps, ratio=None):
    """Exit Mach number, exit over chamber pressure, and vacuum thrust coefficient of one-dimensional flow at area ratio ``eps``."""
    from scipy.optimize import brentq
    g = gamma
    area = lambda M: (2 / (g + 1) * (1 + (g - 1) / 2 * M * M)) ** ((g + 1) / 2 / (g - 1)) / M
    M = brentq(lambda m: area(m) - eps, 1.0, 60.0) if eps > 1 + 1e-9 else 1.0
    pe = (1 + (g - 1) / 2 * M * M) ** (-g / (g - 1))
    cf = np.sqrt(2 * g * g / (g - 1) * (2 / (g + 1)) ** ((g + 1) / (g - 1)) * (1 - pe ** ((g - 1) / g))) + pe * eps
    return M, pe, cf


def cstar(gamma, W, Tc):
    g = gamma
    return np.sqrt(RU / W * Tc / g) * (2 / (g + 1)) ** (-(g + 1) / 2 / (g - 1))


def write(out, x, r, *, Pc, Tc, W, gamma, Pa=101325.0, mu=None, Pr=0.7, Tw=700.0, across=30, plume=None, laminar=False, inviscid=False):
    """Write the case. ``across``: cells over the throat's radius. ``mu`` [Pa s] at ``Tc`` (default: a hot combustion gas's,
    1.18e-7 W^0.5 T^0.6 kg/m/s by Bartz). ``plume``: exit radii of open air downstream; None stops the grid just past the exit when
    the ambient is a vacuum or nearly, else 12. A vacuum is run at the lowest pressure the solver holds and the thrust corrected."""
    x, r = np.asarray(x, float), np.asarray(r, float)
    assert (np.diff(x) > 0).all() and len(x) == len(r), "the wall must run downstream, one radius for each x"
    k = int(np.argmin(r))
    rt, re, xe = r[k], r[-1], x[-1]
    eps = (re / rt) ** 2
    M, pe, _ = ideal(gamma, eps)
    air = max(Pa, 0.03 * pe * Pc)                            # below this the plume no longer reaches the nozzle
    if plume is None:
        plume = 12.0 if Pa > 0.05 * pe * Pc else 1.5
    h = rt / across
    far, side = xe + plume * 2 * re, max(2.5, 0.4 * plume) * re
    # fine through the throat, then as coarse as the widening nozzle allows
    size = lambda s: h * np.clip(np.interp(s, x, r, right=re) / rt, 1.0, 3.0)
    f = [x[k]]
    while f[-1] < far:
        s = f[-1]
        f.append(s + (size(s) if s < xe + re else min((f[-1] - f[-2]) * 1.03, 0.25 * re)))
    b = [x[k]]
    while b[-1] > x[0]:
        b.append(b[-1] - min(h * 1.02 ** len(b), 3 * h))
    xf = np.r_[b[:0:-1], f]
    i0 = int(np.argmin(np.abs(xf - x[0])))
    xf = xf[i0:]
    x0 = xf[0]
    top = max(r.max(), re)
    rf = [0.0]
    while rf[-1] < side:
        s = rf[-1]
        rf.append(s + (h if s < 1.3 * rt else min((s - rf[-2]) * 1.03, 3 * h if s < 1.1 * top else 0.25 * re)))
    rf = np.array(rf)
    y1 = side + 1.0
    poly = [(x0 - 1, -1.0), (far + 1, -1.0), (far + 1, y1), (xe, y1), (xe, re), *zip(x[::-1][1:], r[::-1][1:]), (x0 - 1, r[0])]
    c = C.cut(xf, rf, np.array(poly))                        # the air's near side is the exit plane: a flat, slippery wall outside the lip
    xc, rc = 0.5 * (xf[1:] + xf[:-1]), 0.5 * (rf[1:] + rf[:-1])
    X, Y = np.meshgrid(xc, rc)
    from scipy.spatial import cKDTree
    pts = np.concatenate([np.linspace(p, q, max(2, int(np.hypot(*(np.subtract(q, p))) / (0.05 * h)))) for p, q in zip(np.c_[x, r][:-1], np.c_[x, r][1:])])
    d = cKDTree(pts).query(np.c_[X.ravel(), Y.ravel()], workers=2)[0].reshape(X.shape)
    d = np.where(c["wall"].any(-1), np.maximum(d, 0.35 * np.minimum(np.diff(xf), np.diff(rf)[:, None])), d)
    R = RU / W * 1e-3
    P, T = Pc * 1e-6, Tc * 1e-3
    mu = mu or 1.184e-7 * W ** 0.5 * Tc ** 0.6
    Ts = 0.24
    # start: one-dimensional flow to the exit, then still air
    A = (np.interp(xc, x, r, right=re) / rt) ** 2
    ms = np.geomspace(1e-4, 1, 400), np.linspace(1, 12, 800)
    ar = lambda m: (2 / (gamma + 1) * (1 + (gamma - 1) / 2 * m * m)) ** ((gamma + 1) / 2 / (gamma - 1)) / m
    Mx = np.where(xc < x[k], np.interp(-A, -ar(ms[0]), ms[0]), np.interp(A, ar(ms[1]), ms[1]))
    f = 1 + (gamma - 1) / 2 * Mx ** 2
    inside = X < xe
    p = np.where(inside, P * f ** (-gamma / (gamma - 1)), air * 1e-6)
    t = np.where(inside, T / f, 0.3)
    u = np.where(inside, Mx * np.sqrt(gamma * R * T / f), 0.0)
    slope = np.interp(xc, x, np.gradient(r, x)) * Y / np.interp(xc, x, r)
    K = np.stack([np.maximum(1e-4 * u * u, 1e-9), np.maximum(u, 0.01) / (0.05 * rt) * 0.1], -1)
    q = dict(viscous=int(not inviscid), turb=int(not (inviscid or laminar)), g=gamma, R=R, Pr=Pr, As=mu * 1e-3 * (T + Ts) / T ** 1.5, Ts=Ts, Tw=Tw * 1e-3,
             pa=air * 1e-6, Ta=0.3, hush=20 * re / 0.347, k_far=1e-9, w_far=1e-2, stag=1, fix_r=P / (R * T), fix_p=P, k_in=1e-4 * u[0].max() ** 2 + 1e-9,
             w_in=0.1 * max(u[0].max(), 0.01) / (0.05 * rt))
    C.write(out, xf, rf, c, np.stack([p / (R * t), u, u * slope * inside, p], -1), K, dist=d, **q)
    rec = dict(Pc=Pc, Tc=Tc, W=W, gamma=gamma, Pa=Pa, air=air, rt=rt, re=re, xe=xe, xt=x[k], eps=eps, mu=mu, Tw=Tw, across=across, laminar=laminar, inviscid=inviscid,
               x=list(x), r=list(r), Re_throat=2 * rt * Pc / cstar(gamma, W, Tc) / mu, cells=int(c["gas"].sum()))
    (Path(out) / "nozzle.json").write_text(json.dumps(rec))
    return rec


def measure(out, which=-1, mean=False):
    """Mass flow, thrust and coefficients of a save, from the flow through the exit plane and, as a check, the forces on the walls."""
    s, n = C.Saved(out, which), json.loads((Path(out) / "nozzle.json").read_text())
    W = s.M if mean else s.W
    g = s.grid
    xf = g["xf"]
    i = int(np.searchsorted(xf, n["xe"] - 1e-9)) - 1                              # last cells wholly inside the nozzle
    i -= xf[i + 1] > n["xe"] + 1e-9

    def across(i):                                                                 # the flow through the upright face between cells i - 1 and i
        a = 2 * np.pi * g["A"][:, i, 0]
        w = np.stack([np.where(np.isnan(W[:, i - 1]), W[:, i], W[:, i - 1]), np.where(np.isnan(W[:, i]), W[:, i - 1], W[:, i])])
        return a, *np.nan_to_num(np.moveaxis(w.mean(0), -1, 0))
    a, r, u, v, p = across(i)
    md = 1e3 * (r * u * a).sum()
    F = 1e6 * ((r * u * u + p) * a).sum()                                          # into a vacuum
    At, Ae = np.pi * n["rt"] ** 2, np.pi * n["re"] ** 2
    a0, r0, u0, v0, p0 = across(2)
    m0 = 1e3 * (r0 * u0 * a0).sum()
    b = C.walls(s, W=W)
    on = (b["i"] >= 2) & (b["i"] < i)
    push = -2 * np.pi * (b["p"] * b["n"][:, 0])[on].sum()                          # the walls' pressure force forward is minus p times the outward area
    drag = 0.0
    if "shear" in b:
        drag = 2 * np.pi * (b["shear"] * np.hypot(*b["n"].T))[on].sum()
    Fw = 1e6 * ((r0 * u0 * u0 + p0) * a0).sum() + push - drag
    T = p / np.maximum(r, 1e-9) / (RU / n["W"] * 1e-3)
    M = np.where(r > 0, np.hypot(u, v) / np.sqrt(n["gamma"] * np.maximum(T, 1e-9) * RU / n["W"] * 1e-3), 0)
    Me, pe, cf1 = ideal(n["gamma"], n["eps"])
    md1 = n["Pc"] * At / cstar(n["gamma"], n["W"], n["Tc"])
    return {k: float(v) for k, v in dict(t_ms=s.t, mdot=md, mdot_in=m0, mdot_ideal=md1, Cd=m0 / md1, thrust_vac=F, thrust=F - n["Pa"] * Ae, thrust_from_walls_vac=Fw, isp=(F - n["Pa"] * Ae) / md / G0, isp_vac=F / md / G0,
                Cf_vac=F / n["Pc"] / At, Cf=(F - n["Pa"] * Ae) / n["Pc"] / At, Cf_vac_ideal=cf1, Cf_efficiency_vac=F / md / (cf1 * cstar(n["gamma"], n["W"], n["Tc"])),
                exit_mach_mean=float((M * r * u * a).sum() / (r * u * a).sum()), exit_mach_ideal=Me, exit_p_mean=1e6 * float((p * a).sum() / a.sum()), exit_p_ideal=pe * n["Pc"], exit_reversed=a[u < 0].sum() / a.sum()).items()}


def separation(out, which=-1, mean=False):
    """Where along the wall the gas beside it first runs backward past the throat, as x [m], or None."""
    s, n = C.Saved(out, which), json.loads((Path(out) / "nozzle.json").read_text())
    b, W = C.walls(s), s.M if mean else s.W
    on = (b["x"] > n["xt"] + 0.3 * n["rt"]) & (b["x"] < n["xe"] - 0.2 * n["rt"])                 # not the lip, where the gas turns outward
    back = b["x"][on][W[b["j"], b["i"], 1][on] < 0]
    return float(back.min()) if len(back) else None


def settle(out, tol=5e-4, most=40, cfl=0.4):
    """March in goes of one flow-through time until mass flow and thrust each move less than ``tol`` over a go, twice running.
    Settled only if mass in and out also agree to 1 %."""
    out = Path(out)
    n = json.loads((out / "nozzle.json").read_text())
    s = C.Saved(out, -1) if list(out.glob("out_*.bin")) else None
    go = (n["xe"] - n["x"][0]) / (0.5 * cstar(n["gamma"], n["W"], n["Tc"]) * 1e-3)
    last, calm, log = None, 0, []
    for k in range(1, most + 1):
        C.run(out, k * go, go, cfl)
        m = measure(out)
        log.append(dict(m, sep=separation(out)))
        if last:
            calm = calm + 1 if max(abs(m[q] / last[q] - 1) for q in ("mdot", "thrust_vac")) < tol else 0
        last = m
        if calm == 2:
            break
        C.resume(out)
    gap = abs(last["mdot"] / last["mdot_in"] - 1)                                 # steady is not enough: what goes in must come out
    done = calm == 2 and gap < 0.01
    (out / "settle.json").write_text(json.dumps(dict(settled=done, steady=calm == 2, mass_gap=gap, goes=log), indent=1))
    return done


def report(out):
    """The settled answer as a dictionary: ``measure``, separation, whether it settled, and the wall's peak heat flux."""
    m = measure(out) | dict(separation_x=separation(out), settled=json.loads((Path(out) / "settle.json").read_text())["settled"])
    b, n = C.walls(C.Saved(out)), json.loads((Path(out) / "nozzle.json").read_text())
    if "heat" in b:
        on = b["x"] < n["xe"]
        near = np.abs(b["x"] - n["xt"]) < 0.5 * n["rt"]
        m |= dict(heat_throat=float(np.median(b["heat"][near])), heat_peak=float(np.percentile(b["heat"][on], 98)))
        if "yplus" in b:
            m["yplus_throat"] = float(np.median(b["yplus"][near]))
    return m | {k: n[k] for k in ("Re_throat", "cells", "across", "eps", "Pa", "air")}


def wall_line(out, which=-1, bins=80):
    """Along the wall in even steps of x: pressure [Pa], heat [W/m2], Mach number just off it."""
    s, n = C.Saved(out, which), json.loads((Path(out) / "nozzle.json").read_text())
    b = C.walls(s)
    e = np.linspace(n["x"][0], n["xe"], bins + 1)
    k = np.digitize(b["x"], e) - 1
    a = np.hypot(*b["n"].T)
    mean = lambda v: np.array([np.average(v[k == q], weights=a[k == q]) if (k == q).any() else np.nan for q in range(bins)])
    return dict(x=0.5 * (e[1:] + e[:-1]), p=mean(b["p"]), heat=mean(b["heat"]) if "heat" in b else None)


def draw(out, picture, title=""):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    s, n = C.Saved(out), json.loads((Path(out) / "nozzle.json").read_text())
    R = RU / n["W"] * 1e-3
    M = np.hypot(s.W[..., 1], s.W[..., 2]) / np.sqrt(n["gamma"] * s.W[..., 3] / s.W[..., 0])
    fig, (a, b) = plt.subplots(2, 1, figsize=(12, 8), layout="constrained", height_ratios=[1.5, 1])
    g = s.grid
    end = min(n["xe"] + 8 * n["re"], g["xf"][-1])
    top = 1.2 * max(max(n["r"]), 1.4 * n["re"])
    for sgn in (1, -1):
        h = a.pcolormesh(g["xf"] * 1e3, sgn * g["rf"] * 1e3, M, cmap="viridis", vmin=0, vmax=np.nanpercentile(M, 99.8), rasterized=True)
        a.plot(np.array(n["x"]) * 1e3, sgn * np.array(n["r"]) * 1e3, color="0.2", lw=1.5)
    a.set(xlim=(n["x"][0] * 1e3, end * 1e3), ylim=(-top * 1e3, top * 1e3), aspect="equal", ylabel="Radius, mm", facecolor="0.85")
    a.set_title(title or "Mach number", loc="left"), fig.colorbar(h, ax=a, label="Mach number", shrink=0.8)
    w = wall_line(out)
    f = [ideal(n["gamma"], max((np.interp(q, n["x"], n["r"]) / n["rt"]) ** 2, 1))[1] if q > n["xt"] else np.nan for q in w["x"]]
    b.semilogy(w["x"] * 1e3, w["p"] / n["Pc"], color="#08519c", lw=2, label="Wall, this solver"), b.semilogy(w["x"] * 1e3, f, "--", color="0.4", label="One-dimensional")
    b.axhline(n["Pa"] / n["Pc"], color="#cb181d", lw=1) if n["Pa"] > 0 else None
    b.set(xlabel="Distance along the axis, mm", ylabel="Wall pressure / chamber pressure", xlim=(n["x"][0] * 1e3, n["xe"] * 1e3)), b.legend(frameon=False)
    fig.savefig(picture, dpi=110)
    plt.close(fig)
