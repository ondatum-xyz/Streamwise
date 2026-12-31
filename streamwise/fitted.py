"""A nozzle on a mesh that follows its wall: thin wall layers, a smooth start, and cells split where the shocks turn out to be.

    from streamwise import fitted
    m = fitted.solve(out, x, r, Pc=2e6, Tc=3000, W=25, gamma=1.2, Pa=101325, Tw=700)       # x, r [m]: chamber to exit
    print(fitted.report(out, m)); fitted.draw(out, m, "mach.png")

The gas, the walls and the numbers reported are those of ``nozzle``. ``yplus`` is the first cell centre's: 1 carries the flow to the wall
itself (what heat flux wants), 30 and up leans on the wall law and is quicker. Marched with each cell on its own time step, so an answer
counts only once settled; a flow that never settles (deep separation) needs ``nozzle``, which keeps true time.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import mesh as G
from .nozzle import G0, RU, cstar, ideal


def _stations(x0, x1, size):
    s = np.linspace(x0, x1, 4001)
    c = np.r_[0, np.cumsum(np.diff(s) / size(0.5 * (s[1:] + s[:-1])))]
    return np.interp(np.linspace(0, c[-1], max(int(np.ceil(c[-1])), 2) + 1), c, s)


def _mach(ratio, gamma, fast):
    """Mach number where the passage is ``ratio`` of the sonic one."""
    a = np.maximum(ratio, 1.0)
    ar = lambda m: (2 / (gamma + 1) * (1 + (gamma - 1) / 2 * m * m)) ** ((gamma + 1) / 2 / (gamma - 1)) / m
    lo, hi = np.geomspace(1e-4, 1, 600), np.linspace(1, 15, 1500)
    return np.where(fast, np.interp(a, ar(hi), hi), np.interp(-a, -ar(lo), lo))


def setup(x, r, *, Pc, Tc, W, gamma, Pa=101325.0, mu=None, Pr=0.7, Tw=700.0, across=16, yplus=1.0, grow=1.25, plume=None, laminar=False, inviscid=False, deep=2, coarse=0,
          stir=None):
    """The mesh and the case's numbers. ``across``: even cells over the throat's radius before any split; ``grow``: each wall layer
    over the last, at the throat. ``stir``: how turbulent the chamber's gas is, ``(share of its speed, eddy size [m])``; almost calm
    unless said, which reads a chamber wall's heat about 11 % low against a lively one."""
    x, r = np.asarray(x, float), np.asarray(r, float)
    assert (np.diff(x) > 0).all() and len(x) == len(r), "the wall must run downstream, one radius for each x"
    k = int(np.argmin(r))
    rt, re, xt, xe = r[k], r[-1], x[k], x[-1]
    eps = (re / rt) ** 2
    M, pe, _ = ideal(gamma, eps)
    air = max(Pa, 0.03 * pe * Pc)
    if plume is None:
        plume = 12.0 if Pa > 0.05 * pe * Pc else 1.5
    h, far, side = rt / across, xe + plume * 2 * re, max(2.5, 0.4 * plume) * re
    R, P, T, Ts = RU / W * 1e-3, Pc * 1e-6, Tc * 1e-3, 0.24
    mu = mu or 1.184e-7 * W ** 0.5 * Tc ** 0.6
    As = mu * 1e-3 * (T + Ts) / T ** 1.5
    size = lambda s: np.minimum(h * np.clip(np.interp(s, x, r) / rt, 1.0, 3.0), h * (1 + 0.25 * np.abs(s - xe) / h))
    xs = _stations(x[0], xt, size)
    xs = np.r_[xs, _stations(xt, xe, size)[1:]]
    ni = len(xs) - 1
    xs = np.r_[xs, _stations(xe, far, lambda s: np.minimum(h * (1 + 0.06 * (s - xe) / h), 0.3 * re))[1:]]
    # the first cell's height, from pipe friction in one-dimensional flow
    rw = lambda s: np.interp(s, x, r)
    mach = _mach((rw(xs) / rt) ** 2, gamma, xs > xt)
    t = T / (1 + (gamma - 1) / 2 * mach ** 2)
    p = P * (t / T) ** (gamma / (gamma - 1))
    rho, u = p / (R * t), mach * np.sqrt(gamma * R * t)
    visc = lambda T: As * T ** 1.5 / (T + Ts)
    tr = 0.5 * (t + Tw * 1e-3)
    ut = np.sqrt(0.5 * 0.046 * (2 * rw(xs) * rho * u / visc(tr)) ** -0.2 * (t / tr)) * u * np.sqrt(Tw * 1e-3 / t)
    nu = visc(Tw * 1e-3) * R * Tw * 1e-3 / p
    if inviscid:
        n, y1 = 2, np.full(len(xs), h)
    else:
        y1 = np.minimum(2 * yplus * nu / ut, 0.5 * h)
        n = max(int(np.ceil(np.log(h / y1[np.argmin(np.abs(xs - xt))]) / np.log(grow))) + 1, 2)
    past = np.arange(len(xs)) - ni                                                # past the lip the layers fan out, gently: a kink there flickers
    y1 = np.where(past > 0, np.minimum(y1[ni] * 1.2 ** np.maximum(past, 0), y1[ni] + 0.1 * np.maximum(xs - xe, 0)), y1)
    core = across
    wall = np.where(xs > xe, re, rw(xs))
    jw, no = core + n, n + core
    y1 = np.minimum(y1, 0.8 * wall / jw)
    fine_x = np.unique(np.r_[xs, *(xs[:-1] + np.diff(xs) * q / 8 for q in range(1, 8))])   # stations the splits will use too, so walls stay true
    yy = np.exp(np.interp(fine_x, xs, np.log(y1)))
    ww = np.where(fine_x > xe, re, rw(fine_x))
    inn = ww[:, None] - G.layers(yy, ww, core, n)[:, ::-1]
    inn[:, 0] = 0.0
    out = ww[:, None] + G.layers(np.minimum(yy, 0.8 * (side - re) / no), side - ww, core, n)[:, 1:]
    rows = np.c_[inn, out]

    def place(i, j):
        i, j = np.broadcast_arrays(np.asarray(i, float), np.asarray(j, float))
        X = np.interp(i, np.arange(len(xs)), xs)
        q = np.clip(np.searchsorted(fine_x, X - 1e-12 * rt), 0, len(fine_x) - 1)
        c = np.minimum(j.astype(int), rows.shape[1] - 2)
        return X, rows[q, c] + (j - c) * (rows[q, c + 1] - rows[q, c])
    nx, nr = len(xs) - 1, rows.shape[1] - 1
    I, J = np.meshgrid(np.arange(nx), np.arange(nr))
    lay = (I < ni) & (J >= core) & (J < jw)
    if inviscid:
        lay[:] = False
    W_ = G.SLIP if inviscid else G.WALL
    m = G.Mesh(nx, nr, place, dict(west=G.CHAMBER, east=G.OPEN, south=G.SLIP, north=G.OPEN, hole_i=G.SLIP, hole_j=W_), shut=(I < ni) & (J >= jw), rows=lay, deep=deep,
               coarse=coarse, zone=(I >= ni).astype(int))
    q = dict(viscous=int(not inviscid), turb=int(not (inviscid or laminar)), g=gamma, R=R, Pr=Pr, As=As, Ts=Ts, Tw=Tw * 1e-3, pa=air * 1e-6, Ta=0.3,
             hush=20 * re / 0.347, k_far=1e-9, w_far=1e-2, fix_r=P / (R * T), fix_p=P, k_in=1e-4 * u[0] ** 2 + 1e-9, w_in=0.1 * max(u[0], 0.01) / (0.05 * rt))
    if stir:
        q["k_in"] = 1.5 * (stir[0] * u[0]) ** 2 + 1e-12
        q["w_in"] = np.sqrt(q["k_in"]) / (0.09 ** 0.25 * stir[1])
    rec = dict(Pc=Pc, Tc=Tc, W=W, gamma=gamma, Pa=Pa, air=air, rt=rt, re=re, xe=xe, xt=xt, eps=eps, mu=mu, Tw=Tw, across=across, laminar=laminar, inviscid=inviscid,
               x=list(x), r=list(r), Re_throat=2 * rt * Pc / cstar(gamma, W, Tc) / mu, ni=ni, jw=jw, layers=n, yplus=yplus)
    return m, q, rec


def start(m, q, rec, blank=False):
    """A smooth start. Laplace's equation gives a flow through the whole passage; how it speeds up tells each cell its share of the
    passage's area, so its Mach number, pressure and temperature; the wall law shapes the layers; and Laplace again joins the exit to the
    still air. ``blank``: instead, one-dimensional flow by station, for comparison."""
    f, n, g = m.f, rec, q["g"]
    inside = m.i0 < n["ni"] * f
    x, r = m.at.T
    P, T0, R = q["fix_p"], n["Tc"] * 1e-3, q["R"]
    if blank:
        rw = np.interp(x, n["x"], n["r"])
        M, way = _mach((rw / n["rt"]) ** 2, g, x > n["xt"]), np.stack([np.ones(m.n), np.interp(x, n["x"], np.gradient(n["r"], n["x"])) * r / rw], 1)
    else:
        phi, v = G.potential(m, m.kind == G.CHAMBER, m.kind == G.OPEN)
        sp = np.hypot(*v.T)
        i = int(np.argmin(np.abs(np.asarray(m.place(np.arange(m.nx * f + 1) / f, 0)[0]) - n["xt"])))
        c = np.unique(m.own[:n["jw"] * f, i])
        most = np.average(sp[c], weights=m.V[c])
        fast = phi < np.average(phi[c], weights=m.V[c])
        M, way = _mach(np.clip(most / np.maximum(sp, 1e-9 * most), 1, 1.2 * max(n["eps"], (n["r"][0] / n["rt"]) ** 2)), g, fast), v / np.maximum(sp, 1e-12 * most)[:, None]
    f0 = 1 + (g - 1) / 2 * M * M
    p, t = P * f0 ** (-g / (g - 1)), T0 / f0
    u = M * np.sqrt(g * R * t)
    K = np.stack([np.maximum(1e-4 * u * u, 1e-9), np.maximum(u, 0.01) / (0.05 * n["rt"]) * 0.1], 1)
    if q["viscous"] and not blank:
        y, Tw = m.distance(), q["Tw"]
        visc = lambda T: q["As"] * T ** 1.5 / (T + q["Ts"])
        tr = 0.5 * (t + Tw)
        rh = p / (R * tr)
        ut = np.sqrt(0.5 * 0.046 * (2 * np.interp(x, n["x"], n["r"]) * p / (R * t) * u / visc(tr)) ** -0.2 * t / tr) * u * np.sqrt(tr / t)
        thick = np.minimum(0.12 * np.maximum(x - n["x"][0], n["rt"]) * (rh * u * np.maximum(x - n["x"][0], n["rt"]) / visc(tr)) ** -0.2, 0.25 * n["rt"])
        yp = y * ut * rh / visc(tr)
        z = np.minimum(1, G.uplus(yp) / G.uplus(thick * ut * rh / visc(tr)))
        Taw = t + 0.9 * (T0 - t)
        t2 = Tw + (Taw - Tw) * z + (t - Taw) * z * z
        if q["turb"]:
            near = inside & (y < thick)
            K[near, 0] = np.maximum(K[:, 0], ut ** 2 / 0.3 * (1 - np.exp(-yp / 12)) ** 2 * (1 - 0.8 * y / thick))[near]
            K[near, 1] = np.hypot(ut / (0.123 * y), 80 * visc(t2) * R * t2 / p / y ** 2)[near]
        u, t = u * z, t2
    F = np.stack([np.log(p), np.log(t), u * way[:, 0], u * way[:, 1], np.log(K[:, 0]), np.log(K[:, 1])], 1)
    still = [np.log(q["pa"]), np.log(q["Ta"]), 0, 0, np.log(q["k_far"]), np.log(q["w_far"])]
    F[~inside] = still
    if not blank:
        edge = np.zeros(m.n, bool)
        edge[m.a[m.kind == G.OPEN]] = True
        F = G.smooth(m, inside | edge, F)
    p, t = np.exp(F[:, 0]), np.exp(F[:, 1])
    return np.stack([p / (R * t), F[:, 2], F[:, 3], p], 1), np.exp(F[:, 4:])


def climb(m, s, rec, new, q, nrec):
    """The settled answer ``s`` of an unsplit mesh ``m`` moved to another mesh of the same nozzle, by station and distance from the wall.
    Below the old first cell the wall law fills in the profile. This is the quick start: a mesh with thicker layers settles in a fraction
    of the steps, and hands on boundary layers that are already nearly right."""
    f, ni, onx = new.f, rec["ni"], m.nx
    F = np.concatenate([np.log(s.W[:, 3:]), np.log(s.T)[:, None], s.W[:, 1:3], np.log(s.K)], 1)
    col, row = m.i0, m.j0

    def wall(mesh, rc, x):                                                        # each mesh's own wall: straight between its stations
        i = np.arange(mesh.nx + 1)
        X, R = mesh.place(i, np.full(len(i), rc["jw"]))
        return np.interp(x, X, R)
    order = np.lexsort((row, col))
    at = np.searchsorted(col[order], np.arange(onx + 1))
    xc = np.array([m.at[order[at[i]:at[i + 1]], 0].mean() for i in range(onx)])
    x, r = new.at.T
    y = wall(new, nrec, x) - r                                                               # past the lip, from the lip's own radius
    ins = new.i0 < nrec["ni"] * f
    out = np.zeros((new.n, 6))
    first = np.zeros(new.n)
    for part, lo, hi in ((ins, 0, ni), (~ins, ni, onx)):
        k = np.flatnonzero(part)
        a = np.clip(np.searchsorted(xc[lo:hi], x[k]) - 1, 0, hi - lo - 2) + lo
        t = np.clip((x[k] - xc[a]) / (xc[a + 1] - xc[a]), 0, 1)
        for i in np.unique(a):
            g = k[a == i]
            for c, w in ((i, 1 - t[a == i]), (i + 1, t[a == i])):
                o = order[at[c]:at[c + 1]][::-1]
                yo = wall(m, rec, m.at[o, 0]) - m.at[o, 1]
                out[g] += w[:, None] * np.stack([np.interp(y[g], yo, F[o, v]) for v in range(6)], 1)
                if part is ins:
                    first[g] += w * yo[0]
    if q["viscous"]:                                                              # inside the old first cell
        d = new.distance()
        k = np.flatnonzero(ins & (y < first))
        Tw, T = q["Tw"], np.exp(out[k, 1])
        mu = lambda T: q["As"] * T ** 1.5 / (T + q["Ts"])
        rho, sp, y1 = np.exp(out[k, 0]) / (q["R"] * T), np.hypot(out[k, 2], out[k, 3]) + 1e-9, first[k]
        z = d[k] / y1
        if q["turb"]:
            e = T / Tw
            per = rho * np.where(np.abs(e - 1) < 1e-2, 1, e * np.log(e) / np.where(e == 1, 2, e - 1)) / mu(Tw)
            ut = np.sqrt(sp / per / y1)
            for _ in range(10):
                ut = np.sqrt(ut * sp / G.uplus(ut * per * y1))
            yp = ut * per * d[k]
            fu, ft = G.uplus(yp) / G.uplus(yp / z), G.tplus(yp, q["Pr"]) / G.tplus(yp / z, q["Pr"])
            damp = ((1 - np.exp(-yp / 12)) / (1 - np.exp(-yp / z / 12))) ** 2
            out[k, 4] += np.log(np.maximum(damp, 1e-9))
        else:
            fu = ft = z
        T2 = Tw + (T - Tw) * np.minimum(ft, 1)
        out[k, 1], out[k, 2], out[k, 3] = np.log(T2), out[k, 2] * np.minimum(fu, 1), out[k, 3] * np.minimum(fu, 1)
        if q["turb"]:
            out[k, 5] = np.log(np.hypot(ut / (0.123 * d[k]), 80 * mu(T2) * q["R"] * T2 / np.exp(out[k, 0]) / d[k] ** 2))
    p, T = np.exp(out[:, 0]), np.exp(out[:, 1])
    return np.stack([p / (q["R"] * T), out[:, 2], out[:, 3], p], 1), np.exp(out[:, 4:])


def measure(out, m, which=-1):
    """The numbers ``nozzle.measure`` gives, under the same names, from the flow the solver itself passed through each face."""
    s, n = G.Saved(out, m, which), json.loads((Path(out) / "nozzle.json").read_text())

    def across(i):
        q = np.flatnonzero(m.across & (m.kind == G.INNER) & (m.line == i * m.f) & (m.j0[m.a] < n["jw"] * m.f))
        return 2 * np.pi * m.area[q], s.F[q, 0], s.F[q, 1], s.push[q], np.hypot(*(0.5 * (s.W[m.a[q], 1:3] + s.W[m.b[q], 1:3])).T), 0.5 * (s.W[m.a[q], 1] + s.W[m.b[q], 1]), 0.5 * (s.W[m.a[q], 3] / s.W[m.a[q], 0] + s.W[m.b[q], 3] / s.W[m.b[q], 0])
    a, f, g, p, sp, u, rt = across(n["ni"])
    md, F = 1e3 * (f * a).sum(), 1e6 * ((g + p) * a).sum()
    a0, f0, g0, p0, *_ = across(2)
    m0 = 1e3 * (f0 * a0).sum()
    b = G.walls(s)
    x2 = m.place(2, 0)[0]
    on = (b["x"] > x2) & (b["x"] < n["xe"] - 1e-9) & (b["r"] < n["re"] * 1.0001 + 9 * (b["x"] < n["xe"]))
    push = -2 * np.pi * (b["p"] * b["n"][:, 0])[on].sum()
    drag = 2 * np.pi * (b["shear"] * np.abs(b["n"][:, 1]))[on].sum() if "shear" in b else 0.0
    Fw = 1e6 * ((g0 + p0) * a0).sum() + push - drag
    M = sp / np.sqrt(n["gamma"] * rt)
    At, Ae, cs = np.pi * n["rt"] ** 2, np.pi * n["re"] ** 2, cstar(n["gamma"], n["W"], n["Tc"])
    Me, pe, cf1 = ideal(n["gamma"], n["eps"])
    md1 = n["Pc"] * At / cs
    return {k: float(v) for k, v in dict(steps=s.t, mdot=md, mdot_in=m0, mdot_ideal=md1, Cd=md / md1, thrust_vac=F, thrust=F - n["Pa"] * Ae, thrust_from_walls_vac=Fw, drag=drag,
                isp=(F - n["Pa"] * Ae) / md / G0, isp_vac=F / md / G0, Cf_vac=F / n["Pc"] / At, Cf=(F - n["Pa"] * Ae) / n["Pc"] / At, Cf_vac_ideal=cf1,
                Cf_efficiency_vac=F / md / (cf1 * cs), exit_mach_mean=(M * f * a).sum() / (f * a).sum(), exit_mach_ideal=Me,
                exit_p_mean=1e6 * (p * a).sum() / a.sum(), exit_p_ideal=pe * n["Pc"], exit_reversed=a[u < 0].sum() / a.sum()).items()}


def separation(out, m, which=-1):
    s, n = G.Saved(out, m, which), json.loads((Path(out) / "nozzle.json").read_text())
    b = G.walls(s)
    on = (b["x"] > n["xt"] + 0.3 * n["rt"]) & (b["x"] < n["xe"] - 0.2 * n["rt"])
    back = b["x"][on][s.W[b["cell"], 1][on] < 0]
    return float(back.min()) if len(back) else None


def settle(out, m, tol=5e-4, go=4000, most=15, cfl=0.6):
    """March ``go`` steps at a time until mass flow, thrust and the throat's heat hold to ``tol`` (heat ten times that), twice running."""
    out, last, calm, log = Path(out), None, 0, []
    n = json.loads((out / "nozzle.json").read_text())
    for k in range(1, most + 1):
        G.run(out, k * go, go, cfl)
        a, s = measure(out, m), G.Saved(out, m)
        b = G.walls(s)
        near = np.abs(b["x"] - n["xt"]) < 0.5 * n["rt"]
        a["heat_throat"] = float(np.average(b["heat"][near], weights=np.hypot(*b["n"][near].T))) if "heat" in b else 0.0
        log.append(a)
        if last:
            calm = calm + 1 if max(abs(a["mdot"] / last["mdot"] - 1), abs(a["thrust_vac"] / last["thrust_vac"] - 1), abs(a["mdot"] / a["mdot_in"] - 1) / 4,
                                   0.1 * abs(a["heat_throat"] / max(last["heat_throat"], 1e-9) - 1) * ("heat" in b)) < tol else 0
        last = a
        resume(out, s)
        if calm == 2:
            break
    (out / "settle.json").write_text(json.dumps(dict(settled=calm == 2, goes=log), indent=1))
    return calm == 2


def resume(out, s):
    """The next run starts from the save ``s``."""
    g, (r, u, v, p) = s.par["g"], s.W.T
    np.stack([r, r * u, r * v, p / (g - 1) + 0.5 * r * (u * u + v * v)], 1).astype("<f4").tofile(Path(out) / "u.bin")
    (s.K * r[:, None]).astype("<f4").tofile(Path(out) / "k.bin")
    f = Path(out) / "case.txt"
    f.write_text("\n".join({"t0": f"t0 {s.t!r}", "ease": "ease 200.0"}.get(k.split()[0], k) for k in f.read_text().splitlines()) + "\n")


def solve(out, x, r, *, refine=2, share=0.08, begin="climb", coarse=0, tol=5e-4, cfl=0.6, **gas):
    """Mesh, start, settle (``begin``: "climb" from a quick mesh with thick layers, itself begun smoothly; "smooth"; "line");
    ``coarse``: how many times cells may be merged, 2 x 2, past the exit where little happens: for large domains;
    then ``refine`` times split where the flow asks, carry the answer over and settle again. Each stage keeps its folder (``out/0``, ``out/1``, ...). Returns the last mesh; ``out/stages.json`` has each stage's numbers."""
    out = Path(out)
    inside = lambda m: m.at[:, 0] < rec["xe"] + rec["re"]                         # merging in the nozzle spoils its heat and thrust; the plume and the air can take it
    m, q, rec = setup(x, r, deep=max(refine, 0), coarse=coarse, **gas)
    seen, thick = [], 40.0
    if begin == "climb" and q["turb"] and rec["yplus"] < thick / 3:                  # laminar layers are not helped by a thick first cell
        m0, q0, rec0 = setup(x, r, deep=0, **(gas | dict(yplus=thick, across=max(rec["across"] * 3 // 4, 8))))
        d = out / "quick"
        G.write(d, m0, *start(m0, q0, rec0), steady=1, **q0)
        (d / "nozzle.json").write_text(json.dumps(rec0 | dict(cells=m0.n)))
        settle(d, m0, 4 * tol, go=2000, cfl=cfl)
        W, K = climb(m0, G.Saved(d, m0), rec0, m, q, rec)
        seen.append(report(d, m0) | dict(quick=True))
    else:
        W, K = start(m, q, rec, begin == "line")
    m, W, K = G.thin(m, W, K, q["g"], share, inside)
    for k in range(refine + 1):
        d = out / str(k)
        G.write(d, m, W, K, steady=1, **q)
        (d / "nozzle.json").write_text(json.dumps(rec | dict(cells=m.n)))
        settle(d, m, tol if k == refine else 4 * tol, cfl=cfl)
        seen.append(report(d, m))
        if k < refine:
            s = G.Saved(d, m)
            new = m.refined(G.want(m, s.W, q["g"], share, skip=m.at[:, 0] > rec["xe"] + 6 * rec["re"], keep=inside(m)))
            (W, K), m = m.carry(new, s.W, s.K), new
    (out / "stages.json").write_text(json.dumps(seen, indent=1))
    for f in ("nozzle.json", "settle.json", "case.txt"):
        (out / f).write_bytes((d / f).read_bytes())
    for f in out.glob("out_*.bin"):
        f.unlink()
    last = sorted(d.glob("out_*.bin"))[-1]
    (out / last.name).write_bytes(last.read_bytes())
    return m


def report(out, m):
    out = Path(out)
    n, log = json.loads((out / "nozzle.json").read_text()), json.loads((out / "settle.json").read_text())
    a = measure(out, m) | dict(separation_x=separation(out, m), settled=log["settled"])
    b = G.walls(G.Saved(out, m))
    if "heat" in b:
        near = np.abs(b["x"] - n["xt"]) < 0.5 * n["rt"]
        a |= dict(heat_throat=log["goes"][-1]["heat_throat"], heat_peak=float(np.percentile(b["heat"][b["x"] < n["xe"] - 1e-9], 98)))
        if "yplus" in b:
            a["yplus_throat"] = float(np.median(b["yplus"][near]))
    return a | {k: n[k] for k in ("Re_throat", "cells", "across", "eps", "Pa", "air", "layers")}


class Field:
    """A solved nozzle and its jet as a flow in space, to ask at any point or to draw: ``near`` as the result of ``streamwise.flow`` has it.

    The nozzle's axis lies along ``along``, its stations at the x they were given, in mm. ``jet``: how much of the jet to show, in exit diameters."""
    fields = {"mach": ("Mach", ""), "pressure": ("pressure", "bar"), "temperature": ("temperature", "K")}

    def __init__(self, out, m, along="x", jet=4.0):
        from scipy.interpolate import LinearNDInterpolator
        from scipy.spatial import cKDTree
        n, s = json.loads((Path(out) / "nozzle.json").read_text()), G.Saved(out, m)
        self.report, self.axis = report(out, m), "xyz".index(along)
        self.settled, self.width = bool(self.report["settled"]), 2e3 * n["rt"]
        x, r = np.asarray(n["x"]) * 1e3, np.asarray(n["r"]) * 1e3
        far, wide = x[-1] + jet * 2 * r[-1], 1.02 * max(r.max(), 1.6 * r[-1])
        lo, hi = np.full(3, -wide), np.full(3, wide)
        lo[self.axis], hi[self.axis] = x[0] + 1e-3 * (x[-1] - x[0]), min(far, m.at[:, 0].max() * 1e3)
        self.box = lo, hi
        U = np.c_[s.W[:, 1:3] * 1e3, s.mach, s.W[:, 3] * 10, s.T * 1e3]             # m/s, bar, K
        edge = np.flatnonzero(m.kind != G.INNER)                                     # the rim too, with its cells' values: no triangle then spans the metal
        core = np.flatnonzero(m.at[:, 1] < 0.2 * n["rt"])                            # and the middle's cells again across the axis, where no face lies
        self._read = LinearNDInterpolator(np.r_[m.at, m.mid[edge], m.at[core] * (1, -1)] * 1e3, np.r_[U, U[m.a[edge]], U[core] * (1, -1, 1, 1, 1)], fill_value=0.0)
        self._wall, self._end = (x, r), x[-1]
        q = np.linspace(x[0], x[-1], 20001)
        self._tree = cKDTree(np.c_[q, np.interp(q, x, r)])
        self.speed = float(U[m.at[:, 0] < n["x"][0] + 0.2 * n["rt"], 0].mean())

    def near(self, points):
        """At ``points`` [mm], (n, 3): velocity ``v`` [m/s], ``mach``, pressure ``p`` [bar], ``temperature`` [K], and ``gap``, the distance to the nozzle's wall [mm],
        below 0 outside the bore, where the metal is and nothing was solved. Straight lines between the cells."""
        P = np.asarray(points, float).reshape(-1, 3)
        x, side = P[:, self.axis], np.delete(np.arange(3), self.axis)
        r = np.hypot(*P[:, side].T)
        gap = self._tree.query(np.c_[x, r], workers=2)[0]
        gap = np.where(x > self._end, np.where(r > self._wall[1][-1], x - self._end, gap), np.where(r < np.interp(x, *self._wall), gap, -gap))
        q = self._read(np.c_[x, r])
        v = np.empty((len(P), 3))
        v[:, self.axis], v[:, side] = q[:, 0], q[:, 1:2] * P[:, side] / np.maximum(r, 1e-12)[:, None]
        return dict(v=v, mach=q[:, 2], p=q[:, 3], temperature=q[:, 4], gap=gap)

    def __str__(self):
        a = self.report
        return (f"Mach {a['exit_mach_mean']:.2f} at the exit ({a['exit_mach_ideal']:.2f} in one-dimensional flow), exit pressure {a['exit_p_mean'] / 1e5:.2f} bar, "
                f"{a['mdot']:.3g} kg/s, thrust {a['thrust']:.3g} N, {a['cells']:,} cells" + ("" if self.settled else ", NOT settled"))


def draw(out, m, picture, title="", lines=True):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    s, n = G.Saved(out, m), json.loads((Path(out) / "nozzle.json").read_text())
    fig, ax = plt.subplots(figsize=(12, 5), layout="constrained")
    kw = dict(cmap="viridis", vmin=0, vmax=np.percentile(s.mach, 99.8))
    h = m.show(ax, s.mach, **kw)
    m.show(ax, s.mach, lines=lines, flip=True, **kw)
    end, top = min(n["xe"] + 8 * n["re"], m.at[:, 0].max()), 1.2 * max(max(n["r"]), 1.4 * n["re"])
    ax.set(xlim=(n["x"][0] * 1e3, end * 1e3), ylim=(-top * 1e3, top * 1e3), aspect="equal", xlabel="Distance along the axis, mm", ylabel="Radius, mm", facecolor="0.85")
    ax.set_title(title or "Mach number; mesh below the axis", loc="left"), fig.colorbar(h, ax=ax, label="Mach number", shrink=0.8)
    fig.savefig(picture, dpi=110)
    plt.close(fig)
