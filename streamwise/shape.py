"""Between a FluidForm model and the flow solver, both ways.

    from streamwise import nozzle, shape
    x, r, spread = shape.bore(wall, 0.0, 80.0)            # the gas-side wall, read off the model's own distance field [m]
    nozzle.write(out, x, r, Pc=..., ...); nozzle.settle(out)
    w = shape.loads(out)                                  # pressure, heat and film coefficient along the wall, for the sizing
    scene_objects = [wall, *shape.skin(w["x"], w["r"], w["heat"])]

``wall`` is a FluidForm object, a list of them (taken as one body) or any function from (N, 3) points to signed distance, negative in
metal. FluidForm works in mm with the engine's axis on +y; ``axis`` and ``mm`` change that. Nothing here meshes or exports the model.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def field(wall):
    if isinstance(wall, (list, tuple)):
        parts = [field(w) for w in wall]
        return lambda P: np.min([f(P) for f in parts], 0)
    return (lambda P: np.asarray(wall.evaluate(P), float)) if hasattr(wall, "evaluate") else wall


def around(x, r, az, axis=1):
    """Points at stations ``x``, radii ``r`` and azimuths ``az`` [deg] of a model whose axis is ``axis``."""
    a = np.radians(az)
    P = np.empty(np.broadcast_shapes(np.shape(x), np.shape(r), np.shape(a)) + (3,))
    P[..., axis], P[..., (axis + 1) % 3], P[..., (axis + 2) % 3] = x, r * np.sin(a), r * np.cos(a)
    return P


def bore(wall, x0, x1, n=300, r_max=None, az=24, axis=1, mm=1e-3, ray=400):
    """The first metal met going out from the axis, at ``n`` stations from ``x0`` to ``x1`` (model units) and ``az`` azimuths.
    Returns x and r in metres and, for each station, how far the azimuths differ [m]: ports, channels and flats show there. The radius is
    the azimuths' median, so a few small ports do not move it. The field need only have the right sign, not be a true distance."""
    f = field(wall)
    x, a = np.linspace(x0, x1, n), np.arange(az) * 360.0 / az + 0.5 * 360.0 / az
    r_max = r_max or 2.0 * (x1 - x0)
    X, A = np.meshgrid(x, a, indexing="ij")
    s = np.linspace(0.0, r_max, ray)
    d = np.stack([f(around(X, q, A, axis).reshape(-1, 3)).reshape(X.shape) for q in s])
    hit = d <= 0
    if hit[0].any():
        raise ValueError(f"metal on the axis at {x[hit[0].any(1)][0]:g}: that is a plug, not a bore")
    if not hit.any(0).all():
        raise ValueError(f"no wall within {r_max:g} of the axis at {x[~hit.any(0).all(1)][0]:g}")
    k = hit.argmax(0)
    lo, hi = s[k - 1], s[k]
    for _ in range(40):
        m = 0.5 * (lo + hi)
        metal = f(around(X, m, A, axis).reshape(-1, 3)).reshape(X.shape) <= 0
        lo, hi = np.where(metal, lo, m), np.where(metal, m, hi)
    return x * mm, np.median(hi, 1) * mm, np.ptp(hi, 1) * mm


def gap(wall, x, r, az=24, axis=1, mm=1e-3):
    """Signed distance [m] from each point of a flow case's outline to the live model, the worst over ``az`` azimuths: about zero while the
    case still matches the design. Positive: the metal has moved off the outline. Negative: it now stands in the flow."""
    X, A = np.meshgrid(np.asarray(x) / mm, np.arange(az) * 360.0 / az + 0.5 * 360.0 / az, indexing="ij")
    d = field(wall)(around(X, np.asarray(r)[:, None] / mm, A, axis).reshape(-1, 3)).reshape(X.shape) * mm
    return np.take_along_axis(d, np.abs(d).argmax(1)[:, None], 1)[:, 0]


def loads(out, which=-1, bins=80):
    """What the sizing needs along the wall of a settled ``nozzle`` case: x, r [m], pressure [Pa], heat flux [W/m2] into a wall at the
    case's ``Tw`` and the film coefficient [W/m2/K] with the recovery temperature [K] it goes with. Written to ``loads.json``."""
    from . import nozzle
    w, n = nozzle.wall_line(out, which, bins), json.loads((Path(out) / "nozzle.json").read_text())
    r, g = np.interp(w["x"], n["x"], n["r"]), n["gamma"]
    t = (np.clip(w["p"] / n["Pc"], 1e-9, 1.0)) ** ((g - 1) / g)             # static over chamber temperature, isentropic to the wall pressure
    Tr = n["Tc"] * (t + 0.7 ** (1 / 3) * (1 - t))
    res = dict(x=w["x"], r=r, p=w["p"], heat=w["heat"], T_recovery=Tr, h=None if w["heat"] is None else w["heat"] / (Tr - n["Tw"]), Tw=n["Tw"])
    (Path(out) / "loads.json").write_text(json.dumps({k: v.tolist() if hasattr(v, "tolist") else v for k, v in res.items()}))
    return res


SKIN = """
fn PFX_near(q: vec2<f32>) -> f32 {
    var s = array<vec4<f32>, %d>(%s);
    var d = 1e9;
    for (var i = 0u; i < %du; i++) {
        let e = s[i].zw - s[i].xy; let v = q - s[i].xy;
        d = min(d, length(v - e * clamp(dot(v, e) / max(dot(e, e), 1e-12), 0.0, 1.0)));
    }
    return d;
}"""


def skin(x, r, value, levels=10, lo=None, hi=None, cmap="viridis", thick=0.15, cut=None, axis=1, mm=1e-3, name="skin"):
    """FluidForm objects that paint ``value`` along the wall line (x, r) [m]: one thin revolved skin per colour level. ``cut``: a span of
    azimuth [deg, as in ``around``] to leave out. Returns them; ``objects[i].range`` is the span of values that level stands for."""
    import matplotlib
    from fluidform import CustomSDF
    assert axis == 1, "FluidForm models here stand on +y"
    P = np.stack([np.asarray(x), np.asarray(r)], 1) / mm
    v = np.asarray(value, float)
    v = 0.5 * (v[1:] + v[:-1]) if len(v) == len(P) else v                    # one value for each segment
    lo, hi = np.nanmin(v) if lo is None else lo, np.nanmax(v) if hi is None else hi
    k = np.clip(((v - lo) / max(hi - lo, 1e-30) * levels), 0, levels - 1)
    colours = matplotlib.colormaps[cmap]((np.arange(levels) + 0.5) / levels)
    made = []
    for q in range(levels):
        on = np.isfinite(v) & (np.floor(np.nan_to_num(k, nan=-1)) == q)
        if not on.any():
            continue
        s = np.concatenate([P[:-1][on], P[1:][on]], 1)
        R, y0, y1 = s[:, [1, 3]].max() + thick, s[:, [0, 2]].min() - thick, s[:, [0, 2]].max() + thick
        a = None if cut is None else np.radians(cut)
        wedge = ""
        if a is not None:
            join = "min" if a[1] - a[0] > np.pi else "max"
            wedge = f"d = max(d, -{join}({np.sin(a[0]):.7f} * p.x - {np.cos(a[0]):.7f} * p.z, {np.cos(a[1]):.7f} * p.z - {np.sin(a[1]):.7f} * p.x));"

        class Skin(CustomSDF):
            HELPERS = SKIN % (len(s), ", ".join("vec4<f32>(%.5f, %.5f, %.5f, %.5f)" % tuple(t) for t in s), len(s))
            WGSL = f"var d = PFX_near(vec2<f32>(p.y, length(p.xz))) - {thick:.5f}; {wedge} return d;"
            LIPSCHITZ, S, A, J, B = 1.0, s, a, None if a is None else (np.minimum if a[1] - a[0] > np.pi else np.maximum), (R, y0, y1)

            def sdf_numpy(self, p, k):
                w = np.stack([p[:, 1], np.hypot(p[:, 0], p[:, 2])], 1)[:, None]
                e = self.S[:, 2:] - self.S[:, :2]
                u = w - self.S[:, :2]
                t = np.clip((u * e).sum(-1) / np.maximum((e * e).sum(-1), 1e-12), 0, 1)
                d = np.linalg.norm(u - e * t[..., None], axis=-1).min(1) - thick
                if self.A is not None:
                    (a, b) = self.A
                    d = np.maximum(d, -self.J(np.sin(a) * p[:, 0] - np.cos(a) * p[:, 2], np.cos(b) * p[:, 2] - np.sin(b) * p[:, 0]))
                return d

            def sdf_bounds(self):
                R, y0, y1 = self.B
                return (-R, y0, -R), (R, y1, R)

        o = Skin(color=tuple(float(c) for c in colours[q][:3]), metallic=0.0, roughness=0.6, name=f"{name}_{q}")
        o.range = (lo + (hi - lo) * q / levels, lo + (hi - lo) * (q + 1) / levels)
        made.append(o)
    return made
