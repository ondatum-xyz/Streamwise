"""Supersonic flow: hot air through a converging-diverging nozzle and out into still air.

    python examples/nozzle.py

Air at 12 bar and 600 K reaches the speed of sound at the throat and about twice that at the exit. It leaves a little above the
pressure outside, so the jet swells and pinches in turn, which draws the crossing shocks.
"""
import tempfile
from pathlib import Path

import numpy as np

from streamwise import fitted

OUT = Path(__file__).with_name("out")
AIR = dict(Pc=12e5, Tc=600.0, W=28.97, gamma=1.4, Pa=101325.0, Tw=500.0)      # chamber, gas, outside, walls


def contour(throat=10.0, mouth=13.5, chamber=22.0, bell=35.0, straight=20.0, slope=30.0, lip=2.0):
    """The wall from the chamber to the exit, mm: stations, throat at 0, and the radius at each."""
    a = np.radians(slope)
    t, s, q = np.linspace(-a, 0, 24), np.linspace(0, a, 16), np.linspace(0, 1, 60)[1:]
    x, r = 1.5 * throat * np.sin(t), throat + 1.5 * throat * (1 - np.cos(t))                         # into the throat
    bend = 1.2 * throat
    start = x[0] - (chamber - bend * (1 - np.cos(a)) - r[0]) / np.tan(a) - bend * np.sin(a)
    end = np.tan(np.radians(lip)) * bell
    out = throat + (3 * (mouth - throat) - end) * q ** 2 + (end - 2 * (mouth - throat)) * q ** 3     # a bell, nearly straight at the lip
    return (np.r_[start - straight, start + bend * np.sin(s), x, bell * q],
            np.r_[chamber, chamber - bend * (1 - np.cos(s)), r, out])


def main():
    OUT.mkdir(exist_ok=True)
    x, r = contour()
    with tempfile.TemporaryDirectory() as case:
        mesh = fitted.solve(case, x * 1e-3, r * 1e-3, across=20, yplus=40, refine=2, plume=5, **AIR)
        field = fitted.Field(case, mesh)
        fitted.draw(case, mesh, OUT / "nozzle.png", "Mach number", lines=False)
    print(field)
    for at in (-30.0, 0.0, 35.0):
        q = field.near([(at, 0.0, 0.0)])
        print(f"on the axis at {at:+.0f} mm: Mach {q['mach'][0]:.2f}, {q['p'][0]:.2f} bar, {q['temperature'][0]:.0f} K")
    print("picture:", OUT / "nozzle.png")
    return field.report


if __name__ == "__main__":
    main()
