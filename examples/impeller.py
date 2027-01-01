"""A pump wheel: 20 mm in radius, six swept-back blades, 20,000 rpm in water.

    python examples/impeller.py

No volute, no seals and no gap to the casing (`gap` adds one), so the efficiency is the wheel's alone; it has not been checked against a measured pump.
"""
import math
from pathlib import Path

import streamwise

OUT = Path(__file__).with_name("out")


def main():
    OUT.mkdir(exist_ok=True)
    r = streamwise.impeller(r1=8, r2=20, b=2, beta1=30, beta2=40, blades=6, t=0.8,      # mm and degrees
                            rpm=20000, mdot=0.5, fluid=streamwise.Fluid(), fine=0.35)        # coarse, to be quick: 1 or more for figures to design with
    print(r)
    wiesner = 1 - math.sqrt(math.sin(math.radians(40))) / 6 ** 0.7     # how much of the blades' swirl the water takes up
    print(f"slip factor {r.slip:.3f}, {wiesner:.3f} by Wiesner's formula")
    r.draw(OUT / "impeller.png")
    print("picture:", OUT / "impeller.png")
    return r


if __name__ == "__main__":
    main()
