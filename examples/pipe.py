"""Start here: oil through a round hole, against the exact answer for slow flow in a pipe.

    python examples/pipe.py

The part is a plain function: how far each point is from the metal's surface, in mm, below 0 in the metal. Any shape you can write that way will do.
"""
from pathlib import Path

import numpy as np

import streamwise

OUT = Path(__file__).with_name("out")


def metal(p):
    """A block with a 2 mm hole along x."""
    return 1 - np.hypot(p[:, 1], p[:, 2])


def main():
    OUT.mkdir(exist_ok=True)
    oil = streamwise.Fluid("oil", rho=1000.0, mu=1e-2, k=0.5, cp=100.0)
    r = streamwise.flow(metal, 0.25, fluid=oil, along="x", box=((0, -1.2, -1.2), (24, 1.2, 1.2)))
    print(r)
    a, b = r.at(13), r.at(18)                                  # two places well past the inlet, 5 mm apart
    drop, exact = a["p"] - b["p"], 32 * oil.mu * 0.25 * 5e-3 / 2e-3 ** 2
    print(f"pressure drop over 5 mm: {drop:.1f} Pa, exactly {exact:.1f} Pa ({drop / exact - 1:+.1%})")
    print("picture:", r.draw(OUT / "pipe.png"))
    return drop / exact


if __name__ == "__main__":
    main()
