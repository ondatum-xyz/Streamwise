"""Water through a gyroid, the lattice printed heat exchangers are made of, at three speeds.

    python examples/gyroid.py

Nothing is meshed by hand: the lattice is one line of sines. At creeping speeds the pressure drop grows in step with the speed;
the last column climbs once the water's own momentum starts to count.
"""
from pathlib import Path

import numpy as np

import streamwise

OUT = Path(__file__).with_name("out")
CELL, WALL = 6.0, 0.35                                        # mm, and how thick the sheets are, as a level of the sines


def metal(p):
    k = 2 * np.pi / CELL
    x, y, z = k * p.T
    g = np.sin(x) * np.cos(y) + np.sin(y) * np.cos(z) + np.sin(z) * np.cos(x)
    return (np.abs(g) - WALL) / (np.sqrt(3) * k)              # divided by its steepest climb: a distance must never be overstated


def main():
    OUT.mkdir(exist_ok=True)
    box, per = ((0, 0, 0), (2 * CELL, CELL, CELL)), []
    for speed in (0.0004, 0.002, 0.01):                         # m/s, over the whole open face
        r = streamwise.flow(metal, speed, along="x", box=box, across=12)
        per.append(r.drop / speed)
        print(f"{1e3 * speed:4.1f} mm/s: {r.drop:6.3f} Pa, Reynolds number {r.reynolds:4.0f}, film coefficient {r.film:5.0f} W/m2/K, "
              f"drop over speed {per[-1] / per[0]:.2f} times the first; {r.cells:,} cells, {'settled' if r.settled else 'NOT settled'}, {r.seconds:.0f} s")
    print("picture:", r.draw(OUT / "gyroid.png"))
    return per


if __name__ == "__main__":
    main()
