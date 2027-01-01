"""Stress: a pulled plate with a hole in it, against the textbook figure.

    python examples/plate.py

The metal beside the hole carries about three times the plate's own stress. Howland's figure for a hole a fifth of the plate's width is 3.14.
"""
from pathlib import Path

import numpy as np

from streamwise import solid

OUT = Path(__file__).with_name("out")
HOLE, HALF, LONG, CUBE = 5.0, 25.0, 60.0, 0.25                # mm: the hole's radius, half the width, half the length, the cubes
E, NU, PULL = 200e3, 0.3, 100.0                               # MPa


def metal(p):
    return HOLE - np.hypot(p[:, 0], p[:, 1])                  # below 0 in the metal


def main():
    OUT.mkdir(exist_ok=True)
    part = solid.Solid(solid.fractions(metal, (0, 0, 0), (LONG, HALF, 2 * CUBE), CUBE), CUBE)   # a quarter of the plate, two cubes thick
    x, y, z = part.at.T
    held = np.c_[x < 1e-9, y < 1e-9, z < 1e-9]                # the planes it was cut on slide but do not open
    end = x > LONG - 1e-9
    load = np.zeros((part.n, 3))
    share = np.where((y < 1e-9) | (y > HALF - 1e-9), 0.5, 1.0) * np.where((z < 1e-9) | (z > 2 * CUBE - 1e-9), 0.5, 1.0)
    load[end, 0] = PULL * CUBE ** 2 * share[end]
    moved, said = part.stretch(E, NU, load=load, held=held)
    s = part.stress(moved, E, NU)
    i, j, k = part.cells.T
    row = np.flatnonzero((i == 0) & (k == 0) & (part.f[i, j, k] > 0.99))                        # out from the hole, across the pull
    at, along = part.middles[row, 1], s[row, 0]
    peak = np.polyval(np.polyfit(at[:5] - HOLE, along[:5], 2), 0) / PULL                        # carried to the hole's edge from the nearest cubes
    print(f"{len(part.cells):,} cubes; {said.strip()}")
    print(f"stress beside the hole: {peak:.2f} times the pull (Howland: 3.14)")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    v = np.full(part.f.shape[:2], np.nan)
    on = k == 0
    v[i[on], j[on]] = solid.von_mises(s)[on] / PULL
    v = np.c_[v[:, ::-1], v]                                  # the other quarters, mirrored
    fig, ax = plt.subplots(figsize=(10, 4.4), layout="constrained")
    h = ax.imshow(np.r_[v[::-1], v].T, origin="lower", extent=(-LONG, LONG, -HALF, HALF), cmap="viridis")
    ax.set(xlabel="mm", ylabel="mm"), ax.set_title("Von Mises stress over the pull at the ends", loc="left")
    fig.colorbar(h, ax=ax), fig.savefig(OUT / "plate.png", dpi=120), plt.close(fig)
    print("picture:", OUT / "plate.png")
    return peak


if __name__ == "__main__":
    main()
