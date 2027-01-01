"""What bends do to a cooling passage: a wavy 3 mm hole against a straight one, water at 2 m/s.

    python examples/cooling_passage.py

The water breaks away from the wall after each bend, as the picture shows: that stirs it, which takes more heat away, and costs pressure.
"""
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

import streamwise

OUT = Path(__file__).with_name("out")
LONG, RADIUS = 36.0, 1.5


def passage(wave):
    """Metal round a 3 mm hole whose middle swings ``wave`` mm to either side on its way along x."""
    x = np.linspace(-5, LONG + 5, 9201)
    s = np.clip(x / LONG, 0, 1)
    line = cKDTree(np.c_[x, wave * np.sin(4 * np.pi * s) * np.sin(np.pi * s), 0 * x])          # straight where it meets the ends
    return lambda p: RADIUS - line.query(p, workers=2)[0]


def picture(r, side, to):
    """Speed on the middle plane, asked for point by point from the answer."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    x, y = np.meshgrid(np.linspace(0.05, LONG - 0.05, 1200), np.linspace(-side, side, int(1200 * 2 * side / LONG)))
    q = r.near(np.c_[x.ravel(), y.ravel(), 0 * x.ravel()])
    speed = np.where(q["gap"] > 0, np.linalg.norm(q["v"], axis=1), np.nan).reshape(x.shape)
    fig, ax = plt.subplots(figsize=(10, 3.2), layout="constrained")
    ax.set(facecolor="0.85", xlabel="mm", ylabel="mm"), ax.set_title("Speed, m/s", loc="left")
    fig.colorbar(ax.imshow(speed, origin="lower", extent=(0, LONG, -side, side), cmap="viridis"), ax=ax)
    fig.savefig(to, dpi=120), plt.close(fig)


def main():
    OUT.mkdir(exist_ok=True)
    found = {}
    for name, wave in (("straight", 0.0), ("wavy", 3.0)):
        side = wave + RADIUS + 0.3
        r = found[name] = streamwise.flow(passage(wave), 2.0, along="x", across=10, box=((0, -side, -1.8), (LONG, side, 1.8)))
        print(f"{name}: {r}")
        picture(r, side, OUT / f"cooling_passage_{name}.png")
    a, b = found["straight"], found["wavy"]
    print(f"the bends cost {b.drop / a.drop - 1:+.0%} pressure for {b.film / a.film - 1:+.0%} heat transfer")
    print("pictures:", OUT / "cooling_passage_*.png")
    return b.drop / a.drop, b.film / a.film


if __name__ == "__main__":
    main()
