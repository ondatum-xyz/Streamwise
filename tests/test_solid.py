"""Heat and stress in solids against exact answers."""
import numpy as np
import pytest

from streamwise import solid as S
from tests.test_flow import pytestmark  # noqa: F401

E, NU, A, B = 70000.0, 0.33, 5.0, 8.0                                                    # mm, N, MPa


@pytest.fixture(scope="module")
def tube():
    """A quarter of a thick tube, two cubes long and held to that length, cut by its bore and outside anywhere in the cubes."""
    h, r = 0.25, lambda P: np.hypot(P[:, 0], P[:, 1])
    hi = (8.5, 8.5, 2 * h)
    s = S.Solid(S.fractions(lambda P: np.maximum(A - r(P), r(P) - B), (0, 0, 0), hi, h), h)
    x, y, z = s.at.T
    held = np.c_[x < 1e-9, y < 1e-9, (z < 1e-9) | (z > 2 * h - 1e-9)]
    return s, S.fractions(lambda P: r(P) - A, (0, 0, 0), hi, h), S.fractions(lambda P: B - r(P), (0, 0, 0), hi, h), held


def test_pressure(tube):
    """Lame: growth of the bore within 0.5 %, stress in whole cubes within 2 %."""
    s, bore, _, held = tube
    U, _ = s.stretch(E, NU, load=s.pressure(bore, 10.0), held=held)
    r, k = np.hypot(*s.middles[:, :2].T), 10 * A * A / (B * B - A * A)
    a, b, c = k * (1 - B * B / r ** 2), k * (1 + B * B / r ** 2), 2 * NU * k
    exact = np.sqrt(0.5 * ((a - b) ** 2 + (b - c) ** 2 + (c - a) ** 2))
    whole = s.f[tuple(s.cells.T)] > 0.99
    off = (S.von_mises(s.stress(U, E, NU)) / exact - 1)[whole]
    at = np.abs(np.hypot(*s.at[:, :2].T) - A) < 0.3 * s.h
    grown = np.hypot(*U[at, :2].T).mean() / ((1 + NU) / E * k * ((1 - 2 * NU) * A + B * B / A)) - 1
    print(f"bore growth {grown:+.2%}, stress rms {np.sqrt((off ** 2).mean()):.2%}")
    assert abs(grown) < 0.005 and np.sqrt((off ** 2).mean()) < 0.02


def test_heat(tube):
    """Heat from a hot gas inside to a coolant outside, and the stress it leaves."""
    s, bore, out, held = tube
    lam, h1, h2, T1, T2, al = 0.02, 0.01, 0.02, 1000.0, 300.0, 2e-5
    T, _ = s.conduct(lam, film=[(bore, h1, T1), (out, h2, T2)])
    R = 1 / (h1 * A), np.log(B / A) / lam, 1 / (h2 * B)
    Q, r = (T1 - T2) / sum(R), np.hypot(*s.at[:, :2].T)
    inside = (r > A) & (r < B)
    off = (T - (T1 - Q * (R[0] + np.log(r / A) / lam)))[inside]
    through = (s.area(bore) * h1 * (T1 - T)).sum() / (Q * np.pi / 2 * 2 * s.h) - 1
    T = -Q / lam * np.log(np.clip(r, A - s.h, B + s.h) / A)
    U, _ = s.stretch(E, NU, held=held, alpha=al, T=T)
    q, (x, y, _), r = s.stress(U, E, NU, al, T), s.middles.T, np.hypot(*s.middles[:, :2].T)
    hoop = (q[:, 0] * y ** 2 + q[:, 1] * x ** 2 - 2 * q[:, 3] * x * y) / r ** 2
    exact = E * al * Q / lam / (2 * (1 - NU)) * (1 - np.log(B / r) - A * A / (B * B - A * A) * (1 + B * B / r ** 2) * np.log(B / A))
    whole = s.f[tuple(s.cells.T)] > 0.99
    bad = np.sqrt(((hoop - exact)[whole] ** 2).mean()) / np.abs(exact[whole]).max()
    print(f"temperature rms {np.sqrt((off ** 2).mean()):.2f} of {Q * R[1]:.0f} K, heat {through:+.2%}, thermal stress {bad:.2%}")
    assert np.sqrt((off ** 2).mean()) < 0.01 * Q * R[1] and abs(through) < 0.015 and bad < 0.02


@pytest.mark.parametrize("n", [1, 2])
def test_bending(n):
    """A strip one and two cubes thick bends as a beam should."""
    s = S.Solid(np.ones((20 * n, n, n)), 1 / n)
    end, F = s.at[:, 0] > 20 - 1e-9, np.zeros((s.n, 3))
    F[end, 2] = 1 / end.sum()
    U, _ = s.stretch(E, 0.0, load=F, held=s.at[:, 0] < 1e-9)
    assert U[end, 2].mean() == pytest.approx(20 ** 3 / (3 * E / 12) + 1.2 * 20 * 2 / E, rel=0.005)


def test_loose():
    """A piece held by nothing is dropped on request; pressure in a closed hollow pushes no way at all."""
    f = np.ones((12, 12, 12))
    f[4:7, 4:8, 5:8] = 0
    f[:, :, 9] = 0
    s = S.Solid(f, 0.5)
    assert np.abs(s.pressure((f == 0) & (np.arange(12) < 9), 3.0).sum(0)).max() < 1e-9
    assert len(s.pieces(s.at[:, 2] < 1e-9).cells) == (f[:, :, :9] > 0).sum()


def test_large_thin_ring_held_at_points():
    """A wide thin ring pressed from inside, all but free to turn: hoop stress as Lame has it. Whole displacements summed in 32 bits lost this."""
    a, b, h = 30.0, 33.0, 0.1
    M = int(np.ceil((b + 2 * h) / h))
    x = (np.arange(4 * M) + 0.5) * h / 2 - M * h
    r = np.hypot(x[:, None], x[None, :])
    share = lambda m: m.reshape(2 * M, 2, 2 * M, 2).mean((1, 3))[:, :, None]
    s = S.Solid(share((r >= a) & (r <= b)), h, (-M * h, -M * h, 0))
    held = np.zeros((s.n, 3), bool)
    held[:, 2] = True
    for x0, y0, d in ((b, 0, 1), (-b, 0, 1), (0, b, 0)):
        e = np.hypot(s.at[:, 0] - x0 * (1 - h / b), s.at[:, 1] - y0 * (1 - h / b)).argmin()
        held[np.abs(s.at - s.at[e])[:, :2].sum(1) < 0.1 * h, d] = True
    U, _ = s.stretch(1.3e5, 0.34, s.pressure(share(r < a), 5.0), held, most=2000)
    q = s.stress(U, 1.3e5, 0.34)
    R = np.hypot(*s.middles[:, :2].T)
    m = (R > a + 1) & (R < b - 1)
    both = q[m, 0] + q[m, 1]                                                              # hoop and radial together are the same everywhere
    assert abs(both.mean() / (2 * 5.0 * a * a / (b * b - a * a)) - 1) < 0.01
