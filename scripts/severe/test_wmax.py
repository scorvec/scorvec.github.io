#!/usr/bin/env python3
"""wmax.py on made-up columns whose answers are known."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import wmax as W


def column(cape, u10, winds):
    """The fields of one point: CAPE, the 10 m westerly and the westerly at LEVELS; no meridional wind."""
    f = {(p, None): np.array([[v]], float) for p, v in zip(W.SURFACE, (cape, u10, 0.0))}
    for lev, u in zip(W.LEVELS, winds):
        f |= {("u", lev): np.array([[u]], float), ("v", lev): np.zeros((1, 1))}
    return f


def test_weights():
    """They add to one, lie between the right levels, and give back a wind linear in ln p."""
    z = np.array([[-50.0, 0.0, 1200.0, 2500.0, 3100.0]])
    w = W.top_weights(z)
    assert np.allclose(w.sum(axis=0), 1.0) and (w >= 0).all()
    assert w[2, 0, 1] == 0 and w[0, 0, 4] == 0
    p = np.tensordot(np.log(W.LEVELS), w, axes=1)
    assert np.allclose(p, np.log(W.standard_pressure(np.maximum(z, 0) + W.DEPTH)), atol=1e-6)


def test_standard_pressure():
    assert abs(W.standard_pressure(0.0) - 1013.25) < 1e-9 and abs(W.standard_pressure(6000.0) - 471.8) < 0.5


def test_index():
    """sqrt(2 x 1250) x 20 = 1000; each criterion alone can fail; a missing CAPE is none."""
    w = W.top_weights(np.zeros((1, 1)))
    x, bad = W.index(column(1250.0, 5.0, (25.0,) * 3), w)
    assert abs(x[0, 0] - 1000.0) < 1e-2 and bad[0, 0]
    for cape, shear in ((100.0, 60.0), (5000.0, 9.0), (200.0, 20.0), (W.NOT_SET, 60.0)):
        assert not W.index(column(cape, 0.0, (shear,) * 3), w)[1][0, 0]
    assert W.index(column(W.NOT_SET, 0.0, (60.0,) * 3), w)[0][0, 0] == 0


def test_day():
    """The share counts a member once however many states are severe, and leaves the control out."""

    def states(_date, step, _wire):
        for m in range(W.MEMBERS + 1):
            hit = m == 0 or (m <= 10 and step in (30, 36)) or (10 < m <= 20 and step == 48)
            yield m, column(1250.0 if hit else 0.0, 0.0, (20.0,) * 3)

    real, W.states = W.states, states
    try:
        z = np.zeros((1, 1))
        out, n = W.one_day("20260101", 2, W.top_weights(z), z > 0, {})
    finally:
        W.states = real
    assert n == W.MEMBERS and abs(out["chance"][0, 0] - 40.0) < 1e-4
    assert out["median"][0, 0] == 0 and abs(out["control"][0, 0] - 1000.0) < 1e-2


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name)
