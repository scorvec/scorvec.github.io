#!/usr/bin/env python3
"""fast_wave.py: the steps in C give what the ones in numpy give. python scripts/turbulence/test_fast_wave.py"""

import time

import breaking_wave as B
import fast_wave as F
import numpy as np
from test_breaking_wave import air, hill


def made(kind, steep=1.2):
    _, h = hill(200, 1000.0, 10000.0, steep * 2000.0)
    z, th, u, v = air(20.0, 0.01)
    given = 1000.0, h - h[0], (z, th, u + z / 2000, v + z / 1500), 1e5
    return F.Slice(*given, kind=kind) if kind else B.Slice(*given)


def test_same():
    """Twenty minutes over a hill high enough to break the waves: alike to rounding in double precision."""
    a, b = made(None).run(1200), made("float64").run(1200)
    for n in F.AIR:
        x, y = getattr(a, n), getattr(b, n)
        assert np.abs(x - y).max() < 1e-7 * max(np.abs(x).max(), 1e-3), (n, np.abs(x - y).max(), np.abs(x).max())


def test_single():
    """An hour and a half in single precision: the same wind down the lee and the same strongest turbulence."""
    a, b = made("float64").run(5400), made("float32").run(5400)
    assert abs(a.u[0].max() - b.u[0].max()) < 0.5 and abs(a.edr.max() - b.edr.max()) < 0.05
    assert np.sqrt(np.mean((a.u - b.u) ** 2)) < 0.3, np.sqrt(np.mean((a.u - b.u) ** 2))


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_") and callable(test):
            t = time.time()
            test()
            print("ok", name, f"{time.time() - t:.1f} s")
