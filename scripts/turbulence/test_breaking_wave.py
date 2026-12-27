#!/usr/bin/env python3
"""breaking_wave.py: air at rest stays so, and a low hill gives the waves of the linear answer."""

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import breaking_wave as B
import mountain_wave as W


def air(u, n, top=28000.0):
    z = np.arange(0, top, 100.0)
    return z, 290 * np.exp(n**2 * z / B.G), u + 0 * z, 0 * z


def hill(n, dx, a, h0):
    x = (np.arange(n) - n // 2) * dx
    return x, h0 / (1 + (x / a) ** 2)


def test_rest():
    _, h = hill(160, 1000.0, 5000.0, 1500.0)
    got = B.Slice(1000.0, h - h[0], air(0.0, 0.01), 1e5).run(1800)
    assert np.abs(got.w).max() < 0.02 and np.abs(got.u).max() < 0.05, (np.abs(got.w).max(), np.abs(got.u).max())


def test_linear():
    """A hill of 10 m: the size of w within 5 % of the linear answer up to 11 km, its shape within 15 %."""
    dx = 1000.0
    x, h = hill(240, dx, 5000.0, 10.0)
    got = B.Slice(dx, h - h[0], air(20.0, 0.01), 1e5, B.Setup(top=32000.0, calm=20000.0)).run(3 * 3600)
    z = np.arange(0, 30001, 100.0)
    rho = np.exp(np.interp(z, got.zc[:, 0], np.log(got.rt[:, 0] / got.th0[:, 0])))
    drag, W.DRAG = W.DRAG, 1e-6
    want = W.solve(z, 20 + 0 * z, 1e-4 + 0 * z, rho, x, h)["w"]
    W.DRAG = drag
    w, here = 0.5 * (got.w[1:] + got.w[:-1]), np.abs(x) < 40e3
    for q in (1500, 5000, 9000, 11000):
        a, b = w[np.abs(got.zc[:, 0] - q).argmin()][here], want[np.abs(z - q).argmin()][here]
        size, off = (a * b).sum() / (b * b).sum(), np.sqrt(((a - b) ** 2).sum() / (b * b).sum())
        assert abs(size - 1) < 0.05 and off < 0.15, (q, size, off)


def broken(steep):
    """The strongest wind at the ground and the weakest dtheta/dz aloft over a wide hill with N h / U = steep."""
    x, h = hill(260, 1000.0, 10000.0, steep * 2000.0)
    got = B.Slice(1000.0, h - h[0], air(20.0, 0.01), 1e5).run(2 * 3600)
    aloft = (got.zc > steep * 1000) & (got.zc < 14000) & (np.abs(x) < 60e3)
    return got.u[0].max(), (np.gradient(got.th, got.dz, axis=0) / got.jac)[aloft].min(), got.edr[aloft].max()


def test_low():
    """N h / U = 0.5: waves, none that break (they do from 0.85, Miles and Huppert 1969; sooner in air that thins)."""
    wind, lapse, edr = broken(0.5)
    assert wind < 32 and lapse > 0 and edr < 0.02, (wind, lapse, edr)


def test_high():
    """N h / U = 1.2: they break, and the wind down the lee is more than twice what comes in."""
    wind, lapse, edr = broken(1.2)
    assert wind > 50 and lapse < -1e-3 and edr > 0.3, (wind, lapse, edr)


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_") and name in (sys.argv[1:] or [name]):
            t = time.time()
            f()
            print("ok", name, f"{time.time() - t:.0f} s")
