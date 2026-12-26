#!/usr/bin/env python3
"""wcb_flow.py on made-up air whose answers are known."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import elias as E
import wcb_flow as F

SHAPE = (F.P.size, F.LAT.size, F.LON.size)


def test_sources():
    assert [F.source(h) for h in (-72, -69, -3, 0, 6)] == [(-78, 6), (-72, 3), (-6, 3), (0, 0), (0, 6)]


def test_carry():
    """A steady east wind and ascent: 48 h east by u t / (a cos lat), 600 hPa up."""
    n = 17
    u = np.broadcast_to(20.0 * np.cos(np.deg2rad(F.LAT))[:, None], (n, *SHAPE))
    wind = dict(u=u, v=np.zeros_like(u), w=np.full_like(u, -600e2 / (48 * 3600)))
    lat, lon, p = F.carry(wind, 0, np.array([40.0]), np.array([170.0]), np.array([950e2]), 16)
    assert abs(lon[-1, 0] - (170.0 + 20.0 * 48 * 3600 / F.W.METRE)) < 1e-6 and lat[-1, 0] == 40.0
    assert abs(p[-1, 0] - 350e2) < 1e-3


def test_heating():
    """Saturated air going up warms by the vapour its moist adiabat drops; dry or sinking air does not."""
    t = (300.0 * (F.P / 1e5) ** 0.19)[:, None]
    qs = F.saturation(t, F.P[:, None])
    h = F.heating(t, qs, np.full_like(t, -0.5))
    assert (h[:8] > 0).all()
    assert (F.heating(t, 0.5 * qs, np.full_like(t, -0.5)) == 0).all() and (
        F.heating(t, qs, np.full_like(t, 0.5)) == 0
    ).all()
    k = 3  # 700 hPa: a parcel lifted 10 hPa keeps cp T + L q + g z
    dp, T, p = -1000.0, t[k, 0], F.P[k]
    dth = h[k, 0] * dp / -0.5
    dT = dth * (p / 1e5) ** E.KAPPA + E.KAPPA * T / p * dp
    dq = F.saturation(T + dT, p + dp) - F.saturation(T, p)
    assert abs(F.LV * -dq / (E.CP * (dT - E.KAPPA * T / p * dp)) - 1) < 0.05


def test_core_grid():
    """A smooth field comes out on the Gaussian grid where it should."""
    lat, lon = 90.0 - 0.25 * np.arange(721), -180.0 + 0.25 * np.arange(1440)
    y, x = np.deg2rad(lat)[:, None], np.deg2rad(lon)
    got = F.core_grid(np.sin(y) + 0.3 * np.cos(y) * np.sin(x), lat, lon)
    mu, x = np.polynomial.legendre.leggauss(128)[0], np.deg2rad(np.arange(256) * 360 / 256)[:, None]
    assert np.abs(got - (mu + 0.3 * np.sqrt(1 - mu**2) * np.sin(x))).max() < 2e-3


def test_ground():
    """The surface sits where the pressure profile puts it, below the lowest level too."""
    z = (8000.0 * np.log(1000.0 / np.array(F.CORE_LEV)))[:, None, None]
    assert np.abs(F.ground(z, np.array([[1020e2]])) + 8000 * np.log(1.02)).max() < 1e-6
    assert np.abs(F.ground(z, np.array([[700e2]])) - 8000 * np.log(1 / 0.7)).max() < 1e-6


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
            print("ok", name)
