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


def ball(centre_lev=4):
    y, x = F.LAT[:, None], F.LON
    far = np.hypot(y - 45.0, x * np.cos(np.deg2rad(45.0)))
    lev = np.exp(-(((np.arange(F.P.size) - centre_lev) / 1.5) ** 2))
    return lev[:, None, None] * np.exp(-((far / 6.0) ** 2))


def test_inversion():
    """The heights of a potential vorticity give it back, and heating makes a ridge above and a trough below."""
    lapse = np.diff(290.0 * (F.P / 1e5) ** -0.1) / np.diff(F.P)
    q = F.F * F.stretched(5.0 * ball(), lapse)
    assert abs((q * F.thickness()[:, None, None]).sum(axis=0)).max() < 1e-12
    solve = F.Inversion(lapse)
    z = solve(q)
    j, i = np.flatnonzero(F.LAT == 45.0)[0], np.flatnonzero(F.LON == 0.0)[0]
    assert z[8, j, i] > 5 and z[1, j, i] < -5
    psi = E.G * z / np.where(np.abs(F.F) > 1e-5, F.F, np.nan)
    cos = np.cos(np.deg2rad(F.LAT))[:, None]
    dy = np.gradient(psi, F.W.METRE, axis=1)
    lap = (np.roll(psi, -1, 2) + np.roll(psi, 1, 2) - 2 * psi) / (F.W.METRE * cos) ** 2 + np.gradient(
        dy * cos, F.W.METRE, axis=1
    ) / cos
    back = lap + np.einsum("kl,lji->kji", solve.stretch, psi)
    box = np.s_[:, j - 6 : j + 7, i - 6 : i + 7]
    assert np.abs(back[box] - q[box]).max() < 0.08 * np.abs(q).max()


def test_gathered():
    """A steady source carried east: the sum along the way is the source's own trail."""
    n = 17
    u = np.broadcast_to(20.0 * np.cos(np.deg2rad(F.LAT))[:, None], (n, *SHAPE))
    d = dict(ur=u, vr=np.zeros_like(u))
    one = np.ones((n, *SHAPE))
    keep = np.broadcast_to(np.cos(np.deg2rad(F.LON)), SHAPE)
    total, carried = F.gathered(d, one, 16, keep)
    assert np.allclose(total, 48 * 3600)
    back = 20.0 * 48 * 3600 / F.W.METRE
    assert np.abs(carried - np.cos(np.deg2rad(F.LON - back)))[:, F.LAT < 85].max() < 1e-3


def test_rotational():
    """A solid turn is left as it is; a wind that is all divergence goes."""
    y = np.deg2rad(F.LAT)[:, None]
    u, zero = 20.0 * np.cos(y) * np.ones(F.LON.size), np.zeros((F.LAT.size, F.LON.size))
    assert np.abs(F.rotational(u, zero) - np.stack([u, zero])).max() < 1e-3
    far = np.hypot(F.LAT[:, None] - 45.0, F.LON * np.cos(np.deg2rad(45.0)))
    chi = 1e7 * np.exp(-((far / 8.0) ** 2))
    cos = np.maximum(np.cos(y), 0.02)
    out = np.stack(
        [(np.roll(chi, -1, 1) - np.roll(chi, 1, 1)) / (2 * F.W.METRE * cos), np.gradient(chi, F.W.METRE, axis=0)]
    )
    assert np.abs(F.rotational(*out)).max() < 0.1 * np.abs(out).max()


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
            print("ok", name)
