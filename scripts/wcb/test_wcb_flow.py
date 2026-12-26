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


def test_pv_rate():
    """Solid rotation on isentropic layers: PV is -g (zeta + f) dtheta/dp; heating that peaks at 500 hPa makes PV below
    it and destroys PV above it, by the same rule."""
    s = np.sin(np.deg2rad(F.LAT))[:, None]
    u = np.broadcast_to(20.0 * np.cos(np.deg2rad(F.LAT))[:, None], SHAPE)
    v, p = np.zeros(SHAPE), F.P[:, None, None]
    turn = 2 * (7.2921e-5 + 20.0 / E.R_EARTH) * s
    got = F.pv_rate(np.broadcast_to(300.0 - 5e-4 * (p - 1e5), SHAPE), u, v)
    j = (F.LAT > -5) & (F.LAT < 88)
    assert np.abs(got[:, j] / (1e6 * E.G * turn * 5e-4)[j] - 1)[:, F.LAT[j] > 5].max() < 5e-3
    q = np.broadcast_to(1e-4 * np.exp(-(((p - 500e2) / 150e2) ** 2)), SHAPE)
    at = F.pv_rate(q, u, v)[:, F.LAT == 45.0, 0].ravel()
    assert at[F.LEV == 700] > 0 > at[F.LEV == 300]
    west = np.broadcast_to(1e-4 * np.sin(np.deg2rad(F.LON)), SHAPE)  # no shear, no dq/dp: nothing
    assert np.nanmax(np.abs(F.pv_rate(west, u, v))) < 1e-15


def test_follow():
    """A parcel in still PV that heating alone changes: the sum is the rate times the time."""
    b = dict(start=np.array([0, 1]), lat=np.full((2, 17), 45.0), lon=np.full((2, 17), 10.0), p=np.full((2, 17), 500e2))
    n = 18
    rate = np.full((n, *SHAPE), 1.0 / 86400) * np.array([1.0] * n)[:, None, None, None]
    pv = np.broadcast_to(np.arange(n)[:, None, None, None] * 3 / 24.0, (n, *SHAPE)).copy()
    got = F.follow(b, pv, rate)
    assert got[24][1:3] == (1.0, 1.0) and got[48][1:3] == (2.0, 2.0)


def test_response():
    """Heating in mid-troposphere raises the heights above it and lowers those below, with no net change of the column;
    and the solution satisfies the equation it came from, worked out another way."""
    s = np.interp(0.5 * (F.P[1:] + F.P[:-1]), [1e4, 3e4, 5e4, 1e5], [2e-5, 5e-6, 2.2e-6, 1.5e-6])
    lat, lon = np.deg2rad(F.LAT)[:, None], np.deg2rad(F.LON - F.LON[180])[None]
    away = np.arccos(np.clip(np.sin(lat) * np.sin(np.pi / 4) + np.cos(lat) * np.cos(np.pi / 4) * np.cos(lon), -1, 1))
    warm = 10 / 86400 * np.exp(-(((F.P - 5e4) / 1.5e4) ** 2))[:, None, None] * np.exp(-((away / 0.1) ** 2))
    z = F.Response(s)(warm)
    j = int(np.flatnonzero(F.LAT == 45)[0])
    day = 86400 * z[:, j, 180]
    assert day[F.LEV == 250][0] > 10 and day[F.LEV == 925][0] < -5, day
    f = 2 * 7.2921e-5 * np.sin(lat)
    psi = F.E.G * z / np.where(np.abs(f) > 1e-6, f, np.nan)
    assert np.nanmax(np.abs(np.tensordot(F.thickness(), psi, 1))) < 1e-9 * np.nanmax(np.abs(psi)) * 9e4
    g = (f * np.diff(psi, axis=0) / np.diff(F.P)[:, None, None]
         + F.E.RD * 0.5 * (warm[1:] + warm[:-1]) / (0.5 * (F.P[1:] + F.P[:-1]))[:, None, None]) * f / s[:, None, None]  # fmt: skip
    g = np.concatenate([0 * g[:1], g, 0 * g[:1]])
    stretch = -np.diff(g, axis=0) / F.thickness()[:, None, None]
    a, h = 6.371e6, np.deg2rad(1)
    cos = np.cos(lat)
    lap = (np.gradient(cos * np.gradient(psi, h, axis=1), h, axis=1) / cos
           + (np.roll(psi, -1, 2) - 2 * psi + np.roll(psi, 1, 2)) / h**2 / cos**2) / a**2  # fmt: skip
    near = np.s_[:, j - 15 : j + 16, 160:200]
    assert np.abs(lap + stretch)[near].max() < 0.1 * np.abs(stretch)[near].max()


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
            print("ok", name)
