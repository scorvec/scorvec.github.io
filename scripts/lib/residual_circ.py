"""The residual (Brewer-Dobson) circulation from zonal means and the waves' eddy fluxes: downward control, and the weekly
form of it for a forecast's planetary waves."""

from __future__ import annotations

import numpy as np

A_E, G, K, P0, OM = 6.371e6, 9.80665, 0.2857, 1000.0, 7.292e-5
LAT = np.arange(-90.0, 91.0)  # the grid a week's streamfunction is computed on: derivatives depend on the grid
SMOOTH = 2.0  # degrees, the Gaussian the zonal means and fluxes are smoothed with
BASE = 200.0  # hPa: the fluxes are taken from here up
SHOWN = (5.0, 100.0)  # hPa, the levels of the forecast


def downward_control(lat, p_hpa, ubar, tbar, vT, uv, uw, X):
    """Steady downward control. Inputs on (lev, lat), p ascending (top -> bottom), eddy covariances with omega in Pa/s,
    X = parameterized drag (m/s^2). Returns psi* (1e9 kg/s) from the total, the resolved EP-flux part and the X part."""
    phi = np.deg2rad(lat)
    c = np.cos(phi)
    cc = np.where(np.abs(c) < 1e-3, 1e-3, c)
    p = p_hpa * 100.0
    th = tbar * (P0 / p_hpa)[:, None] ** K
    vth = vT * (P0 / p_hpa)[:, None] ** K
    th_p = th / p[:, None] * np.gradient(np.log(th), np.log(p), axis=0)  # through ln theta: theta curves sharply in p
    th_p = np.where(th_p > -1e-7, -1e-7, th_p)  # stable floor: an unstable mean must not flip v*, w*
    u_p = np.gradient(ubar, p, axis=0)
    f = 2 * OM * np.sin(phi)
    fhat = f[None, :] - np.gradient(ubar * c[None, :], phi, axis=1) / (A_E * cc[None, :])
    Fphi = A_E * c[None, :] * (u_p * vth / th_p - uv)
    Fp = A_E * c[None, :] * (fhat * vth / th_p - uw)
    divF = np.gradient(Fphi * c[None, :], phi, axis=1) / (A_E * cc[None, :]) + np.gradient(Fp, p, axis=0)
    D_ep = divF / (A_E * cc[None, :])
    fh = np.where(np.abs(fhat) < 1e-6, np.nan, fhat)

    def integ(Dx):
        q = Dx / fh
        cum = np.concatenate(
            [np.zeros((1, q.shape[1])), np.cumsum(0.5 * (q[1:] + q[:-1]) * np.diff(p)[:, None], axis=0)]
        )
        return -(2 * np.pi * A_E * c[None, :] / G) * cum / 1e9

    return integ(D_ep + X), integ(D_ep), integ(X)


def fill_tropics(psi, lat, edge=15.0):
    """Replace |lat| < edge (downward control undefined as fhat -> 0) by linear interpolation in sin(lat) between the
    edges - the profile of uniform tropical upwelling."""
    out = psi.copy()
    s = np.sin(np.deg2rad(lat))
    i0, i1 = int(np.argmin(np.abs(lat + edge))), int(np.argmin(np.abs(lat - edge)))
    w = (s[i0 + 1 : i1] - s[i0]) / (s[i1] - s[i0])
    out[:, i0 + 1 : i1] = psi[:, [i0]] + (psi[:, [i1]] - psi[:, [i0]]) * w[None, :]
    return out


def weekly_psi(lat, lev, u, uv, vth, th, days):
    """Psi* (level, LAT), 1e9 kg/s, of a week from daily zonal means and planetary-wave fluxes (day, level, latitude), with
    the levels up to BASE hPa, ascending. days: the rows of the week.

    A steady circulation balances the wave driving alone. Over a week the wind changes too, and
        -fhat v* = D - du/dt,
    so its tendency (the slope of the week's daily winds) enters as a force of the opposite sign. Not in it: gravity-wave
    drag, waves of number 4 and more, the vertical momentum flux, and the driving above the top level."""
    from scipy.interpolate import CubicSpline
    from scipy.ndimage import gaussian_filter1d

    lat, lev = np.asarray(lat, float), np.asarray(lev, float)
    at = np.argsort(lev)[: int((lev <= BASE).sum())]
    o = np.argsort(lat)

    def grid(x):
        # splined and smoothed: linear interpolation between rings leaves kinks that the derivatives turn into stripes
        x = CubicSpline(lat[o], np.asarray(x, float)[:, at][..., o], axis=-1)(np.clip(LAT, lat.min(), lat.max()))
        return gaussian_filter1d(x, SMOOTH, axis=-1, mode="nearest")

    U, UV, VTH, TH = (grid(np.asarray(x)[days]) for x in (u, uv, vth, th))
    t = np.arange(len(U)) - (len(U) - 1) / 2
    slope = np.tensordot(t, U, 1) / max((t**2).sum(), 1.0) / 86400.0  # none from a single day
    p = lev[at]
    ex = (p / P0)[:, None] ** K
    uv0 = UV.mean(0)
    psi = downward_control(LAT, p, U.mean(0), TH.mean(0) * ex, VTH.mean(0) * ex, uv0, 0 * uv0, -slope)[0]
    return p, psi


def trailing_weeks(last: int):
    """The rows of days d-6 to d for every day d from 7 to last."""
    return [np.arange(d - 6, d + 1) for d in range(7, last + 1)]


def daily_psi(lat, lev, u, uv, vth, th, weeks):
    """weekly_psi of every one of weeks: (the shown levels, (week, level, latitude))."""
    got = [weekly_psi(lat, lev, u, uv, vth, th, days) for days in weeks]
    p = got[0][0]
    keep = (p >= SHOWN[0]) & (p <= SHOWN[1])
    return p[keep], np.array([x for _, x in got])[:, keep]
