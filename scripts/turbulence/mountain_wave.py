"""Steady mountain waves over a profile of wind and stability: the linear Taylor-Goldstein equation.

For each wavenumber k of the terrain the vertical motion follows w'' + (l^2 - k^2) w = 0, with the Scorer parameter l^2 =
N^2 / U^2 - U'' / U, in layers of even l^2: where l^2 > k^2 the wave travels up, where l^2 < k^2 it fades with height and
may leak through to the air above. At the ground it follows the terrain, w = U dh/dx; at the top it only goes up. DRAG
damps it slowly, which also absorbs it where the wind along it dies (a critical level).

Linear: the terrain is taken as low, so the shape of the waves and where they steepen are its answer, not the full
strength of a breaking wave or a windstorm.
"""

from __future__ import annotations

import numpy as np

DRAG = 1.0 / 7200.0  # 1/s
G = 9.80665


def scorer(z, u, n2, k):
    """l^2 (k, level) with the drag in it; z even."""
    bend = np.gradient(np.gradient(u, z), z)
    c = u - 1j * DRAG / k[:, None]
    return n2 / c**2 - bend / c


def solve(z, u, n2, rho, x, h):
    """The waves over the terrain h (m) at x, even and periodic, on even heights z above it: {w, u (m/s), rise (m), slope}
    (level, x), slope = d(rise)/dz, which is -1 where the air has lost its stability and 1 where it is infinitely thin."""
    z, u = np.asarray(z, float), np.asarray(u, float)
    dz = z[1] - z[0]
    k = 2 * np.pi * np.fft.rfftfreq(x.size, x[1] - x[0])
    hk = np.fft.rfft(h - h.mean())
    k, hk = k[1:], hk[1:]
    m = np.sqrt(scorer(z, u, n2, k) - k[:, None] ** 2 + 0j)
    m = np.where(m.imag < 0, -m, m)  # fading upwards; the drag settles which way a travelling wave goes
    r = 1j * m[:, -1]  # w' / w at the top of the layer below
    ratio = np.empty((k.size, z.size), complex)
    ratio[:, -1] = r
    step = np.empty((k.size, z.size - 1), complex)
    for q in range(z.size - 2, -1, -1):
        a = 0.5 * (m[:, q] + m[:, q + 1])
        c, s = np.cos(a * dz), np.sin(a * dz) / a
        step[:, q] = 1 / (c - r * s)  # w above over w here
        r = (r * c + a**2 * s) / (c - r * s)
        ratio[:, q] = r
    grown = np.concatenate([np.ones((k.size, 1)), np.cumprod(step, axis=1)], axis=1)
    wk = 1j * k[:, None] * (u[0] - 1j * DRAG / k[:, None]) * hk[:, None] * grown * np.sqrt(rho[0] / rho)
    slope = ratio + 0.5 * np.gradient(-np.log(rho), z)  # the density's share of w' / w
    c = 1j * k[:, None] * (u - 1j * DRAG / k[:, None])
    rise = wk / c
    rising = rise * (slope - np.gradient(u, z) / (u - 1j * DRAG / k[:, None]))

    def back(a):
        full = np.concatenate([np.zeros((1, z.size)), a])
        return np.fft.irfft(full, x.size, axis=0).T

    return dict(w=back(wk), u=back(1j * wk * ratio / k[:, None]), rise=back(rise), slope=back(rising))
