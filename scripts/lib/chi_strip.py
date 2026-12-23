"""The 200 hPa velocity potential of the tropics from winds on a regular global grid, in numpy alone.

What walker_chi.chi_strip (scripts/mjo/src) solves with pyshtools for one field, as a matrix per zonal wavenumber built
once: a member's 46 days take a tenth of a second, and a job that runs a model needs no spherical-harmonic library. The
harmonics are those of degree LMAX and below and the strip is the χ history's grid, so the two can be read together.

    chi = strip(u, v)      winds (..., 121, 240) at 1.5 deg, 90 -> -90, from 0 E, m s-1 -> (..., 31, 172), 1e6 m2 s-1
"""

from functools import cache

import numpy as np

A = 6.371e6
LMAX = 42
NLAT = 2 * (LMAX + 1)
_all = 90.0 - np.arange(NLAT) * 180.0 / NLAT
LAT = _all[np.abs(_all) <= 32.0]
LON = np.arange(2 * NLAT) * 180.0 / NLAT


def legendre(m: int, x: np.ndarray) -> np.ndarray:
    """(LMAX + 2 - m, x): the associated Legendre functions of order m and degrees m..LMAX + 1, each with a unit
    integral of its square over x from -1 to 1."""
    p = np.zeros((LMAX + 2 - m, x.size))
    p[0] = np.sqrt(0.5 * np.prod([(2 * k + 1) / (2 * k) for k in range(1, m + 1)])) * (1 - x**2) ** (m / 2)
    if len(p) > 1:
        p[1] = np.sqrt(2 * m + 3) * x * p[0]
    for i in range(2, len(p)):
        n = m + i
        p[i] = (x * p[i - 1] - eps(n - 1, m) * p[i - 2]) / eps(n, m)
    return p


def eps(n, m: int):
    return np.sqrt((n**2 - m**2) / (4.0 * n**2 - 1))


@cache
def operators(nlat: int) -> tuple[np.ndarray, np.ndarray]:
    """The strip's χ of each zonal wavenumber from the winds': (m, strip latitude, latitude) for u and for v."""
    lat = np.linspace(np.pi / 2, -np.pi / 2, nlat)
    w = np.full(nlat, np.pi / (nlat - 1))
    w[[0, -1]] /= 2
    U, V = np.zeros((LMAX + 1, LAT.size, nlat), complex), np.zeros((LMAX + 1, LAT.size, nlat), complex)
    for m in range(LMAX + 1):
        n = np.arange(max(m, 1), LMAX + 1)
        full, out = legendre(m, np.sin(lat)), legendre(m, np.sin(np.deg2rad(LAT)))[n - m]
        below = np.where((n > m)[:, None], full[np.maximum(n - 1 - m, 0)], 0.0)
        slope = ((n + 1) * eps(n, m))[:, None] * below - (n * eps(n + 1, m))[:, None] * full[n + 1 - m]  # cos dP/dlat
        inverse = -A / (n * (n + 1.0))  # of the Laplacian, times the 1 / A of the divergence
        U[m] = (out.T * inverse) @ (1j * m * full[n - m] * w)
        V[m] = (out.T * inverse) @ (-slope * w)
    return U, V


def strip(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    U, V = operators(u.shape[-2])
    nx = u.shape[-1]
    fu, fv = (np.fft.rfft(f, axis=-1)[..., : LMAX + 1] / nx for f in (u, v))
    c = np.einsum("mjy,...ym->...jm", U, fu) + np.einsum("mjy,...ym->...jm", V, fv)
    full = np.zeros((*c.shape[:-1], LON.size // 2 + 1), complex)
    full[..., : LMAX + 1] = c * LON.size
    return np.fft.irfft(full, LON.size, axis=-1) / 1e6
