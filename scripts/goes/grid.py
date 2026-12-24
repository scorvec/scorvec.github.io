"""The GOES-East fixed grid at 0.5 km: longitude and latitude to pixel and back (GOES-R Product User Guide, vol. 3, 5.1.2.8).

Pixel (0, 0) is the centre of the disc's upper-left pixel; angles in radians; longitude east positive.
"""

from __future__ import annotations

import math

import numpy as np

A, B = 6378137.0, 6356752.31414  # GRS80
H = 42164160.0  # the satellite's distance from the Earth's centre
LON0 = math.radians(-75.0)
STEP = 14e-6  # radians per pixel
X0 = -0.151865  # scan angle of the first pixel's centre
N = 21696
TILE = 678
LTG_A, LTG_B = A + 14000, B + 6000  # the ellipsoid GLM positions are reported on: near the clouds' tops


def project(lon, lat, a: float = A, b: float = B):
    """(column, row, whether the satellite sees it) of a point on the ellipsoid with semi-axes a and b."""
    e2 = 1 - (b / a) ** 2
    phi = np.arctan((b / a) ** 2 * np.tan(lat))
    r = b / np.sqrt(1 - e2 * np.cos(phi) ** 2)
    sx = H - r * np.cos(phi) * np.cos(lon - LON0)
    sy = -r * np.cos(phi) * np.sin(lon - LON0)
    sz = r * np.sin(phi)
    seen = H * (H - sx) >= sy**2 + (a / b) ** 2 * sz**2
    x = np.arcsin(-sy / np.sqrt(sx**2 + sy**2 + sz**2))
    y = np.arctan(sz / sx)
    return (x - X0) / STEP, (-X0 - y) / STEP, seen


def unproject(i, j):
    """(longitude, latitude, cosine of the viewing zenith angle) of a pixel; off the disc, those of the nearest limb."""
    x, y = X0 + STEP * np.asarray(i, float), -X0 - STEP * np.asarray(j, float)
    cx, cy, sx, sy = np.cos(x), np.cos(y), np.sin(x), np.sin(y)
    a = sx**2 + cx**2 * (cy**2 + (A / B) ** 2 * sy**2)
    b = -2 * H * cx * cy
    rs = (-b - np.sqrt(np.maximum(b * b - 4 * a * (H * H - A * A), 0))) / (2 * a)
    px, py, pz = rs * cx * cy, -rs * sx, rs * cx * sy
    lon = LON0 - np.arctan2(py, H - px)
    lat = np.arctan((A / B) ** 2 * pz / np.hypot(H - px, py))
    c = np.cos(lat) * np.cos(lon - LON0)
    muv = (H * c - A) / np.sqrt(H * H + A * A - 2 * H * A * c)
    return lon, lat, np.clip(muv, 0, 1)
