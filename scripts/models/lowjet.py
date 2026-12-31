"""The low-level jet and the low-level wind shear on the HRRR's own levels, which follow the ground.

  llj   the strongest wind from the ground to JET_TOP above it: u, v and its height above ground; a true low-level jet
        where that maximum is at least JET_MIN, above SURFACE_LAYER, and the wind over it falls by JET_DROP or more
        before it rises past the maximum again or reaches DROP_TOP (Bonner 1968, criterion 1)
  lls   the vector difference between the wind SHEAR_TOP (2,000 ft) above ground and the 10 m wind

The levels are the first N_LEV hybrid levels of wrfnat: about 8, 40, 90, 160 m ... 3 km above ground, over high ground
as over low, so nothing is extrapolated below it.
"""

from __future__ import annotations

import numpy as np

N_LEV = 16
JET_TOP, DROP_TOP = 2000.0, 3000.0  # m above ground
JET_MIN, JET_DROP, SURFACE_LAYER = 12.0, 6.0, 80.0  # m/s, m/s, m
SHEAR_TOP = 609.6  # m: 2,000 ft


def want():
    """.idx regexes of the wrfnat messages."""
    return {
        f"nat:{v}:{k}": rf"^{v}:{k} hybrid level:(anl|\d+ hour fcst):?$"
        for v in ("UGRD", "VGRD", "HGT")
        for k in range(1, N_LEV + 1)
    }


def strongest(u, v, h):
    """u, v (m/s), h (m above ground), each (level, y, x) from the ground up -> u, v, height of the strongest wind up to
    JET_TOP, and where it is a low-level jet."""
    s = np.hypot(u, v)
    k = np.argmax(np.where(h <= JET_TOP, s, -1.0), axis=0)[None]
    um, vm, hm, top = (np.take_along_axis(a, k, 0)[0] for a in (u, v, h, s))
    below = np.ones(top.shape, bool)  # the wind has not risen past the maximum yet
    falls = np.zeros(top.shape, bool)
    for i in range(1, len(s)):
        over = (i > k[0]) & (h[i] <= DROP_TOP)
        below &= ~over | (s[i] <= top)
        falls |= over & below & (s[i] <= top - JET_DROP)
    return um, vm, hm, falls & (top >= JET_MIN) & (hm > SURFACE_LAYER)


def patches(jet, cells=7):
    """The jet flag where most of the cells x cells points around agree, so its outline has no specks or pinholes."""
    from scipy.ndimage import uniform_filter

    return uniform_filter(jet.astype(np.float32), cells, mode="nearest") > 0.5


def at_height(a, h, z):
    """a (level, y, x) at z metres above ground, linear in height between the levels around it."""
    k = np.clip((h < z).sum(axis=0), 1, len(h) - 1)[None]
    h0, h1, a0, a1 = (np.take_along_axis(x, q, 0)[0] for x, q in ((h, k - 1), (h, k), (a, k - 1), (a, k)))
    return a0 + (a1 - a0) * np.clip((z - h0) / (h1 - h0), 0.0, 1.0)


def shear(u, v, h, u10, v10):
    """The wind SHEAR_TOP above ground less the 10 m wind (m/s, vector)."""
    return at_height(u, h, SHEAR_TOP) - u10, at_height(v, h, SHEAR_TOP) - v10
