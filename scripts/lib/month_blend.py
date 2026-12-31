"""Monthly patterns read at a day of the year: the two whose mid-months bracket it, weighted linearly.

The teleconnection projectors are fitted per calendar month. Read as a step, an index jumps at the first of a month
with no change in the weather (by up to 0.4 seasonal sd, against 0.03 on another day of an ensemble mean), so a day
takes both neighbouring months' patterns, as CPC's daily indices do.
"""

from __future__ import annotations

import numpy as np

LENGTH = np.array([31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])
MID = np.cumsum(LENGTH) - LENGTH / 2 + 0.5  # the common-year day at each month's middle


def pairs(doys, months, defined=None) -> list:
    """[(month index 0..11, weight), (...)] for samples of day-of-year key ``doys`` (common-year day, 1-365) in calendar
    ``months`` (1-12). ``defined``: the months in which a pattern exists; a day beside one where it does not takes its
    own month's alone."""
    doys, own = np.asarray(doys, "float64"), np.asarray(months) - 1
    x = np.r_[MID[-1] - 365, MID, MID[0] + 365]
    j = np.clip(np.searchsorted(x, doys, side="right") - 1, 0, 12)
    w = (doys - x[j]) / (x[j + 1] - x[j])
    lo, hi = (j - 1) % 12, j % 12
    if defined is not None:
        ok = np.isin(np.arange(1, 13), sorted(defined))
        lo, hi = np.where(ok[lo], lo, own), np.where(ok[hi], hi, own)
    return [(lo, 1 - w), (hi, w)]


def project(anom, doys, months, P, std=None, defined=None) -> np.ndarray:
    """Each sample's anomaly (n, lat, lon), over the month's ``std`` (12, lat, lon) where given, dotted with the blended
    projectors ``P`` (12, lat, lon) -> (n,)."""
    Q = P if std is None else np.divide(P, std, out=np.zeros(np.broadcast_shapes(P.shape, std.shape)), where=std > 0)
    out = np.zeros(len(anom))
    for month, w in pairs(doys, months, defined):
        for m in np.unique(month):
            k = month == m
            out[k] += w[k] * np.tensordot(anom[k], Q[m], axes=([1, 2], [0, 1]))
    return out
