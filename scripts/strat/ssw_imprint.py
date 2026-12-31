#!/usr/bin/env python3
"""The surface response the CMIP6 coupling test measures (cmip6_coupling_extract.py): a day's sea-level pressure projected
on the CMIP6 post-SSW pattern.

PATTERN. The CMIP6 "What usually follows" composite (reference/cmip6_follow.nc, build_cmip6_follow.py): the nine
models' sea-level pressure anomaly over days 1-60 after their sudden warmings (set ssw_all, the mean of the d1_30 and
d31_60 windows), the models weighted equally, on its 2.5 deg boxes 20-90N. Only the robust cells carry weight (across
models a t-test passing FDR 10 % and at least 80 % of the models on the sign, strat_history.robust); the rest are zero.

INDEX. I = sum(w P A) / sum(w P^2) over the boxes, w = cos(latitude), A = the day's sea-level pressure anomaly averaged
onto the same boxes (area-weighted overlap, any regular grid): 1 = an imprint as strong as the CMIP6 composite, positive
= SSW-like (pressure high over the Arctic, low across the mid-latitude Atlantic: a negative Arctic Oscillation).
Anomalies are taken from ERA5's 1991-2020 four-harmonic day-of-year climatology (366 slots) with each box's linear trend
removed, the coefficients stored in reference/ssw_imprint.nc (build_ssw_imprint.py).
"""

from __future__ import annotations
import sys

from pathlib import Path

import pyproj  # noqa: F401  (load pyproj's libproj before xarray/eccodes: else a double free at exit)
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))

HERE = Path(__file__).resolve().parent
REF = HERE / "reference" / "ssw_imprint.nc"
LAT_EDGES = np.arange(20.0, 90.0 + 1e-6, 2.5)  # the CMIP6 composite's boxes
LON_EDGES = np.arange(0.0, 360.0 + 1e-6, 2.5)
HARMONICS = 4
EPOCH = pd.Timestamp("1991-01-01")  # the trend's origin


def _overlap(centres: np.ndarray, width: float, edges: np.ndarray) -> np.ndarray:
    """(boxes, cells) overlap lengths of 1-D cells of `width` centred on `centres` with the boxes between `edges`."""
    lo, hi = centres - width / 2, centres + width / 2
    return np.clip(np.minimum(hi[None], edges[1:, None]) - np.maximum(lo[None], edges[:-1, None]), 0.0, None)


class Boxes:
    """Area-weighted averaging of a regular lat-lon grid onto the 2.5 deg boxes: boxes(field) for (..., lat, lon)."""

    def __init__(self, lat, lon):
        lat, lon = np.asarray(lat, float), np.asarray(lon, float) % 360.0
        dla, dlo = abs(lat[1] - lat[0]), abs(lon[1] - lon[0])
        wla = _overlap(lat, dla, LAT_EDGES) * np.cos(np.deg2rad(lat))[None]
        # a cell straddling 0 E also overlaps the boxes just below 360 E
        wlo = (
            _overlap(lon, dlo, LON_EDGES)
            + _overlap(lon - 360.0, dlo, LON_EDGES)
            + _overlap(lon + 360.0, dlo, LON_EDGES)
        )
        if (wla.sum(1) == 0).any() or (wlo.sum(1) == 0).any():
            raise ValueError("the grid does not cover 20-90N at every longitude")
        self.wla = wla / wla.sum(1, keepdims=True)
        self.wlo = wlo / wlo.sum(1, keepdims=True)

    def __call__(self, field: np.ndarray) -> np.ndarray:
        return np.einsum("il,...lk,jk->...ij", self.wla, np.asarray(field, float), self.wlo, optimize=True)


def design(t: pd.DatetimeIndex) -> np.ndarray:
    """Four annual harmonics on the 366-slot day of year, then the linear trend in years from EPOCH."""
    from quantmet.degdays import doy366

    x = 2 * np.pi * (np.asarray(doy366(t), float) - 1) / 366.0
    cols = [np.ones(len(t))] + [f(k * x) for k in range(1, HARMONICS + 1) for f in (np.cos, np.sin)]
    return np.column_stack([*cols, (t - EPOCH).days.values / 365.25])


class Ref:
    """The stored pattern and baseline: ref.index(times, boxes_hpa) -> the imprint index of each day."""

    def __init__(self, path: Path = REF):
        import xarray as xr

        with xr.open_dataset(path) as f:
            ds = f.load()
        self.ds = ds
        self.pattern = ds.pattern.values  # (lat, lon) hPa, zero outside the robust cells
        self.w = np.cos(np.deg2rad(ds.lat.values))[:, None] * np.ones_like(self.pattern)
        self.coef = ds.baseline.values  # (term, lat, lon)

    def anomaly(self, t: pd.DatetimeIndex, slp_boxes: np.ndarray) -> np.ndarray:
        """(time, lat, lon) sea-level pressure on the boxes (hPa) less the ERA5 baseline of each day."""
        return np.asarray(slp_boxes, float) - np.einsum("tk,kij->tij", design(pd.DatetimeIndex(t)), self.coef)

    def project(self, anom: np.ndarray) -> np.ndarray:
        wp = self.w * self.pattern
        return (np.asarray(anom) * wp).sum((-2, -1)) / (wp * self.pattern).sum()

    def index(self, t, slp_boxes) -> np.ndarray:
        return self.project(self.anomaly(t, slp_boxes))
