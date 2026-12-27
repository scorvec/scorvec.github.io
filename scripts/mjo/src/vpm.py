"""The velocity-potential MJO index (VPM, after Ventrice et al. 2013): shared by its reference builder (build_vpm.py)
and the forecasts that project onto it.

The Wheeler-Hendon RMM with OLR replaced by 200 hPa velocity potential: 15°S-15°N means of χ200, u850 and u200 on
the RMM's 2.5° longitudes, each less a mean and three annual harmonics and less the mean of its previous WINDOW days,
divided by its longitude-averaged standard deviation, projected on the two combined EOFs of ERA5 1991-2020
(data/reference/vpm_ref.nc) and divided by each PC's standard deviation, so an amplitude of 1 means what it means for
the RMM. χ is smooth and global, so it carries the MJO's divergent circulation over the Maritime Continent and the
Pacific where OLR is patchy; for the same reason a growing El Niño leaks into it more, and the reference keeps a
correction on dN34 as the site's cleaned RMM does (enso_rmm.py).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from doycal import noleap_doy

REF = Path(__file__).resolve().parent.parent / "data" / "reference"
REF_FILE = REF / "vpm_ref.nc"
FIELDS = ("chi200", "u850", "u200")
LON = np.arange(0, 360, 2.5)  # the RMM's longitudes
BAND = 15.0
NHARM = 3
WINDOW = 120  # days of the low-frequency mean taken out, as for the RMM


def band(x: np.ndarray, lat: np.ndarray) -> np.ndarray:
    """x (..., lat, lon) -> its cos-weighted mean over |lat| <= BAND, (..., lon)."""
    m = np.abs(lat) <= BAND
    w = np.cos(np.deg2rad(lat[m]))
    return (x[..., m, :] * (w / w.sum())[:, None]).sum(-2)


def to_grid(x: np.ndarray, lon: np.ndarray) -> np.ndarray:
    """x (..., lon) on any longitudes -> on LON, linear and periodic."""
    lon = np.asarray(lon, float) % 360
    o = np.argsort(lon)
    lw = np.r_[lon[o][-1] - 360, lon[o], lon[o][0] + 360]
    xw = np.concatenate([x[..., o[-1:]], x[..., o], x[..., o[:1]]], -1)
    flat = xw.reshape(-1, xw.shape[-1])
    return np.stack([np.interp(LON, lw, row) for row in flat]).reshape(*x.shape[:-1], LON.size)


def chi200(u: np.ndarray, v: np.ndarray, lat: np.ndarray, lon: np.ndarray):
    """200 hPa winds (lat, lon) on a regular grid -> (χ in 10⁶ m² s⁻¹, its latitudes, longitudes) on walker_chi's strip,
    the χ history's grid, its 360° column dropped."""
    import walker_chi as wc

    def da(x):
        return xr.DataArray(x, dims=("latitude", "longitude"), coords={"latitude": lat, "longitude": lon})

    chi, clat, clon = wc.chi_strip(da(u), da(v))
    return chi[:, :-1].astype(float) / 1e6, clat, clon[:-1]


def design(t) -> np.ndarray:
    """(time, 2 NHARM + 1): a mean and NHARM annual harmonics on the common-year day."""
    a = 2 * np.pi * (noleap_doy(pd.DatetimeIndex(t)) - 1) / 365.0
    cols = [np.ones_like(a)]
    for k in range(1, NHARM + 1):
        cols += [np.cos(k * a), np.sin(k * a)]
    return np.stack(cols, 1)


def less_window(x: np.ndarray) -> np.ndarray:
    """x (day, lon), contiguous days -> x less the mean of its previous WINDOW days; NaN for the first WINDOW."""
    c = np.cumsum(np.r_[np.zeros((1, x.shape[1])), x], 0)
    out = np.full_like(x, np.nan, dtype=float)
    out[WINDOW:] = x[WINDOW:] - (c[WINDOW:-1] - c[: -WINDOW - 1]) / WINDOW
    return out


def load() -> xr.Dataset:
    return xr.open_dataset(REF_FILE).load()


def anomaly(ref: xr.Dataset, field: str, t, x: np.ndarray) -> np.ndarray:
    """Band means x (..., time, lon) of `field` on LON at days t -> less the reference's harmonics."""
    return x - design(t) @ ref.harmonics.sel(field=field).values


def components(ref: xr.Dataset, filtered: dict[str, np.ndarray]) -> np.ndarray:
    """{field: anomaly less its previous-window mean, (..., lon)} -> (..., 2): VPM1 and VPM2 in RMM units."""
    x = np.concatenate([filtered[f] / float(ref.norm.sel(field=f)) for f in FIELDS], -1)
    e = ref.eof.values.reshape(2, -1)
    return (x @ e.T) / ref.pc_std.values
