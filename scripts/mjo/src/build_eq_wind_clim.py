#!/usr/bin/env python3
"""
Build the equatorial 10 m zonal-wind climatology used to anomalize the AIFS/IFS
ensemble Hovmöller. Averages 5°S–5°N and fits a smooth day-of-year harmonic
(mean + annual + semiannual) per longitude. Output: data/reference/eq_u10_clim.nc
(coeffs: coef × longitude), committed; the daily workflow only reads this.

Modes:
  --mode daily   (default) true ERA5 daily means, 1991-2020, streamed per year
                 from ARCO-ERA5 (00/06/12/18 UTC averaged to daily; no CDS).
  --mode monthly ERA5 monthly means (one small CDS request) — fast fallback; the
                 seasonal cycle is ~identical after the harmonic fit.

    python src/build_eq_wind_clim.py            # daily
    python src/build_eq_wind_clim.py --mode monthly
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from doycal import doy366, noleap_doy

REF = Path("data/reference")
MONTHLY_RAW = REF / "era5_u10_monthly.nc"
OUT = REF / "eq_u10_clim.nc"
LON_GRID = np.arange(0.0, 360.0, 1.0)
LAT_BAND = 5.0
YEARS = range(1991, 2021)
AREA = [6, -180, -6, 179.75]
GRID = [1.0, 1.0]


ARCO_URL = "gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3"
ARCO_HOURS = [0, 6, 12, 18]  # 4×/day -> daily mean


def build_arco():
    """True ERA5 daily-mean climatology streamed from ARCO-ERA5 (Google Cloud,
    no CDS queue). Per-year so progress is visible and memory bounded."""
    import time

    ds = xr.open_zarr(ARCO_URL, storage_options={"token": "anon"})
    u = ds["10m_u_component_of_wind"].sel(latitude=slice(6, -6))
    lat = u.latitude
    w = np.cos(np.deg2rad(lat)).where(np.abs(lat) <= LAT_BAND, 0.0)
    lon = u.longitude.values
    ssum = np.zeros((366, lon.size))  # doy366 slots: 29 Feb = 59, 1 March = 60 in every year
    scnt = np.zeros(366)
    for y in YEARS:
        uy = u.sel(time=slice(f"{y}-01-01", f"{y}-12-31"))
        uy = uy.sel(time=uy.time.dt.hour.isin(ARCO_HOURS))
        daily = uy.weighted(w).mean("latitude").resample(time="1D").mean()
        t0 = time.time()
        dv = daily.compute()
        doy = doy366(dv.time.values)
        for i, dd in enumerate(doy):
            ssum[dd] += dv.values[i]
            scnt[dd] += 1
        print(f"  {y}: {dv.sizes['time']} days in {time.time() - t0:.0f}s", flush=True)
    clim = ssum / np.maximum(scnt, 1)[:, None]
    # slot positions on the common-year day axis of the harmonic phase (29 Feb at 59.5)
    xs = noleap_doy(pd.date_range("2000-01-01", "2000-12-31"))
    clim_da = xr.DataArray(clim, dims=("doy", "longitude"), coords={"doy": xs, "longitude": lon})
    clim_da = clim_da.assign_coords(longitude=clim_da.longitude % 360).sortby("longitude").interp(longitude=LON_GRID)
    coeffs = _fit_harmonics(clim_da.values, clim_da.doy.values)
    _save(coeffs, "ERA5 1991-2020 daily means (ARCO-ERA5)")


def _band_series(u: xr.DataArray) -> xr.DataArray:
    """5°S–5°N cosine-weighted mean on the 1° longitude grid -> (time, lon)."""
    latn = "latitude" if "latitude" in u.coords else "lat"
    lonn = "longitude" if "longitude" in u.coords else "lon"
    lat = u[latn]
    w = np.cos(np.deg2rad(lat)).where(np.abs(lat) <= LAT_BAND, 0.0)
    band = u.weighted(w).mean(dim=latn)
    band = band.assign_coords({lonn: (band[lonn] % 360)}).sortby(lonn)
    return band.interp({lonn: LON_GRID})


def _fit_harmonics(clim_by_doy: np.ndarray, doys: np.ndarray) -> np.ndarray:
    """Mean + annual + semiannual harmonics; doys are common-year days (doycal.noleap_doy)."""
    w = 2 * np.pi * doys / 365.25
    X = np.column_stack([np.ones_like(w), np.cos(w), np.sin(w), np.cos(2 * w), np.sin(2 * w)])
    return np.linalg.lstsq(X, clim_by_doy, rcond=None)[0]  # (5, nlon)


def build_monthly():
    import cdsapi

    if not MONTHLY_RAW.exists():
        REF.mkdir(parents=True, exist_ok=True)
        print("requesting ERA5 monthly 10u …", flush=True)
        cdsapi.Client(quiet=True).retrieve(
            "reanalysis-era5-single-levels-monthly-means",
            {
                "product_type": "monthly_averaged_reanalysis",
                "variable": "10m_u_component_of_wind",
                "year": [str(y) for y in YEARS],
                "month": [f"{m:02d}" for m in range(1, 13)],
                "time": "00:00",
                "area": AREA,
                "grid": GRID,
                "format": "netcdf",
            },
            str(MONTHLY_RAW),
        )
    ds = xr.open_dataset(MONTHLY_RAW)
    uname = "u10" if "u10" in ds else next(iter(ds.data_vars))
    band = _band_series(ds[uname])
    tname = "valid_time" if "valid_time" in band.coords else "time"
    t = pd.to_datetime(band[tname].values)
    clim = band.groupby(xr.DataArray(t.month, dims=tname, name="month")).mean()
    mid = pd.to_datetime([f"2001-{m:02d}-15" for m in range(1, 13)]).dayofyear.values
    coeffs = _fit_harmonics(clim.transpose("month", "longitude").values, mid)
    _save(coeffs, "ERA5 1991-2020 monthly means")


def _save(coeffs, base):
    xr.DataArray(
        coeffs,
        dims=("coef", "longitude"),
        coords={"coef": np.arange(5), "longitude": LON_GRID},
        attrs={"base": base, "var": "10u", "lat_band": f"|lat|<= {LAT_BAND}"},
    ).to_netcdf(OUT)
    print(f"  saved {OUT} ({base})", flush=True)


def eval_clim(coeffs: np.ndarray, doy) -> np.ndarray:
    """Climatology at common-year day `doy` (doycal.noleap_doy: 1 March = 60 in every year, 29 Feb = 59.5)."""
    w = 2 * np.pi * np.asarray(doy, float) / 365.25
    X = np.stack([np.ones_like(w), np.cos(w), np.sin(w), np.cos(2 * w), np.sin(2 * w)], axis=-1)
    return X @ coeffs


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["daily", "monthly"], default="daily")
    args = ap.parse_args()
    if args.mode == "daily":
        build_arco()  # ERA5 daily means streamed from ARCO (no CDS)
    else:
        build_monthly()  # CDS monthly-means fallback
