#!/usr/bin/env python3
"""The normals the polar-cap forecasts and the one-member view (polarcap.py, member_sheets.py) are measured against.

ERA5 1991-2020 on WeatherBench 2's 1.5-deg cells (conservative cell means of ERA5, 240 x 121 with the poles), the
Northern Hemisphere from 19.5 N. Per cell a smooth curve through the twelve monthly means, every day of a month weighted
alike (scripts/lib/harmonic_clim.py: the mean and NHARM annual harmonics whose month averages match them):

  z500  the ERA5 store's daily means (the mean of 00, 06, 12 and 18 UTC, metres; offline: $ERA5_STORE)
        -> reference/z500_clim.nc, coef (term, latitude, longitude) in m. The 500 hPa height's daily cycle is a few
        metres, so the one curve serves forecasts valid at 00 and at 12 UTC.
  z100  the same from the store's 13-level heights (zplev, 100 hPa) -> reference/z100_clim.nc.
  z10   the 10 hPa height, which WeatherBench 2 does not reach (its levels stop at 50 hPa): the ERA5 day-of-year mean
        height of fetch_strat_clim.py (ARCO ERA5 1991-2020, 00 UTC every 5th day, each a +/-7-day mean, 1 deg), averaged
        onto the cells, the mean and Z10_NHARM annual harmonics fitted to its 73 days -> reference/z10_clim.nc.
  msl   each of 00, 06, 12 and 18 UTC separately, from WeatherBench 2's 6-hourly zarr (one pass over 1991-2020, ~3.5 GB;
        in Actions, polarcap-clim.yml): sea-level pressure has a daily tide of about 1 hPa at 20 N, which a daily-mean
        normal would leave in the anomaly of a forecast valid at a fixed hour.
        -> reference/msl_clim.nc, coef (hour, term, latitude, longitude) in hPa, with each cell's surface height orog
        (m, geopotential_at_surface / g: the polar cap's sea-level pressure leaves out the high cells).
  t2m   the 2 m temperature the same way, for the one-member view's map -> reference/t2m_clim.nc, coef in deg C.

    python scripts/strat/build_polarcap_clim.py z500
    python scripts/strat/build_polarcap_clim.py z100
    python scripts/strat/build_polarcap_clim.py z10 --strat-clim PATH/strat_clim_1991-2020.nc
    python scripts/strat/build_polarcap_clim.py msl
    python scripts/strat/build_polarcap_clim.py t2m
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[0] / "lib"))
import cellmeans as CM
import harmonic_clim as HC

REF = HERE / "reference"
YEARS = (1991, 2020)
LAT = np.round(np.arange(13, 61) * 1.5, 2)  # 19.5..90 N
LON = np.round(np.arange(240) * 1.5, 2)  # 0..358.5 E
HOURS = (0, 6, 12, 18)
Z10_NHARM = 4  # as the 10 hPa temperature normal (build_t10_clim.py)
G = 9.80665
WB2 = "gs://weatherbench2/datasets/era5/1959-2023_01_10-6h-240x121_equiangular_with_poles_conservative.zarr"


def on_grid(da: xr.DataArray) -> xr.DataArray:
    """The cells LAT x LON of a (..., latitude, longitude) field, whatever its dimension order."""
    da = da.sel(latitude=LAT, longitude=LON, method="nearest", tolerance=1e-3)
    return da.transpose(*[d for d in da.dims if d not in ("latitude", "longitude")], "latitude", "longitude")


def fit(sums: np.ndarray, days: np.ndarray, what: str) -> np.ndarray:
    """The curve's coefficients through the monthly means sums / days (12, ...), and the fit's month residual."""
    means = sums / days.reshape(12, *([1] * (sums.ndim - 1)))
    coef = HC.fit(means)
    resid = np.tensordot(HC.design(), coef, axes=(1, 0)) - means
    q = np.percentile(np.sqrt((resid**2).mean(0)), [50, 99, 100]).round(3)
    print(f"  {what}: month-mean residual of the fit, rms per cell (median, 99 %, max): {q.tolist()}", flush=True)
    return coef


def save(path: Path, ds: xr.Dataset) -> None:
    ds.to_netcdf(path, encoding={v: {"zlib": True, "complevel": 4} for v in ds.data_vars})
    print(f"wrote {path} ({path.stat().st_size / 1e6:.1f} MB)", flush=True)


HEIGHTS = {"z500": ("z500", None, (4500, 6000)), "z100": ("zplev", 100, (14500, 17500))}  # store set, level, metres


def height(var: str) -> None:
    from localdirs import env_dir

    name, level, (lo, hi) = HEIGHTS[var]
    s, n = np.zeros((12, LAT.size, LON.size)), np.zeros(12)
    for y in range(YEARS[0], YEARS[1] + 1):
        with xr.open_dataset(env_dir("ERA5_STORE", "wb2_1p5_daily", name, f"{name}_{y}.nc")) as ds:
            da = ds[name] if level is None else ds[name].sel(level=level)
            z = on_grid(da).load()  # metres, whatever the attributes say
        if not lo < float(z.mean()) < hi:
            raise SystemExit(f"{name}_{y}.nc: not the {var[1:]} hPa height in metres")
        month = z.time.dt.month.values
        for m in range(12):
            s[m] += z.values[month == m + 1].sum(0)
            n[m] += (month == m + 1).sum()
    coef = fit(s, n, var)
    save(
        REF / f"{var}_clim.nc",
        xr.Dataset(
            {"coef": (("term", "latitude", "longitude"), coef.astype("float32"))},
            coords={"term": np.arange(coef.shape[0]), "latitude": LAT, "longitude": LON},
            attrs={
                "source": f"ERA5 {var[1:]} hPa height, daily means {YEARS[0]}-{YEARS[1]} (WeatherBench 2, 1.5 deg)",
                "method": f"mean + {HC.NHARM} annual harmonics fitted to the month means (scripts/lib/harmonic_clim.py)",
                "units": "m",
            },
        ),
    )


def z10(strat_clim: Path) -> None:
    with xr.open_dataset(strat_clim) as ds:
        z = ds["Z"].sel(level=10).transpose("doy", "lat", "lon").load()
    if not 28000 < float(z.sel(lat=slice(90, 20)).mean()) < 32000:
        raise SystemExit(f"{strat_clim.name}: not the 10 hPa height in metres")
    lat, lon = z.lat.values, z.lon.values
    rows = lat >= LAT[0] - 1.5
    cells = CM.coarsen(z.values[:, rows].astype("float64"), lat[rows], lon, 1.0, LAT, LON, 1.5, 360.0)
    t = z.doy.values - 1.0  # 00 UTC of each day, on the common-year calendar
    w = 2.0 * np.pi * np.arange(1, Z10_NHARM + 1) / 365.0
    basis = np.hstack([np.ones((t.size, 1)), np.cos(np.outer(t, w)), np.sin(np.outer(t, w))])
    coef = np.linalg.lstsq(basis, cells.reshape(t.size, -1), rcond=None)[0].reshape(-1, LAT.size, LON.size)
    resid = HC.evaluate(coef, t) - cells
    q = np.percentile(np.sqrt((resid**2).mean(0)), [50, 99, 100]).round(1)
    print(f"  z10: residual of the fit, rms per cell in m (median, 99 %, max): {q.tolist()}", flush=True)
    save(
        REF / "z10_clim.nc",
        xr.Dataset(
            {"coef": (("term", "latitude", "longitude"), coef.astype("float32"))},
            coords={"term": np.arange(coef.shape[0]), "latitude": LAT, "longitude": LON},
            attrs={
                "source": f"ERA5 10 hPa height, {YEARS[0]}-{YEARS[1]} day-of-year means (ARCO ERA5, 00 UTC every 5th "
                "day, +/-7 days, 1 deg), averaged onto 1.5-deg cells",
                "method": f"mean + {Z10_NHARM} annual harmonics fitted to the 73 day-of-year means",
                "units": "m",
            },
        ),
    )


# WeatherBench 2 name, what it is, unit, and the value in that unit from the store's
HOURLY = {
    "msl": ("mean_sea_level_pressure", "mean sea-level pressure", "hPa", lambda x: x / 100.0),
    "t2m": ("2m_temperature", "2 m temperature", "degC", lambda x: x - 273.15),
}


def hourly(var: str) -> None:
    """A surface field's normal at each of HOURS."""
    name, what, unit, scale = HOURLY[var]
    ds = xr.open_zarr(WB2, storage_options={"token": "anon"}, chunks=None)
    p = ds[name]
    s, n = np.zeros((12, len(HOURS), LAT.size, LON.size)), np.zeros(12)
    for y in range(YEARS[0], YEARS[1] + 1):
        t = pd.DatetimeIndex(p.time.sel(time=str(y)).values)
        keep = t[t.hour.isin(HOURS)]
        v = scale(on_grid(p.sel(time=keep)).load())
        hours = v.time.dt.hour.values
        month = v.time.dt.month.values
        for m in range(12):
            for k, h in enumerate(HOURS):
                s[m, k] += v.values[(month == m + 1) & (hours == h)].sum(0)
            n[m] += ((month == m + 1) & (hours == HOURS[0])).sum()
        print(f"  {y}: {len(keep)} fields, mean {float(v.mean()):.1f} {unit}", flush=True)
    coef = fit(s, n, var)  # (term, hour, lat, lon)
    tide = np.abs(coef[0, HOURS.index(12)] - coef[0, HOURS.index(0)]).mean(1)  # annual means' 12 - 00 UTC, by latitude
    print(
        f"  |12 - 00 UTC| ({unit}) at "
        + ", ".join(f"{la} N {tide[np.searchsorted(LAT, la)]:.2f}" for la in (19.5, 45, 70.5))
    )
    out = {"coef": (("hour", "term", "latitude", "longitude"), coef.transpose(1, 0, 2, 3).astype("float32"))}
    if var == "msl":
        orog = on_grid(ds["geopotential_at_surface"]).load().values / G
        out["orog"] = (("latitude", "longitude"), orog.astype("float32"))
    save(
        REF / f"{var}_clim.nc",
        xr.Dataset(
            out,
            coords={"hour": list(HOURS), "term": np.arange(coef.shape[0]), "latitude": LAT, "longitude": LON},
            attrs={
                "source": f"ERA5 {what} at 00, 06, 12 and 18 UTC, {YEARS[0]}-{YEARS[1]} (WeatherBench 2, 1.5 deg)",
                "method": f"mean + {HC.NHARM} annual harmonics fitted to the month means (scripts/lib/harmonic_clim.py)",
                "units": unit + ("; orog m" if "orog" in out else ""),
            },
        ),
    )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("var", choices=(*HEIGHTS, "z10", *HOURLY))
    ap.add_argument("--strat-clim", type=Path, help="z10: the ERA5 10/100 hPa day-of-year climatology")
    a = ap.parse_args()
    if a.var == "z10":
        if not a.strat_clim:
            ap.error("z10 needs --strat-clim")
        z10(a.strat_clim)
    else:
        hourly(a.var) if a.var in HOURLY else height(a.var)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
