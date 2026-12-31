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
  --mode hours / hours-build
                 the hour offsets, data/reference/eq_u10_hour_offset.nc: how far a
                 00 or 12 UTC field sits from its day's mean (the diurnal cycle, up
                 to ~1 m/s over East Africa), the same harmonics by common-year day,
                 from WeatherBench2's 6-hourly ERA5 (1.5 deg; a day = the mean of its
                 00/06/12/18 UTC fields). The forecasts and analyses are 00 or 12 UTC
                 fields and the normal is a day mean: eval_hour_offset puts them on it.
                 `hours` writes one part's sums (eqwind-hours.yml runs five-year parts
                 in parallel), `hours-build` fits the parts.

    python src/build_eq_wind_clim.py            # daily
    python src/build_eq_wind_clim.py --mode monthly
    python src/build_eq_wind_clim.py --mode hours --years 1991 1995 --out part.npz
    python src/build_eq_wind_clim.py --mode hours-build part*.npz
"""

from __future__ import annotations

import argparse
import sys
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
WB2 = "gs://weatherbench2/datasets/era5/1959-2023_01_10-6h-240x121_equiangular_with_poles_conservative.zarr"
HOUR_OUT = REF / "eq_u10_hour_offset.nc"
OFFSET_HOURS = (0, 12)  # the cycles the Hovmöller and the Kelvin tracker run on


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
    if not MONTHLY_RAW.exists():
        sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "sst"))
        from cds_seq import retrieve

        REF.mkdir(parents=True, exist_ok=True)
        print("requesting ERA5 monthly 10u …", flush=True)
        ok = retrieve(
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
            MONTHLY_RAW,
            "ERA5 monthly 10u",
        )
        if not ok:
            raise SystemExit("the Climate Data Store did not deliver the monthly 10 m wind")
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


def fetch_hours(y0: int, y1: int, out: Path):
    """The years y0..y1: per doy366 slot, the sum of each OFFSET_HOURS field's departure from its day's mean (5S-5N
    band, cos-weighted, 1.5 deg) and the count of days; a day without all four times is left out."""
    ds = xr.open_zarr(WB2, storage_options={"token": "anon"})
    u = ds["10m_u_component_of_wind"].sortby("latitude")
    u = u.sel(latitude=slice(-LAT_BAND, LAT_BAND))
    band = u.weighted(np.cos(np.deg2rad(u.latitude))).mean("latitude").transpose("time", "longitude")
    times = pd.DatetimeIndex(band.time.values)
    lon = band.longitude.values
    ssum = np.zeros((len(OFFSET_HOURS), 366, lon.size))
    scnt = np.zeros(366)
    for m0 in pd.date_range(f"{y0}-01-01", f"{y1}-12-01", freq="MS"):
        sel = np.flatnonzero((times >= m0) & (times < m0 + pd.offsets.MonthBegin(1)))
        blk, bt = band.isel(time=sel).values, times[sel]
        for day in pd.DatetimeIndex(sorted(set(bt.normalize()))):
            k = np.flatnonzero(bt.normalize() == day)
            if len(k) != 4:
                continue
            mean = blk[k].mean(0)
            slot = doy366([day])[0]
            for j, h in enumerate(OFFSET_HOURS):
                ssum[j, slot] += blk[k[bt[k].hour == h][0]] - mean
            scnt[slot] += 1
        print(f"  {m0:%Y-%m}: {len(sel)} times", flush=True)
    if not 0 < np.abs(ssum).sum() / max(scnt.sum(), 1) / lon.size < 5.0:
        raise SystemExit("hour departures out of range: not a 10 m wind in m/s")
    np.savez_compressed(out, ssum=ssum, scnt=scnt, lon=lon, hours=np.array(OFFSET_HOURS))


def build_hours(parts: list[str]):
    """Sum the parts, fit the harmonics per hour, save HOUR_OUT on the 1 deg grid and print the offsets by region."""
    ssum = scnt = lon = None
    for p in parts:
        with np.load(p) as z:
            ssum = z["ssum"] if ssum is None else ssum + z["ssum"]
            scnt = z["scnt"] if scnt is None else scnt + z["scnt"]
            lon = z["lon"]
            assert tuple(z["hours"]) == OFFSET_HOURS, p
    print(f"  {int(scnt.sum())} days in {len(parts)} parts", flush=True)
    xs = noleap_doy(pd.date_range("2000-01-01", "2000-12-31"))
    ok = scnt > 0
    coeffs = []
    for j in range(len(OFFSET_HOURS)):
        c = _fit_harmonics(ssum[j][ok] / scnt[ok, None], xs[ok])  # (5, nlon) on the 1.5 deg longitudes
        cyc = xr.DataArray(np.concatenate([c, c[:, :1]], 1), dims=("coef", "longitude"),
                           coords={"longitude": np.append(lon, lon[0] + 360.0)})  # fmt: skip
        coeffs.append(cyc.interp(longitude=LON_GRID).values)
    da = xr.DataArray(
        np.stack(coeffs),
        dims=("hour", "coef", "longitude"),
        coords={"hour": list(OFFSET_HOURS), "coef": np.arange(5), "longitude": LON_GRID},
        attrs={
            "base": "ERA5 1991-2020, WeatherBench2 6-hourly 1.5 deg: a UTC hour's field minus its day's 00/06/12/18 mean",
            "var": "10u",
            "lat_band": f"|lat|<= {LAT_BAND}",
        },
    )
    da.to_netcdf(HOUR_OUT)
    x = LON_GRID
    for j, h in enumerate(OFFSET_HOURS):
        mean = da.isel(hour=j, coef=0).values
        for name, (a, b) in {"East Africa": (25, 45), "Maritime Continent": (95, 150), "Pacific 160E-90W": (160, 270),
                             "South America": (280, 320)}.items():  # fmt: skip
            k = (x >= a) & (x < b)
            print(
                f"  {h:02d} UTC {name:18s} annual mean {mean[k].mean():+.2f}, largest {np.abs(mean[k]).max():.2f} m/s"
            )
    print(f"  saved {HOUR_OUT}", flush=True)


def eval_clim(coeffs: np.ndarray, doy) -> np.ndarray:
    """Climatology at common-year day `doy` (doycal.noleap_doy: 1 March = 60 in every year, 29 Feb = 59.5)."""
    w = 2 * np.pi * np.asarray(doy, float) / 365.25
    X = np.stack([np.ones_like(w), np.cos(w), np.sin(w), np.cos(2 * w), np.sin(2 * w)], axis=-1)
    return X @ coeffs


def eval_hour_offset(coeffs: xr.DataArray, times) -> np.ndarray:
    """(n, nlon) how far each time's field sits from its day's mean (eq_u10_hour_offset.nc), at the times' UTC hours
    and common-year days; an hour the file does not hold raises KeyError."""
    t = pd.DatetimeIndex(times)
    return np.stack([eval_clim(coeffs.sel(hour=h).values, d) for h, d in zip(t.hour, noleap_doy(t))])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["daily", "monthly", "hours", "hours-build"], default="daily")
    ap.add_argument("--years", type=int, nargs=2, help="hours: first and last year of the part")
    ap.add_argument("--out", type=Path, help="hours: the part's .npz")
    ap.add_argument("parts", nargs="*", help="hours-build: the parts")
    args = ap.parse_args()
    if args.mode == "daily":
        build_arco()  # ERA5 daily means streamed from ARCO (no CDS)
    elif args.mode == "monthly":
        build_monthly()  # CDS monthly-means fallback
    elif args.mode == "hours":
        fetch_hours(*args.years, args.out)
    else:
        build_hours(args.parts)
