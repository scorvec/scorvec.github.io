#!/usr/bin/env python3
"""The polar vortex before 1959: heights of two reanalyses that reach back past the satellites.

    python early_vortex.py era5 --first 1941 --last 1943 --out early   # winters (November to March), 00 UTC
    python early_vortex.py era5 --season rest --first 1941 --last 1943 --out early   # April to October of the same years
    python early_vortex.py jra3q --first 1948 --last 1957 --out early  # calendar years, monthly means

  era5    ERA5 from its public copy on Google Cloud, 37 levels at 0.25 degrees: the zonal-mean height by latitude, the first
          three waves of the height at 60N, the 500 hPa height and sea-level pressure on a 3-degree grid, and the pressure
          over the Azores and Iceland
  jra3q   the Japan Meteorological Agency's JRA-3Q monthly means at 1.25 degrees (NCAR Geoscience Data Exchange, d640002),
          the zonal-mean height by latitude and level

Heights in metres, pressure in hPa. One file per winter, rest of a year or year.
"""

from __future__ import annotations

import argparse
import tempfile
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

ARCO = "gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3"
JRA = "https://data.gdex.ucar.edu/d640002/anl_p125/{m}/jra3q-ms-mn.anl_p125.0_3_5.hgt-pres-an-ll125-mn.{m}0100_{m}{last}18.nc"
G = 9.80665
WAVES = 3
SOUTH = 20.0  # southernmost latitude kept
BOXES = {"azores": (36, 40, 332, 340), "iceland": (63, 70, 335, 344)}
WORKERS = 6
TRIES = 5


def coarse(field: np.ndarray, lat: np.ndarray) -> np.ndarray:
    """A 0.25-degree field (lat from the north, lon) at every third degree, 20N to the pole."""
    keep = np.flatnonzero((lat % 3 == 0) & (lat >= SOUTH))
    return field[..., keep, ::12].astype("f4")


def era5_day(ds: xr.Dataset, day: pd.Timestamp) -> dict[str, np.ndarray]:
    for attempt in range(TRIES):
        try:
            z = ds["geopotential"].sel(time=day).values / G
            p = ds["mean_sea_level_pressure"].sel(time=day).values / 100
            break
        except OSError as e:
            print(f"{day:%Y-%m-%d}: {e}", flush=True)
            time.sleep(10 * (attempt + 1))
    else:
        raise OSError(f"{day:%Y-%m-%d}: not read in {TRIES} tries")
    lat, lon, level = ds.latitude.values, ds.longitude.values, ds.level.values
    north = lat >= SOUTH
    out = {
        "zonal": z[:, north].mean(-1)[:, ::4].astype("f4"),
        "waves": (np.fft.rfft(z[:, lat == 60.0][:, 0], axis=-1)[:, 1 : WAVES + 1] * 2 / lon.size).astype("c8"),
        "z500": coarse(z[level == 500][0], lat),
        "slp": coarse(p, lat),
    }
    for name, (a, b, w, e) in BOXES.items():
        rows = (lat >= a) & (lat <= b)
        out[name] = np.average(p[rows][:, (lon >= w) & (lon <= e)].mean(1), weights=np.cos(np.deg2rad(lat[rows])))
    return out


def era5(first: int, last: int, out: Path, season: str) -> None:
    ds = xr.open_zarr(ARCO, chunks=None, storage_options={"token": "anon"})
    lat = ds.latitude.values
    grid = {"level": ds.level.values, "zonal_lat": lat[lat >= SOUTH][::4]}
    for year in range(first, last + 1):
        winter = season == "winter"
        days = pd.date_range(
            *((f"{year - 1}-11-01", f"{year}-03-31") if winter else (f"{year}-04-01", f"{year}-10-31"))
        )
        with ThreadPoolExecutor(WORKERS) as pool:
            rows = list(pool.map(lambda d: era5_day(ds, d), days))
        fields = {k: np.stack([r[k] for r in rows]) for k in rows[0]}
        np.savez_compressed(
            out / f"era5_{'' if winter else 'rest_'}{year}.npz",
            time=days.values.astype("datetime64[D]"),
            **grid,
            **fields,
        )
        print(year, len(days), "days", flush=True)


def jra_month(month: pd.Timestamp) -> tuple[np.ndarray, ...] | None:
    url = JRA.format(m=f"{month:%Y%m}", last=month.days_in_month)
    for attempt in range(TRIES):
        try:
            with tempfile.NamedTemporaryFile(suffix=".nc") as f:
                with urllib.request.urlopen(url, timeout=180) as r:
                    f.write(r.read())
                f.flush()
                with xr.open_dataset(f.name) as d:
                    z = next(v for v in d.data_vars.values() if {"lat", "lon"} <= set(v.dims)).squeeze()
                    level = next(c for c in z.dims if c not in ("lat", "lon"))
                    z = z.transpose(level, "lat", "lon")
                    north = d.lat.values >= SOUTH
                    return z.values[:, north].mean(-1).astype("f4"), d[level].values, d.lat.values[north]
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            print(f"{month:%Y-%m}: {e}", flush=True)
        except OSError as e:
            print(f"{month:%Y-%m}: {e}", flush=True)
        time.sleep(15 * (attempt + 1))
    raise OSError(f"{month:%Y-%m}: not served in {TRIES} tries")


def jra3q(first: int, last: int, out: Path, _season: str) -> None:
    for year in range(first, last + 1):
        months = [m for m in pd.date_range(f"{year}-01-01", periods=12, freq="MS") if m.month in (1, 2, 3, 11, 12)]
        got = {m: v for m in months if (v := jra_month(m)) is not None}
        if not got:
            print(year, "not on the server", flush=True)
            continue
        level, lat = next(iter(got.values()))[1:]
        times = np.array(list(got), "datetime64[D]")
        np.savez_compressed(
            out / f"jra3q_{year}.npz", time=times, level=level, lat=lat, zonal=np.stack([v[0] for v in got.values()])
        )
        print(year, len(got), "months", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source", choices=("era5", "jra3q"))
    ap.add_argument("--first", type=int, required=True)
    ap.add_argument("--last", type=int, required=True)
    ap.add_argument("--season", choices=("winter", "rest"), default="winter")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    {"era5": era5, "jra3q": jra3q}[a.source](a.first, a.last, a.out, a.season)


if __name__ == "__main__":
    main()
