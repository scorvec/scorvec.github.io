#!/usr/bin/env python3
"""Daily means over the tropics (30S-30N) on 3-degree cells, one file: ERA5 fields from WeatherBench 2 (to 2022), or NOAA's
HIRS outgoing longwave radiation record from NCEI (the newest version, preliminary months included).

python src/tropics_daily.py --what q700 --years 1979 1990 --out q700.npz
"""

from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

WB2 = "gs://weatherbench2/datasets/era5/1959-2023_01_10-6h-240x121_equiangular_with_poles_conservative.zarr"
FIELDS = {
    "q700": ("specific_humidity", 700, 1e3),
    "tcwv": ("total_column_water_vapour", None, 1),
    "u850": ("u_component_of_wind", 850, 1),
    "v850": ("v_component_of_wind", 850, 1),
    "u200": ("u_component_of_wind", 200, 1),
    "slp": ("mean_sea_level_pressure", None, 0.01),
    "wind10": ("10m_wind_speed", None, 1),
    "sst": ("sea_surface_temperature", None, 1),
}


def era5(what: str, first: int, last: int):
    name, level, scale = FIELDS[what]
    ds = xr.open_zarr(WB2, storage_options={"token": "anon"})
    x = ds[name] if level is None else ds[name].sel(level=level)
    parts = []
    for y in range(first, last + 1):
        a = (
            x.sel(time=str(y))
            .transpose("time", "latitude", "longitude")
            .sortby("latitude")
            .sel(latitude=slice(-30.1, 30.1))
        )
        a = a.load().resample(time="1D").mean()
        parts.append(a.isel(latitude=slice(None, None, 2), longitude=slice(None, None, 2)) * scale)
        print(what, y, a.sizes["time"], float(a.mean()) * scale, flush=True)
    a = xr.concat(parts, "time")
    return a.time.values, a.latitude.values, a.longitude.values, a.values


def olr(first: int, last: int):
    here = Path(__file__).resolve()
    sys.path[:0] = [str(here.parents[2] / "sst"), str(here.parents[2] / "lib")]
    from build_olr_baseline import ncei_files

    days = pd.date_range(f"{first}-01-01", min(pd.Timestamp(f"{last}-12-31"), pd.Timestamp.now().normalize()))
    out = np.full((len(days), 20, 120), np.nan, "f4")
    with tempfile.TemporaryDirectory() as tmp:
        for f in ncei_files(days, Path(tmp)):
            with xr.open_dataset(f) as d:
                a = d.olr.sortby("lat").sel(lat=slice(-30, 30)).load()
                at = days.get_indexer(pd.to_datetime(a.time.values).normalize())
                cells = a.values.reshape(len(at), 20, 3, 120, 3)
                out[at[at >= 0]] = np.nanmean(cells, axis=(2, 4))[at >= 0]
    print("olr", len(days), "days,", int(np.isnan(out).all((1, 2)).sum()), "missing", float(np.nanmean(out)))
    return days.values, np.arange(-28.5, 30, 3), np.arange(1.5, 360, 3), out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--what", choices=["olr", *FIELDS], required=True)
    ap.add_argument("--years", nargs=2, type=int, required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    t, lat, lon, x = olr(*a.years) if a.what == "olr" else era5(a.what, *a.years)
    np.savez_compressed(a.out, days=t.astype("datetime64[D]"), lat=lat, lon=lon, x=x.astype("f4"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
