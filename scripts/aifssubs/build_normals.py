#!/usr/bin/env python3
"""ERA5 1991-2020 normals of the state at one hour of the day, for AIFS-SUBS anomalies: the model's daily output is the
state at its start hour, and a daily-mean normal would leave the diurnal cycle of 2 m temperature and the pressure tides
on every map.

WeatherBench2's 1.5 deg 6-hourly ERA5, the samples of that hour only (every sample for ALL_HOURS), pooled within +-7 days of each 5-day centre on the
common-year calendar: the recipe and grid of the site's other normals (scripts/gefs/build_era5_normal.py).
-> era5_<HH>z_1991-2020.npz (release aifs-subs-ref-v1): n_<tag> (73, 121, 240) float32, lat 90 -> -90, lon from 0E.
A field already in the file is skipped.

    python build_normals.py --hour 12 --out DIR
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "gefs"))
from gefs_reforecast import noleap_doy

WB2 = "gs://weatherbench2/datasets/era5/1959-2023_01_10-6h-240x121_equiangular_with_poles_conservative.zarr"
G = 9.80665
FIELDS = {  # tag: (variable, level, scale)
    "t2m": ("2m_temperature", None, 1.0),
    "mslp": ("mean_sea_level_pressure", None, 1.0),
    "zg500": ("geopotential", 500, 1 / G),
    "t850": ("temperature", 850, 1.0),
    "u850": ("u_component_of_wind", 850, 1.0),
    "v850": ("v_component_of_wind", 850, 1.0),
    "u200": ("u_component_of_wind", 200, 1.0),
    "v200": ("v_component_of_wind", 200, 1.0),
    "zg100": ("geopotential", 100, 1 / G),
    "t100": ("temperature", 100, 1.0),
    "u100": ("u_component_of_wind", 100, 1.0),
    "pr": ("total_precipitation_24hr", None, 1000.0),  # the 24 h to that hour, mm
    "olr": ("mean_top_net_long_wave_radiation_flux", None, -1.0),  # W m-2, every sample: the model's is a 24 h mean
}
ALL_HOURS = ("olr",)
CENTRES, HALF, YEARS = np.arange(1, 366, 5), 7, range(1991, 2021)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hour", type=int, required=True, choices=(0, 6, 12, 18))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out) / f"era5_{a.hour:02d}z_1991-2020.npz"
    have = dict(np.load(out)) if out.exists() else {}
    ds = xr.open_zarr(WB2, storage_options={"token": "anon"})
    for tag, (var, level, scale) in FIELDS.items():
        if f"n_{tag}" in have:
            continue
        da = ds[var] if level is None else ds[var].sel(level=level)
        if tag not in ALL_HOURS:
            da = da.sel(time=da.time.dt.hour == a.hour)
        tot, cnt, t0 = np.zeros((len(CENTRES), 121, 240)), np.zeros(len(CENTRES)), time.time()
        for y in YEARS:
            d = da.sel(time=slice(f"{y}-01-01", f"{y}-12-31")).transpose("time", "latitude", "longitude")
            d = d.sortby("latitude", ascending=False).compute()
            v, doy = d.values.astype("float64") * scale, noleap_doy(d.time.values.astype("datetime64[D]"))
            for k, c in enumerate(CENTRES):
                gap = np.abs(doy - c)
                pick = np.minimum(gap, 365 - gap) <= HALF
                tot[k] += v[pick].sum(0)
                cnt[k] += pick.sum()
        have[f"n_{tag}"] = (tot / cnt[:, None, None]).astype("float32")
        np.savez_compressed(out, **have)
        print(f"{tag}: {time.time() - t0:.0f} s, mean {have[f'n_{tag}'].mean():.2f}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
