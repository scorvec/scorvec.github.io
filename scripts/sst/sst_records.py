"""Tropical Pacific sea-surface temperature from several records, monthly, cut to one small file.

    python scripts/sst/sst_records.py --out DIR --only noaa|mur

  oisst.nc    NOAA OISST v2.1 monthly means of this year's complete months, from the cached daily file (oisst9120), with
              its 1991-2020 monthly climatology
  ersst6.nc   NOAA ERSSTv6, every month
  mur.nc      NASA JPL MUR v4.1 monthly means at 0.25 degree, August to November of the strong El Niños (CoastWatch ERDDAP)
  tao.csv     the TAO/TRITON buoys' monthly sea-surface temperature, whole record (PMEL, through CoastWatch ERDDAP)

A record that cannot be fetched is reported and left out. Run by sst-records.yml.
"""

from __future__ import annotations

import argparse
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parent))
import oisst9120 as O

LAT, LON = (-20, 20), (120, 290)
ERDDAP = "https://coastwatch.pfeg.noaa.gov/erddap"
MUR_YEARS = (2009, 2015, 2023, 2026)  # the strong El Niño autumns MUR covers


def fetch(url: str, dest: Path, tries: int = 3) -> bool:
    for k in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=300) as r:
                dest.write_bytes(r.read())
            return True
        except Exception as e:  # noqa: BLE001
            print(f"  {url[:140]}: {str(e)[:120]}", flush=True)
            time.sleep(20 * (k + 1))
    return False


def oisst(out: Path) -> None:
    year = pd.Timestamp.now("UTC").year
    box = dict(lat=slice(*LAT), lon=slice(*LON))
    with xr.open_dataset(O.ensure_mean(year)) as ds:
        da = ds["sst"].sel(**box)
        days = da["time"].dt.strftime("%Y-%m")
        parts = {}
        for m in np.unique(days.values):
            x = da.isel(time=np.flatnonzero(days.values == m))
            if x.sizes["time"] == pd.Period(m).days_in_month:
                parts[pd.Timestamp(f"{m}-01")] = x.mean("time").load()
    c = O.ltm().sel(**box)
    # the daily climatology has 365 slots: month numbers of a common year
    clim = c.load().values
    mon = pd.date_range("2001-01-01", periods=365).month.values
    ds = xr.Dataset(
        {
            "sst": xr.concat(list(parts.values()), pd.Index(parts, name="time")),
            "clim": (("month", "lat", "lon"), np.stack([clim[mon == m].mean(0) for m in range(1, 13)])),
        },
        coords={"month": np.arange(1, 13)},
    )
    ds.astype("float32").to_netcdf(out / "oisst.nc", encoding={v: {"zlib": True} for v in ("sst", "clim")})
    print("oisst:", [str(t)[:7] for t in ds["time"].values])


def ersst(out: Path) -> None:
    with xr.open_dataset(O.DATA / "ersst_v6_mnmean.nc") as ds:
        da = ds["sst"].sortby("lat").sel(lat=slice(*LAT), lon=slice(*LON)).load()
    da.to_netcdf(out / "ersst6.nc", encoding={"sst": {"zlib": True}})
    print("ersst6: through", str(da["time"].values[-1])[:7])


def mur(out: Path) -> None:
    parts = []
    for y in MUR_YEARS:
        halves = []
        for a, b in ((120.0, 179.75), (-180.0, -70.0)):
            q = f"sst[({y}-08-01):1:({y}-11-30)][({LAT[0]}.0):25:({LAT[1]}.0)][({a}):25:({b})]"
            f = out / f".mur_{y}_{a:.0f}.nc"
            if not fetch(f"{ERDDAP}/griddap/jplMURSST41mday.nc?{q}", f, tries=2):
                break
            with xr.open_dataset(f) as ds:
                halves.append(ds["sst"].load())
            f.unlink()
        if len(halves) == 2:
            for h in halves:
                h["longitude"] = np.round(h["longitude"] % 360, 2)
            parts.append(xr.concat(halves, "longitude"))
            print("mur:", y, parts[-1].sizes["time"], "months", flush=True)
    if parts:
        xr.concat(parts, "time").to_netcdf(out / "mur.nc", encoding={"sst": {"zlib": True, "dtype": "float32"}})


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--only", choices=("noaa", "mur"), required=True)
    args = ap.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    if args.only == "noaa":
        fetch(f"{ERDDAP}/tabledap/pmelTaoMonSst.csv?station,longitude,latitude,time,T_25,QT_5025", out / "tao.csv")
    for step in (mur,) if args.only == "mur" else (oisst, ersst):
        try:
            step(out)
        except Exception as e:  # noqa: BLE001
            print(f"::warning::{step.__name__}: {e!r}", flush=True)


if __name__ == "__main__":
    main()
