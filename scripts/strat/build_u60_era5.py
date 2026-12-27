#!/usr/bin/env python3
"""ERA5 zonal-mean zonal wind at 60N, 10 and 1 hPa, one field a day (12 UTC), for the winters before MERRA-2 begins:
the wind the sudden warmings of 1958/59 to 1979/80 are dated from (build_ssw_checklist.py).

ARCO-ERA5 (hourly, 0.25 deg, anonymous GCS) holds all 37 levels of a variable at one hour in one zarr chunk, so every
day costs a whole chunk. Before the satellite era (1979) the 10 hPa analysis rests on radiosondes and the 1 hPa one on
very little.

  fetch  one part of the days -> npz
  pack   parts -> reference/u60_era5_early.nc

Built in Actions (ssw-early-ref.yml).

    python build_u60_era5.py fetch --part 0/8 --out u60_0.npz
    python build_u60_era5.py pack parts/u60_*.npz
"""

from __future__ import annotations

import argparse
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

OUT = Path(__file__).resolve().parent / "reference" / "u60_era5_early.nc"
ARCO = "gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3"
SINCE, UNTIL = "1958-07-01", "1980-06-30"
HOUR = 12
LEVELS = (10, 1)
LAT = 60.0


def fetch(days: pd.DatetimeIndex, workers: int = 8) -> dict:
    ds = xr.open_zarr(ARCO, chunks=None, storage_options={"token": "anon"})
    u = ds["u_component_of_wind"]

    def read(day):
        ts = day + pd.Timedelta(hours=HOUR)
        for attempt in range(4):
            try:
                return u.sel(time=ts, level=list(LEVELS), latitude=LAT).values.astype(np.float64).mean(axis=-1)
            except Exception as e:  # noqa: BLE001
                if attempt == 3:
                    raise
                print(f"  ARCO {ts:%Y-%m-%d %H}: {type(e).__name__}, retrying", flush=True)
                time.sleep(10 * (attempt + 1))

    rows = []
    with ThreadPoolExecutor(workers) as ex:
        for day, x in zip(days, ex.map(read, days)):
            if not np.isfinite(x).all() or np.abs(x).max() > 200:
                raise SystemExit(f"ARCO {day:%Y-%m-%d}: implausible u(60N) {x}")
            rows.append(x)
            if day.day == 1:
                print(f"  ARCO {day:%Y-%m}", flush=True)
    return {"day": np.array(days, "datetime64[s]"), "u": np.array(rows, np.float32)}


def pack(paths, out: Path = OUT) -> None:
    day, u = [], []
    for p in paths:
        with np.load(p) as f:
            day.append(f["day"])
            u.append(f["u"])
    s = pd.DataFrame(np.concatenate(u), pd.DatetimeIndex(np.concatenate(day)), list(LEVELS)).sort_index()
    s = s[~s.index.duplicated()].asfreq("D")
    ds = xr.Dataset(
        {"u60": (("time", "lev"), s.to_numpy(np.float32), {"units": "m s-1"})},
        coords={"time": s.index, "lev": [float(k) for k in LEVELS]},
        attrs={
            "title": f"ERA5 zonal-mean zonal wind at {LAT:.0f}N, {HOUR} UTC",
            "source": "ARCO-ERA5 hourly 0.25 deg",
        },
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    ds.to_netcdf(out, encoding={"u60": {"zlib": True, "complevel": 6}})
    print(
        f"wrote {out.name}: {s.index[0]:%Y-%m-%d} .. {s.index[-1]:%Y-%m-%d}, {int(s.isna().any(axis=1).sum())} missing"
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("fetch")
    s.add_argument("--part", default="0/1")
    s.add_argument("--out", required=True)
    sub.add_parser("pack").add_argument("parts", nargs="+")
    a = ap.parse_args()
    if a.cmd == "fetch":
        k, n = (int(x) for x in a.part.split("/"))
        days = pd.DatetimeIndex(np.array_split(pd.date_range(SINCE, UNTIL).values, n)[k])
        print(f"part {k}/{n}: {len(days)} days, {days[0]:%Y-%m-%d} .. {days[-1]:%Y-%m-%d}", flush=True)
        np.savez_compressed(a.out, **fetch(days))
    else:
        pack(a.parts)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
