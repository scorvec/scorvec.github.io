#!/usr/bin/env python3
"""NOAA CMORPH CDR daily rain (satellite, gauge-adjusted, 0.25 degree, from 1998) over one box, one file for all years.

python src/cmorph_box.py --years 1998:2020 --box -82 -66 -5 14 --out rain.npz
"""

from __future__ import annotations

import argparse
import io
import re
from concurrent.futures import ThreadPoolExecutor

import h5py
import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter, Retry

BUCKET = "https://noaa-cdr-precip-cmorph-pds.s3.amazonaws.com"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--years", required=True, help="first:last")
    ap.add_argument("--box", nargs=4, type=float, required=True, metavar=("WEST", "EAST", "SOUTH", "NORTH"))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    y0, y1 = map(int, a.years.split(":"))
    s = requests.Session()
    s.mount(
        "https://", HTTPAdapter(pool_maxsize=24, max_retries=Retry(5, backoff_factor=1, status_forcelist=(500, 503)))
    )
    west, east, south, north = a.box
    grid = {}

    def fetch(day):
        key = f"data/daily/0.25deg/{day:%Y/%m}/CMORPH_V1.0_ADJ_0.25deg-DLY_00Z_{day:%Y%m%d}.nc"
        got = s.get(f"{BUCKET}/{key}", timeout=60)
        return got.content if got.status_code == 200 else None

    days = pd.date_range(f"{y0}-01-01", f"{y1}-12-31")
    out, lost = [], []
    with ThreadPoolExecutor(24) as ex:
        for month in np.array_split(days, max(1, len(days) // 200)):
            for day, raw in zip(month, ex.map(fetch, month)):
                if raw is None:
                    lost.append(day)
                    out.append(None)
                    continue
                with h5py.File(io.BytesIO(raw)) as f:
                    if not grid:
                        lat, lon = f["lat"][:], f["lon"][:]
                        lon = np.where(lon > 180, lon - 360, lon)
                        grid["j"] = np.where((lat >= south) & (lat <= north))[0]
                        grid["i"] = np.where((lon >= west) & (lon <= east))[0]
                        grid["lat"], grid["lon"] = lat[grid["j"]], lon[grid["i"]]
                        name = next(k for k in f if re.fullmatch("cmorph|precip.*", k, re.I))
                        fill = f[name].attrs.get("_FillValue", [-999])[0]
                        scale = float(np.ravel(f[name].attrs.get("scale_factor", 1.0))[0])
                    x = f[name][0][np.ix_(grid["j"], grid["i"])].astype(np.float32)
                x[(x == fill) | (x < 0)] = np.nan
                out.append(x * scale)
    blank = np.full((len(grid["j"]), len(grid["i"])), np.nan, np.float32)
    rain = np.stack([blank if x is None else x for x in out])
    print(
        f"{len(days)} days, {len(lost)} not there, mean {np.nanmean(rain):.2f} mm/day, missing {np.isnan(rain).mean():.2%}"
    )
    np.savez_compressed(
        a.out, rain=rain, days=days.strftime("%Y-%m-%d").to_numpy(str), lat=grid["lat"], lon=grid["lon"]
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
