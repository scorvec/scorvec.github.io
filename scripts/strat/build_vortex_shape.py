#!/usr/bin/env python3
"""The polar vortex at 10 hPa each day of November to April since 1958/59, from ERA5: the wind around its edge, where its
centre lies and whether it is in one piece (vortex_shape.py), which decide what counts as a reflection event (reflection.py).

ARCO-ERA5 (hourly, 0.25 deg, anonymous GCS), the 12 UTC height every 1.5 deg north of 19.5N: the forecasts' member maps.

  fetch  one part of the days -> npz, the maps (int16, m less 30 km) with the day's numbers
  pack   parts -> reference/vortex_shape_era5.nc, the numbers

Built in Actions (vortex-shape-ref.yml).

    python build_vortex_shape.py fetch --part 0/8 --out shape_0.npz
    python build_vortex_shape.py pack parts/shape_*.npz
"""

from __future__ import annotations

import argparse
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

import vortex_shape as VS
from build_u60_era5 import ARCO, HOUR

OUT = Path(__file__).resolve().parent / "reference" / "vortex_shape_era5.nc"
SINCE, UNTIL = "1958-11-01", "2026-04-30"
MONTHS = (11, 12, 1, 2, 3, 4)
G = 9.80665
UNITS = {"edge": "m s-1", "centre": "degrees_north", "split": "1"}


def fetch(days: pd.DatetimeIndex, workers: int = 8) -> dict:
    ds = xr.open_zarr(ARCO, chunks=None, storage_options={"token": "anon"})
    z = ds["geopotential"].sel(level=10).isel(latitude=slice(0, 6 * len(VS.LAT), 6), longitude=slice(None, None, 6))
    if not (np.allclose(z.latitude, VS.LAT) and np.allclose(z.longitude, VS.LON)):
        raise SystemExit("ARCO: not the grid expected")

    def read(day):
        for attempt in range(4):
            try:
                return z.sel(time=day + pd.Timedelta(hours=HOUR)).values.astype("float64") / G
            except Exception as e:  # noqa: BLE001
                if attempt == 3:
                    raise
                print(f"  ARCO {day:%Y-%m-%d}: {type(e).__name__}, retrying", flush=True)
                time.sleep(10 * (attempt + 1))

    maps, numbers = [], []
    with ThreadPoolExecutor(workers) as ex:
        for day, x in zip(days, ex.map(read, days), strict=True):
            if not (np.isfinite(x).all() and x.min() > 26000 and x.max() < 33500):
                raise SystemExit(f"ARCO {day:%Y-%m-%d}: implausible 10 hPa height {x.min():.0f}..{x.max():.0f} m")
            maps.append(np.round(x - 30000).astype("int16"))
            numbers.append(VS.numbers(x[None])[0])
            if day.day == 1:
                print(f"  ARCO {day:%Y-%m}", flush=True)
    return {"day": np.array(days, "datetime64[s]"), "z10": np.stack(maps), "numbers": np.array(numbers, "float32")}


def pack(paths, out: Path = OUT) -> None:
    parts = [np.load(p) for p in paths]
    s = pd.DataFrame(
        np.concatenate([p["numbers"] for p in parts]),
        pd.DatetimeIndex(np.concatenate([p["day"] for p in parts])),
        list(VS.NUMBERS),
    ).sort_index()
    ds = xr.Dataset(
        {k: ("time", s[k].to_numpy("float32"), {"units": UNITS[k]}) for k in VS.NUMBERS},
        coords={"time": s.index},
        attrs={"title": f"The polar vortex at 10 hPa, {HOUR} UTC, November to April", "source": "ARCO-ERA5 0.25 deg"},
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    ds.to_netcdf(out, encoding={k: {"zlib": True, "complevel": 6} for k in VS.NUMBERS})
    print(f"wrote {out.name}: {len(s)} days, {s.index[0]:%Y-%m-%d} .. {s.index[-1]:%Y-%m-%d}")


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
        every = pd.date_range(SINCE, UNTIL)
        days = pd.DatetimeIndex(np.array_split(every[every.month.isin(MONTHS)].values, n)[k])
        print(f"part {k}/{n}: {len(days)} days, {days[0]:%Y-%m-%d} .. {days[-1]:%Y-%m-%d}", flush=True)
        np.savez_compressed(a.out, **fetch(days))
    else:
        pack(a.parts)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
