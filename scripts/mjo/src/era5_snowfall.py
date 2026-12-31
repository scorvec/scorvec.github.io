#!/usr/bin/env python3
"""Observed daily snowfall over North America for the MJO and Kelvin-wave impact composites (mjo_impacts.py obs):
ERA5 hourly snowfall (metres of water equivalent per hour) streamed from the ARCO-ERA5 store on Google Cloud
(anonymous), 1979-2024. Runs in Actions (mjo-impacts-ref.yml, input `snowfall`), a few years a job; the joined file
goes to the release that keeps the other observed fields.

A UTC day is the sum of the 24 hourly accumulations ending 01 to 24 UTC, in mm of water; the 0.25-degree sums are
averaged over each 2-degree cell of the composites' North America grid (cmip6_mjo_extract.GRIDS["na"]), the points on a
cell's edge counting half, as they are shared with the next cell.

    python era5_snowfall.py fetch 1979 1984 part_1979.npz
    python era5_snowfall.py join part_*.npz era5_snow.npz      # -> dates, prsn_na (mm/day, float16)
"""

from __future__ import annotations

import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cmip6_mjo_extract import GRIDS

ARCO = "gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3"
VAR = "snowfall"
HALF = 1.0  # degrees: half a cell of the 2-degree grid


def _weights(src, dst):
    """(len(dst), len(src)) box-mean weights: the source points within HALF of each target, the edge ones halved."""
    d = np.abs(src[None, :] - dst[:, None])
    w = np.where(d < HALF - 1e-6, 1.0, np.where(d < HALF + 1e-6, 0.5, 0.0))
    return w / w.sum(axis=1, keepdims=True)


def open_snowfall():
    import xarray as xr

    ds = xr.open_zarr(ARCO, storage_options={"token": "anon"}, chunks=None)
    if VAR not in ds:
        raise SystemExit(f"{VAR} is not in the store; snow variables: {[v for v in ds.data_vars if 'snow' in v]}")
    a = ds[VAR]
    units = a.attrs.get("units", "")
    if units and units.split()[0] != "m":  # ARCO: "m of water equivalent"
        raise SystemExit(f"{VAR} units {units!r}, expected metres of water equivalent")
    glat, glon = GRIDS["na"]
    return a.sel(
        latitude=slice(glat.max() + HALF, glat.min() - HALF), longitude=slice(glon.min() - HALF, glon.max() + HALF)
    )


def day_sum(a, wy, wx, day):
    """One UTC day's snowfall on the na grid (mm of water)."""
    times = pd.date_range(day + pd.Timedelta(hours=1), periods=24, freq="h")
    for attempt in range(4):
        try:
            v = a.sel(time=times).values
            break
        except Exception:  # noqa: BLE001  (transient storage errors)
            if attempt == 3:
                raise
            time.sleep(5 * (attempt + 1))
    if not np.isfinite(v).all():
        raise ValueError(f"{day:%Y-%m-%d}: missing hours")
    s = np.clip(v, 0.0, None).sum(axis=0) * 1000.0
    return (wy @ s @ wx.T).astype(np.float32)


def fetch(y0, y1, out, workers=16):
    a = open_snowfall()
    glat, glon = GRIDS["na"]
    wy = _weights(a.latitude.values.astype(float), glat)
    wx = _weights(a.longitude.values.astype(float), glon)
    days = pd.date_range(f"{y0}-01-01", f"{y1}-12-31", freq="D")
    print(f"ERA5 {VAR} {days[0]:%Y-%m-%d} -> {days[-1]:%Y-%m-%d}: {len(days)} days x 24 hours", flush=True)
    t0 = time.time()
    got = []
    with ThreadPoolExecutor(workers) as ex:
        for i, r in enumerate(ex.map(lambda d: day_sum(a, wy, wx, d), days), 1):
            got.append(r)
            if i % 365 == 0:
                print(f"  {i}/{len(days)} days, {(time.time() - t0) / 60:.1f} min", flush=True)
    S = np.stack(got)
    if S.max() > 500:  # mm of water a day: far beyond any observed snowfall
        raise SystemExit(f"implausible daily snowfall {S.max():.0f} mm")
    np.savez_compressed(out, dates=days.strftime("%Y-%m-%d").to_numpy(dtype="U10"), prsn_na=S.astype(np.float16))
    print(f"wrote {out}: {len(days)} days, mean {S.mean():.3f} mm/day, in {(time.time() - t0) / 60:.1f} min")


def join(parts, out):
    zs = sorted((np.load(p) for p in parts), key=lambda z: z["dates"][0])
    dates = np.concatenate([z["dates"] for z in zs])
    d = pd.DatetimeIndex(dates)
    if not (np.diff(d.values).astype("timedelta64[D]").astype(int) == 1).all():
        raise SystemExit("the parts leave a gap or overlap")
    np.savez_compressed(out, dates=dates, prsn_na=np.concatenate([z["prsn_na"] for z in zs]))
    print(f"wrote {out}: {dates[0]} .. {dates[-1]}")


def main() -> int:
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "fetch" and len(sys.argv) == 5:
        fetch(int(sys.argv[2]), int(sys.argv[3]), sys.argv[4])
    elif cmd == "join" and len(sys.argv) >= 4:
        join(sys.argv[2:-1], sys.argv[-1])
    else:
        print(__doc__)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
