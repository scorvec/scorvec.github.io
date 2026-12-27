#!/usr/bin/env python3
"""Monthly 500 hPa height of the ENSO-impact study's CMIP6 members over the whole globe, one table per model.

The members are the `zg` subset of reference/cmip6_enso_members.csv (up to 10 per model: the tests count each model once,
and every zg chunk carries all 19 levels). Amon zg at 500 hPa, 1949-12 to 2014-12, from the Pangeo CMIP6 archive on
Google Cloud: area-overlap means on a 2.5-degree grid, 90S-90N, int16 in steps of 1 m from 5000 m.

    python scripts/sst/cmip6_z500.py --model MIROC6 --out z500 [--workers 2] [--max-members 1]
"""

from __future__ import annotations

import argparse
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import cmip6_enso_flavour as FL


def level_500(v):
    """The 500 hPa level of Amon zg."""
    plev = v.plev.values.astype(float)
    want = 50000.0 if plev.max() > 2000 else 500.0  # Pa, or hPa in a few stores
    k = int(np.argmin(np.abs(plev - want)))
    if abs(plev[k] - want) > 1:
        raise ValueError(f"no 500 hPa level: {plev}")
    return v.isel(plev=k)


def member(store: str) -> tuple[np.ndarray, list[str], str]:
    """(months, lat, lon) in metres, the months and the calendar's name."""
    v = level_500(FL._open(store, "zg"))
    months, _ = FL._calendar(v)
    z = FL.regrid(v.values.astype("float64"), *FL.overlap_ops(v.lat.values, v.lon.values, *FL.GLOBE))
    if not (np.isfinite(z).all() and z.min() > 4000 and z.max() < 6300):
        raise ValueError(f"height {np.nanmin(z):.0f} to {np.nanmax(z):.0f} m, {np.isnan(z).sum()} missing")
    return z, months, str(v.time.dt.calendar)


def one(row) -> tuple[str, tuple | None]:
    for attempt in range(3):
        t0 = time.time()
        try:
            z, months, cal = member(row.zg_store)
            print(f"  {row.member_id}: {time.time() - t0:.0f} s, mean {z.mean():.0f} m", flush=True)
            return row.member_id, (np.round(z - 5000.0).astype("int16"), months, cal)
        except Exception as e:  # noqa: BLE001  one bad store must not hide the state of the others
            print(f"  {row.member_id} attempt {attempt + 1}: {type(e).__name__}: {str(e)[:300]}", flush=True)
            time.sleep(15)
    return row.member_id, None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--max-members", type=int, default=0)
    a = ap.parse_args()
    rows = pd.read_csv(FL.MEMBERS)
    rows = rows[(rows.source_id == a.model) & rows.zg]
    if rows.empty:
        raise SystemExit(f"{a.model}: no zg member in {FL.MEMBERS.name}")
    if a.max_members:
        rows = rows.head(a.max_members)
    with ThreadPoolExecutor(a.workers) as ex:
        got = dict(ex.map(one, rows.itertuples()))
    bad = [m for m, r in got.items() if r is None]
    if bad:
        raise SystemExit(f"{a.model}: no height for {', '.join(bad)}")
    a.out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        a.out / f"z500_{a.model}.npz",
        z=np.stack([r[0] for r in got.values()]),
        members=np.array(list(got)),
        calendars=np.array([r[2] for r in got.values()]),
        months=np.array(next(iter(got.values()))[1]),
        lat=FL.GLOBE[0],
        lon=FL.GLOBE[1],
    )
    print(f"{a.model}: {len(got)} members", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
