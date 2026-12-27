#!/usr/bin/env python3
"""Monthly 500 hPa height of the ENSO-impact study's CMIP6 members over the whole globe, one table per model.

The members are the `zg` subset of reference/cmip6_enso_members.csv (up to 10 per model: the tests count each model once,
and every zg chunk carries all 19 levels). Amon zg at 500 hPa, 1949-12 to 2014-12, from the Pangeo CMIP6 archive on
Google Cloud: area-overlap means on a 2.5-degree grid, 90S-90N, int16 in steps of 1 m from 5000 m.

With --forced, the runs of reference/cmip6_forced_members.csv that test the PDO's own effect instead: amip (observed sea
temperatures, 1979-2014, Pangeo) and DCPP component C's dcppC-ipv-NexTrop-pos / -neg (the pattern imposed north of the
tropics; whole files from the ESGF node, reduced and deleted), one table per model and experiment.

    python scripts/sst/cmip6_z500.py --model MIROC6 --out z500 [--workers 2] [--max-members 1] [--forced]
"""

from __future__ import annotations

import argparse
import shutil
import sys
import tempfile
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import cmip6_enso_flavour as FL


FORCED = HERE / "reference" / "cmip6_forced_members.csv"
_NC = threading.Lock()  # netCDF reads are not thread-safe


def level_500(v):
    """The 500 hPa level of Amon zg."""
    plev = v.plev.values.astype(float)
    want = 50000.0 if plev.max() > 2000 else 500.0  # Pa, or hPa in a few stores
    k = int(np.argmin(np.abs(plev - want)))
    if abs(plev[k] - want) > 1:
        raise ValueError(f"no 500 hPa level: {plev}")
    return v.isel(plev=k)


def forced_field(row) -> xr.DataArray:
    """The 500 hPa heights of a forced run, (time, lat, lon): a zarr store, or the run's files one after another."""
    if row.zg.startswith("gs://"):
        v = FL._open(row.zg, "zg").sel(time=slice("1979-01-01", None))
        return level_500(v)
    parts = []
    for url in row.zg.split():
        with tempfile.TemporaryDirectory() as td:
            f = Path(td) / "zg.nc"
            req = urllib.request.Request(url, headers={"User-Agent": "research/1.0"})
            with urllib.request.urlopen(req, timeout=300) as src, open(f, "wb") as out:
                shutil.copyfileobj(src, out, 1 << 20)
            with _NC, xr.open_dataset(f) as ds:
                parts.append(level_500(ds["zg"]).load())
    v = xr.concat(parts, "time").sortby("time")
    return v.assign_coords(lon=v.lon % 360).sortby("lon").sortby("lat")


def member(row) -> tuple[np.ndarray, list[str], str]:
    """(months, lat, lon) in metres, the months and the calendar's name."""
    if hasattr(row, "experiment_id"):
        v = forced_field(row)
        months = [f"{t.year:04d}-{t.month:02d}" for t in v.indexes["time"]]
        if len(set(months)) != len(months):
            raise ValueError("a month twice")
    else:
        v = level_500(FL._open(row.zg_store, "zg"))
        months, _ = FL._calendar(v)
    z = FL.regrid(v.values.astype("float64"), *FL.overlap_ops(v.lat.values, v.lon.values, *FL.GLOBE))
    if not (np.isfinite(z).all() and z.min() > 4000 and z.max() < 6300):
        raise ValueError(f"height {np.nanmin(z):.0f} to {np.nanmax(z):.0f} m, {np.isnan(z).sum()} missing")
    return z, months, str(v.time.dt.calendar)


def one(row) -> tuple[str, tuple | None]:
    for attempt in range(3):
        t0 = time.time()
        try:
            z, months, cal = member(row)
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
    ap.add_argument("--forced", action="store_true")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    rows = pd.read_csv(FORCED if a.forced else FL.MEMBERS)
    rows = rows[(rows.source_id == a.model) & (rows.zg.notna() if a.forced else rows.zg)]
    if rows.empty:
        raise SystemExit(f"{a.model}: no zg member in the list")
    if a.forced:
        for exp, sub in rows.groupby("experiment_id"):
            table(a, sub, f"z500_{exp}_{a.model}.npz")
    else:
        table(a, rows, f"z500_{a.model}.npz")
    return 0


def table(a, rows, name: str) -> None:
    """One table of the runs in ``rows``; stops if any of them could not be read."""
    if a.max_members:
        rows = rows.head(a.max_members)
    with ThreadPoolExecutor(a.workers) as ex:
        got = dict(ex.map(one, rows.itertuples()))
    bad = [m for m, r in got.items() if r is None]
    if bad:
        raise SystemExit(f"{name}: no height for {', '.join(bad)}")
    if len({tuple(r[1]) for r in got.values()}) != 1:
        raise SystemExit(f"{name}: the runs cover different months")
    np.savez_compressed(
        a.out / name,
        z=np.stack([r[0] for r in got.values()]),
        members=np.array(list(got)),
        calendars=np.array([r[2] for r in got.values()]),
        months=np.array(next(iter(got.values()))[1]),
        lat=FL.GLOBE[0],
        lon=FL.GLOBE[1],
    )
    print(f"{name}: {len(got)} members", flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
