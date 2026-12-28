#!/usr/bin/env python3
"""CESM1 with the Indian Ocean held to observations, and the same model left free, 1920-2013.

    python cesm_pacemaker.py iop --out cesm                       # <out>/iop_<member>.npz, one file at a time
    python cesm_pacemaker.py lens --part 0 --parts 4 --out cesm   # one job's share of the free runs

  iop    the Indian Ocean Pacemaker Ensemble, 10 runs (sea-surface temperature anomalies 15S-15N, Africa to the date line,
         nudged to ERSSTv3b), from the NCAR Geoscience Data Exchange, d651021
  lens   the CESM1 Large Ensemble, 40 runs under the same forcing (but for ozone), from its public copy on Amazon

What the two ensembles' means do not share is the nudged ocean's work. Kept by month from January 1920 to December 2013,
on the grids of amip_hist.py: azores, iceland and psl (hPa), pr (mm/day).
"""

from __future__ import annotations

import argparse
import re
import shutil
import tempfile
import time
import urllib.request
from functools import cache
from pathlib import Path

import numpy as np
import xarray as xr
from amip_hist import BOXES, FIELDS, box
from amip_winters import bins

NCAR = "https://tds.gdex.ucar.edu/thredds/{}/files/d651021/IOD-PACEMAKER/atm/proc/tseries/month_1/{}/"
AMAZON = "s3://ncar-cesm-lens/atm/monthly/cesmLE-{}-{}.zarr"
PARTS = {"psl": ("PSL",), "pr": ("PRECC", "PRECL")}
SCALE = {"psl": 0.01, "pr": 86400.0 * 1000}
MEMBERS = {"iop": 10, "lens": 40}
TRIES = 8
MONTHS = ("192001-200512", 1032), ("200601-201312", 96)


def fetch(url: str, path: Path) -> Path:
    """The server times out while it stages a file: wait and ask again."""
    for attempt in range(TRIES):
        try:
            with urllib.request.urlopen(url, timeout=600) as r, path.open("wb") as f:
                shutil.copyfileobj(r, f)
                size = r.headers.get("Content-Length")
            if size is None or path.stat().st_size == int(size):
                return path
        except OSError as e:
            print(f"{url.rsplit('/', 1)[-1]}: {e}", flush=True)
        time.sleep(30 * (attempt + 1))
    raise OSError(f"{url}: not served in {TRIES} tries")


@cache
def listing(var: str) -> set[str]:
    with tempfile.TemporaryDirectory() as tmp:
        page = fetch(NCAR.format("catalog", var) + "catalog.html", Path(tmp) / "a.html").read_text()
    return set(re.findall(r"b\.e11\.[\w.-]+\.nc", page))


def pacemaker(var: str, member: int) -> np.ndarray:
    out = []
    for months, count in MONTHS:
        (name,) = [n for n in listing(var) if f".ens{member:02d}." in n and n.endswith(f".{var}.{months}.nc")]
        with tempfile.TemporaryDirectory() as tmp:
            path = fetch(NCAR.format("fileServer", var) + name, Path(tmp) / "a.nc")
            with xr.open_dataset(path, decode_times=False) as ds:
                out.append(ds[var].values)
        if len(out[-1]) != count:
            raise ValueError(f"{name}: {len(out[-1])} months, not {count}")
    return np.concatenate(out)


def large(var: str, member: int) -> np.ndarray:
    out = []
    for era, (_, count) in zip(("20C", "RCP85"), MONTHS):
        ds = xr.open_zarr(
            AMAZON.format(era, var), storage_options={"anon": True}, consolidated=True, decode_times=False
        )
        out.append(ds[var].isel(member_id=member - 1, time=slice(0, count)).values)
    return np.concatenate(out)


def extract(ensemble: str, member: int) -> dict[str, np.ndarray]:
    read = {"iop": pacemaker, "lens": large}[ensemble]
    axes = {"lat": np.linspace(-90, 90, 192), "lon": np.arange(288) * 1.25}
    out = {}
    for var, parts in PARTS.items():
        a = xr.DataArray(sum(read(p, member) for p in parts), dims=("time", "lat", "lon"), coords=axes) * SCALE[var]
        if var == "psl":
            out |= {name: box(a, *edges) for name, edges in BOXES.items()}
        out[var] = bins(a, *FIELDS[var][:2])
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ensemble", choices=MEMBERS)
    ap.add_argument("--part", type=int, default=0)
    ap.add_argument("--parts", type=int, default=1)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for member in range(1, MEMBERS[args.ensemble] + 1)[args.part :: args.parts][: args.limit]:
        kept = extract(args.ensemble, member)
        np.savez_compressed(args.out / f"{args.ensemble}_{member:02d}.npz", **kept)
        print(
            f"{args.ensemble} {member}: Azores less Iceland {(kept['azores'] - kept['iceland']).mean():.1f} hPa",
            flush=True,
        )


if __name__ == "__main__":
    main()
