#!/usr/bin/env python3
"""What the sea-surface temperatures of a winter ask of the atmosphere: CMIP6 AMIP runs, 1979-2014.

    python amip_winters.py --part 0 --parts 6 --out amip       # one job's runs: <out>/<model>_<member>.npz
    python amip_winters.py --part 0 --parts 60 --limit 1 --out /tmp/amip

Every run is given the observed sea-surface temperature and sea ice, so what the runs of a winter share is what the ocean
forces and what they do not share is weather. Read from the Pangeo CMIP6 archive on Google Cloud (Amon, one run a time,
at most MOST runs of a model); kept, by month from January 1979 to December 2014:
  alaska, hudson   500 hPa height, 55-70N 170-140W and 50-65N 95-70W, m
  midwest, east    2 m temperature, 37-50N 100-80W and 30-50N 95-70W, K
  z500             500 hPa height, 20-90N, 5 degrees, m
  olr              outgoing longwave radiation, 20S-20N, 5 x 10 degrees, W/m2
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

LISTING = "https://storage.googleapis.com/storage/v1/b/cmip6/o?"
MOST = 10
YEARS = (1979, 2014)
BOXES = {
    "alaska": ("zg", 55, 70, 190, 220),
    "hudson": ("zg", 50, 65, 265, 290),
    "midwest": ("tas", 37, 50, 260, 280),
    "east": ("tas", 30, 50, 265, 290),
}
FIELDS = {
    "z500": ("zg", np.arange(22.5, 90, 5), np.arange(2.5, 360, 5)),
    "olr": ("rlut", np.arange(-17.5, 20, 5), np.arange(5.0, 360, 10)),
}


def under(prefix: str) -> list[str]:
    q = urllib.parse.urlencode({"delimiter": "/", "prefix": prefix, "fields": "prefixes"})
    with urllib.request.urlopen(LISTING + q, timeout=60) as r:
        return [p.rstrip("/").split("/")[-1] for p in json.load(r).get("prefixes", [])]


def runs() -> list[str]:
    """CMIP6/CMIP/<institute>/<model>/amip/<member>/Amon/ of every run that has all three variables."""
    with ThreadPoolExecutor(8) as ex:
        homes = under("CMIP6/CMIP/")
        models = ex.map(lambda i: [f"CMIP6/CMIP/{i}/{m}/amip/" for m in under(f"CMIP6/CMIP/{i}/")], homes)
        models = [m for ms in models for m in ms]
        members = ex.map(lambda m: [f"{m}{r}/Amon/" for r in sorted(under(m))[:MOST]], models)
        every = [r for rs in members for r in rs]
        have = ex.map(lambda r: {"zg", "tas", "rlut"} <= set(under(r)), every)
        return [r for r, ok in zip(every, have) if ok]


def monthly(run: str, var: str):
    """The variable's months of YEARS, (time, lat south to north, lon from 0)."""
    import xarray as xr

    grid = under(f"{run}{var}/")
    grid = "gn" if "gn" in grid else grid[0]
    version = sorted(under(f"{run}{var}/{grid}/"))[-1]
    ds = xr.open_zarr(f"gs://cmip6/{run}{var}/{grid}/{version}", storage_options={"token": "anon"}, consolidated=True)
    a = ds[var]
    if "plev" in a.dims:
        level = int(np.argmin(np.abs(a.plev.values - 50000.0)))
        if abs(float(a.plev[level]) - 50000.0) > 1:
            raise ValueError("no 500 hPa level")
        a = a.isel(plev=level)
    y = a.time.dt.year
    a = a.isel(time=np.flatnonzero((y >= YEARS[0]) & (y <= YEARS[1]))).transpose("time", "lat", "lon")
    month = (a.time.dt.year.values - YEARS[0]) * 12 + a.time.dt.month.values - 1
    want = np.arange((YEARS[1] - YEARS[0] + 1) * 12)
    if not np.array_equal(month, want):
        raise ValueError(f"{var}: {len(month)} months, not {len(want)}")
    a = a.assign_coords(lon=a.lon % 360).sortby("lon").sortby("lat").load()
    return a.where(np.abs(a) < 1e10)


def bins(a, lat, lon):
    """Area means in boxes centred on lat, lon."""
    half = (lat[1] - lat[0]) / 2, (lon[1] - lon[0]) / 2
    w = np.cos(np.deg2rad(a.lat.values))
    out = np.full((a.sizes["time"], len(lat), len(lon)), np.nan, "f4")
    v = a.values
    for i, y in enumerate(lat):
        rows = np.abs(a.lat.values - y) <= half[0]
        for j, x in enumerate(lon):
            box = v[:, rows][:, :, np.abs(a.lon.values - x) <= half[1]]
            if box.size:
                out[:, i, j] = np.nanmean(np.nanmean(box, 2) * w[rows], 1) / w[rows].mean()
    return out


def reduce(run: str, out: Path) -> str:
    _, _, _, model, _, member, *_ = run.split("/")
    fields = {v: monthly(run, v) for v in ("zg", "tas", "rlut")}
    kept = {}
    for k, (var, a0, a1, o0, o1) in BOXES.items():
        b = fields[var].sel(lat=slice(a0, a1), lon=slice(o0, o1))
        kept[k] = b.mean("lon").weighted(np.cos(np.deg2rad(b.lat))).mean("lat").values.astype("f4")
    for k, (var, lat, lon) in FIELDS.items():
        kept[k] = bins(fields[var], lat, lon)
    np.savez_compressed(out / f"{model}_{member}.npz", model=model, member=member, **kept)
    return f"{model} {member}: Alaska {kept['alaska'].mean():.0f} m, Midwest {kept['midwest'].mean():.1f} K"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--part", type=int, default=0)
    ap.add_argument("--parts", type=int, default=1)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    every = runs()
    mine = every[a.part :: a.parts][: a.limit]
    print(f"{len(every)} runs of {len({r.split('/')[3] for r in every})} models, {len(mine)} here", flush=True)
    failed = 0
    for run in mine:
        try:
            print(" ", reduce(run, a.out), flush=True)
        except Exception as e:  # one broken store must not lose the others
            failed += 1
            print(f"::warning::{run}: {type(e).__name__}: {str(e)[:200]}", flush=True)
    if failed > len(mine) / 3:
        sys.exit(f"{failed} of {len(mine)} runs failed")


if __name__ == "__main__":
    main()
