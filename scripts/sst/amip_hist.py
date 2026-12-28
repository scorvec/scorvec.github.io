#!/usr/bin/env python3
"""What each influence since 1870 asks of the North Atlantic: CMIP6 runs given one influence at a time, 1870-2014.

    python amip_hist.py --experiment hist-aer --part 0 --parts 6 --out amip    # one job's runs: <out>/<model>_<member>.npz

  amip-hist   the observed sea-surface temperature and sea ice
  hist-aer    coupled, man-made aerosols alone
  hist-nat    coupled, volcanoes and the sun alone
  hist-GHG    coupled, greenhouse gases alone

Read from the Pangeo CMIP6 archive on Google Cloud (Amon, one run a time, at most MOST runs of a model); kept, by month
from January 1870:
  azores, iceland  sea-level pressure, 36-40N 28-20W and 63-70N 25-16W, hPa
  psl              sea-level pressure, 20-90N, 5 degrees, hPa
  pr               rain, 20S-20N, 5 x 10 degrees, mm/day
  ts               surface temperature, 60S-70N, 10 degrees, K
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import amip_winters
import numpy as np
from amip_winters import bins, monthly, under

MOST = 10
NEEDED = {"psl", "pr", "ts"}
ACTIVITY = {"amip-hist": "GMMIP", "hist-aer": "DAMIP", "hist-nat": "DAMIP", "hist-GHG": "DAMIP"}
BOXES = {"azores": (36, 40, 332, 340), "iceland": (63, 70, 335, 344)}
FIELDS = {
    "psl": (np.arange(22.5, 90, 5), np.arange(2.5, 360, 5), 0.01),
    "pr": (np.arange(-17.5, 20, 5), np.arange(5.0, 360, 10), 86400.0),
    "ts": (np.arange(-55.0, 70, 10), np.arange(5.0, 360, 10), 1.0),
}


def runs(experiment: str) -> list[str]:
    """CMIP6/<activity>/<institute>/<model>/<experiment>/<member>/Amon/ of every run that has all three variables."""
    out = []
    activity = f"CMIP6/{ACTIVITY[experiment]}/"
    for home in under(activity):
        for model in under(f"{activity}{home}/"):
            top = f"{activity}{home}/{model}/{experiment}/"
            every = [f"{top}{r}/Amon/" for r in sorted(under(top))]
            with ThreadPoolExecutor(8) as ex:
                have = list(ex.map(lambda r: set(under(r)) >= NEEDED, every))
            out += [r for r, ok in zip(every, have) if ok][:MOST]
    return out


def box(a, south: float, north: float, west: float, east: float) -> np.ndarray:
    part = a.sel(lat=slice(south, north), lon=slice(west, east))
    return part.weighted(np.cos(np.deg2rad(part.lat))).mean(("lat", "lon")).values.astype("f4")


def extract(run: str) -> dict[str, np.ndarray]:
    out = {}
    for var, (lat, lon, scale) in FIELDS.items():
        a = monthly(run, var)
        if var == "psl":
            out |= {name: box(a, *edges) * 0.01 for name, edges in BOXES.items()}
        out[var] = bins(a, lat, lon) * scale
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--experiment", choices=ACTIVITY, default="amip-hist")
    ap.add_argument("--part", type=int, default=0)
    ap.add_argument("--parts", type=int, default=1)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    amip_winters.YEARS = (1870, 2014)
    args.out.mkdir(parents=True, exist_ok=True)
    mine = runs(args.experiment)[args.part :: args.parts][: args.limit]
    for run in mine:
        model, _, member = run.split("/")[3:6]
        try:
            np.savez_compressed(args.out / f"{model}_{member}.npz", **extract(run))
            print(f"{model} {member}", flush=True)
        except (ValueError, KeyError, OSError) as e:
            print(f"::warning::{model} {member}: {e}", flush=True)


if __name__ == "__main__":
    main()
