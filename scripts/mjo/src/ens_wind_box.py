#!/usr/bin/env python3
"""Every member's 10 m wind speed and rain over one box: a 00 UTC run of IFS-ENS or AIFS-ENS to day 15 (Google Cloud
mirror), and the box's wind speed in the first hours of each earlier run, as the record of the past weeks.

python src/ens_wind_box.py --model ifs --run 20261225 --back 45 --box 60 95 -15 2.5 --out wind.npz
"""

from __future__ import annotations

import argparse
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "ecmwf"))
import rangefetch as rf

STEP = 12
TO_MM = {"aifs-ens": 1.0, "ifs": 1000.0}


def means(day: str, model: str, hour: int, box: list[float], rain: bool) -> dict:
    """{member: (box-mean wind speed, box-mean rain so far in mm)} at one forecast hour."""
    west, east, south, north = box
    rows = tuple(range(round((90 - north) / 0.25), round((90 - south) / 0.25) + 1))
    names = ("10u", "10v", "tp") if rain and hour else ("10u", "10v")
    got: dict = {}

    def cut(v, lats, lons):
        lon = (np.asarray(lons) + 180) % 360 - 180
        return np.asarray(v, np.float32)[:, (lon >= west) & (lon <= east)], np.cos(np.deg2rad(np.asarray(lats, float)))

    for kind in ("cf", "pf") if model == "aifs-ens" else ("ef",):
        index = rf.fetch_index(day, "00", model, hour, kind)
        for name in names:
            want = rf.select(index, param=name)
            for e, a in zip(
                want, rf.fetch_rows(rf.path_for(day, "00", model, hour, kind) + ".grib2", want, rows, each=cut)
            ):
                got.setdefault(0 if e.get("type") == "cf" else int(e["number"]), {})[name] = a
    out = {}
    for m, f in got.items():
        w = f["10u"][1]
        speed = np.average(np.hypot(f["10u"][0], f["10v"][0]).mean(1), weights=w)
        out[m] = speed, np.average(f["tp"][0].mean(1), weights=w) * TO_MM[model] if "tp" in f else 0.0
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", choices=sorted(TO_MM), required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--back", type=int, default=45, help="days of earlier runs")
    ap.add_argument("--box", nargs=4, type=float, required=True, metavar=("WEST", "EAST", "SOUTH", "NORTH"))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    hours = list(range(0, 361, STEP))
    with ThreadPoolExecutor(4) as ex:
        steps = list(ex.map(lambda h: means(a.run, a.model, h, a.box, True), hours))
    members = sorted(set.intersection(*map(set, steps)))
    ahead = np.array([[s[m] for m in members] for s in steps])
    print(a.model, a.run, len(members), "members, wind", np.round(ahead[::4, :, 0].mean(1), 2), flush=True)

    def first(t):
        try:
            return [np.mean([v[0] for v in means(f"{t:%Y%m%d}", a.model, h, a.box, False).values()]) for h in (0, 12)]
        except Exception as ex:  # noqa: BLE001
            print(f"::warning::{t:%Y%m%d}: {type(ex).__name__}: {str(ex)[:150]}", flush=True)
            return [np.nan, np.nan]

    past = pd.date_range(end=a.run, periods=a.back + 1)[:-1]
    with ThreadPoolExecutor(4) as ex:
        seen = np.array(list(ex.map(first, past)))
    np.savez_compressed(
        a.out,
        hours=hours,
        members=members,
        wind=ahead[..., 0],
        rain=ahead[..., 1],
        past=past.values.astype("datetime64[D]"),
        seen=seen,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
