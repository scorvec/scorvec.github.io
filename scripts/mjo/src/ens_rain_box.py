#!/usr/bin/env python3
"""Every member's daily rain over one box, days 1-7 of past 00 UTC runs of IFS-ENS or AIFS-ENS (Google Cloud mirror):
one file, rain (run, member, day, lat, lon) in tenths of a millimetre.

python src/ens_rain_box.py --model ifs --start 2024-12-19 --end 2025-02-28 --step 2 --box -79 -72 0 10 --out rain.npz
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "ecmwf"))
import rangefetch as rf

HOURS = range(24, 169, 24)
TO_MM = {"aifs-ens": 1.0, "ifs": 1000.0}


def run(day: str, model: str, box: list[float]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(member, day, lat, lon) daily rain in mm, with the box's latitudes and longitudes."""
    west, east, south, north = box
    rows = tuple(range(round((90 - north) / 0.25), round((90 - south) / 0.25) + 1))
    where = {}

    def cut(v, lats, lons):
        lon = (np.asarray(lons) + 180) % 360 - 180
        keep = (lon >= west) & (lon <= east)
        where.update(lat=np.asarray(lats, float), lon=lon[keep])
        return np.maximum(np.asarray(v, np.float32)[:, keep], 0) * TO_MM[model]

    steps = []
    for hour in HOURS:
        members = {}
        for kind in ("cf", "pf") if model == "aifs-ens" else ("ef",):
            want = rf.select(rf.fetch_index(day, "00", model, hour, kind), param="tp")
            got = rf.fetch_rows(rf.path_for(day, "00", model, hour, kind) + ".grib2", want, rows, each=cut)
            for e, a in zip(want, got):
                members[0 if e.get("type") == "cf" else int(e["number"])] = a
        steps.append(members)
    numbers = sorted(set.intersection(*map(set, steps)))
    total = np.stack([[m[n] for n in numbers] for m in steps], axis=1)
    return np.diff(total, axis=1, prepend=0), where["lat"], where["lon"]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", choices=sorted(TO_MM), required=True)
    ap.add_argument("--start", required=True)
    ap.add_argument("--end", required=True)
    ap.add_argument("--step", type=int, default=2, help="days between runs")
    ap.add_argument("--box", nargs=4, type=float, required=True, metavar=("WEST", "EAST", "SOUTH", "NORTH"))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    days, rain = [], []
    for t in pd.date_range(a.start, a.end, freq=f"{a.step}D"):
        try:
            x, lat, lon = run(f"{t:%Y%m%d}", a.model, a.box)
        except Exception as ex:  # noqa: BLE001
            print(f"::warning::{a.model} {t:%Y%m%d}: {type(ex).__name__}: {str(ex)[:150]}", flush=True)
            continue
        if len(x) < 50:
            print(f"::warning::{a.model} {t:%Y%m%d}: {len(x)} members", flush=True)
            continue
        days.append(t.to_datetime64())
        rain.append(np.round(10 * np.maximum(x[:50], 0)).astype(np.uint16))
        print(f"{t:%Y%m%d} {len(x)} members, box mean {x.mean():.1f} mm a day", flush=True)
    if not rain:
        return 1
    np.savez_compressed(a.out, days=np.array(days, "datetime64[D]"), lat=lat, lon=lon, rain=np.stack(rain))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
