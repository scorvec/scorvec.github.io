#!/usr/bin/env python3
"""AIFS-ENS over South America east of the Andes, every member, 6-hourly: a one-degree box for a case study of
northward-moving cold surges. Saves (step, member, field, latitude, longitude) for the steps asked (npz).

    python src/andes_box.py --date 20261225 --time 00 --steps 0:90 --out box.npz
"""

from __future__ import annotations

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "ecmwf"))
import rangefetch as rf

FIELDS = (("t", "925"), ("t", "850"), ("v", "925"), ("v", "850"), ("msl", None), ("tp", None))
NORTH, SOUTH, WEST, EAST = 16, -46, -82, -40
MEMBERS = 50


def one(date: str, hh: str, step: int) -> np.ndarray:
    import eccodes

    idx = rf.fetch_index(date, hh, "aifs-ens", step)
    want = [e for e in idx if (e["param"], e.get("levelist") and str(e["levelist"])) in FIELDS]
    blob = rf.fetch_ranges(rf.path_for(date, hh, "aifs-ens", step) + ".grib2", rf.coalesce(want))
    lat, lon = np.arange(NORTH, SOUTH - 1, -1), np.arange(WEST, EAST + 1)
    out = np.full((MEMBERS, len(FIELDS), len(lat), len(lon)), np.nan, np.float32)
    at = 0
    while at < len(blob):
        size = int.from_bytes(blob[at + 8 : at + 16], "big")
        h = eccodes.codes_new_from_message(blob[at : at + size])
        at += size
        name = eccodes.codes_get(h, "shortName")
        level = str(eccodes.codes_get(h, "level")) if name in ("t", "v") else None
        x = eccodes.codes_get_values(h).reshape(721, 1440)
        first = eccodes.codes_get(h, "longitudeOfFirstGridPointInDegrees")
        j = ((90 - lat) * 4).astype(int)
        i = np.round(((lon - first) % 360) * 4).astype(int)
        out[eccodes.codes_get(h, "perturbationNumber") - 1, FIELDS.index((name, level))] = x[np.ix_(j, i)]
        eccodes.codes_release(h)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", required=True)
    ap.add_argument("--time", default="00")
    ap.add_argument("--steps", required=True, help="first:last, 6-hourly")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    first, last = map(int, a.steps.split(":"))
    steps = list(range(first, last + 1, 6))
    with ProcessPoolExecutor(3) as ex:
        x = np.stack(list(ex.map(partial(one, a.date, a.time), steps)))
    missing = [f"{p}{lev or ''}" for k, (p, lev) in enumerate(FIELDS) if np.isnan(x[1:, :, k]).any()]
    print(f"{len(steps)} steps, missing after the first: {missing or 'none'}")
    np.savez_compressed(a.out, x=x, steps=np.array(steps), fields=[f"{p}{lev or ''}" for p, lev in FIELDS])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
