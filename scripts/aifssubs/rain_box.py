#!/usr/bin/env python3
"""The AIFS-SUBS hindcast's daily rain over one box: the two members' mean at 1.5 deg, days 1-46 of every start.

python rain_box.py --box -84 -66 -6 12 --out rain.npz
"""

from __future__ import annotations

import argparse
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "gefs"), str(HERE.parent / "lib")]
import drift_test as DT
import gefs_daily as gd
import tail_test as TT
from hindcast import STARTS, YEARS


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--box", nargs=4, type=float, required=True, metavar=("WEST", "EAST", "SOUTH", "NORTH"))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    west, east, south, north = a.box
    lat, lon = np.arange(90, -90.1, -1.5), np.arange(0, 360, 1.5)
    j, i = np.flatnonzero((lat >= south) & (lat <= north)), np.flatnonzero((lon >= west % 360) & (lon <= east % 360))
    valid, at = DT.valid()

    def one(job):
        s, k = job
        q = TT.arrays(f"{DT.RELEASE}hc_{STARTS[s]}_{YEARS[k]}.npz", ("d_pr",))["d_pr"]
        return gd.unpack("pr", q[:, j][:, :, i]).astype(np.float32), valid[at[s, k]][0].to_datetime64()

    with ThreadPoolExecutor(8) as pool:
        rain, first = zip(*pool.map(one, [(s, k) for s in range(len(STARTS)) for k in range(len(YEARS))]))
    np.savez_compressed(a.out, first_day=np.array(first, "datetime64[D]"), lat=lat[j], lon=lon[i], rain=np.stack(rain))
    print(np.stack(rain).shape, f"{np.mean(rain):.2f} mm a day", str(first[0]), str(first[-1]))


if __name__ == "__main__":
    main()
