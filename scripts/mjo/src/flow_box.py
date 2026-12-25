#!/usr/bin/env python3
"""Daily means of the 850 and 200 hPa winds and sea-level pressure over one box, on 1.5 degrees, from the IFS control's
own analyses and 6 h forecasts (00, 06, 12, 18 UTC; Google Cloud mirror): the last days of what ERA5 gives later.

python src/flow_box.py --end 2026-12-24 --days 35 --box -120 -30 -15 30 --out flow.npz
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
from gwd_forecast import _message

FIELDS = {"u850": ("u", 850), "v850": ("v", 850), "u200": ("u", 200), "v200": ("v", 200), "slp": ("msl", 0)}


def at(day: str, hh: str, step: int) -> np.ndarray:
    """(field, lat, lon) of the globe on 1.5 degrees, south to north."""
    ((path, idx),) = rf.oper_files(day, hh, "ifs", step)
    want = [e for e in idx if (e["param"], int(e.get("levelist", 0))) in FIELDS.values()]
    with ThreadPoolExecutor(5) as ex:
        got = dict(ex.map(lambda e: _message(path, e), want))
    return np.stack([got[k][::6, ::6] for k in FIELDS.values()])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--end", required=True)
    ap.add_argument("--days", type=int, default=35)
    ap.add_argument("--box", nargs=4, type=float, required=True, metavar=("WEST", "EAST", "SOUTH", "NORTH"))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    west, east, south, north = a.box
    lat, lon = np.arange(-90, 90.1, 1.5), np.arange(0, 360, 1.5)
    j, i = (lat >= south) & (lat <= north), (lon >= west % 360) & (lon <= east % 360)
    days = pd.date_range(end=a.end, periods=a.days)
    mean = []
    for t in days:
        x = np.mean([at(f"{t:%Y%m%d}", hh, step) for hh in ("00", "12") for step in (0, 6)], axis=0)
        mean.append(x[:, j][:, :, i].astype(np.float32))
        print(f"{t:%Y%m%d}", x[4].mean().round(0), flush=True)
    np.savez_compressed(
        a.out, fields=list(FIELDS), days=days.to_numpy("datetime64[D]"), lat=lat[j], lon=lon[i], x=np.stack(mean)
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
