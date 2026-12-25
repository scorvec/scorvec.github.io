#!/usr/bin/env python3
"""The gravity-wave and blocked-flow torque of the IFS control forecast, days 0 to 15: gwd_drag.py's two unscaled
torques every six hours, from the run's own winds, temperatures and surface pressure (open data, Google Cloud mirror)
and ERA5's subgrid terrain, over the ranges and latitude bands. IFS-ENS does not publish the drag its scheme makes.

One step is ~17 MB, held one at a time; a run is ~1 GB.

    python src/gwd_forecast.py --runs 2026010100 2026010900 --out part.csv
"""

from __future__ import annotations

import argparse
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import eccodes
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "ecmwf"))
import rangefetch as rf
from gwd_drag import LEVELS, Terrain, stress
from torque_history_era5 import BANDS, Grid, _open

LAST, EVERY = 360, 6


def _message(path: str, entry: dict) -> tuple[tuple, np.ndarray]:
    """((param, level or 0), field with latitude ascending and longitude 0..360) of one index entry."""
    h = eccodes.codes_new_from_message(rf.fetch_ranges(path, rf.coalesce([entry]), workers=1))
    ni, nj = eccodes.codes_get(h, "Ni"), eccodes.codes_get(h, "Nj")
    west = eccodes.codes_get(h, "longitudeOfFirstGridPointInDegrees") % 360
    x = eccodes.codes_get_values(h).reshape(nj, ni)[::-1]
    eccodes.codes_release(h)
    return (entry["param"], int(entry.get("levelist", 0))), np.roll(x, round(west * ni / 360), axis=1)


def fields(date: str, hh: str, step: int) -> dict:
    """{(param, level or 0): field} of the control at one step: u, v and t on LEVELS, and the surface pressure."""
    ((path, idx),) = rf.oper_files(date, hh, "ifs", step)
    levels = {str(p) for p in LEVELS}
    want = [
        e
        for e in idx
        if (e.get("levtype") == "pl" and e["param"] in ("u", "v", "t") and e["levelist"] in levels)
        or (e.get("levtype") == "sfc" and e["param"] == "sp")
    ]
    with ThreadPoolExecutor(8) as ex:
        return dict(ex.map(lambda e: _message(path, e), want))


def run(date: str, hh: str, g: Grid, land: Terrain) -> pd.DataFrame:
    """The run's unscaled torques, Hadley, a row a step: blocked_<R> and wave_<R> for every range and band."""
    names = [*g.box, *BANDS]
    rows = []
    for step in range(0, LAST + 1, EVERY):
        f = fields(date, hh, step)
        cube = [np.stack([f[k, p][land.land] for p in LEVELS]) for k in ("u", "v", "t")]
        row = {"init": f"{date}{hh}", "step": step}
        for kind, tau in zip(("blocked", "wave"), stress(*cube, f["sp", 0][land.land], *land.args)):
            z = np.zeros(g.h.shape)
            z[land.land] = tau
            row |= {f"{kind}_{n}": round(float(x), 4) for n, x in zip(names, land.sums(-z * land.area))}
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", required=True, help="YYYYMMDDHH")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    g = Grid()
    land = Terrain(_open(), g)
    done = []
    for t in a.runs:
        try:
            done.append(run(t[:8], t[8:], g, land))
        except Exception as ex:  # noqa: BLE001
            print(f"::warning::control {t}: {type(ex).__name__}: {str(ex)[:200]}", flush=True)
            continue
        print(t, done[-1][["blocked_glob", "wave_glob"]].iloc[::12].round(1).to_numpy().tolist(), flush=True)
    if done:
        pd.concat(done).to_csv(a.out, index=False)
    return 0 if done else 1


if __name__ == "__main__":
    raise SystemExit(main())
