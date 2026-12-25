#!/usr/bin/env python3
"""Does a gravity-wave torque close the forecast's own momentum budget? For past IFS control runs, days 1 to 5: the day's
change of atmospheric angular momentum, the mountain and friction torques, and the unscaled blocked-flow and wave
torques of gwd_drag.py from the run's own winds and temperatures, over the ranges and latitude bands. The change less
the first two is what the gravity-wave torque should be.

Every six hours; a day is the trapezoid of its five values. One control run is ~0.6 GB, one step held at a time, from
the Google Cloud mirror.

    python src/gwd_budget.py --days 20260101 20260109 --out part.csv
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
from aam import SCALE, aam_of, mass_of
from gwd_drag import LEVELS, Terrain, stress
from torque_history_era5 import BANDS, G0, HU, Grid, _open

AAM_LEVELS = (50, 100, 150, 200, 250, 300, 400, 500, 600, 700, 850, 925, 1000)  # 10 hPa is not in every run
LAST, EVERY = 120, 6
WEIGHT = np.array([0.125, 0.25, 0.25, 0.25, 0.125])
DAY_S = 86400.0


def step_fields(day: str, step: int) -> dict:
    """{(param, level or 0): (lat ascending, lon 0..360) field} of the control at one step."""
    daily = step % 24 == 0
    levels = {str(p) for p in (*LEVELS, *(AAM_LEVELS if daily else ()))}
    low = {str(p) for p in LEVELS}
    ((path, idx),) = rf.oper_files(day, "00", "ifs", step)
    want = [
        e
        for e in idx
        if (e.get("levtype") == "pl" and e["param"] == "u" and e["levelist"] in levels)
        or (e.get("levtype") == "pl" and e["param"] in ("v", "t") and e["levelist"] in low)
        or (e.get("levtype") == "sfc" and e["param"] in ("sp", "ewss", "z"))
    ]
    out = {}
    for e, raw in zip(want, _messages(path, want)):
        h = eccodes.codes_new_from_message(raw)
        ni, nj = eccodes.codes_get(h, "Ni"), eccodes.codes_get(h, "Nj")
        west = eccodes.codes_get(h, "longitudeOfFirstGridPointInDegrees") % 360
        x = eccodes.codes_get_values(h).reshape(nj, ni)[::-1]
        eccodes.codes_release(h)
        out[e["param"], int(e.get("levelist", 0))] = np.roll(x, round(west * ni / 360), axis=1)
    return out


def _messages(path: str, want: list) -> list:
    """The wanted messages' bytes, in the order of `want`."""
    with ThreadPoolExecutor(8) as ex:
        return list(ex.map(lambda e: rf.fetch_ranges(path, rf.coalesce([e]), workers=1), want))


def run(day: str, g: Grid, land: Terrain) -> list[dict]:
    names = [*g.box, *BANDS]
    p_pa = np.array(AAM_LEVELS) * 100.0
    dl = np.deg2rad(0.25)
    aam, fric, torque, height = {}, {0: 0.0 * g.h}, {}, None
    for step in range(0, LAST + 1, EVERY):
        f = step_fields(day, step)
        sp = f["sp", 0]
        if step == 0:
            height = f["z", 0] / G0
        cube = lambda k: np.stack([f[k, p][land.land] for p in LEVELS])  # noqa: B023, E731
        row = []
        for tau in stress(cube("u"), cube("v"), cube("t"), sp[land.land], *land.args):
            z = np.zeros(g.h.shape)
            z[land.land] = tau
            row.append(land.sums(-z * land.area))
        dp = (np.roll(sp, -1, 1) - np.roll(sp, 1, 1)) / (2 * dl)
        row.append(land.sums(height * dp * g.cellA / HU))
        torque[step] = np.array(row)
        if step % 24 == 0:
            u = np.stack([f["u", int(p / 100)] for p in p_pa])
            aam[step] = (aam_of(u, p_pa, sp, g.lat, dl, dl)[0] + mass_of(sp, g.lat, g.lon)[0]) / SCALE
            if step:
                fric[step] = f["ewss", 0]
    rows = []
    for end in range(24, LAST + 1, 24):
        parts = sum(w * torque[s] for w, s in zip(WEIGHT, range(end - 24, end + 1, EVERY)))
        drag = land.sums(-(fric[end] - fric[end - 24]) / DAY_S * land.area)
        row = {"init": day, "day": end // 24, "change": (aam[end] - aam[end - 24]) * SCALE / DAY_S / HU}
        for k, v in zip(("blocked", "wave", "mtn", "fric"), (*parts, drag)):
            row |= {f"{k}_{n}": round(float(x), 4) for n, x in zip(names, v)}
        rows.append(row)
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--days", nargs="+", required=True, help="00 UTC runs, YYYYMMDD")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    g = Grid()
    land = Terrain(_open(), g)
    rows = []
    for day in a.days:
        try:
            rows += run(day, g, land)
        except Exception as ex:  # noqa: BLE001
            print(f"::warning::control {day}: {type(ex).__name__}: {str(ex)[:200]}", flush=True)
            continue
        d = pd.DataFrame(rows[-LAST // 24 :])
        left = d.change - d.mtn_glob - d.fric_glob
        print(day, "left over", left.round(1).tolist(), "blocked", d.blocked_glob.round(1).tolist(), flush=True)
    pd.DataFrame(rows).to_csv(a.out, index=False)
    return 0 if rows else 1


if __name__ == "__main__":
    raise SystemExit(main())
