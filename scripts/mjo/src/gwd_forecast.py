#!/usr/bin/env python3
"""The gravity-wave and blocked-flow torque of the IFS forecast, days 1 to 15, against normal: the part of the mountains'
push that IFS-ENS does not publish, estimated from the control run (open data, Google Cloud mirror).

gwd_drag.py's two unscaled torques every twelve hours, from the run's own winds, temperatures and surface pressure and
ERA5's subgrid terrain; a day is the trapezoid over its window, as the mountain torque's (torque_forecast.py). Their
strengths, and how much of the estimate to keep at each lead, come from data/reference/gwd_fit.json (build_gwd_fit.py):
kept in full the control's own swings would outlast its skill, which is about 12 days. One step is ~17 MB, held one at
a time; a run is ~0.5 GB.

--runs writes past runs' unscaled torques, for that fit. Otherwise the run's anomalies go to --out for aam_page.py and,
before the fading, to the archive; so does the first day of any run of the last FILL days it lacks, for the days between
ERA5's last and this run.

    python src/gwd_forecast.py --date 20261225 --time 00 --out /tmp/gwd.json
    python src/gwd_forecast.py --runs 2026010100 2026010900 --out part.csv
"""

from __future__ import annotations

import argparse
import json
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

REF = Path(__file__).resolve().parent.parent / "data" / "reference"
FIT = REF / "gwd_fit.json"
ARCHIVE = (
    REF / "gwd_forecast_archive.csv.gz"
)  # every run's estimate by forecast day, hemispheres and ranges, before the fading
KINDS = ("blocked", "wave")
DAYS = range(1, 16)
EVERY = 12
FILL = 9  # days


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


def run(date: str, hh: str, g: Grid, land: Terrain, last: int = 24 * DAYS[-1]) -> pd.DataFrame:
    """The run's unscaled torques, Hadley, a row a step: blocked_<R> and wave_<R> for every range and band."""
    names = [*g.box, *BANDS]
    rows = []
    for step in range(0, last + 1, EVERY):
        f = fields(date, hh, step)
        cube = [np.stack([f[k, p][land.land] for p in LEVELS]) for k in ("u", "v", "t")]
        row = {"init": f"{date}{hh}", "step": step}
        for kind, tau in zip(KINDS, stress(*cube, f["sp", 0][land.land], *land.args)):
            z = np.zeros(g.h.shape)
            z[land.land] = tau
            row |= {f"{kind}_{n}": round(float(x), 4) for n, x in zip(names, land.sums(-z * land.area))}
        rows.append(row)
    return pd.DataFrame(rows)


def seasons(t: pd.DatetimeIndex) -> np.ndarray:
    """(time, 5): a constant and two harmonics of the year."""
    x = np.asarray(t.dayofyear) / 365.25 * 2 * np.pi
    return np.column_stack([np.ones(len(x)), np.cos(x), np.sin(x), np.cos(2 * x), np.sin(2 * x)])


def daily(steps: pd.DataFrame) -> pd.DataFrame:
    """One run's torques as forecast-day means (index: the day), the trapezoid of its 12-hourly values."""
    x = steps.set_index("step").drop(columns="init")
    ends = range(24, int(x.index[-1]) + 1, 24)
    return pd.DataFrame({h // 24: 0.25 * x.loc[h - 24] + 0.5 * x.loc[h - 12] + 0.25 * x.loc[h] for h in ends}).T


def estimate(days: pd.DataFrame, init: pd.Timestamp, fit: dict) -> pd.DataFrame:
    """The gravity-wave torque anomaly by forecast day, hemispheres and ranges, at the fitted strengths and before the fading."""
    mid = pd.DatetimeIndex([init + pd.Timedelta(hours=24 * d - 12) for d in days.index])
    x = seasons(mid)
    out = pd.DataFrame({"init": init, "day": days.index, "mid": mid, "NH": 0.0, "SH": 0.0})
    for b, f in fit["areas"].items():
        part = sum(
            k * (days[f"{kind}_{b}"].to_numpy() - x @ np.array(n))
            for kind, k, n in zip(KINDS, f["strength"], f["normal"])
        )
        if b in BANDS:
            out["NH" if b.endswith("n") else "SH"] += part
        else:
            out[b] = part
    return out


def faded(est: pd.DataFrame, fit: dict) -> dict:
    """What ERA5's anomaly is expected to be, given the estimate: {area: a value per row}, "G" the hemispheres' sum."""
    i = est["day"].to_numpy(int) - 1
    out = {
        h: est[h].to_numpy() * np.array(f["slope"])[i] + np.array(f["intercept"])[i]
        for h, f in fit["lead"].items()
        if "slope" in f
    }
    return {k: v.round(2).tolist() for k, v in (out | {"G": out["NH"] + out["SH"]}).items()}


def forecast(init: pd.Timestamp, g: Grid, land: Terrain, archive: Path, out: Path) -> None:
    fit = json.loads(FIT.read_text())
    old = pd.read_csv(archive, parse_dates=["init"]) if archive.exists() else pd.DataFrame(columns=["init", "day"])
    new = [estimate(daily(run(f"{init:%Y%m%d}", f"{init:%H}", g, land)), init, fit)]
    for t in pd.date_range(init - pd.Timedelta(days=FILL), init, freq="12h", inclusive="left"):
        if (old["init"] == t).any():
            continue
        try:
            new.append(estimate(daily(run(f"{t:%Y%m%d}", f"{t:%H}", g, land, 24)), t, fit))
        except Exception as ex:  # noqa: BLE001
            print(f"::warning::control {t:%Y%m%d%H}, first day: {type(ex).__name__}: {str(ex)[:200]}", flush=True)
    keep = [d.drop(columns="mid").round(3) for d in new]
    rows = pd.concat([old, *keep] if len(old) else keep).drop_duplicates(["init", "day"], keep="last")
    rows.sort_values(["init", "day"]).to_csv(archive, index=False)
    first = rows[(rows["day"] == 1) & (rows["init"] < init)]
    out.write_text(
        json.dumps(
            {
                "init": f"{init:%Y-%m-%dT%HZ}",
                "units": "Hadley (1e18 N m), anomaly against ERA5 1991-2020",
                **faded(new[0], fit),
                "s": {h: f["s"] for h, f in fit["lead"].items()},
                "first_days": {"init": [f"{t:%Y-%m-%dT%H:%M}" for t in first["init"]], **faded(first, fit)},
            }
        )
    )
    print(f"gravity-wave torque {init:%Y%m%d%H}: {faded(new[0], fit)['G']}; {len(new) - 1} first days added")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--date", help="YYYYMMDD")
    ap.add_argument("--time", default="00")
    ap.add_argument("--archive", type=Path, default=ARCHIVE)
    ap.add_argument("--runs", nargs="+", help="YYYYMMDDHH: past runs' unscaled torques instead")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    g = Grid()
    land = Terrain(_open(), g)
    if not a.runs:
        forecast(pd.Timestamp(f"{a.date}T{a.time}:00"), g, land, a.archive, a.out)
        return 0
    done = []
    for t in a.runs:
        try:
            done.append(run(t[:8], t[8:], g, land))
        except Exception as ex:  # noqa: BLE001
            print(f"::warning::control {t}: {type(ex).__name__}: {str(ex)[:200]}", flush=True)
            continue
        print(t, done[-1][["blocked_glob", "wave_glob"]].iloc[::6].round(1).to_numpy().tolist(), flush=True)
    if done:
        pd.concat(done).to_csv(a.out, index=False)
    return 0 if done else 1


if __name__ == "__main__":
    raise SystemExit(main())
