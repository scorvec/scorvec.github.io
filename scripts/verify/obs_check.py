#!/usr/bin/env python3
"""Whether the observations of a forecast's days are all in, for the runs the verification database files for good: a
source that stops or runs late (IGRA's radiosondes in November 2026, the Stage IV archive in December) leaves a run
with a tenth of its pairs, and nothing else would say so.

``short`` counts, at 00Z of each day, the soundings with a 500 hPa height and the stations with a 2 m temperature that
passed quality control, and looks for each day's Stage IV analysis. ``waits`` holds a run back while any of its days is
short, until it is GIVE_UP days old: then it is filed with what there is, before ECCC's HPFX deletes its GEPS and GDPS.

    python scripts/verify/obs_check.py --db obs.duckdb     # the nightly's last step: fails when a source is short
"""

from __future__ import annotations

import argparse
import sys

import pandas as pd

# About three quarters of an ordinary 00Z hour in 2026 (540 soundings, 6,500 stations); the days a source was missing
# had under 90 and 700.
FLOORS = {("RAOB", "z500"): (400, "soundings"), ("GHCNH", "t2m"): (4500, "stations")}
GIVE_UP = 40  # days after its start a run is filed whatever is missing
SETTLED = (8, 18)  # days old: every source has a day's observations by then
ALARM = 3  # settled days a source may be short of before the nightly fails


def short(store, first: pd.Timestamp, last: pd.Timestamp) -> dict[str, list[pd.Timestamp]]:
    """The days from ``first`` to ``last`` that each source is short of, the sources that have them all left out."""
    days = pd.date_range(first.normalize(), last.normalize(), freq="1D")
    out = {}
    for (network, variable), (floor, name) in FLOORS.items():
        n = store.fetch_obs([variable], days[0], days[-1], networks=[network], times=days).groupby("valid_time").size()
        n = n.reindex(days, fill_value=0)
        out[name] = list(n.index[n < floor])
    have = {t.normalize() for t in store.grid_times("stageiv", 24, days[0], days[-1] + pd.Timedelta("1D"))}
    out["Stage IV rain"] = [d for d in days[1:] if d not in have]
    return {k: v for k, v in out.items() if v}


def said(missing: dict[str, list[pd.Timestamp]]) -> str:
    return "; ".join(f"{k} on {', '.join(f'{d:%-d %b}' for d in v)}" for k, v in missing.items())


def waits(store, init: str, days: int) -> bool:
    """Whether the run ``init`` (YYYYMMDDHH), ``days`` long, should wait for observations its days are short of."""
    start = pd.to_datetime(init, format="%Y%m%d%H")
    if not (missing := short(store, start, start + pd.Timedelta(days=days))):
        return False
    late = pd.Timestamp.now(tz="UTC").tz_localize(None) - start >= pd.Timedelta(days=GIVE_UP)
    print(f"::warning::{init}: {'filed' if late else 'waits,'} short of {said(missing)}", flush=True)
    return not late


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--db", required=True, help="mverify observation database")
    a = ap.parse_args()

    from mverify.db.store import ObsStore

    today = pd.Timestamp.now(tz="UTC").tz_localize(None).normalize()
    with ObsStore.open(a.db, read_only=True) as store:
        missing = short(store, today - pd.Timedelta(days=SETTLED[1]), today - pd.Timedelta(days=SETTLED[0]))
    if missing:
        print(f"::warning::observations short of {said(missing)}")
    if any(len(v) >= ALARM for v in missing.values()):
        print("::error::a source of observations is failing: runs wait for it (scripts/verify/obs_check.py)")
        sys.exit(1)
    print("observations complete" if not missing else "within bounds")


if __name__ == "__main__":
    main()
