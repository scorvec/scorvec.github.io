#!/usr/bin/env python3
"""What the world's radiosondes measured at 00Z, for the error by height and lead of verification.html
(upper_profile.py --truth raob). Files of the verification database (verifydb.sh), beside the upper-air fields:

  raob-upa_<day>.npz   every IGRA2 ascent of 00Z of the day at LEVELS: height (z, m), temperature (t, K) and wind (u, v,
                       m/s), each (ascent, level), and where the balloon was at each level (lat, lon), NaN where the
                       ascent has no value or the value failed mverify's range and hydrostatic checks

The ascents come from IGRA2's files of the current year, one a station, reduced to the levels by mverify. A day is
archived once it is SETTLED days old and at least MIN_ASCENTS stations have reached 500 hPa; the files are read only when
DUE days are waiting, or the oldest of them has waited that long.

    balloons.py archive --first YYYYMMDD --last YYYYMMDD --have have.txt --archive-out db-new
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

LEVELS = (925, 850, 700, 500, 300, 250, 200, 100, 70, 50, 30, 20, 10)  # hPa: the fields' levels a balloon reaches
SETTLED = 4  # days for the late reports to reach IGRA2
DUE = 7  # days waiting that are worth reading every station's file for
MIN_ASCENTS = 400  # 00Z ascents to 500 hPa of a day that has arrived: some 550 do
VARS = ("z", "t", "u", "v")


def day_file(day: pd.Timestamp) -> str:
    return f"raob-upa_{day:%Y%m%d}.npz"


def ascent(prof: pd.DataFrame, hour: pd.Timestamp, lat: float, lon: float) -> np.ndarray | None:
    """(variable or position, level) of one ascent: VARS, then the balloon's latitude and longitude."""
    from mverify import variables as V
    from mverify.db import qc
    from mverify.ingest.soundings import mandatory_levels

    # every level mverify knows, so that a height is checked against the nearest ones on either side
    got = mandatory_levels(prof, hour, lat, lon, levels=V.LEVELS + V.STRATOSPHERE_LEVELS)
    got = got[got["value"].notna()].reset_index()
    if got.empty:
        return None
    got = qc.run_sounding_levels(got.assign(station_id="", valid_time=hour, qc=0))
    got = got[got["qc"] == 0].set_index("variable")
    out = np.full((len(VARS) + 2, len(LEVELS)), np.nan)
    for j, p in enumerate(LEVELS):
        for i, v in enumerate(VARS):
            name = V.upper_name(v, p)
            if name in got.index:
                row = got.loc[name]
                out[i, j] = row["value"] + (273.15 if v == "t" else 0.0)
                out[-2:, j] = (row["lat"], row["lon"]) if np.isfinite(row["lat"]) else (lat, lon)
    return out if np.isfinite(out[: len(VARS)]).any() else None


def pack(rows: list[np.ndarray]) -> dict[str, np.ndarray]:
    x = np.stack(rows).astype(np.float32)
    return {"levels": np.array(LEVELS), **{k: x[:, i].round(3) for i, k in enumerate((*VARS, "lat", "lon"))}}


def waiting(first: str, last: str, have: set[str], now: pd.Timestamp) -> list[pd.Timestamp]:
    """The settled days of the range that the database lacks, or none while they are too few and too new to be due."""
    stop = min(pd.Timestamp(last), now.normalize() - pd.Timedelta(days=SETTLED))
    todo = [d for d in pd.date_range(pd.Timestamp(first), stop, freq="D") if day_file(d) not in have]
    return todo if len(todo) >= DUE or (todo and (stop - todo[0]).days >= DUE) else []


def archive(a) -> None:
    from mverify.ingest import igra

    have = set(a.have.read_text().split()) if a.have else set()
    todo = waiting(a.first, a.last, have, pd.Timestamp.now(tz="UTC").tz_localize(None))
    if not todo:
        print("no days due")
        return
    print(f"{len(todo)} days: {todo[0]:%Y-%m-%d} to {todo[-1]:%Y-%m-%d}", flush=True)
    known = igra.station_list(a.cache).set_index("id")
    files = {s: n for s, (n, _) in igra.listing("y2d").items() if s in known.index}

    def station(item) -> list | None:
        sid, name = item
        try:
            found = igra.parse(igra._read("y2d", name), todo[0], todo[-1])
        except (OSError, ValueError) as e:  # a file cut off or refused: this station is left out
            print(f"  {name}: {e}", flush=True)
            return None
        lat, lon = known.at[sid, "lat"], known.at[sid, "lon"]
        return [(h, x) for h, _, _, p in found if h.hour == 0 and (x := ascent(p, h, lat, lon)) is not None]

    by_day, lost = {d: [] for d in todo}, 0
    with ThreadPoolExecutor(8) as pool:
        for got in pool.map(station, sorted(files.items())):
            lost += got is None
            for h, x in got or []:
                if h in by_day:
                    by_day[h].append(x)
    if lost > len(files) / 20:
        raise SystemExit(f"{lost} of {len(files)} station files could not be read; nothing archived")
    a.archive_out.mkdir(parents=True, exist_ok=True)
    k = LEVELS.index(500)
    for d, rows in by_day.items():
        deep = sum(np.isfinite(x[1, k]) for x in rows)
        if deep < MIN_ASCENTS:
            print(f"::warning::radiosondes {d:%Y-%m-%d}: {deep} ascents to 500 hPa, for the next pass", flush=True)
            continue
        np.savez_compressed(a.archive_out / day_file(d), **pack(rows))
        top = sum(np.isfinite(x[1, LEVELS.index(10)]) for x in rows)
        print(f"{d:%Y-%m-%d}: {len(rows)} ascents, {deep} to 500 hPa, {top} to 10 hPa", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    s = ap.add_subparsers(dest="cmd", required=True).add_parser("archive", help="the days due")
    s.add_argument("--first", required=True, help="YYYYMMDD")
    s.add_argument("--last", required=True, help="YYYYMMDD")
    s.add_argument("--have", type=Path, help="names of the files the database holds, one per line")
    s.add_argument("--cache", type=Path, default=Path("igra-cache"), help="where the station list is kept")
    s.add_argument("--archive-out", type=Path, default=Path("db-new"), help="where the files to add are written")
    archive(ap.parse_args())


if __name__ == "__main__":
    main()
