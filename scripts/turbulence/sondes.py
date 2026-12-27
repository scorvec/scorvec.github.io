#!/usr/bin/env python3
"""The radiosondes of the West in the winters of the turbulence cases, from NOAA's archive IGRA 2, and the one upwind of a place.

Each launch keeps its levels: height, pressure, temperature, the two winds and the seconds since release. Heights the
archive leaves out are read off the pressure between those it gives.

    python scripts/turbulence/sondes.py --out sondes
"""

from __future__ import annotations

import argparse
import datetime as dt
import io
import time
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

# robots.txt closes /data*, not /pub
IGRA = "https://www.ncei.noaa.gov/pub/data/igra/"
WEST = (28, 53, -128, -99)
SINCE, UNTIL, MONTHS = "2024-11", "2026-05", (11, 12, 1, 2, 3, 4)
COLUMNS = ("z", "p", "t", "u", "v", "s")
TOP, LEAST = 14000.0, 25  # a launch must reach this height (m) with so many temperatures and winds
HOURS, KM, ASIDE = 6.0, (30, 400), 200  # how far off in time, upwind, and to the side of the wind
LATE = 40.0  # km that an hour's difference counts as


def get(path):
    for k in range(4):
        try:
            with urllib.request.urlopen(urllib.request.Request(IGRA + path, headers={"User-Agent": "weather-research"}), timeout=180) as r:  # fmt: skip
                return r.read()
        except OSError:
            if k == 3:
                raise
            time.sleep(20 * (k + 1))


def stations(text):
    """[(id, lat, lon)] of the stations of the West still flying."""
    out = []
    for line in text.splitlines():
        if line[:2] not in ("US", "CA"):
            continue
        lat, lon = float(line[12:20]), float(line[21:30])
        here = WEST[0] <= lat <= WEST[1] and WEST[2] <= lon <= WEST[3]
        if here and int(line[77:81]) >= int(SINCE[:4]):
            out.append((line[:11], lat, lon))
    return out


def number(text, scale=1.0):
    v = int(text)
    return v * scale if v > -8000 else np.nan


def level(line):
    """One level -> COLUMNS, NaN where the archive has none."""
    e, d, w = int(line[3:8]), number(line[40:45]), number(line[46:51], 0.1)
    a = np.radians(d)
    return (
        number(line[16:21]),
        number(line[9:15]),
        number(line[22:27], 0.1) + 273.15,
        -w * np.sin(a),
        -w * np.cos(a),
        60 * (e // 100) + e % 100 if e >= 0 else np.nan,
    )


def filled(a):
    """A launch's levels in order of height, the heights left out read off the pressure; None if it is too thin."""
    z, p = a[:, 0], a[:, 1]
    both = np.isfinite(z) & np.isfinite(p)
    if both.sum() < 5:
        return None
    order = np.argsort(-p[both])
    known = -np.log(p[both][order]), z[both][order]
    lost = np.isnan(z) & np.isfinite(p) & (-np.log(p) >= known[0][0]) & (-np.log(p) <= known[0][-1])
    z[lost] = np.interp(-np.log(p[lost]), *known)
    back = np.isnan(p) & np.isfinite(z) & (z >= known[1][0]) & (z <= known[1][-1])
    p[back] = np.exp(-np.interp(z[back], known[1], known[0]))
    a = a[np.isfinite(z)]
    a = a[np.unique(a[:, 0], return_index=True)[1]]
    for k in (2, 3):
        m = np.isfinite(a[:, k])
        if m.sum() < LEAST or a[m, 0][-1] < TOP:
            return None
    return a


def launches(lines):
    """[(time, levels)] of the launches in the winters asked for."""
    out, keep, rows, at = [], False, [], None

    def done():
        if keep and rows and (a := filled(np.array(rows, float))) is not None:
            out.append((at, a))

    for line in lines:
        if line[0] == "#":
            done()
            rows, month, hour = [], line[13:17] + "-" + line[18:20], int(line[24:26])
            keep = SINCE <= month < UNTIL and int(month[5:]) in MONTHS and hour < 24
            if keep:
                day = dt.datetime(int(month[:4]), int(month[5:]), int(line[21:23]), tzinfo=dt.UTC).timestamp()
                freed = int(line[27:31])
                at = day + 3600 * hour
                if freed < 2400:  # released up to an hour or so before the hour it is filed under
                    s = 3600 * (freed // 100) + 60 * (freed % 100 if freed % 100 < 60 else 0)
                    at = day + s - (86400 if s - 3600 * hour > 43200 else 0)
        elif keep:
            rows.append(level(line))
    done()
    return out


def collect(out):
    got, place = [], []
    for name, lat, lon in stations(get("igra2-station-list.txt").decode("latin1")):
        with zipfile.ZipFile(io.BytesIO(get(f"data/data-por/{name}-data.txt.zip"))) as z:
            text = io.TextIOWrapper(z.open(z.namelist()[0]), "latin1")
            here = launches(text)
        print(f"  {name}: {len(here)} launches", flush=True)
        got += here
        place += [(name, lat, lon)] * len(here)
    np.savez_compressed(
        out / "sondes.npz",
        station=np.array([p[0] for p in place]),
        place=np.array([p[1:] for p in place]),
        time=np.array([t for t, _ in got]),
        start=np.cumsum([0] + [len(a) for _, a in got]),
        levels=np.concatenate([a for _, a in got]).astype(np.float32),
        columns=np.array(COLUMNS),
    )
    print(f"{len(got)} launches of {len(set(place))} stations")


class Upwind:
    """The launches, to be asked for the one that best stands for the air coming to a place."""

    def __init__(self, path):
        with np.load(path) as f:
            self.station, self.place, self.time, self.start, self.levels = (f[k] for k in ("station", "place", "time", "start", "levels"))  # fmt: skip

    def nearest(self, valid, lat, lon, way):
        """(levels, station, km upwind, km aside, hours off) for a wind along `way` (east, north); None without one."""
        off = (self.time - valid) / 3600
        east = (lon - self.place[:, 1]) * 111.2 * np.cos(np.radians(lat))
        north = (lat - self.place[:, 0]) * 111.2
        up, aside = east * way[0] + north * way[1], np.abs(east * way[1] - north * way[0])
        ok = (np.abs(off) <= HOURS) & (up >= KM[0]) & (up <= KM[1]) & (aside <= ASIDE)
        if not ok.any():
            return None
        i = np.flatnonzero(ok)[np.argmin((np.hypot(up, aside) + LATE * np.abs(off))[ok])]
        a = self.levels[self.start[i] : self.start[i + 1]].astype(float)
        return a, str(self.station[i]), float(up[i]), float(aside[i]), float(off[i])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=Path("sondes"))
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    collect(a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
