#!/usr/bin/env python3
"""Radiosonde temperatures at the tropical tropopause and just above it, station by station and launch by launch: the
observed record a study of the stratosphere's reach into the tropics is checked against.

    python sonde_tropics.py --out sonde_tropics.npz [--stations 3]

  stations  every IGRA station within LAT_MAX of the equator that reports from FIRST or earlier to LAST or later, with at
            least MIN_OBS soundings (igra2-station-list.txt)
  record    each station's period-of-record file, read one at a time; from every sounding the temperature at the
            mandatory levels of LEVELS, as reported (no interpolation between levels), where its quality flag is not a
            failure
  output    t[station, hour, level, day] in tenths of a kelvin (int16, MISSING where none): hour 0 = launches within
            3 h of 00 UTC, 1 = within 3 h of 12 UTC, kept apart because the two differ by the daily cycle and by the
            sonde's solar heating; day 0 = 1 January of FIRST. With it: id, name, lat, lon, levels.

Source: NOAA NCEI Integrated Global Radiosonde Archive, version 2 (public domain). Sequential requests, one station at
a time.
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

IGRA = "https://www.ncei.noaa.gov/pub/data/igra/"
UA = "scorvec.com stratosphere study (+https://scorvec.com)"
LAT_MAX, FIRST, LAST, MIN_OBS = 15.0, 1979, 2025, 12000
LEVELS = (200, 150, 100, 70, 50, 30)  # hPa
MISSING = -32768
DAY0 = dt.date(FIRST, 1, 1)


def get(url: str, tries: int = 4) -> bytes:
    for attempt in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": UA}), timeout=300) as r:
                return r.read()
        except OSError:
            if attempt == tries - 1:
                raise
            time.sleep(20 * (attempt + 1))
    raise RuntimeError(url)


def stations() -> list:
    """(id, name, lat, lon) of the stations kept, from the archive's fixed-width list."""
    out = []
    for ln in get(IGRA + "igra2-station-list.txt").decode().splitlines():
        try:
            lat, lon, first, last, n = (
                float(ln[12:20]), float(ln[21:30]), int(ln[72:76]), int(ln[77:81]), int(ln[82:88])
            )  # fmt: skip
        except ValueError:  # a short line, or a station without a position
            continue
        if abs(lat) <= LAT_MAX and first <= FIRST and last >= LAST and n >= MIN_OBS:
            out.append((ln[:11], ln[41:71].strip(), lat, lon))
    return out


def record(gid: str, ndays: int) -> np.ndarray:
    """One station's t[hour, level, day], tenths of a kelvin."""
    raw = get(IGRA + f"data/data-por/{gid}-data.txt.zip")
    z = zipfile.ZipFile(io.BytesIO(raw))
    t = np.full((2, len(LEVELS), ndays), MISSING, np.int16)
    want = {lev * 100: k for k, lev in enumerate(LEVELS)}
    day = hour = None
    with z.open(z.namelist()[0]) as f:
        for b in f:
            if b[:1] == b"#":
                day = hour = None
                try:
                    d, h = dt.date(int(b[13:17]), int(b[18:20]), int(b[21:23])), int(b[24:26])
                except ValueError:
                    continue
                slot = 0 if (h <= 3 or h >= 21) and h != 99 else 1 if 9 <= h <= 15 else None
                if slot is None or d.year < FIRST:
                    continue
                if h >= 21:  # a launch before midnight is the next day's 00 UTC sounding
                    d += dt.timedelta(days=1)
                i = (d - DAY0).days
                if 0 <= i < ndays:
                    day, hour = i, slot
                continue
            if day is None or b[:1] != b"1":  # level type 1: a standard pressure level
                continue
            try:
                k = want.get(int(b[9:15]))
                v = int(b[22:27])
            except ValueError:
                continue
            if k is not None and v > -8000:
                t[hour, k, day] = v + 2732  # tenths of a degree Celsius -> tenths of a kelvin
    return t


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--stations", type=int, default=0, help="only the first N stations (a trial)")
    a = ap.parse_args()
    ndays = (dt.date.today() - DAY0).days + 1
    sts = stations()
    if a.stations:
        sts = sts[: a.stations]
    print(
        f"{len(sts)} stations within {LAT_MAX:g} deg of the equator, {FIRST} or earlier to {LAST} or later", flush=True
    )
    kept, t = [], []
    for gid, name, lat, lon in sts:
        t0 = time.time()
        try:
            x = record(gid, ndays)
        except Exception as e:  # noqa: BLE001  a station whose file cannot be read is left out, the rest stand
            print(f"::warning::{gid} {name}: {e!r}", flush=True)
            continue
        have = (x[:, LEVELS.index(100)] != MISSING).sum()
        print(
            f"  {gid} {name:30s} {lat:+6.2f} {lon:+7.2f}  {have} soundings at 100 hPa ({time.time() - t0:.0f} s)",
            flush=True,
        )
        kept.append((gid, name, lat, lon))
        t.append(x)
    np.savez_compressed(
        Path(a.out),
        t=np.stack(t),
        id=np.array([k[0] for k in kept]),
        name=np.array([k[1] for k in kept]),
        lat=np.array([k[2] for k in kept]),
        lon=np.array([k[3] for k in kept]),
        levels=np.array(LEVELS),
        day0=np.array(DAY0.isoformat()),
    )
    print(f"{len(kept)} stations -> {a.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
