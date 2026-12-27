#!/usr/bin/env python3
"""Do aircraft keep out of the air a forecast calls rough? Traffic and the forecast in every box over the US, empty ones too.

A forecast of severe turbulence that no one flies through is never confirmed, so the reports alone make it look wrong. The
traffic shows whether fewer aircraft than usual went there, and how those that did fared: a sensor's smooth reading speaks
against the forecast, the silence of an aircraft without one much less.

BOXES. BOX degrees over the US, the layers between the GFS's levels from 500 hPa up (as in cases.py), and the 3 h
about each forecast hour.

    traffic   the aircraft in each box: every one that sent a position to NOAA's public MADIS archive, counted once a box.
              Four counts: all, those that sent an EDR, and those whose largest was at least each of ROUGH. Aircraft with
              a faulty sensor (edr_events.py) count as sending none. Nothing that names an aircraft is kept.
    air       the forecast there: the largest of each index (indices.py) in the box, the mean wind, and how far off the
              nearest lightning was. For the hours cases.py draws, each with its weight.

    python scripts/turbulence/avoidance.py traffic 202512 --edr edr/events.npz --out avoidance
    python scripts/turbulence/avoidance.py air --part 0 8 --severe severe --edr edr/events.npz --out avoidance
"""

from __future__ import annotations

import argparse
import calendar
import datetime as dt
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from functools import partial
from pathlib import Path

import cases as C
import indices as X
import numpy as np
from edr_events import fetch
from gdps_turb import pressure

BOX = 2.5
LATS, LONS = np.arange(25.0, 50.0, BOX), np.arange(-125.0, -65.0, BOX)  # southern and western edges
LEVELS = np.array(C.LEVELS["gfs"][C.FIRST :])  # hPa, the layers' edges
ROUGH = (0.22, 0.45)
SHAPE = (LEVELS.size - 1, LATS.size, LONS.size)


def cells(lat, lon, alt):
    """The box of each position as one number, -1 outside them all."""
    k = np.searchsorted(-100.0 * LEVELS, -pressure(alt), side="right") - 1
    j, i = np.floor((lat - LATS[0]) / BOX), np.floor((lon - LONS[0]) / BOX)
    ok = (k >= 0) & (k < SHAPE[0]) & (j >= 0) & (j < SHAPE[1]) & (i >= 0) & (i < SHAPE[2])
    out = np.full(np.shape(lat), -1, np.int64)
    out[ok] = np.ravel_multi_index((k[ok], j[ok].astype(int), i[ok].astype(int)), SHAPE)
    return out


def merged(rows):
    """Each aircraft once an hour and box, with the roughest it met there."""
    rows = rows[:, np.lexsort((rows[3], rows[2], rows[1], rows[0]))]
    last = np.ones(rows.shape[1], bool)
    last[:-1] = (rows[:3, 1:] != rows[:3, :-1]).any(axis=0)
    return rows[:, last]


def positions(body, faulty=()):
    """(forecast hour's number, box, the archive's code as a number, 0 without an EDR or 1 + the ROUGH it reached)."""
    from netCDF4 import Dataset, chartostring

    with Dataset("acars", memory=body) as d:
        at, lat, lon, alt, edr = (np.ma.filled(d[n][:].astype(float), np.nan) for n in ("timeObs", "latitude", "longitude", "altitude", "maxEDR"))  # fmt: skip
        plane = np.char.strip(chartostring(d["en_tailNumber"][:]).astype("U12"))
    ok = np.isfinite(at + lat + lon + alt) & (alt > 0) & (alt < 2e4)
    at, lat, lon, alt, edr, plane = (a[ok] for a in (at, lat, lon, alt, edr, plane))
    halves = np.char.encode(plane, "ascii", "replace").astype("S16").view("<u8").reshape(-1, 2)
    code = halves[:, 0] * np.uint64(0x9E3779B97F4A7C15) ^ halves[:, 1]
    met = np.where((edr >= 0) & (edr < 1.5) & ~np.isin(plane, faulty), 1 + sum(edr >= e - 1e-4 for e in ROUGH), 0)
    box = cells(lat, lon, alt)
    rows = np.stack([np.round(at / C.STEP).astype(np.uint64), box.astype(np.uint64), code, met.astype(np.uint64)])
    return merged(rows[:, box >= 0])


def traffic(name, faulty, out):
    """One month of files -> traffic-name.npz: the aircraft by forecast hour and box, and the hours missing."""
    first = dt.datetime(int(name[:4]), int(name[4:]), 1)
    hours = [first + dt.timedelta(hours=h) for h in range(24 * calendar.monthrange(first.year, first.month)[1])]
    count, held, missing = {}, np.empty((4, 0), np.uint64), []
    size = int(np.prod(SHAPE))

    def add(rows):
        for t in np.unique(rows[0]):
            box, met = rows[1:4:2, rows[0] == t].astype(int)
            got = [np.bincount(box[met >= k], minlength=size) for k in range(2 + len(ROUGH))]
            count[int(t)] = np.stack(got).reshape(-1, *SHAPE).astype(np.uint16)

    with ThreadPoolExecutor(2) as ex:
        for k in range(0, len(hours), 24):
            got = [held]
            for at, body in ex.map(fetch, hours[k : k + 24]):
                if isinstance(body, str):
                    missing.append(int(at.replace(tzinfo=dt.UTC).timestamp()))
                else:
                    got.append(positions(body, faulty))
            rows = merged(np.concatenate(got, axis=1))
            last = rows[0] >= rows[0].max() if rows.size else np.zeros(0, bool)
            add(rows[:, ~last])
            held = rows[:, last]  # the hour that runs on into the next day
            print(f"  to {hours[k]:%d %b}: {len(count)} hours, {len(missing)} files missing", flush=True)
    add(held)
    at = np.array(sorted(count))
    np.savez_compressed(out / f"traffic-{name}.npz", hour=at * C.STEP, count=np.stack([count[t] for t in at]), missing=np.array(missing, np.int64))  # fmt: skip


def boxed(a, lat, lon, how):
    """`how` of (layer, lat, lon) over the cells whose middle is in each box."""
    j = [np.flatnonzero((lat >= q - 1e-6) & (lat < q + BOX - 1e-6)) for q in LATS]
    i = [np.flatnonzero((lon >= q % 360 - 1e-6) & (lon < q % 360 + BOX - 1e-6)) for q in LONS]
    return np.stack([[how(a[..., q[0] : q[-1] + 1, r[0] : r[-1] + 1], axis=(-2, -1)) for r in i] for q in j]).transpose(2, 0, 1)  # fmt: skip


def air(ahead, job):
    """An hour's forecast by box -> (hour, weight, {index: largest}, mean wind, km to the nearest lightning)."""
    valid, weight = job
    try:
        with ThreadPoolExecutor(12) as pool:
            f, lat, lon, _ = C.fields("gfs", valid, pool, ahead)
            got, full = C.flashes(valid, pool)
    except (RuntimeError, AssertionError, OSError) as err:
        print(f"  {valid}: {err}", flush=True)
        return None
    index = X.indices(f, 100.0 * np.array(C.LEVELS["gfs"]), lat, lon, dict(u=f["u0"], v=f["v0"]))
    top = np.stack([boxed(index[n][C.FIRST :], lat, lon, np.max) for n in C.NAMES]).astype(np.float32)
    wind = [boxed(0.5 * (f[n][C.FIRST : -1] + f[n][C.FIRST + 1 :]), lat, lon, np.mean) for n in "uv"]
    middle = [dict(lat=a + BOX / 2, lon=o + BOX / 2, time=valid) for a in LATS for o in LONS]
    far = np.array(C.lightning(middle, got, full)).reshape(SHAPE[1:])
    return valid, weight, top, np.stack(wind).astype(np.float32), far


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=("traffic", "air"))
    ap.add_argument("month", nargs="?", help="YYYYMM")
    ap.add_argument("--ahead", type=int, default=C.AHEAD)
    ap.add_argument("--part", type=int, nargs=2, default=(0, 1), metavar=("I", "N"))
    ap.add_argument("--most", type=int, help="stop after so many hours (a trial)")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--severe", type=Path, default=Path("severe"))
    ap.add_argument("--edr", type=Path, nargs="+", default=[Path("edr/events.npz")])
    ap.add_argument("--out", type=Path, default=Path("avoidance"))
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    if a.what == "traffic":
        traffic(a.month, np.load(a.edr[0])["faulty"], a.out)
        return 0
    want, t0 = C.hours(*C.load(a.severe, a.edr)), time.time()
    mine = sorted(want.items())[a.part[0] :: a.part[1]][: a.most]
    with ProcessPoolExecutor(a.workers) as ex:
        got = [g for g in ex.map(partial(air, a.ahead), mine) if g]
    print(f"{len(got)} of {len(mine)} hours read, {time.time() - t0:.0f} s")
    if len(got) <= 0.8 * len(mine):
        return 1
    names = ("hour", "weight", "top", "wind", "lightning_km")
    np.savez_compressed(a.out / f"air-{a.part[0]:02d}.npz", index=np.array(C.NAMES), **{n: np.stack([g[q] for g in got]) for q, n in enumerate(names)})  # fmt: skip
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
