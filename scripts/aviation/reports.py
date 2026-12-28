#!/usr/bin/env python3
"""What aircraft report of turbulence, hour by hour, for the page that sets it against the forecast.

  * `pilot`: pilot reports with a word on turbulence, icing or low-level wind shear, those of none included. NOAA's
    Aviation Weather Center, within minutes.
  * `edr`: the turbulence airliners measure (eddy dissipation rate, m2/3 s-1). NOAA's public MADIS archive: open once 48
    hours old, so an hour is asked for only when all of it is.

THINNED. Every EDR of EDR_ALL or more is kept and, of the calmer ones, the strongest in each box of an hour. No aircraft,
flight or airline identifier is written: a position report gives its flight number where a pilot report gives the type of
aircraft, so its type is left empty.

Files: OUT/<layer>/<YYYYMMDDHH>.json, {made, rows}, a row starting [minutes from the hour, lat, lon, flight level], and
OUT/hours.json, {made, layers: {layer: [hours]}}. What is older than KEEP_H is deleted.

    python scripts/aviation/reports.py OUT [--madis 8] [--pilot 4]
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "turbulence"))
import edr_events as E
import pireps as P
import severe as V

OPEN_H = 48  # the archive's hold on airlines' data
KEEP_H = 96
EDR_ALL = 0.10
EDR_BOX = (1.0, 4000.0)  # degrees, ft
STUCK, STUCK_LEAST = 0.20, 5  # an aircraft whose usual reading in an hour is this high, of so many, has a bad sensor
NOW = dt.datetime.now(dt.UTC)
WORDS = ("tbInt1", "icgInt1")
FT = 3.28084
NUMBERS = dict(time="timeObs", lat="latitude", lon="longitude", alt="altitude", edr="maxEDR")


def hour_of(t):
    return f"{dt.datetime.fromtimestamp(t, dt.UTC):%Y%m%d%H}"


def start(tag):
    return dt.datetime.strptime(tag, "%Y%m%d%H").replace(tzinfo=dt.UTC)


def pilot(got):
    """{hour: rows} of NOAA's reports: [min, lat, lon, FL, base, top, turbulence, icing, wind shear, type of aircraft,
    a mountain wave named]."""
    out = defaultdict(dict)
    for x in got:
        words = [x.get(k) or "" for k in WORDS]
        shear = int("LLWS" in (x.get("tbType1"), x.get("tbType2")) or "LLWS" in (x.get("rawOb") or ""))
        if not (any(words) or shear) or x.get("lat") is None or x.get("lon") is None:
            continue
        level = x.get("fltLvl")
        ends = [x.get(k) for k in ("tbBas1", "tbTop1")]
        level = level if level else next((e for e in ends if e), None)
        kind = "" if x["pirepType"] == "AIREP" else (x.get("acType") or "")[:4]
        tag = hour_of(x["obsTime"])
        named = int(bool(V.WAVE.search((x.get("rawOb") or "").upper())))
        row = [
            int(x["obsTime"] % 3600 // 60),
            round(x["lat"], 2),
            round(x["lon"], 2),
            level,
            *ends,
            *words,
            shear,
            kind,
            named,
        ]
        out[tag][json.dumps(row)] = row  # a report sent twice counts once
    return {tag: sorted(rows.values(), key=lambda r: r[0]) for tag, rows in out.items()}


def first_of(order, key):
    """The first row of each box, in the order given."""
    return order[np.sort(np.unique(key[order], axis=0, return_index=True)[1])]


def boxes(lat, lon, ft, box):
    return np.column_stack([np.floor(lat / box[0]), np.floor(lon / box[0]), np.floor(ft / box[1])]).astype(int)


def listed(tag, a, index, *columns):
    t0 = start(tag).timestamp()
    rows = [
        [round((a["time"][i] - t0) / 60), round(float(a["lat"][i]), 2), round(float(a["lon"][i]), 2),
         round(float(a["ft"][i]) / 100), *(c(i) for c in columns)]
        for i in index
    ]  # fmt: skip
    return sorted(rows, key=lambda r: r[0])


def edr_rows(tag, a):
    """[min, lat, lon, FL, EDR]: all from EDR_ALL up, and the strongest of each box below it."""
    ok = (a["edr"] >= 0) & (a["edr"] < 1.5)
    for p in np.unique(a["plane"][ok]):
        mine = ok & (a["plane"] == p)
        if p and mine.sum() >= STUCK_LEAST and np.median(a["edr"][mine]) >= STUCK:
            ok &= ~mine
    i = np.flatnonzero(ok)
    strong = i[a["edr"][i] >= EDR_ALL - 1e-4]
    calm = i[a["edr"][i] < EDR_ALL - 1e-4]
    key = boxes(a["lat"], a["lon"], a["ft"], EDR_BOX)
    taken = {tuple(k) for k in key[strong]}
    calm = first_of(calm[np.argsort(-a["edr"][calm])], key)
    calm = [k for k in calm if tuple(key[k]) not in taken]
    return listed(tag, a, [*strong, *calm], lambda n: round(float(a["edr"][n]), 2))


def madis(body):
    """An hour's reports that pass MADIS's own checks of place and height."""
    from netCDF4 import Dataset, chartostring

    with Dataset("acars", memory=body) as d:
        a = {k: np.ma.filled(d[v][:].astype(float), np.nan) for k, v in NUMBERS.items()}

        def failed(name):
            return np.isin(np.ma.filled(d[name][:], b" ").astype("U1"), ["X", "Q"])

        ok = ~(failed("latitudeDD") | failed("longitudeDD") | failed("altitudeDD"))
        a["plane"] = np.char.strip(chartostring(d["en_tailNumber"][:]).astype("U12"))
    ok &= (np.abs(a["lat"]) <= 90) & (np.abs(a["lon"]) <= 180) & (a["alt"] > -500) & (a["alt"] < 16000)
    a["ft"] = a["alt"] * FT
    return {k: v[ok] for k, v in a.items()}


def due(have, now, most):
    """The archive's hours that are open and not held yet, newest first."""
    last = now.replace(minute=0, second=0, microsecond=0) - dt.timedelta(hours=OPEN_H + 1)
    hours = [last - dt.timedelta(hours=k) for k in range(KEEP_H - OPEN_H - 1)]
    return [h for h in hours if f"{h:%Y%m%d%H}" not in have][:most]


def save(out, layer, tag, rows):
    """An hour's file with the rows not yet in it; none is taken out, as an answer may hold only part of the hour. Left as
    it is when nothing is new: `made` tells expected.py what to look at again."""
    f = out / layer / f"{tag}.json"
    held = json.loads(f.read_text())["rows"] if f.exists() else []
    known = {json.dumps(r) for r in held}
    new = [r for r in rows if json.dumps(r) not in known]
    if f.exists() and not new:
        return
    rows = sorted(held + new, key=lambda r: r[0])
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(dict(made=f"{NOW:%Y-%m-%dT%H:%MZ}", rows=rows), separators=(",", ":")))


def expire(out, layer, first):
    """The hours held of a layer, those before `first` deleted."""
    held = sorted((out / layer).glob("*.*"))
    for f in held:
        if f.stem < first:
            f.unlink()
    return sorted({f.stem for f in held if f.stem >= first})


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    ap.add_argument("--madis", type=int, default=8, help="the archive's hours a run")
    ap.add_argument("--pilot", type=int, default=4, help="hours of pilot reports asked for again")
    a = ap.parse_args()
    now, out = NOW, a.out

    end = now.replace(minute=0, second=0, microsecond=0) + dt.timedelta(hours=1)
    read = lost = 0
    for k in range(0, a.pilot, 2):  # two hours at a time, so that one the server does not answer costs only itself
        until, span = end - dt.timedelta(hours=k), min(2, a.pilot - k)
        try:
            got = P.window(until, span)
        except (OSError, SystemExit) as err:
            lost += 1
            print(f"::warning::aviation reports, pilots to {until:%d %H} UTC: {err}", flush=True)
            continue
        read += len(got)
        for tag, rows in pilot(got).items():
            if tag >= f"{until - dt.timedelta(hours=span):%Y%m%d%H}":
                save(out, "pilot", tag, rows)
    print(f"pilot reports: {read} read, {lost} windows lost", flush=True)
    have = {f.stem for f in (out / "edr").glob("*.json")}
    with ThreadPoolExecutor(2) as pool:
        for at, body in pool.map(E.fetch, due(have, now, a.madis)):
            tag = f"{at:%Y%m%d%H}"
            if isinstance(body, str):
                print(f"  {tag}: {body}")
                continue
            save(out, "edr", tag, edr_rows(tag, madis(body)))

    first = f"{now - dt.timedelta(hours=KEEP_H):%Y%m%d%H}"
    layers = {n: expire(out, n, first) for n in ("pilot", "edr")}
    index = dict(made=f"{now:%Y-%m-%dT%H:%MZ}", layers=layers)
    (out / "hours.json").write_text(json.dumps(index, separators=(",", ":")))
    print({n: len(h) for n, h in layers.items()})
    return int(not read)


if __name__ == "__main__":
    raise SystemExit(main())
