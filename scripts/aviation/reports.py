#!/usr/bin/env python3
"""What aircraft report, hour by hour, for the aviation reports map.

  * `pilot`: pilot reports with a word on turbulence, icing or low-level wind shear, those of none included. NOAA's
    Aviation Weather Center, within minutes.
  * `edr`: the turbulence airliners measure (eddy dissipation rate, m2/3 s-1), and `air`, their temperature and wind.
    NOAA's public MADIS archive: open once 48 hours old, so an hour is asked for only when all of it is.
  * `air` again: the AMDAR reports Japan, Korea, Hong Kong and New Zealand share as core data on the WMO's exchange, within
    the hour or so.

THINNED. Every EDR of EDR_ALL or more is kept and, of the calmer ones, the strongest in each box of an hour; of the
temperatures and winds one in each (coarser) box. No aircraft, flight or airline identifier is written: a position report
gives its flight number where a pilot report gives the type of aircraft, so its type is left empty.

Files: OUT/<layer>/<YYYYMMDDHH>.json, {made, rows}, a row starting [minutes from the hour, lat, lon, flight level], and
OUT/hours.json, {made, open: hours MADIS holds back, layers: {layer: [hours]}}.

    python scripts/aviation/reports.py OUT [--madis 24] [--pilot 3]
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
import urllib.parse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / d) for d in ("turbulence", "skewt")]
import edr_events as E
import mirror_aircraft as A
import pireps as P
import severe as V

OPEN_H = 48  # the archive's hold on airlines' data
KEEP_H = 96
EDR_ALL = 0.10
EDR_BOX, AIR_BOX = (1.0, 4000.0), (1.5, 5000.0)  # degrees, ft
STUCK, STUCK_LEAST = 0.20, 5  # an aircraft whose usual reading in an hour is this high, of so many, has a bad sensor
WORDS = ("tbInt1", "icgInt1")
FT, KT = 3.28084, 1.943844
NUMBERS = dict(time="timeObs", lat="latitude", lon="longitude", alt="altitude", edr="maxEDR", t="temperature", ws="windSpeed", wd="windDir")  # fmt: skip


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


def number(v, digits=0):
    return None if not np.isfinite(v) else round(float(v), digits) if digits else round(float(v))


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


def air_rows(tag, a, source):
    """[min, lat, lon, FL, temperature C, wind direction, wind kt, source]: one of each box."""
    i = np.flatnonzero(np.isfinite(a["t"]))
    whole = np.isfinite(a["ws"][i])
    i = first_of(i[np.argsort(~whole, kind="stable")], boxes(a["lat"], a["lon"], a["ft"], AIR_BOX))
    return listed(tag, a, i, lambda n: number(a["t"][n]), lambda n: number(a["wd"][n]), lambda n: number(a["ws"][n] * KT), lambda n: source)  # fmt: skip


def madis(body):
    """An hour's reports that pass MADIS's own checks of place and height, a failed temperature or wind made NaN."""
    from netCDF4 import Dataset, chartostring

    with Dataset("acars", memory=body) as d:
        a = {k: np.ma.filled(d[v][:].astype(float), np.nan) for k, v in NUMBERS.items()}

        def failed(name):
            return np.isin(np.ma.filled(d[name][:], b" ").astype("U1"), ["X", "Q"])

        ok = ~(failed("latitudeDD") | failed("longitudeDD") | failed("altitudeDD"))
        a["t"][failed("temperatureDD") | (a["t"] < 180) | (a["t"] > 330)] = np.nan
        a["ws"][failed("windSpeedDD") | failed("windDirDD") | (a["ws"] < 0) | (a["ws"] > 130)] = np.nan
        a["plane"] = np.char.strip(chartostring(d["en_tailNumber"][:]).astype("U12"))
    ok &= (np.abs(a["lat"]) <= 90) & (np.abs(a["lon"]) <= 180) & (a["alt"] > -500) & (a["alt"] < 16000)
    a["ft"], a["t"] = a["alt"] * FT, a["t"] - 273.15
    return {k: v[ok] for k, v in a.items()}


def due(have, now, most):
    """The archive's hours that are open and not held yet, newest first."""
    last = now.replace(minute=0, second=0, microsecond=0) - dt.timedelta(hours=OPEN_H + 1)
    hours = [last - dt.timedelta(hours=k) for k in range(KEEP_H - OPEN_H - 1)]
    return [h for h in hours if f"{h:%Y%m%d%H}" not in have][:most]


def amdar(hours):
    """{hour: reports} of the AMDAR messages of the last `hours`."""
    keys = [k for k, came in A.listed() if came > A.M.NOW - dt.timedelta(hours=hours)]

    def fetch(k):
        try:
            return A.reports(
                A.M.get(A.M.WIS2_BASE + urllib.parse.quote(k), timeout=30, tries=2, backoff=2), cruise=True
            )
        except Exception as err:  # noqa: BLE001 - one bad message costs only itself
            print(f"  {type(err).__name__}: an AMDAR message left out", flush=True)
            return []

    out = defaultdict(list)
    with ThreadPoolExecutor(8) as pool:
        for rows in pool.map(fetch, keys):
            for _, _, when, la, lo, x in rows:
                if abs(when - A.M.NOW) < dt.timedelta(hours=KEEP_H) and when < A.M.NOW + dt.timedelta(minutes=10):
                    out[f"{when:%Y%m%d%H}"].append((when.timestamp(), la, lo, x["alt"] * FT, x["t"], x["wd"], x["ws"]))
    names = ("time", "lat", "lon", "ft", "t", "wd", "ws")
    return {tag: dict(zip(names, np.array(r, float).T, strict=True)) for tag, r in out.items()}


def save(out, layer, tag, rows):
    (out / layer).mkdir(parents=True, exist_ok=True)
    body = dict(made=f"{A.M.NOW:%Y-%m-%dT%H:%MZ}", rows=rows)
    (out / layer / f"{tag}.json").write_text(json.dumps(body, separators=(",", ":")))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    ap.add_argument("--madis", type=int, default=24, help="the archive's hours a run")
    ap.add_argument("--pilot", type=int, default=3, help="hours of pilot reports asked for again")
    ap.add_argument("--amdar", type=float, default=4, help="hours of AMDAR messages read again")
    a = ap.parse_args()
    now, out, failed = A.M.NOW, a.out, []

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
    if not read:
        failed.append("no pilot reports")

    try:
        for tag, x in amdar(a.amdar).items():
            rows = air_rows(tag, x, "w")
            f = out / "live" / f"{tag}.json"
            if not f.exists() or len(json.loads(f.read_text())["rows"]) < len(rows):
                save(out, "live", tag, rows)
    except (OSError, RuntimeError) as err:
        failed.append(f"AMDAR: {err}")

    have = {f.stem for f in (out / "edr").glob("*.json")}
    with ThreadPoolExecutor(2) as pool:
        for at, body in pool.map(E.fetch, due(have, now, a.madis)):
            tag = f"{at:%Y%m%d%H}"
            if isinstance(body, str):
                print(f"  {tag}: {body}")
                continue
            x = madis(body)
            save(out, "edr", tag, edr_rows(tag, x))
            save(out, "air", tag, air_rows(tag, x, "m"))

    first = f"{now - dt.timedelta(hours=KEEP_H):%Y%m%d%H}"
    layers = {
        n: sorted(f.stem for f in (out / n).glob("*.json") if f.stem >= first) for n in ("pilot", "edr", "air", "live")
    }
    index = dict(made=f"{now:%Y-%m-%dT%H:%MZ}", open=OPEN_H, layers=layers)
    (out / "hours.json").write_text(json.dumps(index, separators=(",", ":")))
    print({n: len(h) for n, h in layers.items()})
    for f in failed:
        print(f"::warning::aviation reports, {f}")
    return int(len(failed) == 2)


if __name__ == "__main__":
    raise SystemExit(main())
