#!/usr/bin/env python3
"""Mirror temperature and wind profiles from airliners climbing and landing, for the Skew-T Explorer.

They are kept apart from the balloon soundings: their own list (aircraft.json) and folder (aircraft/), which the balloon
mirror, the record watch, the climatology, the launch gaps and the day archive never read.

Two sources:

  * NOAA MADIS, the public archive of aircraft profiles (acarsProfiles, hourly files): mostly US airports. Airlines' data
    are public once 48 hours old, so an hour is asked for only when all of it is.
  * WMO WIS 2.0 Global Cache (AWS Open Data): the AMDAR bulletins Japan, Korea, Hong Kong and New Zealand share as core
    data, in real time. Each report says whether the aircraft climbs or descends; an aircraft's reports are put together
    into a profile in memory.

Both are matched by position to the airport they start or end at (aircraft_airports.json: names from OurAirports,
positions and elevations from the NWS Aviation Weather Center's station list).

No aircraft, flight or airline identifier is written anywhere.

Of the profiles of one airport in one hour the best is kept: with measured humidity first, then the most levels. An
aircraft reports its pressure altitude, which is a pressure; heights are built from it with the measured temperatures.
Most aircraft measure no humidity: the dewpoint is then "nan".

Outputs, beside the balloon mirror's:
  aircraft.json   {generated, format, state, entries: {id: {id, n, la, lo, e, hours: [[time, source, way, humidity, levels]]}}}
                  id = the airport's code; time "YYYY-MM-DD HH:MM" at the ground; source "MADIS" | "WIS2"; way "up" |
                  "down"; humidity 1 where measured
  aircraft/{id}_{YYYYMMDDHH}.csv   the columns of mirror_soundings.py, each level at the aircraft's own position

    python scripts/skewt/mirror_aircraft.py OUT [PREVIOUS]
"""

from __future__ import annotations

import gzip
import json
import math
import os
import shutil
import sys
import time
import urllib.error
import urllib.parse
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, UTC
from itertools import pairwise
from pathlib import Path

import mirror_soundings as M

MADIS = "https://madis-data.ncep.noaa.gov/madisPublic1/data/archive/{0:%Y/%m/%d}/point/acarsProfiles/netcdf/{0:%Y%m%d_%H}00.gz"
CLOSED_H = 48  # airlines' data are public after this
KEEP_H = {"WIS2": M.RETAIN_H, "MADIS": CLOSED_H + M.RETAIN_H}  # both stay listed for RETAIN_H
MADIS_MAX = int(os.environ.get("SKEWT_MADIS_MAX", "24"))  # hourly files a run
MADIS_TRIES = 4
WIS2_PREFIX = "data/jp-jma-gts-to-wis2/data/core/I/U/A/"
WIS2_MAX = int(os.environ.get("SKEWT_AMDAR_MAX", "400"))  # messages a run
WIS2_BACK_H = (2.5, 8.0)  # hours of messages read again at least and at most: a climb comes in several
BUDGET_S = 240
FORMAT = 2  # of the files: profiles of an earlier one are read again
UP, DOWN = {5, 7, 8, 9, 10}, {6, 11, 12, 13, 14}  # BUFR 008004 and 008009
MIN_LEVELS, MIN_DEPTH, MAX_START = 10, 3000.0, 400.0  # m of depth, m from the airport up to the lowest level
SPACING, GAP = 30.0, 2000.0  # m between levels: at least; at most, the profile ends below a longer gap
NEAR_KM = 12.0  # an airport to the lowest report
AIRPORTS = Path(__file__).resolve().parent / "aircraft_airports.json"


def pressure(alt: float) -> float:
    """hPa of a pressure altitude (m): the standard atmosphere's."""
    return (
        1013.25 * (1 - alt / 44330.8) ** (1 / 0.190263) if alt <= 11000 else 226.32 * math.exp((11000 - alt) / 6341.6)
    )


def km(la, lo, la2, lo2) -> float:
    east = ((lo2 - lo + 180) % 360 - 180) * math.cos(math.radians(la))
    return 111.2 * math.hypot(la2 - la, east)


def nearest(places: list, la: float, lo: float) -> dict | None:
    """The airport of the table a profile's lowest report belongs to."""
    if not (abs(la) <= 90 and abs(lo) <= 180):
        return None
    p = min(places, key=lambda p: km(p["la"], p["lo"], la, lo))
    return p if km(p["la"], p["lo"], la, lo) <= NEAR_KM else None


def _uv(L):
    return -L["ws"] * math.sin(math.radians(L["wd"])), -L["ws"] * math.cos(math.radians(L["wd"]))


def checked(levels: list, elev: float, stats: Counter) -> list | None:
    """The levels [{alt, t, td, wd, ws}] (m, C, m/s; None where missing) that pass, lowest first; None rejects all."""
    good = [L for L in levels if -400 < L["alt"] < 15000 and -95 < L["t"] < 55]
    out = []
    for L in sorted(good, key=lambda L: L["alt"]):
        if not out or L["alt"] >= out[-1]["alt"] + SPACING:
            out.append(dict(L, p=pressure(L["alt"])))
    for L in out:
        if L["ws"] is None or L["wd"] is None or not (0 <= L["ws"] < 130 and 0 <= L["wd"] <= 360):
            L["ws"] = L["wd"] = None
        if L["td"] is not None and not -100 < L["td"] <= L["t"] + 0.5:
            L["td"] = None
        elif L["td"] is not None:
            L["td"] = min(L["td"], L["t"])
    spikes = [
        b
        for a, b, c in zip(out, out[1:], out[2:])
        if min(abs(b["t"] - a["t"]), abs(b["t"] - c["t"])) > 8 and (b["t"] > a["t"]) == (b["t"] > c["t"])
    ]
    out = [L for L in out if not any(L is s for s in spikes)]
    windy = [L for L in out if L["ws"] is not None]
    for a, b, c in zip(windy, windy[1:], windy[2:]):
        if all(q["ws"] is not None and math.dist(_uv(b), _uv(q)) > 25 for q in (a, c)):
            b["ws"] = b["wd"] = None
    end = next((k for k, (a, b) in enumerate(pairwise(out), 1) if b["alt"] - a["alt"] > GAP), len(out))
    out = out[:end]
    if len(out) < MIN_LEVELS:
        stats["few levels"] += 1
    elif out[0]["alt"] - elev > MAX_START:
        stats["starts high"] += 1
    elif out[-1]["alt"] - out[0]["alt"] < MIN_DEPTH:
        stats["shallow"] += 1
    elif sum(L["ws"] is not None for L in out) < 0.6 * len(out):
        stats["few winds"] += 1
    elif M.no_troposphere(out) or M.deep_superadiabatic(out):
        stats["impossible lapse"] += 1
    else:
        moist = sum(L["td"] is not None for L in out) >= 0.6 * len(out) and out[0]["td"] is not None
        return out if moist else [dict(L, td=None) for L in out]
    return None


def with_heights(levels: list, elev: float, offset: float) -> list:
    """The first level's height from its pressure altitude less `offset` (what the air pressure at the airport takes it
    off by); mirror_soundings.to_csv builds the rest from it."""
    first = dict(levels[0], h=max(levels[0]["alt"] - offset, elev))
    return [first, *levels[1:]]


def best_of(profiles: list, stats: Counter) -> dict:
    """{(airport id, hour): profile} of the best of each hour, from [{id, n, la, lo, e, time, src, way, levels}]."""
    base = defaultdict(lambda: math.inf)
    kept = []
    for p in profiles:
        levels = checked(p["levels"], p["e"], stats)
        if levels:
            kept.append(dict(p, levels=levels))
            base[p["id"]] = min(base[p["id"]], levels[0]["alt"] - p["e"])
    out = {}
    for p in kept:
        # MADIS profiles start or end on the runway, so the hour's lowest report gives the offset; the others may start
        # some 200 m up, and show it only when they read below the ground
        offset = base[p["id"]] if p["src"] == "MADIS" else min(base[p["id"]], 0.0)
        offset = offset if abs(offset) < 150 else 0.0
        p["levels"] = with_heights(p["levels"], p["e"], offset)
        key = p["id"], M._tag(p["time"])
        if key not in out or rank(p) > rank(out[key]):
            out[key] = p
    stats["kept"] += len(out)
    return out


def rank(p) -> tuple:
    return int(p["levels"][0]["td"] is not None), len(p["levels"])


# ---------------------------------------------------------------- MADIS
def read_madis(body: bytes, places: list, stats: Counter) -> list:
    """The profiles of an hourly file (gzip, netCDF 3)."""
    import netCDF4
    import numpy as np

    with netCDF4.Dataset("madis", memory=gzip.decompress(body)) as d:

        def values(name):
            return np.ma.filled(d[name][:].astype(float), np.nan)

        def flags(name):
            return np.ma.filled(d[name][:], b"").astype(str)

        alt = values("altitude")
        fields = dict(t=values("temperature") - 273.15, td=values("dewpoint") - 273.15)
        fields |= dict(wd=values("windDir"), ws=values("windSpeed"))
        fields["t"][~np.isin(flags("temperatureDD"), ["C", "S", "V", "G"])] = np.nan
        fields["td"][~np.isin(flags("dewpointDD"), ["C", "S", "V", "G"])] = np.nan
        wind = np.isin(flags("windDirDD"), ["C", "S", "V", "G"]) & np.isin(flags("windSpeedDD"), ["C", "S", "V", "G"])
        for n in ("wd", "ws"):
            fields[n][~wind] = np.nan
        alt[np.isin(flags("altitudeDD"), ["X", "Q", "B"])] = np.nan
        track = [values(n) for n in ("trackLat", "trackLon")]
        place = [values(n) for n in ("latitude", "longitude")]
        at, way = values("profileTime"), values("profileType")
    out = []
    for i in range(len(at)):
        ok = np.isfinite(alt[i]) & np.isfinite(fields["t"][i]) & (np.abs(alt[i]) < 2e4)
        if not ok.any() or not np.isfinite(at[i]) or abs(way[i]) != 1:
            continue
        # the airport named in the file can be a neighbour, or its position years old: the track says where it was
        low = np.flatnonzero(ok)[np.argmin(alt[i][ok])]
        la, lo = (float(v[i, low]) for v in track)
        if not (abs(la) <= 90 and abs(lo) <= 180):
            la, lo = (float(v[i]) for v in place)
        airport = nearest(places, la, lo)
        if airport is None:
            stats["no airport"] += 1
            continue
        rows = [
            {"alt": float(alt[i, k])}
            | {n: float(a[i, k]) if np.isfinite(a[i, k]) else None for n, a in fields.items()}
            | {"la": float(track[0][i, k]), "lo": float(track[1][i, k])}
            for k in np.flatnonzero(ok)
        ]
        when = datetime.fromtimestamp(at[i], UTC)
        out.append(airport | dict(time=when, src="MADIS", way="up" if way[i] > 0 else "down", levels=rows))
    return out


def due(state: dict) -> list:
    """The hours not read yet that are public, newest first."""
    last = M.NOW.replace(minute=0, second=0, microsecond=0) - timedelta(hours=CLOSED_H + 1)
    hours = [last - timedelta(hours=k) for k in range(M.RETAIN_H - 1)]
    return [h for h in hours if state["madis"].get(M._tag(h), 0) not in ("read", MADIS_TRIES)]


def run_madis(state: dict, places: list, stats: Counter, until: float) -> list:
    out = []
    for h in due(state)[:MADIS_MAX]:
        if time.time() > until:
            break
        tag = M._tag(h)
        try:
            out += read_madis(M.get(MADIS.format(h), timeout=60, tries=2, backoff=5), places, stats)
            state["madis"][tag] = "read"
        except urllib.error.HTTPError as e:
            if e.code != 404:
                raise
            state["madis"][tag] = state["madis"].get(tag, 0) + 1
            stats["MADIS hours not there"] += 1
    return out


# ---------------------------------------------------------------- WIS2
def listed() -> list:
    """[(key, when it came)] of the AMDAR messages in the cache."""
    out, token = [], None
    while True:
        q = {"list-type": 2, "prefix": WIS2_PREFIX, "max-keys": 1000} | ({"continuation-token": token} if token else {})
        root = ET.fromstring(M.get(M.WIS2_BASE + "?" + urllib.parse.urlencode(q), timeout=60, tries=3, backoff=5))
        out += [
            (c.findtext("s:Key", "", M.WIS2_S3NS), M._lm(c.findtext("s:LastModified", "", M.WIS2_S3NS)))
            for c in root.findall("s:Contents", M.WIS2_S3NS)
        ]
        token = root.findtext("s:NextContinuationToken", "", M.WIS2_S3NS)
        if not token or len(out) > 30000:
            return out


def reports(blob: bytes, cruise: bool = False) -> list:
    """[(aircraft, way, time, la, lo, level)] of the climbing and descending reports in a message, and with `cruise` of
    every other one that gives a temperature."""
    import eccodes as ec

    out, at = [], blob.find(b"BUFR")
    while at >= 0:
        size = int.from_bytes(blob[at + 4 : at + 7], "big")
        h = ec.codes_new_from_message(blob[at : at + size])
        try:
            ec.codes_set(h, "unpack", 1)
            n = ec.codes_get(h, "numberOfSubsets")

            def column(*names, h=h, n=n):
                for name in names:
                    try:
                        v = ec.codes_get_array(h, name)
                    except ec.CodesInternalError:
                        continue
                    if len(v) in (1, n):
                        v = [float(x) if x not in (ec.CODES_MISSING_LONG, ec.CODES_MISSING_DOUBLE) else None for x in v]
                        return v * n if len(v) == 1 else v
                return [None] * n

            who = [""] * n
            for name in ("aircraftRegistrationNumberOrOtherIdentification", "aircraftFlightNumber"):
                try:
                    v = [x.strip() for x in ec.codes_get_string_array(h, name)]
                except ec.CodesInternalError:
                    continue
                if any(v) and len(v) in (1, n):
                    who = v * n if len(v) == 1 else v
                    break
            when = zip(*(column(k) for k in ("year", "month", "day", "hour", "minute")))
            rows = zip(who, column("phaseOfAircraftFlight", "detailedPhaseOfFlight"), when, column("latitude"),
                       column("longitude"), column("flightLevel", "height"), column("airTemperature"),
                       column("dewpointTemperature"), column("windDirection"), column("windSpeed"))  # fmt: skip
            for name, phase, t, la, lo, alt, temp, dew, wd, ws in rows:
                if None in (*t, la, lo, alt, temp) or not (cruise or (name and phase in UP | DOWN)):
                    continue
                level = dict(
                    alt=alt, t=temp - 273.15, td=None if dew is None else dew - 273.15, wd=wd, ws=ws, la=la, lo=lo
                )
                moment = datetime(*(int(x) for x in t), tzinfo=UTC)
                out.append((name, "up" if phase in UP else "down" if phase in DOWN else "level", moment, la, lo, level))
        finally:
            ec.codes_release(h)
        at = blob.find(b"BUFR", at + max(size, 4))
    return out


def joined(rows: list, places: list, stats: Counter) -> list:
    """Reports put together into profiles: one aircraft going one way without a gap of 15 minutes, its heights moving that
    way, with an airport near its lowest report."""
    legs = defaultdict(dict)
    for name, way, when, la, lo, L in rows:
        legs[name, way][when, L["alt"]] = la, lo, L  # a report sent twice counts once
    out = []
    for (_, way), got in legs.items():
        parts, last = [[]], None
        for (when, alt), (la, lo, L) in sorted(
            got.items(), key=lambda q: (q[0][0], q[0][1] if way == "up" else -q[0][1])
        ):
            if last and when - last > timedelta(minutes=15):
                parts.append([])
            parts[-1].append((when, alt, la, lo, L))
            last = when
        for part in parts:
            if len(part) < MIN_LEVELS:
                continue
            steps = [b[1] - a[1] for a, b in pairwise(part) if b[1] != a[1]]
            if sum((s > 0) == (way == "up") for s in steps) < 0.85 * len(steps):
                stats["not one way"] += 1
                continue
            when, _, la, lo, _ = min(part, key=lambda q: q[1])
            place = nearest(places, la, lo)
            if place is None:
                stats["no airport"] += 1
                if min(q[1] for q in part) < 600:
                    print(f"    no airport in the table near {la:.2f}, {lo:.2f}", flush=True)
                continue
            out.append(place | dict(time=when, src="WIS2", way=way, levels=[q[4] for q in part]))
    return out


def run_wis2(state: dict, places: list, stats: Counter, until: float) -> list:
    since = datetime.fromisoformat(state["wis2"]) if state["wis2"] else M.NOW - timedelta(hours=WIS2_BACK_H[1])
    back = min(
        max(M.NOW - since + timedelta(hours=1), timedelta(hours=WIS2_BACK_H[0])), timedelta(hours=WIS2_BACK_H[1])
    )
    keys = sorted((k for k in listed() if k[1] > M.NOW - back), key=lambda k: k[1], reverse=True)[:WIS2_MAX]

    def fetch(k):
        if time.time() > until:
            return None
        try:
            return M.get(M.WIS2_BASE + urllib.parse.quote(k[0]), timeout=30, tries=2, backoff=2)
        except (OSError, RuntimeError):
            return None

    with ThreadPoolExecutor(8) as pool:
        blobs = list(pool.map(fetch, keys))
    rows = []
    for b in blobs:
        try:
            rows += reports(b) if b else []
        except Exception:  # noqa: BLE001 - one bad message costs only itself
            stats["bad messages"] += 1
    stats["messages"] += sum(b is not None for b in blobs)
    state["wis2"] = M.NOW.isoformat(timespec="seconds")
    return joined(rows, places, stats)


# ---------------------------------------------------------------- the list and its files
def carried(prev: Path | None, out: Path) -> dict:
    """What the last run held and is still to be shown, copied over."""
    have = {"entries": {}, "state": {"madis": {}, "wis2": None}}
    if prev is None or not (prev / "aircraft.json").exists():
        return have
    old = json.loads((prev / "aircraft.json").read_text())
    if old.get("format") != FORMAT:
        return have
    have["state"] |= old.get("state") or {}
    for i, e in old["entries"].items():
        hours = []
        for h in e["hours"]:
            when = datetime.strptime(h[0], "%Y-%m-%d %H:%M").replace(tzinfo=UTC)
            f = prev / "aircraft" / f"{i}_{M._tag(when)}.csv"
            if when >= M.NOW - timedelta(hours=KEEP_H[h[1]]) and f.exists():
                shutil.copyfile(f, out / "aircraft" / f.name)
                hours.append(h)
        if hours:
            have["entries"][i] = e | {"hours": hours}
    first = M._tag(M.NOW - timedelta(hours=KEEP_H["MADIS"] + 2))
    have["state"]["madis"] = {k: v for k, v in have["state"]["madis"].items() if k >= first}
    return have


def written(out: Path, have: dict) -> None:
    for e in have["entries"].values():
        e["hours"].sort()
    body = {
        "generated": f"{M.NOW:%Y-%m-%d %H:%M} UTC",
        "format": FORMAT,
        "state": have["state"],
        "entries": have["entries"],
    }
    part = out / "aircraft.part"
    part.write_text(json.dumps(body, separators=(",", ":")))
    part.replace(out / "aircraft.json")


def added(out: Path, have: dict, best: dict) -> int:
    n = 0
    for (i, tag), p in best.items():
        e = have["entries"].setdefault(i, {k: p[k] for k in ("id", "n")} | {k: round(p[k], 3) for k in ("la", "lo")} | {"e": round(p["e"]), "hours": []})  # fmt: skip
        held = next((h for h in e["hours"] if h[0].replace("-", "").replace(" ", "")[:10] == tag), None)
        if held and (held[3], held[4]) >= rank(p):
            continue
        text = M.to_csv(p["levels"], p["time"], p["la"], p["lo"], p["e"])
        if text is None:
            continue
        (out / "aircraft" / f"{i}_{tag}.csv").write_text(text)
        e["hours"] = [h for h in e["hours"] if h is not held] + [[f"{p['time']:%Y-%m-%d %H:%M}", p["src"], p["way"], *rank(p)]]  # fmt: skip
        n += 1
    have["entries"] = {i: e for i, e in have["entries"].items() if e["hours"]}
    return n


def main() -> int:
    out = Path(sys.argv[1])
    prev = Path(sys.argv[2]) if len(sys.argv) > 2 else None
    (out / "aircraft").mkdir(parents=True, exist_ok=True)
    have = carried(prev, out)
    written(out, have)  # whatever happens next, the last run's profiles stand
    places = json.loads(AIRPORTS.read_text())
    t0, failed = time.time(), 0
    for name, run in (("WIS2", run_wis2), ("MADIS", run_madis)):
        stats = Counter()
        try:
            got = run(have["state"], places, stats, t0 + BUDGET_S)
            n = added(out, have, best_of(got, stats))
            print(f"  {name}: {len(got)} profiles read, {n} written; {dict(stats)}", flush=True)
        except Exception as e:  # noqa: BLE001 - one source must not take the other down
            failed += 1
            print(f"::warning::aircraft profiles, {name}: {repr(e)[:160]}", flush=True)
        written(out, have)
    hours = [h for e in have["entries"].values() for h in e["hours"]]
    print(
        f"  {len(have['entries'])} airports, {len(hours)} profiles, {sum(h[3] for h in hours)} with humidity",
        flush=True,
    )
    return int(failed == 2)


if __name__ == "__main__":
    raise SystemExit(main())
