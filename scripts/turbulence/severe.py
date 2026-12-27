#!/usr/bin/env python3
"""Turbulence in pilot reports by the size of the aircraft, and the severe reports of large jets grouped into events.

    python scripts/turbulence/severe.py --iem iem --noaa pireps --out severe

Reads what pireps.py keeps (either folder may be missing). Writes severe/reports.csv.gz, every report that grades its
turbulence and gives a flight level, and severe/events.csv, the severe reports of large jets with the event of each.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import gzip
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
from edr_events import events

LARGE = re.compile(
    r"(A3[0-8][0-9A-Z]|A[12]\dN|A30[06B]|B7[0-8][0-9A-Z]|B3[789]M|B3XM|BCS[13]|MD1[01]|MD8\d|MD9\d|DC10|7[0-8]7|7[2-8]\d|E19[05]|E29[05])"
)
REGIONAL = re.compile(r"(CRJ|E1[347]|E75|E45|DH8|AT[47])")
STORM = re.compile(r"\b(TS|TSTMS?|TSRA|T-?STORMS?|THUNDERSTORMS?|CB|CONV\w*|BUILD ?UPS?|CELLS?|LTG|LIGHTNING)\b")
WAVE = re.compile(r"\b(MTW|MTN WAVES?|MOUNTAIN WAVES?|WAVE)\b")
FIELD = re.compile(r"/\s*TB\s*(.*?)(?=\s*/\s*(?:OV|TM|FL|TP|SK|WX|TA|WV|IC|RM)\b|$)", re.S)
LEVEL = re.compile(r"/\s*FL\s*(\d{3})(?!\d)")
NAMES = ("time", "lat", "lon", "fl", "type", "size", "grade", "storm", "wave", "auto", "source", "raw")


def size(kind):
    kind = (kind or "").upper().strip()
    return "large" if LARGE.match(kind) else "regional" if REGIONAL.match(kind) else "other"


def grade(text):
    """0 none, 1 light, 2 light to moderate, 3 moderate, 4 moderate to severe, 5 severe, 6 extreme; None: not graded."""
    t = (text or "").upper()
    if re.search(r"\bEXT(R?E?M\w*)?\b", t):
        return 6
    if re.search(r"\b(SEV\w*|SVR)\b", t):
        return 4 if re.search(r"\bMO?D\w*\s*(-|/|TO|OR)\s*(SEV|SVR)", t) else 5
    if re.search(r"\bMO?D\w*\b", t):
        return 2 if re.search(r"\b(LGT|LIGHT|LT)\s*(-|/|TO|OR)\s*MO?D", t) else 3
    if re.search(r"\b(LGT|LIGHT|LT)\w*\b", t):
        return 1
    return 0 if re.search(r"\b(NEG|SMTH|SMOOTH|NONE|NIL)\b", t) else None


def report(when, lat, lon, fl, kind, turb, raw, source):
    """One row, or None without a grade, a place or a level."""
    raw = " ".join(raw.upper().split())
    m = FIELD.search(raw)
    g = grade(m.group(1) if m else turb)
    if fl is None and (m := LEVEL.search(raw)):
        fl = int(m.group(1))
    if g is None or fl is None or not 0 < fl < 600 or lat is None or lon is None:
        return None
    flags = (int(bool(p.search(raw))) for p in (STORM, WAVE))
    return (when, round(lat, 2), round(lon, 2), round(fl), kind, size(kind), g, *flags, int("SKYPATH" in raw), source, raw)  # fmt: skip


def number(s):
    try:
        return float(s)
    except (TypeError, ValueError):
        return None


def table(text):
    """The rows of a Mesonet file, each read by itself: a stray quote in one report must not swallow the next."""
    head, *rows = re.split(r"\r?\n(?=\d{12},[TF],)", text)
    names, bad = head.split(","), 0
    for row in rows:
        got = next(csv.reader([" ".join(row.split())]), [])
        if len(got) == len(names):
            yield dict(zip(names, got))
        else:
            bad += 1
    print(f"  {len(rows)} rows, {bad} unreadable")


def iem(folder):
    for f in sorted(folder.glob("iem-*.csv.gz")):
        print(f.name)
        for x in table(gzip.decompress(f.read_bytes()).decode("utf-8", "replace").strip()):
            when = int(dt.datetime.strptime(x["VALID"], "%Y%m%d%H%M").replace(tzinfo=dt.UTC).timestamp())
            fl = number(x["FL"])
            yield report(when, number(x["LAT"]), number(x["LON"]), fl and fl / 100, x["AIRCRAFT"], x["TURBULENCE"], x["REPORT"] or "", "iem")  # fmt: skip


def noaa(folder):
    for f in sorted(folder.glob("pireps-*.json.gz")):
        for x in json.loads(gzip.decompress(f.read_bytes())):
            turb = f"{x.get('tbInt1', '')} {x.get('tbInt2', '')}"
            yield report(x["obsTime"], x.get("lat"), x.get("lon"), x.get("fltLvl"), x.get("acType", ""), turb, x["rawOb"], "noaa")  # fmt: skip


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--iem", type=Path, default=Path("iem"))
    ap.add_argument("--noaa", type=Path, default=Path("pireps"))
    ap.add_argument("--out", type=Path, default=Path("severe"))
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    one = {}
    for r in (*iem(a.iem), *noaa(a.noaa)):
        if r:
            one.setdefault((r[0] // 60, round(r[1], 1), round(r[2], 1), r[3], r[4], r[6]), r)  # the same report sent on
    rows = sorted(one.values())
    with gzip.open(a.out / "reports.csv.gz", "wt", newline="") as h:
        csv.writer(h).writerows([NAMES, *rows])
    print(f"{len(rows)} graded reports with a flight level")
    for name, lo, hi in (("FL200 and above", 200, 600), ("below FL200", 0, 200)):
        got = [r for r in rows if lo <= r[3] < hi]
        for s in ("large", "regional", "other"):
            n = Counter(r[6] for r in got if r[5] == s)
            print(f"{name}, {s}: " + ", ".join(f"grade {g} {n[g]}" for g in range(7)))
    big = [r for r in rows if r[5] == "large" and r[6] >= 5]
    ev = events({k: np.array([r[i] for r in big], float) * (30.48 if k == "alt" else 1) for i, k in enumerate(("time", "lat", "lon", "alt"))})  # fmt: skip
    with (a.out / "events.csv").open("w", newline="") as h:
        csv.writer(h).writerows([("event", *NAMES), *((e, *r) for e, r in zip(ev, big))])
    print(f"severe, large jets: {len(big)} reports in {len(set(ev))} events")
    by = {}
    for e, r in zip(ev, big):
        by.setdefault(e, []).append(r)
    for name, lo, hi in (("FL200 and above", 200, 600), ("below FL200", 0, 200)):
        got = [v for v in by.values() if lo <= v[0][3] < hi]
        month = Counter(f"{dt.datetime.fromtimestamp(v[0][0], dt.UTC):%Y-%m}" for v in got)
        print(
            f"{name}: {len(got)} events; more than one report {sum(len(v) > 1 for v in got)}; a storm named "
            f"{sum(any(r[7] for r in v) for v in got)}; a mountain wave named {sum(any(r[8] for r in v) for v in got)}; "
            f"automatic only {sum(all(r[9] for r in v) for v in got)}; extreme {sum(any(r[6] == 6 for r in v) for v in got)}"
        )
        print("  by month: " + ", ".join(f"{m} {n}" for m, n in sorted(month.items())))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
