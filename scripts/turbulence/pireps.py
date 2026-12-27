#!/usr/bin/env python3
"""Pilot reports kept for the turbulence work: NOAA's day by day, past winters from the Iowa Environmental Mesonet.

NOAA's Aviation Weather Center serves the last 30 days, at most CAP reports a request, so a full answer is asked again in
halves (of the hours, then of the longitudes). Most are positions with no word on turbulence or icing: those are not
kept, and those that say there was none are. The Mesonet holds many years; it is asked for one month at a time.

    python scripts/turbulence/pireps.py noaa --days 2 --out pireps       pireps/pireps-YYYYMM.json.gz, added to
    python scripts/turbulence/pireps.py iem 202411 202412 --out iem      iem/iem-YYYYMM.csv.gz
"""

from __future__ import annotations

import argparse
import calendar
import datetime as dt
import gzip
import json
import time
import urllib.request
from collections import Counter
from pathlib import Path

NOAA = "https://aviationweather.gov/api/data/pirep?format=json"
IEM = "https://mesonet.agron.iastate.edu/cgi-bin/request/gis/pireps.py"
CAP = 400
HOURS = 4
SAYS = ("tbInt1", "tbType1", "icgInt1", "icgType1")  # one of these filled: a word on turbulence or icing


def get(url, timeout, pause):
    """The body of a page, asked at most four times, `pause` seconds after the last request and longer after a failure."""
    for attempt in range(4):
        time.sleep(pause + 15 * attempt)
        try:
            with urllib.request.urlopen(
                urllib.request.Request(url, headers={"User-Agent": "weather-research"}), timeout=timeout
            ) as r:
                return r.read()
        except OSError as err:
            print(f"  {type(err).__name__}: {err}", flush=True)
    raise SystemExit("the server did not answer")


def ask(end, hours, west, east):
    """NOAA's reports of the hours before `end` between two longitudes."""
    body = get(f"{NOAA}&bbox=-90,{west},90,{east}&age={hours}&date={end:%Y%m%d_%H%M}", 60, 0.5)
    got = json.loads(body) if body.strip() else []
    if not isinstance(got, list):
        raise SystemExit(f"NOAA: {got}")
    return got


def window(end, hours, west=-180.0, east=180.0, ask=ask):
    """The same, whole: an answer at the cap is asked again in halves."""
    got = ask(end, hours, west, east)
    if len(got) < CAP:
        return got
    if hours > 1:
        first = hours // 2
        return window(end - dt.timedelta(hours=first), hours - first, west, east, ask) + window(
            end, first, west, east, ask
        )
    if east - west < 1:
        raise SystemExit(f"more than {CAP} reports in an hour at {west}")
    mid = (west + east) / 2
    return window(end, hours, west, mid, ask) + window(end, hours, mid, east, ask)


def merge(old, new):
    """Reports without repeats, in order of time; empty entries are dropped."""
    by = {(x["obsTime"], x["rawOb"]): x for x in old}
    for x in new:
        by.setdefault((x["obsTime"], x["rawOb"]), {k: v for k, v in x.items() if v not in (None, "", [])})
    return [by[k] for k in sorted(by)]


def noaa(days, out):
    end = dt.datetime.now(dt.UTC).replace(minute=0, second=0, microsecond=0)
    new = []
    for k in range(int(days * 24 / HOURS)):
        new += [x for x in window(end - dt.timedelta(hours=k * HOURS), HOURS) if any(x.get(s) for s in SAYS)]
    months = {}
    for x in new:
        months.setdefault(f"{dt.datetime.fromtimestamp(x['obsTime'], dt.UTC):%Y%m}", []).append(x)
    for m, got in sorted(months.items()):
        f = out / f"pireps-{m}.json.gz"
        old = json.loads(gzip.decompress(f.read_bytes())) if f.exists() else []
        kept = merge(old, got)
        f.write_bytes(gzip.compress(json.dumps(kept, separators=(",", ":")).encode()))
        n = Counter(x.get("tbInt1", "none given") for x in kept)
        print(f"{m}: {len(old)} reports, now {len(kept)}; turbulence {dict(n.most_common(8))}")


def iem(months, out):
    for m in months:
        y, k = int(m[:4]), int(m[4:])
        first = dt.datetime(y, k, 1)
        last = first + dt.timedelta(days=calendar.monthrange(y, k)[1])
        body = get(f"{IEM}?sts={first:%Y-%m-%dT%H:%MZ}&ets={last:%Y-%m-%dT%H:%MZ}&fmt=csv", 900, 20)
        lines = body.decode("utf-8", "replace").splitlines()
        if not lines or not lines[0].startswith("VALID,"):
            raise SystemExit(f"{m}: not a table: {lines[:1]}")
        days = Counter(x[:8] for x in lines[1:] if x[:12].isdigit())
        (out / f"iem-{m}.csv.gz").write_bytes(gzip.compress(body))
        print(
            f"{m}: {sum(days.values())} reports on {len(days)} days, fewest {min(days.values(), default=0)}", flush=True
        )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("source", choices=("noaa", "iem"))
    ap.add_argument("months", nargs="*", help="YYYYMM, for iem")
    ap.add_argument("--days", type=float, default=2)
    ap.add_argument("--out", default="pireps")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    noaa(a.days, out) if a.source == "noaa" else iem(a.months, out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
