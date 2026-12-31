#!/usr/bin/env python3
"""How completely the US radiosonde network launches its routine 00Z and 12Z soundings, since 1958.

Every 00Z and 12Z slot of every station in the 50 states, Puerto Rico and the US-run Pacific islands is graded from the headers of its IGRA file:
  1 = on time: launched for 00Z or 12Z, filed under that hour or the one beside it (much of 1990 to 1992 is filed
      under 23Z and 11Z, the hours of release)
  2 = off-hour launch instead (none on time, but one nearer this slot than the other)
  0 = missed (no sounding in IGRA)
More than a year without a sounding is a closed station, not a run of missed launches.

    python scripts/skewt/sounding_gaps.py            # weekly: the year-to-date files, added to the record
    python scripts/skewt/sounding_gaps.py --history  # the whole record, from every station's period-of-record file

Writes skewt/gaps-history.json: per station the slots of each month since January 1958 that were launched on time,
launched off hour, and missed (one character a month each, its place in DIGITS), with the grades of the last
RECENT days as one string (two characters a day, 00Z then 12Z). The page adds them up.

1958 is the first full year of the 00Z and 12Z schedule: until mid-1957 the network launched at 03Z and 15Z.
"""

from __future__ import annotations

import io
import json
import sys
import zipfile
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "skewt" / "gaps-history.json"
# /pub/data/igra/ mirrors the same files; ncei.noaa.gov/robots.txt disallows /data*
IGRA = "https://www.ncei.noaa.gov/pub/data/igra/data/"
UA = "scorvec.com skew-t explorer (+https://scorvec.com/skewt/)"
FIRST = date(1958, 1, 1)
ELSEWHERE = {"USM00074646"}  # Lamont, the Department of Energy's research site
RECENT = 430  # the last 60 days, and the same days a year earlier
# IGRA country codes: the states, Puerto Rico, Guam, American Samoa, Micronesia, Palau, the Marshalls, Wake, Johnston, Midway
NETWORK = ("US", "RQ", "GQ", "AQ", "FM", "PS", "RM", "WQ", "JQ", "MQ")
SILENT = 365  # days without a sounding after which a station counts as closed
LAG = 2  # days the files run behind
WORKERS = 4
DIGITS = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz-"  # 0 to 62 slots in a month


def fetch(path: str) -> bytes | None:
    for _ in range(3):
        try:
            return urlopen(Request(IGRA + path, headers={"User-Agent": UA}), timeout=600).read()
        except Exception as e:
            if getattr(e, "code", None) == 404:
                return None
    return None


def launches(raw: bytes) -> dict[date, set[int]]:
    """{day: hours of its launches}, the nominal hour or, without one, the hour of release. A launch after 18Z is for
    the next day's 00Z: it goes to that day, its hour below zero."""
    out: dict[date, set[int]] = {}
    with zipfile.ZipFile(io.BytesIO(raw)) as z, z.open(z.namelist()[0]) as f:
        for line in f:
            if line[:1] != b"#":
                continue
            try:
                d = date(int(line[13:17]), int(line[18:20]), int(line[21:23]))
                h = int(line[24:26])
                if h == 99:
                    h = int(line[27:31]) // 100
            except ValueError:
                continue
            if 18 < h <= 23:
                d, h = d + timedelta(days=1), h - 24
            if d >= FIRST and h <= 18:
                out.setdefault(d, set()).add(h)
    return out


def grade(days: dict[date, set[int]], start: date, end: date, last: date | None = None) -> dict[date, str]:
    """{day: two grades, 00Z then 12Z} from `start` to `end`; days inside a silence of more than SILENT days are left
    out. `last`: the station's last sounding before `start`, None when it had not opened."""
    out: dict[date, str] = {}
    seen = sorted(d for d in days if start <= d <= end)
    for d in [*seen, end + timedelta(days=1)]:
        if last is not None and (d - last).days <= SILENT:
            gap = last + timedelta(days=1)
            while gap < d:
                if gap >= start:
                    out[gap] = "00"
                gap += timedelta(days=1)
        if d > end:
            break
        # one off-hour launch stands in for one slot: 06Z counts toward 00Z and 18Z toward 12Z, never both
        on = {slot for slot in (0, 12) if days[d] & {slot - 1, slot, slot + 1}}
        off = {h <= 6 for h in days[d]}
        out[d] = "".join("1" if slot in on else "2" if (slot == 0) in off else "0" for slot in (0, 12))
        last = d
    return out


def month(d: date) -> int:
    return (d.year - FIRST.year) * 12 + d.month - 1


def monthly(grades: dict[date, str], n: int, before: dict | None = None, keep: int = 0) -> dict[str, str]:
    """The three month strings, n months long; the first `keep` months come from the record `before`."""
    count = {k: [0] * n for k in "120"}
    for d, g in grades.items():
        for c in g:
            count[c][month(d)] += 1
    names = {"on": "1", "off": "2", "miss": "0"}
    return {
        k: ((before or {}).get(k, "")[:keep]).ljust(keep, "0") + "".join(DIGITS[v] for v in count[c][keep:])
        for k, c in names.items()
    }


def recent(grades: dict[date, str], end: date) -> str:
    return "".join(grades.get(end - timedelta(days=k), "..") for k in reversed(range(RECENT)))


def record(s: dict, end: date) -> tuple[dict, dict | None, Counter]:
    """A station's whole record, from its period-of-record file and the year-to-date one that carries it on."""
    hours: Counter = Counter()
    raw = fetch(f"data-por/{s['gid']}-data.txt.zip")
    if raw is None:
        return s, None, hours
    days = launches(raw)
    if s["y1"] >= end.year - 1 and (more := year_to_date(s["gid"], end.year)):
        for d, h in more.items():
            days.setdefault(d, set()).update(h)
    days = {d: h for d, h in days.items() if d <= end}
    for d, hh in days.items():
        hours.update((d.year // 10 * 10, h % 24) for h in hh)
    if not days:
        return s, None, hours
    g = grade(days, FIRST, end)
    return s, {"last": str(max(days)), **monthly(g, month(end) + 1), "days": recent(g, end)}, hours


def year_to_date(gid: str, year: int) -> dict[date, set[int]] | None:
    """The launches of the station's year-to-date file; one may still begin in the year before."""
    for y in (year, year - 1):
        raw = fetch(f"data-y2d/{gid}-data-beg{y}.txt.zip")
        if raw is not None:
            return launches(raw)
    return None


def update(s: dict, old: dict | None, end: date) -> tuple[dict, dict | None]:
    """The station's record with the months of its year-to-date file graded again."""
    days = year_to_date(s["gid"], end.year)
    if not days:
        return s, None
    # until April the recent days reach into last year, whose months only the file of that year can grade
    y = min(days).year
    start = date(y, 1, 1)
    last = date.fromisoformat(old["last"]) if old else None
    if last is not None and last >= start:
        prior = [m for m in range(month(start)) if old["on"][m] != "0" or old["off"][m] != "0"]
        last = date(FIRST.year + prior[-1] // 12, prior[-1] % 12 + 1, 28) if prior else None
    g = grade(days, start, end, last)
    out = {"last": str(max(d for d in days if d <= end)), **monthly(g, month(end) + 1, old, month(start))}
    fresh = recent(g, end)
    if old and "days" in old and start > end - timedelta(days=RECENT):  # keep last year's days from the last record
        was = date.fromisoformat(old["end"])
        for k in range(RECENT):
            d = end - timedelta(days=RECENT - 1 - k)
            j = RECENT - 1 - (was - d).days
            if d < start and 0 <= j < RECENT:
                fresh = fresh[: 2 * k] + old["days"][2 * j : 2 * j + 2] + fresh[2 * k + 2 :]
    return s, {**out, "days": fresh}


def main() -> int:
    whole = "--history" in sys.argv
    end = datetime.now(UTC).date() - timedelta(days=LAG)
    listed = json.loads((ROOT / "skewt" / "stations.json").read_text())["stations"]
    us = [s for s in listed if s["gid"].startswith(NETWORK) and s["y1"] >= FIRST.year and s["gid"] not in ELSEWHERE]
    old = {} if whole else json.loads(OUT.read_text())
    book = {k: {**v, "end": old["end"]} for k, v in old.get("stations", {}).items()}
    hours: Counter = Counter()
    with ProcessPoolExecutor(WORKERS) as pool:
        if whole:
            jobs = [pool.submit(record, s, end) for s in us]
        else:
            jobs = [pool.submit(update, s, book.get(s["gid"]), end) for s in us if s["y1"] >= end.year - 1]
        fresh = {}
        for job in jobs:
            s, r, *seen = job.result()
            for c in seen:
                hours.update(c)
            if r is None:
                print(f"  {s['id']} {s['n']}: nothing read", flush=True)
                continue
            fresh[s["gid"]] = {
                "id": s["id"],
                "n": s["n"].split(";")[0].split("/")[0].strip(),
                "la": s["la"],
                "lo": s["lo"],
                **r,
            }
    if len(fresh) < 0.8 * len(jobs):
        print(f"::error::only {len(fresh)} of {len(jobs)} stations were read; the record is left as it was")
        return 1
    n = month(end) + 1
    for k, v in book.items():  # closed stations, and any that could not be read this time
        if k not in fresh:
            v.pop("end")
            fresh[k] = {**v, **{c: v[c].ljust(n, "0") for c in ("on", "off", "miss")}}
            fresh[k].pop("days", None)
    for v in fresh.values():
        if not v.get("days", "").strip("."):
            v.pop("days", None)
    for decade in sorted({d for d, _ in hours}):
        tops = Counter({h: c for (d, h), c in hours.items() if d == decade})
        print(
            f"  {decade}s launch hours: "
            + " ".join(f"{h:02d}Z {100 * c / tops.total():.1f}%" for h, c in tops.most_common(8)),
            flush=True,
        )
    out = {
        "start": str(FIRST),
        "end": str(end),
        "updated": f"{datetime.now(UTC):%Y-%m-%d %H:%M UTC}",
        "stations": dict(sorted(fresh.items())),
    }
    OUT.write_text(json.dumps(out, separators=(",", ":")))
    print(f"wrote {OUT.name}: {len(fresh)} stations to {end}, {OUT.stat().st_size / 1e3:.0f} kB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
