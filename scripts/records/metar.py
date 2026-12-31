"""US airports' own reports: METARs from the NWS telecommunications gateway, one file an hour, kept 24 hours. Each gives the
temperature to a tenth, and every six hours the highest and lowest of those six."""

import json
import re
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta

import wis_obs as W

CYCLES = "https://tgftp.nws.noaa.gov/data/observations/metar/cycles/"
STATIONS = "https://data.rcc-acis.org/StnMeta"
REPORT = re.compile(r"(?m)^(\w{4}) (\d{2})(\d{2})(\d{2})Z .*? RMK (.*? )?T([01]\d{3})(?:[01]\d{3})?\b(.*)$")
LATE = 2  # hours a file still changes for


def read(url: str, body: dict | None = None) -> str:
    head = {**W.AGENT, "Content-Type": "application/json"} if body else W.AGENT
    req = urllib.request.Request(url, json.dumps(body).encode() if body else None, head)
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                return r.read().decode("latin1")
        except OSError as e:
            if attempt == 2:
                print(f"::warning::no answer from {url}: {e}")
    return ""


def call_signs(ids: list[str]) -> dict[str, tuple[str, int]]:
    """ICAO call sign -> (GHCN station, hours from UTC in standard time)."""
    out, known = {}, set(ids)
    text = read(STATIONS, {"sids": [f"{s} 6" for s in ids], "meta": ["sids", "tzo"]})
    for m in re.finditer(r'\{"sids"[^{}]*\}', text):
        x = json.loads(m[0])
        sid = next((s[:-2] for s in x["sids"] if s.endswith(" 6") and s[:-2] in known), None)
        if sid and "tzo" in x:
            out |= {s[:-2]: (sid, round(x["tzo"])) for s in x["sids"] if s.endswith(" 5")}
    return out


def tenths(group: str) -> float:
    return (-1 if group[0] == "1" else 1) * int(group[1:]) / 10


def parse(text: str, signs: dict[str, tuple[str, int]], hour: datetime) -> list[tuple]:
    """(station, hours from UTC, time, temperature, six-hour high, six-hour low) of one hour's file."""
    out = {}
    for m in REPORT.finditer(text):
        if m[1] not in signs:
            continue
        at = next((d for d in (hour, hour - timedelta(days=1)) if f"{d:%d}" == m[2]), None)
        if at is None or int(m[3]) > 23 or int(m[4]) > 59:
            continue
        at = at.replace(hour=int(m[3]), minute=int(m[4]))
        if abs(at - hour) > timedelta(hours=2):
            continue
        high = low = None
        if (at + timedelta(minutes=59)).hour % 6 == 0 and at.minute >= 45:
            high = next((tenths(g[1:]) for g in m[7].split() if re.fullmatch(r"1[01]\d{3}", g)), None)
            low = next((tenths(g[1:]) for g in m[7].split() if re.fullmatch(r"2[01]\d{3}", g)), None)
        out[m[1], at] = (*signs[m[1]], f"{at:%Y%m%d%H%M}", tenths(m[6]), high, low)
    return list(out.values())


def reports(ids: list[str], now: datetime, held: dict) -> list[tuple]:
    """The reports of the hours the gateway still has and of those in `held`, which keeps two days and a half."""
    top = now.replace(minute=0, second=0, microsecond=0)
    hours = [top - timedelta(hours=h) for h in range(23)]
    need = [h for h in hours if f"{h:%Y%m%d%H}" not in held or top - h <= timedelta(hours=LATE)]
    signs = call_signs(ids)
    with ThreadPoolExecutor(4) as pool:
        for h, text in zip(need, pool.map(lambda h: read(f"{CYCLES}{h:%H}Z.TXT"), need), strict=True):
            if got := parse(text, signs, h):
                held[f"{h:%Y%m%d%H}"] = got
    for k in [k for k in held if k < f"{top - timedelta(hours=60):%Y%m%d%H}"]:
        del held[k]
    rows = [r for rs in held.values() for r in rs]
    print(f"{len({r[0] for r in rows})} US airports, {len(rows)} reports; {len(need)} files read", flush=True)
    return rows
