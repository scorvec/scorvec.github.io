"""The dated answers in the pages' own text: what the forecasts say today, in one or two sentences of HTML.

The forecast pages draw their numbers with scripts, so a reader without scripts (a search engine, an AI search that
quotes the page it cites) finds no answer in them. A page marks the place with an element

    <p data-now="ssw" hidden></p>

and build_site.py calls fill() on the assembled pages at every deploy: the element gets the sentence and loses
`hidden`. The sentences come from the products' published data files, so they are as new as the figures. A line whose
data are missing, older than MAX_AGE days or out of season is not written, and the element keeps what the page gave it.
"""

from __future__ import annotations

import datetime as dt
import json
import math
import os
import re
import sys
from pathlib import Path

MAX_AGE = 4  # days
SSW = "assets/sst/data/ssw_summary.json"
SUBS = "assets/sst/data/runs/vortex_aifssubs.json"
RMM = "assets/mjo/runs_rmm.json"
CPC = "assets/sst/data/cpc_official.json"
OISST = "assets/sst/data/enso_daily.json"
MONTHS = [dt.date(2000, m, 1).strftime("%B") for m in range(1, 13)]
# AIFS-SUBS starts (month, day) its hindcast covers with the whole run inside the season of sudden warmings. Of those
# 280 hindcast members (7 start dates, 20 years, 2 members) 49 % have easterlies at 60N, 10 hPa on some day.
SUBS_FROM, SUBS_TO = (12, 22), (2, 2)
PHASES = {
    1: "Africa and the western Indian Ocean",
    2: "the Indian Ocean",
    3: "the Indian Ocean",
    4: "the Maritime Continent",
    5: "the Maritime Continent",
    6: "the western Pacific",
    7: "the western Pacific",
    8: "the Western Hemisphere",
}


def _time(s: str) -> dt.datetime:
    """'2026-12-23 12Z' or '2026-12-23T12' -> its time."""
    return dt.datetime.strptime(s.replace(" ", "T").rstrip("Z"), "%Y-%m-%dT%H").replace(tzinfo=dt.UTC)


def _day(t: dt.datetime, year: bool = False) -> str:
    return f"{t.day} {t:%B}" + (f" {t.year}" if year else "")


def _pct(x: float) -> str:
    return f"{100 * x:.0f}&nbsp;%"


def _fresh(t: dt.datetime, now: dt.datetime) -> bool:
    return now - t <= dt.timedelta(days=MAX_AGE)


def _subs_ssw(root: Path, now: dt.datetime) -> str:
    """AIFS-SUBS to day 46: the share of members with a warming, beside the share its hindcast has."""
    run = json.loads((root / SUBS).read_text())["runs"][-1]
    init, valid = _time(run["init"]), run["valid"]
    if not _fresh(init, now) or not ((init.month, init.day) >= SUBS_FROM or (init.month, init.day) <= SUBS_TO):
        return ""
    members = run["u10_members"]
    share = sum(any(u is not None and u < 0 for u in m) for m in members) / len(members)
    return (
        f" In the longer AIFS-SUBS run it does so at some point by {_day(_time(valid[-1]))} in {_pct(share)} of "
        f"{len(members)} members, against about half in the model&rsquo;s runs of past winters."
    )


def ssw(root: Path, now: dt.datetime) -> str | None:
    doc = json.loads((root / SSW).read_text())
    init, share = _time(doc["newest_init"]), doc["ssw"]["share_mean"]
    if share is None or not doc["ssw_season"] or not _fresh(init, now):
        return None
    says = (
        "no sudden stratospheric warming is forecast"
        if share < 0.05
        else "a sudden stratospheric warming is forecast by a minority of ensemble members"
        if share < 0.3
        else "a sudden stratospheric warming is possible"
        if share < 0.6
        else "a sudden stratospheric warming is likely"
    )
    names = [doc["names"][m] for m in doc["ssw"]["models"]]
    line = (
        f"As of {_day(init, True)}, {says} in the next 15 days: the zonal-mean zonal wind at 60°N, 10&nbsp;hPa turns easterly in "
        f"{_pct(share)} of members on average ({', '.join(names)})."
    )
    return line + _subs_ssw(root, now)


def mjo(root: Path, now: dt.datetime) -> str | None:
    doc = json.loads((root / RMM).read_text())
    at, r1, r2 = doc["obs"][-1][:3]
    t, amp = _time(at), math.hypot(r1, r2)
    if not _fresh(t, now):
        return None
    if amp < 1:
        line = (
            f"As of {_day(t, True)}, there is no active MJO: the observed index has an amplitude of {amp:.1f}, below "
            "the 1.0 that counts as active, so it has no phase."
        )
    else:
        ph = math.floor((math.degrees(math.atan2(r2, r1)) + 180) / 45) % 8 + 1
        line = f"As of {_day(t, True)}, the MJO is active in phase {ph}, over {PHASES[ph]}, with an amplitude of {amp:.1f}."
    shares, when = [], t + dt.timedelta(days=10)
    for key, name in (("aifs", "AIFS-ENS"), ("ifs", "IFS-ENS")):
        run = doc["runs"][key][-1]
        lead = [i for i, v in enumerate(run["t"]) if _time(v).date() == when.date()]
        if lead and _fresh(_time(run["init"]), now):
            shares.append(f"{_pct(sum(p[lead[0]] for p in run['raw']['s']) / 100)} of {name} members")
    if shares:
        line += f" It is forecast to be active on {_day(when)} by {' and '.join(shares)}."
    return line


def _season(key: str) -> str:
    """A season's centre month, '2026-10' -> 'September–November 2026'."""
    y, m = int(key[:4]), int(key[5:])
    return f"{MONTHS[m - 2]}–{MONTHS[m % 12]} {y + (m == 12)}"


def _strength(v: float) -> str:
    """The event's class on RONI, as on the monitor."""
    a = abs(v)
    if a < 0.5:
        return "neutral, neither El Niño nor La Niña"
    name = "weak" if a < 1 else "moderate" if a < 1.5 else "strong" if a < 2 else "very strong"
    return f"in a {name} {'El Niño' if v > 0 else 'La Niña'}"


def enso(root: Path, now: dt.datetime) -> str | None:
    """CPC's newest RONI, and the event's strength now: graded on the monitor's estimate of the season after it, the
    OISST value less what it ran above CPC's in the newest season both have (onCpc in scripts/sst/pages/enso.html)."""
    cpc, day = json.loads((root / CPC).read_text()), json.loads((root / OISST).read_text())
    t = _time(day["latest"]["date"] + "T00")
    if not _fresh(t, now):
        return None
    official, est = cpc["roni_2dp"], dict(zip(day["monthly"]["months"], day["monthly"]["roni"], strict=True))
    last, new = max(official), day["latest"]["oni_month"]
    both = max(k for k in est if k in official and est[k] is not None)
    v = est[new] - (est[both] - official[both]) if new > last else official[last]
    return (
        f"As of {_day(t, True)}, the tropical Pacific is {_strength(v)}. The official index (RONI, from NOAA&rsquo;s "
        f"Climate Prediction Center) was {official[last]:+.2f}&nbsp;°C for {_season(last)}."
    )


LINES = {"enso": (enso, (CPC, OISST)), "ssw": (ssw, (SSW, SUBS)), "mjo": (mjo, (RMM,))}
_SLOT = re.compile(r'<p\b([^>]*\bdata-now="(\w+)"[^>]*)>.*?</p>', re.S)


def fill(out: Path, now: dt.datetime | None = None) -> int:
    """Write the lines into every page of the assembled site at `out`; the number of places filled. A page filled is
    dated by the newer of its own time and its data's."""
    now = now or dt.datetime.now(dt.UTC)
    said: dict[str, str | None] = {}
    for key, (line, _) in LINES.items():
        try:
            said[key] = line(out, now)
        except (OSError, ValueError, KeyError, IndexError, TypeError) as e:
            said[key] = None
            print(f"::warning::no '{key}' line for the pages ({type(e).__name__}: {e})", file=sys.stderr)
    n = 0
    for page in [*out.glob("*.html"), *out.glob("topics/*.html")]:
        text = page.read_text()
        keys = [k for _, k in _SLOT.findall(text) if said.get(k)]
        if not keys:
            continue
        times = [page.stat().st_mtime, *((out / f).stat().st_mtime for k in keys for f in LINES[k][1])]
        page.write_text(
            _SLOT.sub(
                lambda m: f"<p{m[1].replace(' hidden', '')}>{said[m[2]]}</p>" if said.get(m[2]) else m[0],
                text,
            )
        )
        os.utime(page, (max(times), max(times)))
        n += len(keys)
    return n
