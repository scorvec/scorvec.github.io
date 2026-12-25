#!/usr/bin/env python3
"""The polar vortex through the winter from every member of every C3S system, day by day: the data.

u at 10 hPa, 90-30N on a 2-degree grid, at 00 UTC each day from the nominal start to 30 April, for the systems on
the site's seasonal pages (SEAS5 has its own files: seas5_ssw.py). Two kinds of table, both zonal means:

    fc_<system>_<YYYYMM>_p<k>.npz        an issue's members
    hc_<system>_<MM>_<y0>-<y1>_p<k>.npz  the same start month in the 1993-2016 hindcast

A lagged system's members start on several days: the hindcast on a few fixed days before the 1st (START_DAYS), the
real-time ensemble on every day of the month before it. The CDS files each member under the day it started, so those
days are asked for (one part k per calendar month, or per run of LAG_CHUNK days), and every member is stored by valid
date. A table is kept only if it is whole: every member has every day, one field each.

A request waits hours in the CDS queue and runs in minutes to hours, so requests are few and large (HC_YEARS winters
each), as many are kept in the queue as the CDS allows, and each table goes to the release as it lands. A run that ends while
requests are queued leaves the jobs on the key and the next run takes it over.

    python c3s_vortex.py owed --have names.txt     # tables still missing, in the order they are fetched
    python c3s_vortex.py fetch --until EPOCH       # fetch them, starting nothing after EPOCH
"""

from __future__ import annotations

import argparse
import datetime as dt
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import cds_seq
from cds_seq import available

DATASET = "seasonal-original-pressure-levels"
RAW = HERE / "data" / "c3s" / "vortex"
TABLES = Path(os.environ.get("C3SVX_DIR", RAW / "tables"))
TAG = os.environ.get("C3SVX_TAG", "")  # release each table is uploaded to
LATS = np.arange(90.0, 29.0, -2.0)
AREA, GRID = [90, -180, 30, 180], [2.0, 2.0]
WINTERS = (1993, 2016)
HC_YEARS = 12  # hindcast winters in one request
ISSUES = (9, 10, 11, 12, 1, 2)  # start months with a winter ahead
LAG_CHUNK = {"jma_4": 10}  # start days per request of a real-time ensemble with five members a day

# key: (centre, system, name, last step in the catalogue)
SYSTEMS = {
    "mf_9": ("meteo_france", "9", "Météo-France", 4344),
    "dwd_22": ("dwd", "22", "DWD", 4344),
    "cmcc_4": ("cmcc", "4", "CMCC", 4344),
    "eccc_4": ("eccc", "4", "ECCC (GEM5-NEMO)", 4344),
    "eccc_5": ("eccc", "5", "ECCC (CanESM5)", 4344),
    "ukmo_610": ("ukmo", "610", "UKMO", 4344),
    "jma_4": ("jma", "4", "JMA", 4344),
}
LAGGED = {"ukmo_610": 30, "jma_4": 30}  # days of starts in a real-time ensemble, the 1st included


# hindcast start days in the month before the nominal start (UKMO also starts on the 1st)
def before(key: str, month: int) -> list[int]:
    if key == "ukmo_610":
        return [9, 17, 25]
    return {1: [16, 31], 9: [13, 28], 10: [13, 28], 11: [12, 27], 12: [12, 27]}[month]


def first(year: int, month: int) -> dt.date:
    return dt.date(year, month, 1)


def winter_end(start: dt.date) -> dt.date:
    return dt.date(start.year + (start.month > 4), 4, 30)


def ndays(start: dt.date) -> int:
    return (winter_end(start) - start).days + 1


def _request(key: str, years: list[int], month: int, days: list[int], start: dt.date) -> dict:
    """00 UTC every day from the nominal start to 30 April (the longest winter's, for several years)."""
    centre, system, _, last = SYSTEMS[key]
    y = max(years, key=lambda x: ndays(first(x + (start.month < month), start.month)))
    start = first(y + (start.month < month), start.month)
    h0 = max(24, (start - dt.date(y, month, max(days))).days * 24)
    h1 = min(last, (winter_end(start) - dt.date(y, month, min(days))).days * 24)
    return {
        "originating_centre": centre,
        "system": system,
        "variable": ["u_component_of_wind"],
        "pressure_level": ["10"],
        "year": [str(x) for x in years],
        "month": [f"{month:02d}"],
        "day": [f"{d:02d}" for d in days],
        "leadtime_hour": [str(h) for h in range(h0, h1 + 1, 24)],
        "area": AREA,
        "grid": GRID,
        "data_format": "grib",
    }


def issue_units(issue: str) -> list[dict]:
    start = first(int(issue[:4]), int(issue[4:]))
    out = []
    for key in SYSTEMS:
        days = sorted(start - dt.timedelta(days=i) for i in range(LAGGED.get(key, 1)))
        parts: list[list[dt.date]] = []
        for d in days:
            new = not parts or d.month != parts[-1][0].month or len(parts[-1]) == LAG_CHUNK.get(key, 31)
            if new:
                parts.append([])
            parts[-1].append(d)
        for k, p in enumerate(parts):
            req = _request(key, [p[0].year], p[0].month, [d.day for d in p], start)
            out.append({"name": f"fc_{key}_{issue}_p{k}", "month": start.month, "req": req})
    return out


def hindcast_units(month: int) -> list[dict]:
    """Systems with one start day first: a part of a lagged system is of no use without its others."""
    out = []
    prev = (month - 2) % 12 + 1
    for key in sorted(SYSTEMS, key=lambda k: k in LAGGED):
        parts = [(month, [1])] if key != "jma_4" else []
        if key in LAGGED:
            parts.insert(0, (prev, before(key, prev)))
        for k, (m, days) in enumerate(parts):
            for y0 in range(WINTERS[0], WINTERS[1] + 1, HC_YEARS):
                ys = list(range(y0, min(y0 + HC_YEARS, WINTERS[1] + 1)))
                years = [y - (m > month) for y in ys]
                req = _request(key, years, m, days, first(ys[0], month))
                out.append({"name": f"hc_{key}_{month:02d}_{ys[0]}-{ys[-1]}_p{k}", "month": month, "req": req})
    return out


def newest_issue(today: dt.date) -> str:
    """This month's issue once the catalogue lists it for Météo-France, else last month's."""
    if available(DATASET, issue_units(f"{today:%Y%m}")[0]["req"]):
        return f"{today:%Y%m}"
    return f"{first(today.year, today.month) - dt.timedelta(days=1):%Y%m}"


def wanted(issue: str) -> list[dict]:
    """The issue, the hindcast it is read against, then the next issue's hindcast, so that is ready when it is out."""
    m = int(issue[4:])
    out = []
    if m in ISSUES:
        out += issue_units(issue) + hindcast_units(m)
    if m % 12 + 1 in ISSUES:
        out += hindcast_units(m % 12 + 1)
    return out


# ── GRIB to table ────────────────────────────────────────────────────────────
def reduce(grib: Path, month: int, last: int) -> dict:
    """Zonal means u[member, day, lat] by valid date (day 0 = the nominal 1st); raises unless every member
    has every day from its start, or the nominal one, to 30 April or the last step asked for."""
    import eccodes

    recs: dict[tuple[int, int], dict[int, np.ndarray]] = {}
    with open(grib, "rb") as fh:
        while (h := eccodes.codes_grib_new_from_file(fh)) is not None:
            try:
                get = lambda k, h=h: eccodes.codes_get(h, k)  # noqa: E731
                ni, nj = int(get("Ni")), int(get("Nj"))
                la1, la2 = get("latitudeOfFirstGridPointInDegrees"), get("latitudeOfLastGridPointInDegrees")
                if (
                    int(get("level")) != 10
                    or int(get("dataTime")) != 0
                    or nj != len(LATS)
                    or (la1, la2) != (90.0, 30.0)
                ):
                    raise ValueError(f"unexpected field: level {get('level')}, rows {la1}..{la2} ({nj})")
                v = eccodes.codes_get_values(h).reshape(nj, ni)
                lo1, lo2 = get("longitudeOfFirstGridPointInDegrees"), get("longitudeOfLastGridPointInDegrees")
                if abs((lo2 - lo1) % 360) < 1e-3:  # 180W and 180E are the same column
                    v = v[:, :-1]
                m = recs.setdefault((int(get("dataDate")), int(get("number"))), {})
                step = int(get("endStep"))
                if step in m:
                    raise ValueError("a field appears twice")
                m[step] = v.mean(axis=1)
            finally:
                eccodes.codes_release(h)
    if not recs:
        raise ValueError("no fields")
    keys = sorted(recs)
    starts = []
    for d, _ in keys:
        y, m, day = d // 10000, d // 100 % 100, d % 100
        starts.append(first(y + (m > month), month) if (m, day) != (month, 1) else dt.date(y, month, 1))
    u = np.full((len(keys), max(ndays(s) for s in starts), len(LATS)), np.nan, np.float32)
    for i, (key, start) in enumerate(zip(keys, starts)):
        init = dt.date(key[0] // 10000, key[0] // 100 % 100, key[0] % 100)
        for step, zm in recs[key].items():
            day = (init + dt.timedelta(hours=step) - start).days
            if 0 <= day < ndays(start):
                u[i, day] = zm
        row = np.isfinite(u[i]).all(axis=1)
        got = np.flatnonzero(row)
        lo, hi = max(0, (init - start).days + 1), min(ndays(start) - 1, (init - start).days + last // 24)
        if not len(got) or got[0] > lo or got[-1] < hi or not row[got[0] : got[-1] + 1].all():
            raise ValueError(f"member {key}: {len(got)} days, not whole")
    if np.nanmax(np.abs(u)) >= 150:
        raise ValueError(f"wind out of range: {np.nanmax(np.abs(u)):.0f} m/s")
    return {
        "u": u,
        "lats": LATS,
        "init": np.array([k[0] for k in keys]),
        "number": np.array([k[1] for k in keys]),
        "start": np.array([s.year * 100 + s.month for s in starts]),
    }


def upload(path: Path) -> None:
    if TAG:
        gh = os.environ.get("GH_BIN") or shutil.which("gh") or "gh"
        repo = os.environ.get("GITHUB_REPOSITORY", "scorvec/scorvec.github.io")
        cmd = [gh, "release", "upload", TAG, "--repo", repo, "--clobber", str(path)]
        for _ in range(3):
            r = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if r.returncode == 0:
                return
            time.sleep(20)
        print(f"::warning::{path.name} not uploaded: {r.stderr.strip()[:200]}", flush=True)


def keep(u: dict, grib: Path) -> bool:
    """A finished request's table, written and uploaded; False when the file is not whole."""
    try:
        t = reduce(grib, u["month"], int(u["req"]["leadtime_hour"][-1]))
    except ValueError as e:
        print(f"::warning::{u['name']} not used: {e}", flush=True)
        return False
    table = TABLES / f"{u['name']}.npz"
    np.savez_compressed(table, **t)
    print(f"  {u['name']}: {len(t['init'])} members kept", flush=True)
    upload(table)
    return True


def fetch(issue: str, until: float) -> int:
    """Keep the CDS queue as full as it allows: requests are sent in order until one is rejected because the queue is
    full, finished ones are downloaded as they come, and the freed places are filled again."""
    TABLES.mkdir(parents=True, exist_ok=True)
    RAW.mkdir(parents=True, exist_ok=True)
    todo = [u for u in wanted(issue) if not (TABLES / f"{u['name']}.npz").exists()]
    todo = [u for u in todo if available(DATASET, u["req"]) is not False]
    print(f"issue {issue}: {len(todo)} table(s) to fetch", flush=True)
    client = cds_seq._client()
    jobs: dict[str, tuple[dict, object]] = {}
    tries: dict[str, int] = {}
    lost: list[str] = []
    for u in list(todo):  # jobs an earlier run left on the key
        if (remote := cds_seq.adopt(client, DATASET, u["req"])) is not None:
            print(f"{u['name']}: taking over job {remote.request_id} ({remote.status})", flush=True)
            jobs[u["name"]] = (u, remote)
            todo.remove(u)
    full_until = 0.0  # nothing is sent before this time, or before a job finishes, once the queue is full
    filled, free = False, 0  # once the queue has been full: a request per freed place, else one at a time to try it
    while jobs or (todo and time.time() < until):
        while todo and full_until <= time.time() < until:
            u = todo.pop(0)
            jobs[u["name"]] = (u, client.submit(DATASET, u["req"]))
            print(f"{u['name']}: sent", flush=True)
            time.sleep(8)  # a full queue rejects within seconds
            if filled:
                free = max(0, free - 1)
                full_until = 0.0 if free else time.time() + 600
            elif jobs[u["name"]][1].status == "rejected":
                break
        for name, (u, remote) in list(jobs.items()):
            try:
                status = remote.status
                if status == "successful":
                    grib = RAW / f"{name}.grib"
                    remote.download(str(grib))
                    if not keep(u, grib):
                        lost.append(name)
                elif status not in ("failed", "rejected", "dismissed"):
                    continue
            except Exception as e:  # noqa: BLE001  a status check or download that fails is tried again
                tries[name] = tries.get(name, 0) + 1
                print(f"  {name}: {str(e)[:150]}", flush=True)
                if tries[name] < 10:
                    continue
                status = "lost"
            del jobs[name]
            if status == "successful":
                full_until, free = 0.0, free + 1
                continue
            why = "" if status == "lost" else cds_seq._reason(remote, status)
            if cds_seq.FULL in why:
                todo.insert(0, u)
                full_until, filled, free = time.time() + 600, True, 0
                print(f"  queue full with {len(jobs)} job(s) in it; {len(todo)} request(s) wait", flush=True)
                continue
            tries[name] = tries.get(name, 0) + 1
            print(f"::warning::{name} {status}: {why}", flush=True)
            (todo if tries[name] < 3 else lost).append(u if tries[name] < 3 else name)
        time.sleep(30)
    print(f"still owed: {', '.join([u['name'] for u in todo] + lost) or 'nothing'}", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("cmd", choices=["owed", "fetch"])
    ap.add_argument("--issue", help="YYYYMM (default: the newest the CDS lists)")
    ap.add_argument("--have", type=Path, help="owed: a file of the release's asset names")
    ap.add_argument("--until", type=float, default=float("inf"), help="fetch: epoch seconds")
    a = ap.parse_args()
    issue = a.issue or newest_issue(dt.datetime.now(dt.UTC).date())
    if a.cmd == "fetch":
        return fetch(issue, a.until)
    have = set(a.have.read_text().split()) if a.have else set()
    for u in wanted(issue):
        if f"{u['name']}.npz" not in have:
            print(u["name"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
