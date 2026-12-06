#!/usr/bin/env python3
"""The Storms view's track record: how well each ensemble called a strong cyclone centre nearby on each day, against
ERA5 run through the same tracker (ensmaps_cyclones).

The event, as the view's chance maps draw it: a strong centre (on a track of at least MIN_HOURS that reaches STRONG
hPa north of STRONG_LAT, the centre itself at STRONG hPa or lower) within RADIUS_KM of a 0.5-degree point at any of a
day's four steps, 06 to 24 UTC. Every run is archived as it is made, in the verification database's releases
verify-track-YYYY-MM (scripts/verify/verifydb.sh), from START on (nothing earlier was kept):
    storm-ens-<model>_<init>.npz   a run's strong tracks (`archive` here, from its cyclones.json): every member's
                                   centres, step by step
    era5-storm_<day>.npz           ERA5's strong centres' footprint on the day (`truth` here, from ARCO): its 6-hourly
                                   sea-level pressure averaged onto the 0.5-degree grid as the members' is
                                   (ensmaps.to_half), tracked from WINDOW_BEFORE days before to WINDOW_AFTER days
                                   after, so a track's strength is judged on as much of its life as a run sees

    python storm_track.py archive --cyclones RUN/cyclones.json --model ifs --out DIR
    python storm_track.py truth --have have.txt --out DIR
    python storm_track.py truth --first 20261201 --last 20261201 --out DIR    (a check of the reader)
    python storm_track.py score --db DIR --out assets/models/storm_track.json

The score: per ensemble and lead day (the 00 UTC runs; day 1 = the run's first day, steps 6 to 24), the Brier score of
the members' share against ERA5's footprint over 20-85N (weighted by the cosine of latitude), as a skill score
against ERA5's own frequency of the event at each point in that calendar month (from every ERA5 day the database
holds: in-sample, which makes the reference harder to beat while the record is short). Intervals: moving blocks of
BLOCK run days, resampled; a cell is published only with at least MIN_DAYS run days, and only when it differs from
zero at a 5 % false discovery rate over every cell tested (Benjamini-Hochberg on the bootstrap's two-sided p-values).
"""

from __future__ import annotations

import pyproj  # noqa: F401  (load pyproj's libproj before eccodes)

import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "lib"))
import ensmaps_cyclones as C
from blockboot import skill_boot

START = pd.Timestamp("2026-12-06")  # the archive's first run
LEADS = (1, 2, 3, 5, 7, 10)  # days
WINDOW_BEFORE, WINDOW_AFTER = 4, 5  # days of ERA5 tracked either side of a day
BLOCK = 5
MIN_DAYS = 30
NBOOT = 4000
FDR = 0.05
ARCO = "gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3"
LABELS = {"ifs": "IFS-ENS", "aifs": "AIFS-ENS", "gefs": "GEFS", "geps": "GEPS"}
FORECAST = re.compile(r"^storm-ens-([a-z]+)_(\d{10})\.npz$")
TRUTH = re.compile(r"^era5-storm_(\d{8})\.npz$")
CELLS = C.LAT.size * C.LON.size


def forecast_name(model, init) -> str:
    return f"storm-ens-{model}_{init:%Y%m%d%H}.npz"


def truth_name(day) -> str:
    return f"era5-storm_{day:%Y%m%d}.npz"


def day_of(valid):
    """The day a valid time's step counts in (06 UTC to 00 UTC the next day, as the chance maps' days)."""
    return (pd.Timestamp(valid) - pd.Timedelta(hours=6)).normalize()


def hits(rows, init, n):
    """A run's strong centres -> {(member, day): [(lat, lon), ...]} at STRONG hPa or lower; rows (k, 5): member, step,
    lat, lon, hPa."""
    out: dict = {}
    for m, s, la, lo, p in rows:
        if p <= C.STRONG and 0 <= m < n:
            out.setdefault((int(m), day_of(init + pd.Timedelta(hours=float(s)))), []).append((la, lo))
    return out


def archive(a) -> None:
    """A run's cyclones.json -> its strong tracks' centres, for the database."""
    doc = json.loads(Path(a.cyclones).read_text())
    init = pd.Timestamp(doc["init"].replace("Z", "")).tz_localize(None)
    rows = [(t["m"], s, la, lo, p) for t in doc["tracks"] for s, la, lo, p in zip(t["t"], t["lat"], t["lon"], t["p"])]
    a.out.mkdir(parents=True, exist_ok=True)
    out = a.out / forecast_name(a.model, init)
    np.savez_compressed(
        out,
        rows=np.array(rows, np.float32).reshape(-1, 5),
        members=np.array(int(doc["members"])),
        meta=np.array(json.dumps(dict(model=a.model, init=f"{init:%Y-%m-%dT%HZ}", rules=doc["rules"]))),
    )
    print(f"archived {out.name}: {len(doc['tracks'])} strong tracks, {doc['members']} members", flush=True)


# ── ERA5 ──────────────────────────────────────────────────────────────────────────────────────────────────────────
def truth(a) -> None:
    """ERA5's footprint on each day from START that ARCO holds with WINDOW_AFTER days after, and the database lacks."""
    import ensmaps as M
    import xarray as xr

    have = set(Path(a.have).read_text().split()) if a.have else set()
    a.out.mkdir(parents=True, exist_ok=True)
    ds = xr.open_zarr(ARCO, chunks=None, storage_options={"token": "anon"})
    stop = pd.Timestamp(ds.attrs["valid_time_stop_era5t"])
    last = stop.floor("D") - pd.Timedelta(days=WINDOW_AFTER)
    print(f"ARCO holds ERA5 to {stop:%Y-%m-%d %H}Z: days to {last:%Y-%m-%d} have {WINDOW_AFTER} days after", flush=True)
    first = pd.Timestamp(a.first) if a.first else START
    last = min(last, pd.Timestamp(a.last)) if a.last else last
    days = [d for d in pd.date_range(first, last, freq="D") if truth_name(d) not in have][: a.max_days]
    if not days:
        print("nothing to add", flush=True)
        return
    t0 = time.time()
    span = pd.date_range(
        days[0] - pd.Timedelta(days=WINDOW_BEFORE), days[-1] + pd.Timedelta(days=WINDOW_AFTER + 1), freq="6h"
    )
    zs = ds["geopotential_at_surface"]
    zs = (zs.isel(time=0) if "time" in zs.dims else zs).values / 9.80665  # m

    def grid(x):  # ERA5's columns start at 0E, the 0.5-degree grid's at 180W
        return M.to_half(np.roll(x, x.shape[-1] // 2, axis=-1), 0.25)

    high = grid((zs > M.HIGH_M).astype(np.float32)) > 0.5  # as ensmaps marks the members' high ground
    found = {}
    for t in span:
        p = ds["mean_sea_level_pressure"].sel(time=t).values / 100.0
        if not np.isfinite(p).all() or not 900.0 < float(np.median(p)) < 1100.0:
            print(f"::warning::ERA5 sea-level pressure at {t:%Y-%m-%d %H}Z is incomplete or out of range", flush=True)
            continue
        found[int((t - span[0]) / pd.Timedelta(hours=1))] = C.centres(grid(p), high)
    tracks = [C.smoothed(t) for t in C.link(found) if C.strong(t)]
    rows = [(0, s, *x) for t in tracks for s, x in zip(t["t"], t["x"])]
    got = hits(rows, span[0], 1)
    print(
        f"ERA5 {span[0]:%Y-%m-%d} to {span[-1]:%Y-%m-%d}: {len(found)} times, {len(tracks)} strong tracks ({time.time() - t0:.0f} s)",
        flush=True,
    )
    for day in days:
        need = [day + pd.Timedelta(hours=h) for h in (6, 12, 18, 24)]
        if not all(int((t - span[0]) / pd.Timedelta(hours=1)) in found for t in need):
            print(f"::warning::ERA5 {day:%Y-%m-%d}: a step is missing; for the next pass", flush=True)
            continue
        pts = got.get((0, day), [])
        foot = C.footprint(np.array(pts)) if pts else np.zeros((C.LAT.size, C.LON.size), bool)
        np.savez_compressed(
            a.out / truth_name(day),
            foot=np.packbits(foot.ravel()),
            centres=np.array(pts, np.float32).reshape(-1, 2),
            meta=np.array(
                json.dumps(dict(source="ERA5 (ERA5T while preliminary) from ARCO", arco_stop=f"{stop:%Y-%m-%dT%H}"))
            ),
        )
        print(
            f"  {day:%Y-%m-%d}: {len(pts)} strong centres, {foot[C.ROWS].mean():.1%} of 20-85N within {C.RADIUS_KM:.0f} km",
            flush=True,
        )


# ── scores ────────────────────────────────────────────────────────────────────────────────────────────────────────
def score(a) -> None:
    from quantmet.stats import benjamini_hochberg as bh

    obs, runs = {}, {}
    for p in sorted(a.db.glob("*.npz")):
        if m := TRUTH.match(p.name):
            with np.load(p) as z:
                obs[pd.Timestamp(m[1])] = (
                    np.unpackbits(z["foot"], count=CELLS).astype(bool).reshape(C.LAT.size, C.LON.size)[C.ROWS]
                )
        elif (m := FORECAST.match(p.name)) and m[2].endswith("00"):
            with np.load(p) as z:
                runs[(m[1], pd.Timestamp(f"{m[2][:8]}T00"))] = (z["rows"], int(z["members"]))
    w = np.cos(np.deg2rad(C.LAT[C.ROWS]))[:, None] * np.ones(C.LON.size)
    w /= w.sum()
    clim = {mon: np.mean([o for d, o in obs.items() if d.month == mon], axis=0) for mon in {d.month for d in obs}}
    rng = np.random.default_rng(20261206)
    cells = []
    for model in LABELS:
        mine = {init: v for (mod, init), v in runs.items() if mod == model}
        for lead in LEADS:
            days, bs, ref = [], [], []
            for init, (rows, n) in mine.items():
                day = init + pd.Timedelta(days=lead - 1)
                if day not in obs:
                    continue
                got = hits(rows, init, n)
                share = np.zeros(obs[day].shape)
                for mem in range(n):
                    if (mem, day) in got:
                        share += C.footprint(np.array(got[(mem, day)]))[C.ROWS]
                f, o, c = share / n, obs[day].astype(float), clim[day.month]
                days.append((init - START).days)
                bs.append(float((w * (f - o) ** 2).sum()))
                ref.append(float((w * (c - o) ** 2).sum()))
            if len(set(days)) < MIN_DAYS:
                continue
            bss, rep = skill_boot(days, bs, ref, rng, BLOCK, NBOOT)
            p = min(1.0, 2 * min((rep <= 0).mean(), (rep >= 0).mean()))
            lo, hi = np.percentile(rep, [2.5, 97.5])
            cells.append(dict(model=model, lead=lead, bss=bss, lo=lo, hi=hi, p=p, runs=len(days)))
    keep = set(np.flatnonzero(bh(np.array([c["p"] for c in cells]), FDR))) if cells else set()
    models = []
    for model, label in LABELS.items():
        row = {
            str(c["lead"]): {x: round(float(c[x]), 2) for x in ("bss", "lo", "hi")} | {"runs": c["runs"]}
            for j, c in enumerate(cells)
            if c["model"] == model and j in keep
        }
        if row:
            models.append(dict(key=model, label=label, cells=row))
    inits = sorted({i for _, i in runs})
    doc = {
        "generated": time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()),
        "leads": list(LEADS),
        "first_run": f"{inits[0]:%Y-%m-%dT%HZ}" if inits else None,
        "last_run": f"{inits[-1]:%Y-%m-%dT%HZ}" if inits else None,
        "era5_to": f"{max(obs):%Y-%m-%d}" if obs else None,
        "tested": len(cells),
        "models": models,
    }
    a.out.write_text(json.dumps(doc, separators=(",", ":")))
    print(
        f"{len(runs)} runs at 00Z, ERA5 to {doc['era5_to']}: {len(cells)} cells with enough runs, {len(keep)} significant",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("archive", help="a run's strong tracks for the database")
    s.add_argument("--cyclones", required=True, help="the run's cyclones.json")
    s.add_argument("--model", required=True, choices=sorted(LABELS))
    s.add_argument("--out", type=Path, required=True)
    t = sub.add_parser("truth", help="ERA5's days the database lacks")
    t.add_argument("--have", help="the database's file names, one a line (verifydb.sh list)")
    t.add_argument("--out", type=Path, required=True)
    t.add_argument("--max-days", type=int, default=31)
    t.add_argument(
        "--first", help="YYYYMMDD, default the archive's start (a day before it: a check, not for the database)"
    )
    t.add_argument("--last", help=f"YYYYMMDD, default ARCO's last day with {WINDOW_AFTER} days after")
    c = sub.add_parser("score", help="the track record from the database's files")
    c.add_argument("--db", type=Path, required=True)
    c.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    {"archive": archive, "truth": truth, "score": score}[a.cmd](a)


if __name__ == "__main__":
    main()
