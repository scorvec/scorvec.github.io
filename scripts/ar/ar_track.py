#!/usr/bin/env python3
"""The atmospheric rivers' track record: how well each model and ensemble called a river at the coastal points
(arlib.coast_points) 3, 5 and 7 days ahead, against ERA5 run through the same detector (ardetect).

Every run is archived as it is made, in the verification database's releases verify-ar-YYYY-MM
(scripts/verify/verifydb.sh), from 3 Dec 2026 on (nothing earlier was kept):
    ar-det-<model>_<init>.npz   a model's run (ar_det.py), 6-hourly to day 7
    ar-ens-<system>_<init>.npz  an ensemble's (ar_ens.py), every member, 6-hourly to day 15
    era5-ar_<day>.npz           ERA5 at 00, 06, 12 and 18Z (`truth` here, from ARCO): IVT from 1000 to 300 hPa on its
                                pressure levels, integrated as the models' are (arlib.integrate), its rivers on the
                                detection grid, and the IVT components there
each with the IVT at the points and along the coastal transect (arlib.transect) and whether they are in a river
(ardetect.near: in one or within a cell of the 0.5-degree grid). Runs from 31 Dec 2026 on follow their rivers from step
to step (ardetect.rivers, `rule` in the file's notes); the runs before it, and ERA5's own files, judge every time alone
(ardetect.objects). Each is scored against ERA5 judged its own way, from the components in ERA5's files.

    python ar_track.py truth --have have.txt --out DIR      ERA5's days that ARCO holds and the database lacks
    python ar_track.py truth --first 20241120 --last 20241120 --out DIR     one day, as a check of the reader
    python ar_track.py score --db DIR --out assets/ar/ar_track.json

The score: the event is a river at the point at any of the four 6-hourly times of the lead day (day 3 = 54 to 72 h
after the run); the forecast is its probability (a model's yes or no, an ensemble's share of members, the four
ensembles' mean for runs of the same cycle). Brier skill score over every point and run, against ERA5's own frequency
of the event at that point in that calendar month (from every 24-hour window of the ERA5 archive). Intervals: moving
blocks of BLOCK run days, resampled; a cell is published only with at least MIN_DAYS run days and MIN_EVENTS events,
and only when it differs from zero at a 5 % false discovery rate over every cell (Benjamini-Hochberg on the
bootstrap's two-sided p-values).
"""

from __future__ import annotations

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
import ardetect as ARD
import arlib as A
from blockboot import skill_boot

START = pd.Timestamp("2026-12-03")  # the archive's first run (GDPS 12Z; the others from 4 Dec 00Z)
LEADS = (3, 5, 7)
BLOCK = 5
MIN_DAYS = 30
MIN_EVENTS = 20
NBOOT = 4000
FDR = 0.05
ARCO = "gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3"
ARCO_LEVELS = (300, 350, 400, 450, 500, 550, 600, 650, 700, 750, 775, 800, 825, 850, 875, 900, 925, 950, 975, 1000)
LABELS = {
    "det-aifs": "AIFS",
    "det-ifs": "IFS control",
    "det-gfs": "GFS",
    "det-gdps": "GDPS",
    "ens-aifs": "AIFS-ENS",
    "ens-ifs": "IFS-ENS",
    "ens-gefs": "GEFS",
    "ens-geps": "GEPS",
    "ens-mm": "All four ensembles",
}
FORECAST = re.compile(r"^ar-((?:det|ens)-[a-z]+)_(\d{10})\.npz$")
TRUTH = re.compile(r"^era5-ar_(\d{8})\.npz$")


def _i16(x):
    return np.clip(np.round(np.nan_to_num(np.asarray(x, "float32"))), -32000, 32000).astype("int16")


def save(folder: Path, kind: str, init, steps, ivt_pts, in_pts, ivt_tr, in_tr, **meta) -> Path:
    """Archive a run's coast: kind det-<model> or ens-<system>; arrays (step, point) and (step, transect), with a
    leading member axis for an ensemble."""
    folder.mkdir(parents=True, exist_ok=True)
    out = folder / f"ar-{kind}_{init:%Y%m%d%H}.npz"
    meta = dict(kind=kind, init=f"{init:%Y-%m-%dT%HZ}", points=[p[2] for p in A.coast_points()], **meta)
    np.savez_compressed(
        out,
        steps_h=np.asarray(steps, "int16"),
        ivt_pts=_i16(ivt_pts),
        in_pts=np.asarray(in_pts, bool),
        ivt_tr=_i16(ivt_tr),
        in_tr=np.asarray(in_tr, bool),
        meta=np.array(json.dumps(meta)),
    )
    return out


# ── ERA5 ──────────────────────────────────────────────────────────────────────────────────────────────────────────
def truth_name(day) -> str:
    return f"era5-ar_{day:%Y%m%d}.npz"


def truth(a) -> None:
    """ERA5 at 00, 06, 12 and 18Z of each day from START that ARCO holds whole and the database lacks."""
    import xarray as xr

    have = set(Path(a.have).read_text().split()) if a.have else set()
    a.out.mkdir(parents=True, exist_ok=True)
    ds = xr.open_zarr(ARCO, chunks=None, storage_options={"token": "anon"})
    stop = pd.Timestamp(ds.attrs["valid_time_stop_era5t"])
    last = (stop - pd.Timedelta(hours=18)).floor("D")
    print(f"ARCO holds ERA5 to {stop:%Y-%m-%d %H}Z: whole days to {last:%Y-%m-%d}", flush=True)
    first = pd.Timestamp(a.first) if a.first else START
    last = min(last, pd.Timestamp(a.last)) if a.last else last
    days = [d for d in pd.date_range(first, last, freq="D") if truth_name(d) not in have][: a.max_days]
    tl, tlon = A.transect()
    cp = A.coast_points()
    names = ("specific_humidity", "u_component_of_wind", "v_component_of_wind")
    for day in days:
        t0 = time.time()
        times = [day + pd.Timedelta(hours=h) for h in (0, 6, 12, 18)]
        box = dict(time=times, latitude=slice(ARD.LAT[-1], ARD.LAT[0]), longitude=slice(ARD.LON[0], ARD.LON[-1]))
        q, u, v = (ds[n].sel(level=list(ARCO_LEVELS), **box).transpose("time", "level", ...).values for n in names)
        ps = ds["surface_pressure"].sel(**box).values
        lat = ds["latitude"].sel(latitude=box["latitude"]).values
        lon = ds["longitude"].sel(longitude=box["longitude"]).values
        bad = [n for n, x in zip(("q", "u", "v", "ps"), (q, u, v, ps), strict=True) if not np.isfinite(x).all()]
        qx, ux, psm = float(np.nanmax(q)), float(np.nanmax(np.abs(u))), float(np.nanmedian(ps))
        if bad or not (0.005 < qx < 0.05) or not (5 < ux < 150) or not (50000 < psm < 105000):
            print(
                f"::warning::ERA5 {day:%Y-%m-%d}: incomplete or out of range ({bad}, q {qx:.4f}, |u| {ux:.0f}, "
                f"ps {psm:.0f}); for the next pass",
                flush=True,
            )
            continue
        ie, inn = np.zeros(ps.shape), np.zeros(ps.shape)
        for k in range(len(times)):
            ie[k], inn[k] = A.integrate(ARCO_LEVELS, q[k], u[k], v[k], ps[k])
        mag = np.hypot(ie, inn)
        i5, j5 = A.nearest_idx(lat, ARD.LAT), A.nearest_idx(lon, ARD.LON)
        e5, n5, m5 = ie[:, i5][:, :, j5], inn[:, i5][:, :, j5], mag[:, i5][:, :, j5]
        ar = np.stack([ARD.objects(m5[k], e5[k], n5[k], ARD.LAT, ARD.LON) for k in range(len(times))])
        near = ARD.near(ar)
        p5, t5 = ARD.cells([p[0] for p in cp], [p[1] for p in cp]), ARD.cells(tl, tlon)
        pi, pj = A.nearest_idx(lat, [p[0] for p in cp]), A.nearest_idx(lon, [p[1] for p in cp])
        ti, tj = A.nearest_idx(lat, tl), A.nearest_idx(lon, tlon)
        np.savez_compressed(
            a.out / truth_name(day),
            valid=np.array([f"{t:%Y-%m-%dT%H}" for t in times]),
            ivte=_i16(e5),
            ivtn=_i16(n5),
            ar=ar,
            ivt_pts=_i16(mag[:, pi, pj]),
            in_pts=near[:, p5[0], p5[1]],
            ivt_tr=_i16(mag[:, ti, tj]),
            in_tr=near[:, t5[0], t5[1]],
            meta=np.array(
                json.dumps(
                    dict(
                        source="ERA5 (ERA5T while preliminary) from ARCO",
                        levels=list(ARCO_LEVELS),
                        points=[p[2] for p in cp],
                        arco_stop=f"{stop:%Y-%m-%dT%H}",
                    )
                )
            ),
        )
        print(f"ERA5 {day:%Y-%m-%d}: {ar.mean():.2%} of the grid in rivers ({time.time() - t0:.0f} s)", flush=True)
        for k, t in enumerate(times):
            on = [
                f"{cp[i][2].split(' (')[0]} {mag[k, pi[i], pj[i]]:.0f}" for i in np.flatnonzero(near[k, p5[0], p5[1]])
            ]
            print(f"  {t:%d %HZ} in a river: {', '.join(on) or 'none'}", flush=True)


# ── scores ────────────────────────────────────────────────────────────────────────────────────────────────────────
def _followed(fields):
    """{time: in a river at each coastal point} from {time: ERA5's IVT components on the detection grid}, the rivers
    followed over every unbroken run of 6-hourly times."""
    cp, out = A.coast_points(), {}
    i, j = ARD.cells([p[0] for p in cp], [p[1] for p in cp])
    times = pd.DatetimeIndex(sorted(fields))
    for part in np.split(times, np.flatnonzero(np.diff(times) != pd.Timedelta(hours=6)) + 1):
        if len(part):
            e, n = np.stack([fields[t] for t in part], axis=1).astype("float32")
            out.update(zip(part, ARD.near(ARD.rivers(np.hypot(e, n), e, n, ARD.LAT, ARD.LON))[:, i, j]))
    return out


def _load(db: Path):
    """ERA5's rivers at the points by rule (None: every time alone), {rule: {time: (point,)}}, and the runs."""
    alone, fields, runs = {}, {}, {}
    for p in sorted(db.glob("*.npz")):
        if TRUTH.match(p.name):
            z = np.load(p)
            for k, t in enumerate(z["valid"]):
                alone[pd.Timestamp(str(t))] = z["in_pts"][k]
                fields[pd.Timestamp(str(t))] = (z["ivte"][k], z["ivtn"][k])
        elif m := FORECAST.match(p.name):
            z = np.load(p)
            runs[(m[1], pd.Timestamp(f"{m[2][:8]}T{m[2][8:]}"))] = (
                z["steps_h"].tolist(),
                z["in_pts"],
                json.loads(str(z["meta"])).get("rule"),
            )
    return {None: alone, ARD.RULE: _followed(fields)}, runs


def _windows(obs):
    """{(month, point): frequency} of a river in any of four successive 6-hourly ERA5 times, by the last one's month."""
    times = sorted(obs)
    have = set(times)
    rows = []
    for t in times:
        w = [t - pd.Timedelta(hours=h) for h in (18, 12, 6, 0)]
        if all(x in have for x in w):
            rows.append((t.month, np.any([obs[x] for x in w], axis=0)))
    clim = {}
    for mon in {r[0] for r in rows}:
        f = np.mean([r[1] for r in rows if r[0] == mon], axis=0)
        clim.update({(mon, i): float(x) for i, x in enumerate(f)})
    return clim


def _cases(obs, runs, lead):
    """{source: [(init, forecast probabilities (point,), ERA5 events (point,), month, rule)]} at the lead."""
    hrs = [24 * (lead - 1) + h for h in (6, 12, 18, 24)]
    out: dict[str, list] = {}
    for (src, init), (steps, inn, rule) in runs.items():
        valid, seen = [init + pd.Timedelta(hours=h) for h in hrs], obs[rule]
        if not set(hrs) <= set(steps) or not all(t in seen for t in valid):
            continue
        idx = [steps.index(h) for h in hrs]
        f = inn[idx].any(0).astype(float) if src.startswith("det") else inn[:, idx].any(1).mean(0)
        o = np.any([seen[t] for t in valid], axis=0)
        out.setdefault(src, []).append((init, f, o, valid[-1].month, rule))
    ens = [s for s in out if s.startswith("ens-")]
    if len(ens) == 4:  # the four ensembles' mean, for the cycles all four ran
        by = {s: {c[0]: c for c in out[s]} for s in ens}
        for init in set.intersection(*[set(b) for b in by.values()]):
            c = by[ens[0]][init]
            if len({by[s][init][4] for s in ens}) == 1:  # the four judged by one rule
                out.setdefault("ens-mm", []).append((init, np.mean([by[s][init][1] for s in ens], axis=0), *c[2:]))
    return out


def score(a) -> None:
    from quantmet.stats import benjamini_hochberg as bh

    obs, runs = _load(a.db)
    clim = {rule: _windows(o) for rule, o in obs.items()}
    rng = np.random.default_rng(20261203)
    cells = []
    for lead in LEADS:
        for src, cs in _cases(obs, runs, lead).items():
            inits = sorted({c[0] for c in cs})
            days = np.array([(c[0].normalize() - START).days for c in cs for _ in c[1]])
            f = np.concatenate([c[1] for c in cs])
            o = np.concatenate([c[2] for c in cs]).astype(float)
            ref_p = np.concatenate([[clim[c[4]][(c[3], i)] for i in range(len(c[1]))] for c in cs])
            nday, nev = len({i.normalize() for i in inits}), int(o.sum())
            if nday < MIN_DAYS or nev < MIN_EVENTS:
                continue
            bss, rep = skill_boot(days, (f - o) ** 2, (ref_p - o) ** 2, rng, BLOCK, NBOOT)
            p = min(1.0, 2 * min((rep <= 0).mean(), (rep >= 0).mean()))
            lo, hi = np.percentile(rep, [2.5, 97.5])
            cells.append(dict(src=src, lead=lead, bss=bss, lo=lo, hi=hi, p=p, days=nday, runs=len(inits), events=nev))
    # Benjamini-Hochberg over every cell tested
    keep = set(np.flatnonzero(bh(np.array([c["p"] for c in cells]), FDR))) if cells else set()
    sources = []
    for src, label in LABELS.items():
        row = {
            str(c["lead"]): {k: round(float(c[k]), 2) for k in ("bss", "lo", "hi")} | {"runs": c["runs"]}
            for k, c in enumerate(cells)
            if c["src"] == src and k in keep
        }
        if row:
            sources.append(dict(key=src, label=label, cells=row))
    inits = sorted({i for _, i in runs})
    doc = {
        "generated": time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()),
        "leads": list(LEADS),
        "first_run": f"{inits[0]:%Y-%m-%dT%HZ}" if inits else None,
        "last_run": f"{inits[-1]:%Y-%m-%dT%HZ}" if inits else None,
        "era5_to": f"{max(obs[None]):%Y-%m-%dT%HZ}" if obs[None] else None,
        "tested": len(cells),
        "sources": sources,
    }
    a.out.write_text(json.dumps(doc, separators=(",", ":")))
    print(
        f"{len(runs)} runs, ERA5 to {doc['era5_to']}: {len(cells)} cells with enough cases, {len(keep)} significant",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("truth", help="ERA5's days the database lacks")
    t.add_argument("--have", help="the database's file names, one a line (verifydb.sh list)")
    t.add_argument("--out", type=Path, required=True)
    t.add_argument("--max-days", type=int, default=31)
    t.add_argument(
        "--first", help="YYYYMMDD, default the archive's start (a day before it: a check, not for the database)"
    )
    t.add_argument("--last", help="YYYYMMDD, default ARCO's last whole day")
    s = sub.add_parser("score", help="the track record from the database's files")
    s.add_argument("--db", type=Path, required=True)
    s.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    truth(a) if a.cmd == "truth" else score(a)


if __name__ == "__main__":
    main()
