#!/usr/bin/env python3
"""The warm conveyor belts' track record: how well IFS-ENS called each stage of a belt 1 to 7 days ahead, against
ERA5 run through the same networks (elias, as wcb_fc reads a member).

Every run is archived as it is made, in the verification database's releases verify-track-YYYY-MM
(scripts/verify/verifydb.sh), from START on (nothing earlier was kept):
    wcb-ens-ifs_<init>.npz   a run (`archive` here, from wcb_fc's npz): per lead (12-hourly) and stage, how many of the
                             members identified had the stage over each column
    era5-wcb_<day>.npz       ERA5 at 00 UTC (`truth` here, from ARCO): each stage's columns, from the networks on
                             ERA5's fields read as a member's are (the 0.25 degree fields averaged onto the networks'
                             1 degree boxes, the irrotational wind from the 300 hPa divergence, the day's decision
                             thresholds), the ascent of the day before and after for the outflow and the inflow

    python wcb_track.py archive --fc wcb_fc.npz --out DIR
    python wcb_track.py truth --archive ARCHIVE --have have.txt --out DIR
    python wcb_track.py truth --archive ARCHIVE --first 20261201 --last 20261201 --out DIR    (a check of the reader)
    python wcb_track.py score --archive ARCHIVE --db DIR --out assets/sst/data/wcb_track.json

The score: per stage and lead day (the forecast valid at 00 UTC, 24 to 168 h after the run), the Brier score of the
members' share against ERA5's columns over the maps' latitudes (wcb_fc.MAP_LAT, weighted by the cosine of latitude),
as a skill score against the trajectory climatology the maps test against (elias.climatology at the valid date).
Intervals: moving blocks of BLOCK run days, resampled; a cell is published only with at least MIN_DAYS run days, and
only when it differs from zero at a 5 % false discovery rate over every cell tested (Benjamini-Hochberg on the
bootstrap's two-sided p-values).
"""

from __future__ import annotations

import pyproj  # noqa: F401  before eccodes: eckit's bundled libproj otherwise clashes (double free at exit)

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
import elias as E
import wcb_fc as W
from blockboot import skill_boot

START = pd.Timestamp("2026-12-06")  # the archive's first run
LEADS = tuple(range(1, 8))  # days; the forecast valid 24 * day hours after the run
BLOCK = 5
MIN_DAYS = 30
NBOOT = 4000
FDR = 0.05
ARCO = "gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3"
ARCO_NAME = {
    "u": "u_component_of_wind",
    "v": "v_component_of_wind",
    "q": "specific_humidity",
    "t": "temperature",
    "z": "geopotential",
}
FORECAST = re.compile(r"^wcb-ens-ifs_(\d{10})\.npz$")
TRUTH = re.compile(r"^era5-wcb_(\d{8})\.npz$")


def _band():
    """The rows of the maps' latitudes (wcb_fc.MAP_LAT)."""
    lat, (lo, hi) = E.LAT, W.MAP_LAT
    return (lat >= lo) & (lat <= hi)


def forecast_name(init) -> str:
    return f"wcb-ens-ifs_{init:%Y%m%d%H}.npz"


def truth_name(day) -> str:
    return f"era5-wcb_{day:%Y%m%d}.npz"


def archive(a) -> None:
    """A run's npz (wcb_fc.run) -> its counts per lead and stage, for the database."""
    run = W.load_run(a.fc)
    have = run["have"]  # (lead, stage, member)
    counts = np.stack([[run["foot"][i, k, have[i, k]].sum(0) for k in range(len(W.STAGE))] for i in range(len(have))])
    a.out.mkdir(parents=True, exist_ok=True)
    out = a.out / forecast_name(run["init"])
    np.savez_compressed(
        out,
        steps_h=np.asarray(run["steps"], "int16"),
        counts=counts.astype("uint8"),  # (lead, stage, LAT, LON)
        members=have.sum(axis=2).astype("int16"),  # (lead, stage)
        meta=np.array(json.dumps(dict(init=f"{run['init']:%Y-%m-%dT%HZ}", stages=W.STAGE, model=W.LABEL))),
    )
    print(f"archived {out.name}: {len(have)} leads, {int(have.sum(axis=2).min())} members at the least", flush=True)


# ── ERA5 ──────────────────────────────────────────────────────────────────────────────────────────────────────────
def divergence(u, v, lat):
    """The horizontal divergence (1/s) of a 0.25 degree wind (rows from 90N, columns from 0E): centred differences of u
    in longitude (periodic) and of v cos(lat) in latitude; a pole row takes the mean of the ring next to it. ARCO has no
    divergence; the open data's is spectral, and irrotational_wind's truncation at degree LMAX leaves the two alike."""
    phi = np.deg2rad(lat)[:, None]
    step = np.deg2rad(0.25)
    du = (np.roll(u, -1, axis=1) - np.roll(u, 1, axis=1)) / (2.0 * step)
    dv = np.gradient(v * np.cos(phi), -step, axis=0)  # the rows run south: latitude falls along them
    with np.errstate(divide="ignore", invalid="ignore"):
        d = (du + dv) / (E.R_EARTH * np.cos(phi))
    d[0], d[-1] = d[1].mean(), d[-2].mean()
    return d


def _era5(ds, t, full):
    """ERA5 at time t as wcb_fc hands a member to the networks -> (fields, irrotational wind speed (1, LAT, LON) when
    full, else None); raises ValueError when the fields are incomplete or out of range."""
    lat, lon = ds["latitude"].values, ds["longitude"].values
    stack = np.empty((1, len(W.FIELDS), E.ROWS.size, E.LON.size), np.float32)
    wind = {}
    for k, levels in E.LEVELS.items():
        a = ds[ARCO_NAME[k]].sel(time=t, level=list(levels)).values  # (level, 721, 1440), rows from 90N
        if not np.isfinite(a).all():
            raise ValueError(f"{ARCO_NAME[k]} has gaps")
        if k in ("u", "v"):
            wind[k] = a[list(levels).index(W.DIV[1])]
        for li, lev in enumerate(levels):
            v = a[li, : W.NORTH] / (E.G if k == "z" else 1.0)  # wcb_fc reads geopotential height
            stack[0, W.FIELDS.index((k, lev))] = W.box_mean(v, lat[: W.NORTH], lon)
    f = W._fields(stack, W.FIELDS)
    qx, ux = float(f["q"][850].max()), float(np.abs(f["u"][300]).max())
    if not (0.005 < qx < 0.05) or not (20 < ux < 150):
        raise ValueError(f"out of range: q850 max {qx:.4f}, |u300| max {ux:.0f}")
    if not full:
        return f, None
    chi = E.irrotational_wind(divergence(wind["u"], wind["v"], lat)[:-1])  # without the south pole, as it takes it
    return f, np.hypot(chi[0], chi[1])[None].astype(np.float32)


def truth(a) -> None:
    """ERA5's stages at 00 UTC on each day from START that ARCO holds with the day after, and the database lacks."""
    import xarray as xr

    have = set(Path(a.have).read_text().split()) if a.have else set()
    a.out.mkdir(parents=True, exist_ok=True)
    ds = xr.open_zarr(ARCO, chunks=None, storage_options={"token": "anon"})
    stop = pd.Timestamp(ds.attrs["valid_time_stop_era5t"])
    last = stop.floor("D") - pd.Timedelta(days=1)  # the inflow needs the ascent a day later
    print(f"ARCO holds ERA5 to {stop:%Y-%m-%d %H}Z: days to {last:%Y-%m-%d} have the day after", flush=True)
    first = pd.Timestamp(a.first) if a.first else START
    last = min(last, pd.Timestamp(a.last)) if a.last else last
    days = [d for d in pd.date_range(first, last, freq="D") if truth_name(d) not in have][: a.max_days]
    if not days:
        print("nothing to add", flush=True)
        return
    ascent = {}  # day -> ascent probability (1, LAT, LON)

    def ascent_of(t, f=None):
        if t not in ascent:
            f = f if f is not None else _era5(ds, t, full=False)[0]
            image = E.ascent_image(f, E.climatology(a.archive, "ascent", t))
            ascent[t] = W._net(a.archive, "ascent")(image)
        return ascent[t]

    for day in days:
        t0 = time.time()
        try:
            f, speed = _era5(ds, day, full=True)
            later, earlier = ascent_of(day + pd.Timedelta(days=1)), ascent_of(day - pd.Timedelta(days=1))
            prob = {
                "ascent": ascent_of(day, f),
                "inflow": W._net(a.archive, "inflow")(E.inflow_image(f, later)),
                "outflow": W._net(a.archive, "outflow")(E.outflow_image(f, speed, earlier)),
            }
        except ValueError as e:
            print(f"::warning::ERA5 {day:%Y-%m-%d}: {e}; for the next pass", flush=True)
            continue
        foot = np.stack([prob[s][0] > E.thresholds(a.archive, s, day) for s in W.STAGE])  # (stage, LAT, LON)
        np.savez_compressed(
            a.out / truth_name(day),
            valid=np.array(f"{day:%Y-%m-%dT%H}"),
            foot=np.packbits(foot.reshape(len(W.STAGE), -1), axis=-1),
            meta=np.array(
                json.dumps(
                    dict(
                        source="ERA5 (ERA5T while preliminary) from ARCO",
                        stages=W.STAGE,
                        arco_stop=f"{stop:%Y-%m-%dT%H}",
                    )
                )
            ),
        )
        band = _band()
        share = ", ".join(f"{s} {foot[k, band].mean():.1%}" for k, s in enumerate(W.STAGE))
        print(
            f"ERA5 {day:%Y-%m-%d} 00Z: {share} of the columns {W.MAP_LAT[0]:.0f}-{W.MAP_LAT[1]:.0f}N ({time.time() - t0:.0f} s)",
            flush=True,
        )
        for t in [t for t in ascent if t < day]:  # the next day needs only its own and the day after
            del ascent[t]


# ── scores ────────────────────────────────────────────────────────────────────────────────────────────────────────
def _load(db: Path):
    obs, runs = {}, {}
    for p in sorted(db.glob("*.npz")):
        if m := TRUTH.match(p.name):
            with np.load(p) as z:
                foot = np.unpackbits(z["foot"], axis=-1, count=W.CELLS).astype(bool)
            obs[pd.Timestamp(m[1])] = foot.reshape(len(W.STAGE), E.LAT.size, E.LON.size)
        elif m := FORECAST.match(p.name):
            with np.load(p) as z:
                runs[pd.Timestamp(f"{m[1][:8]}T{m[1][8:]}")] = (z["steps_h"].tolist(), z["counts"], z["members"])
    return obs, runs


def score(a) -> None:
    from quantmet.stats import benjamini_hochberg as bh

    obs, runs = _load(a.db)
    band = _band()
    w = np.cos(np.deg2rad(E.LAT[band]))[:, None] * np.ones(E.LON.size)
    w /= w.sum()
    clim = {}  # (stage, valid day) -> the trajectory climatology over the band
    rng = np.random.default_rng(20261206)
    cells, base = [], {}
    for k, stage in enumerate(W.STAGE):
        for lead in LEADS:
            days, bs, ref, freq = [], [], [], []
            for init, (steps, counts, members) in runs.items():
                valid = init + pd.Timedelta(days=lead)
                if 24 * lead not in steps or valid not in obs:
                    continue
                i = steps.index(24 * lead)
                f = counts[i, k][band] / members[i, k]
                o = obs[valid][k][band].astype(float)
                if (stage, valid) not in clim:
                    clim[(stage, valid)] = np.nan_to_num(E.climatology(a.archive, stage, valid))[band]
                c = clim[(stage, valid)]
                days.append((init.normalize() - START).days)
                bs.append(float((w * (f - o) ** 2).sum()))
                ref.append(float((w * (c - o) ** 2).sum()))
                freq.append((float((w * o).sum()), float((w * c).sum())))
            nday = len(set(days))
            if freq and lead == LEADS[0]:
                base[stage] = np.mean(freq, axis=0)
            if nday < MIN_DAYS:
                continue
            bss, rep = skill_boot(days, bs, ref, rng, BLOCK, NBOOT)
            p = min(1.0, 2 * min((rep <= 0).mean(), (rep >= 0).mean()))
            lo, hi = np.percentile(rep, [2.5, 97.5])
            cells.append(dict(stage=stage, lead=lead, bss=bss, lo=lo, hi=hi, p=p, runs=len(days)))
    keep = set(np.flatnonzero(bh(np.array([c["p"] for c in cells]), FDR))) if cells else set()
    stages = []
    for stage in W.STAGE:
        row = {
            str(c["lead"]): {x: round(float(c[x]), 2) for x in ("bss", "lo", "hi")} | {"runs": c["runs"]}
            for j, c in enumerate(cells)
            if c["stage"] == stage and j in keep
        }
        if row:
            stages.append(dict(key=stage, label=W.TITLE[stage], cells=row))
    inits = sorted(runs)
    doc = {
        "generated": time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()),
        "leads": list(LEADS),
        "first_run": f"{inits[0]:%Y-%m-%dT%HZ}" if inits else None,
        "last_run": f"{inits[-1]:%Y-%m-%dT%HZ}" if inits else None,
        "era5_to": f"{max(obs):%Y-%m-%d}" if obs else None,
        "tested": len(cells),
        "stages": stages,
    }
    a.out.write_text(json.dumps(doc, separators=(",", ":")))
    for stage, (o, c) in base.items():  # ERA5's frequency against the climatology the reference forecast uses
        print(f"  {stage}: ERA5 {o:.2%} of the band's columns, the trajectory climatology {c:.2%}", flush=True)
    print(
        f"{len(runs)} runs, ERA5 to {doc['era5_to']}: {len(cells)} cells with enough runs, {len(keep)} significant",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("archive", help="a run's counts for the database")
    s.add_argument("--fc", required=True, help="wcb_fc.py's npz")
    s.add_argument("--out", type=Path, required=True)
    t = sub.add_parser("truth", help="ERA5's days the database lacks")
    t.add_argument("--archive", required=True, help="the unzipped ELIAS 2.0 archive (release wcb-ref-v1)")
    t.add_argument("--have", help="the database's file names, one a line (verifydb.sh list)")
    t.add_argument("--out", type=Path, required=True)
    t.add_argument("--max-days", type=int, default=31)
    t.add_argument(
        "--first", help="YYYYMMDD, default the archive's start (a day before it: a check, not for the database)"
    )
    t.add_argument("--last", help="YYYYMMDD, default ARCO's last day that has the day after")
    c = sub.add_parser("score", help="the track record from the database's files")
    c.add_argument("--archive", required=True)
    c.add_argument("--db", type=Path, required=True)
    c.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    {"archive": archive, "truth": truth, "score": score}[a.cmd](a)


if __name__ == "__main__":
    main()
