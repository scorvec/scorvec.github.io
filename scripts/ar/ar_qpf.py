#!/usr/bin/env python3
"""IFS-ENS precipitation for the AR page, days 1-15: every member's total (the control and the 50 perturbed members,
0.25 deg), their mean, the chance of each threshold, all 51 members as stamps, and the IFS control on its own.

From the Google Cloud mirror of ECMWF's open data only: total precipitation (tp, accumulated from the start of the run)
of the 00 or 12 UTC run at every 24 h to +360 h, the grid's rows from NORTH to SOUTH only (rangefetch.fetch_rows), cut
to the AR maps' longitudes. The ensemble files carry the 50 perturbed members only: the control is the deterministic
stream's (oper) run, the IFS control. A day is drawn when the control and at least MIN_PERTURBED perturbed members have
it. Two periods per day d:
    total   the precipitation from the start of the run to day d
    day     the 24 hours to day d (d - 1 must be there too)
The control's own loop is at 0.1 deg (interpolated from the model's ~9 km grid) when the run's 0.1-deg surface files are
complete, else at 0.25 deg (--control-grid); as a member, in the mean, the chances and the stamps, it is at 0.25 deg.

The frames of the loops sst_anim.html plays, per period, region (arlib.DOMAINS) and day k (W<k-1>.webp):
    assets/ar/anim/qpf_<period>_mean_<region>/        the members' mean
    assets/ar/anim/qpf_<period>_ge<t>_<region>/       the share of the members with t inches or more (THRESH_IN; a
                                                      decimal point is written "p": ge0p5)
    assets/ar/anim/qpf_<period>_stamps_<region>/      every member, the control first
    assets/ar/anim/qpf_<period>_control_<region>/     the IFS control
    assets/ar/anim/ar_qpf_manifest.json               the loops, the run, the control's grid and what the fetch cost

The amounts are shaded on one scale everywhere (QPF_LEV, inches of liquid): the hue steps up at 1, 2, 4, 10 and 20
inches and darkens within each step, so a map reads as under an inch, an inch or two, a few inches, over four, over ten.

    python ar_qpf.py --date 20261205 --time 00 --control-grid 0p1 --procs 4
"""

from __future__ import annotations

import pyproj  # noqa: F401  before eccodes: eckit's bundled libproj otherwise clashes (double free at exit)

import argparse
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import arlib as A  # also puts scripts/ecmwf (rangefetch) and scripts/lib on the path

SITE = Path(os.environ.get("SST_SITE_ROOT", HERE.parents[1]))
ANIM = SITE / "assets" / "ar" / "anim"
MANIFEST = ANIM / "ar_qpf_manifest.json"
SOURCES = ["google"]  # the Google Cloud mirror only
DAYS = tuple(range(1, 16))
PERIODS = ("total", "day")
THRESH_IN = {"total": (1, 2, 4, 8), "day": (0.5, 1, 2, 4)}
MIN_PERTURBED = 45  # of 50
INCH = 1000.0 / 25.4  # inches per metre
NORTH, SOUTH, LON0, LON1 = 66.0, 7.0, 128.0, 302.0  # the cut: a degree beyond the maps (arlib.DOMAINS)
STEP_DEG = {"0p25": 0.25, "0p1": 0.1}
GRID_LABEL = {"0p25": "0.25°", "0p1": "0.1°"}
# amounts, inches of liquid: green under an inch, blue 1-2, purple 2-4, magenta 4-10, orange 10-20, brown beyond
QPF_LEV = [0.01, 0.1, 0.25, 0.5, 0.75, 1, 1.5, 2, 3, 4, 6, 8, 10, 15, 20]
QPF_COL = [
    "#dcf0d5",
    "#b5e0a6",
    "#86c97d",
    "#52ab57",
    "#2a8a3e",
    "#9cc9e6",
    "#4a8fc7",
    "#bfb8dc",
    "#8073b8",
    "#f2a5cf",
    "#e0499a",
    "#a8126e",
    "#fdb46e",
    "#e8620f",
    "#6e2a06",  # over 20
]
QPF_TICKS = ["0.01", "0.1", "0.25", "0.5", "0.75", "1", "1.5", "2", "3", "4", "6", "8", "10", "15", "20"]
STAMP_COLS = {"pac": 8, "na": 8, "wc": 9}  # 7, 7 and 6 rows: each sprite about as tall as its map


def ge_key(t) -> str:
    return "ge" + f"{t:g}".replace(".", "p")


def qpf_cmap():
    from matplotlib.colors import BoundaryNorm, ListedColormap

    cm = ListedColormap(QPF_COL[:-1])
    cm.set_over(QPF_COL[-1])
    return cm, BoundaryNorm(QPF_LEV, cm.N)


# ── fetch ─────────────────────────────────────────────────────────────────────────────────────────────────────────
def _rows(grid: str) -> tuple:
    d = STEP_DEG[grid]
    return tuple(range(round((90.0 - NORTH) / d), round((90.0 - SOUTH) / d) + 1))


def _cutter():
    """each() for rangefetch.fetch_rows: a message's rows cut to LON0-LON1 (east of 0), and the grid it shares."""
    grid: dict = {}

    def cut(values, lats, lons):
        if "lat" not in grid:
            lon = np.asarray(lons) % 360.0
            keep = np.flatnonzero((lon >= LON0) & (lon <= LON1))
            keep = keep[np.argsort(lon[keep])]
            grid.update(lat=np.asarray(lats, float), lon=lon[keep], keep=keep)
        return np.maximum(np.asarray(values, np.float32)[:, grid["keep"]], 0.0) * INCH  # packing: tiny negatives

    return cut, grid


def fetch_perturbed(date, hh, wire):
    """{day: (the perturbed members' totals since the run started (member, lat, lon), inches; their numbers)}, latitudes,
    longitudes."""
    import rangefetch as rf

    cut, grid = _cutter()
    out = {}
    for day in DAYS:
        step = 24 * day
        try:
            idx = rf.fetch_index(date, hh, "ifs", step, "ef", sources=SOURCES)
        except rf.IndexUnavailable as e:
            print(f"  members day {day}: step {step} not on the mirror ({e})", flush=True)
            continue
        want = sorted(rf.select(idx, param="tp", type="pf"), key=lambda e: int(e["number"]))
        if len(want) < MIN_PERTURBED:
            print(f"  members day {day}: {len(want)} perturbed members at step {step}; left out", flush=True)
            continue
        rel = rf.path_for(date, hh, "ifs", step, "ef") + ".grib2"
        tot = np.stack(rf.fetch_rows(rel, want, _rows("0p25"), sources=SOURCES, stats=wire, each=cut))
        out[day] = (tot, [str(int(e["number"])) for e in want])
    return out, grid.get("lat"), grid.get("lon")


def fetch_control(date, hh, res, wire):
    """{day: the IFS control's total since the run started (lat, lon), inches}, latitudes, longitudes."""
    import rangefetch as rf

    cut, grid = _cutter()
    out = {}
    for day in DAYS:
        try:
            ((rel, idx),) = rf.oper_files(date, hh, "ifs", 24 * day, res, levtypes=("sfc",), sources=SOURCES)
        except rf.IndexUnavailable as e:
            print(f"  control day {day}: not on the mirror at {res} ({e})", flush=True)
            continue
        want = rf.select(idx, param="tp")
        if len(want) == 1:
            out[day] = rf.fetch_rows(rel, want, _rows(res), sources=SOURCES, stats=wire, each=cut)[0]
    return out, grid.get("lat"), grid.get("lon")


def periods(totals: dict) -> dict:
    """{period: {day: field}} from {day: total since the run started}: the total itself and the 24 h to the day."""
    day = {
        d: totals[d] if d == 1 else np.maximum(totals[d] - totals[d - 1], 0.0)
        for d in totals
        if d == 1 or d - 1 in totals
    }
    return {"total": dict(totals), "day": day}


# ── frames ────────────────────────────────────────────────────────────────────────────────────────────────────────
_R: dict = {}


def window_label(init, period, day):
    end = init + pd.Timedelta(days=day)
    if period == "day":
        return f"Day {day} · 24 h to {end:%a %d %b %HZ}"
    return f"{'Day 1' if day == 1 else f'Days 1–{day}'} · to {end:%a %d %b %HZ}"


def _sub(lat, lon, dom, f):
    w, e, s, n = dom["extent"]
    jj = (lat >= s - 1) & (lat <= n + 1)
    ii = (lon >= w - 1) & (lon <= e + 1)
    return lat[jj], lon[ii], f[..., jj, :][..., ii]


def _shade(ax, lon, lat, f):
    return A.shade(ax, lon, lat, f, QPF_LEV, *qpf_cmap())


def amount_frame(out, lat, lon, f, dom, head, block=1):
    """One field of amounts on one region; block > 1 shades it in blocks of that many cells (a 0.1-deg cell is smaller
    than a pixel on the North Pacific map)."""
    import matplotlib.pyplot as plt

    fig, ax = A.map_axes(dom)
    la, lo, f = _sub(lat, lon, dom, f)
    if block > 1:
        la, lo, f = A.block_mean(la, block), A.block_mean(lo, block), A.block_mean(f, block)
    pm = _shade(ax, lo, la, f)
    A.map_features(ax, dom)
    A.heading(fig, *head)
    A.colour_bar(fig, pm, QPF_LEV, "Precipitation, inches of liquid", "max", ticklabels=QPF_TICKS)
    fig.savefig(out, dpi=A.MAP_DPI, pil_kwargs={"quality": 74, "method": 6})
    plt.close(fig)


def stamps_frame(out, lat, lon, fields, names, dom, cols, head):
    """Every member on one region, a small map each, the control first, under one masthead and over one colour bar."""
    import matplotlib.pyplot as plt

    import house

    house.apply()
    la, lo, f = _sub(lat, lon, dom, fields)
    x0, x1, y0, y1 = (1e6 * v for v in dom["box"])
    rows = int(np.ceil(len(names) / cols))
    k = house.type_scale()  # the figure comes out smaller by it
    w = A.FRAME_W / k
    gap, lab = 0.07, 0.22  # inches; lab: the member's name above its map
    cell_w = (0.96 * w - gap * (cols - 1)) / cols
    cell_h = cell_w * (y1 - y0) / (x1 - x0)
    h = house.MAST + rows * (cell_h + lab + gap) + A.FOOT
    fig = plt.figure(figsize=(A.FRAME_W, k * h))
    pm = None
    for i, name in enumerate(names):
        row, col = divmod(i, cols)
        x = 0.02 * w + col * (cell_w + gap)
        y = h - house.MAST - (row + 1) * (cell_h + lab + gap) + gap
        ax = fig.add_axes([x / w, y / h, cell_w / w, cell_h / h], projection=A.map_projection(dom))
        ax.set_xlim(x0, x1)
        ax.set_ylim(y0, y1)
        pm = _shade(ax, lo, la, f[i])
        house.land(ax, "110m", states=False)
        fig.text(
            x / w, (y + cell_h + 0.03) / h, f"{name} · max {float(f[i].max()):.1f} in", fontsize=7.6, color=house.INK2
        )
    A.heading(fig, *head)
    A.colour_bar(fig, pm, QPF_LEV, "Precipitation, inches of liquid", "max", ticklabels=QPF_TICKS)
    fig.savefig(out, dpi=A.MAP_DPI, pil_kwargs={"quality": 74, "method": 6})
    plt.close(fig)


def _render(job):
    period, show, day, rg = job
    R = _R
    dom = A.DOMAINS[rg]
    out = R["dirs"][(period, show, rg)] / f"W{day - 1}.webp"
    end = R["init"] + pd.Timedelta(days=day)
    span = f"day {day}" if period == "day" or day == 1 else f"days 1–{day}"
    run = f"run {R['init']:%-d %b %HZ}"
    sub = f"{'24 hours' if period == 'day' else 'Total since the run started,'} to {end:%a %-d %b %HZ}."
    if show == "control":
        f = R["control"][period][day]
        block = 2 if rg == "pac" and R["control_grid"] == "0p1" else 1
        head = (
            f"IFS control · {run}",
            f"Precipitation, {span}",
            f"{sub} One run on a {GRID_LABEL[R['control_grid']]} grid.",
        )
        amount_frame(out, R["clat"], R["clon"], f, dom, head, block)
    else:
        f, names = R["members"][period][day], R["names"]
        kicker = f"IFS-ENS · {len(names)} members · {run}"
        if show == "mean":
            head = (kicker, f"Mean precipitation, {span}", f"{sub} The members' mean, smoother than any one of them.")
            amount_frame(out, R["lat"], R["lon"], f.mean(0), dom, head)
        elif show == "stamps":
            head = (
                kicker,
                f"Precipitation in every member, {span}",
                f"{sub} Above each map: the member and its largest amount.",
            )
            stamps_frame(out, R["lat"], R["lon"], f, names, dom, STAMP_COLS[rg], head)
        else:
            t = next(t for t in THRESH_IN[period] if ge_key(t) == show)
            head = (kicker, f"Chance of {t:g} in or more, {span}", sub)
            A.prob_frame(out, R["lat"], R["lon"], (f >= t).mean(0), dom, head, f"% of members with {t:g} in or more")
    return out.stat().st_size


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--date", required=True, help="YYYYMMDD")
    ap.add_argument("--time", required=True, choices=("00", "12"))
    ap.add_argument("--control-grid", choices=tuple(STEP_DEG), default="0p25", help="the IFS control's grid")
    ap.add_argument("--procs", type=int, default=4)
    a = ap.parse_args()
    t0 = time.time()
    init = pd.Timestamp(f"{a.date}T{a.time}:00")
    print(f"== IFS-ENS and the IFS control ({a.control_grid}) {a.date} {a.time}Z: precipitation, days 1-15", flush=True)
    wire: dict = {}
    pert, lat, lon = fetch_perturbed(a.date, a.time, wire)
    ctl25, _, _ = fetch_control(a.date, a.time, "0p25", wire)  # the same 0.25-deg grid as the perturbed members
    members = {d: (np.concatenate([ctl25[d][None], f]), ["control", *n]) for d, (f, n) in pert.items() if d in ctl25}
    if not members:
        raise SystemExit("no day had the control and enough perturbed members: nothing drawn")
    control, clat, clon = (ctl25, lat, lon) if a.control_grid == "0p25" else fetch_control(a.date, a.time, "0p1", wire)
    t_fetch = time.time() - t0
    names = Counter(tuple(n) for _, n in members.values()).most_common(1)[0][0]
    mem = periods({d: f for d, (f, n) in members.items() if tuple(n) == names})  # one member list in every frame
    ctl = periods(control)
    print(f"  members: {len(names)}, days {sorted(mem['total'])}; control: days {sorted(ctl['total'])}", flush=True)
    shows = {p: ["mean", *map(ge_key, THRESH_IN[p]), "stamps", "control"] for p in PERIODS}
    dirs = {}
    for p in PERIODS:
        for show in shows[p]:
            for rg in A.DOMAINS:
                d = ANIM / f"qpf_{p}_{show}_{rg}"
                d.mkdir(parents=True, exist_ok=True)
                for f in d.glob("W*.webp"):
                    f.unlink()
                dirs[(p, show, rg)] = d
    _R.update(members=mem, names=names, lat=lat, lon=lon, control=ctl, clat=clat, clon=clon, init=init, dirs=dirs,
              control_grid=a.control_grid)  # fmt: skip
    days_of = {(p, s): sorted((ctl if s == "control" else mem)[p]) for p in PERIODS for s in shows[p]}
    jobs = [(p, s, d, rg) for (p, s), ds in days_of.items() for d in ds for rg in A.DOMAINS]
    import multiprocessing as mp

    A.warm_features()
    with mp.get_context("fork").Pool(a.procs) as pool:
        sizes = pool.map(_render, jobs, chunksize=2)
    what = {"mean": "IFS-ENS mean", "stamps": "IFS-ENS, all members", "control": "IFS control"}
    regions = {}
    for (p, s), ds in days_of.items():
        label = what.get(s) or f"IFS-ENS chance of {next(t for t in THRESH_IN[p] if ge_key(t) == s):g} in or more"
        for rg in A.DOMAINS:
            regions[f"qpf_{p}_{s}_{rg}"] = {
                "label": f"{label} · {A.DOMAINS[rg]['label']}",
                "frames": [
                    {
                        "idx": k,
                        "file": f"W{d - 1}.webp",
                        "date": (init + pd.Timedelta(days=d)).strftime("%Y-%m-%d"),
                        "label": window_label(init, p, d),
                    }
                    for k, d in enumerate(ds)
                ],
            }
    doc = {
        "ver": int(time.time()),
        "default": "qpf_total_mean_wc",
        "init": f"{init:%Y-%m-%dT%HZ}",
        "members": len(names),
        "control_grid": a.control_grid,
        "thresholds_in": {p: list(THRESH_IN[p]) for p in PERIODS},
        "regions": regions,
        "generated": time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()),
        "download_MB": round(sum(wire.values()) / 1e6),
        "runtime_s": {"fetch": round(t_fetch), "total": round(time.time() - t0)},
        "bytes_frames": int(sum(sizes)),
    }
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST.write_text(json.dumps(doc, separators=(",", ":")))
    print(
        f"wrote {len(sizes)} frames ({doc['bytes_frames'] / 1e6:.0f} MB), {doc['download_MB']} MB fetched, "
        f"{doc['runtime_s']['total']} s",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    rc = main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(rc or 0)
