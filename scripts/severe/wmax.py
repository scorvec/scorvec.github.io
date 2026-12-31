#!/usr/bin/env python3
"""Severe-storm environments of the world, days 1-10: WMAXSHEAR in every member of the 00 UTC IFS-ENS.

    WMAXSHEAR = sqrt(2 CAPE) x (0-6 km bulk wind shear), m2 s-2

An hour counts as a severe environment by the criteria of Taszarek et al. (2020, J. Climate 33, 10263-10286): WMAXSHEAR
above WMS_MIN, CAPE above CAPE_MIN and shear above SHEAR_MIN. They took the CAPE of a parcel mixed over the lowest 500 m;
ECMWF's open data has the most-unstable parcel's only, which is never the smaller, so the criteria are met more easily
here. The ingredients alone cover much of the tropics on most days, so the main map also asks for storms in the model,
by the convective rain the same group's global study asks of a thunderstorm environment (Taszarek et al. 2021, npj Clim.
Atmos. Sci. 4, 35): RAIN_MIN, there over an hour, here the mean of the STEP hours that begin or end with the severe
state, which is harder to reach.

From the Google Cloud mirror of ECMWF's open data only, 0.25 deg, every STEP hours: most-unstable CAPE, convective
rain, the 10 m wind and the wind at LEVELS, of the 50 perturbed members and of the IFS control (which the ensemble files leave out). The
wind 6 km above the ground is interpolated in ln p between LEVELS, at the pressure the standard atmosphere has 6 km
above the model's surface: the 500 hPa wind in its place is good near sea level only (ERA5, 21 days of July-August 2026:
correlation 0.99 below 50 m, 0.83 and 28 % too little shear at 1000-1500 m). Ground above HIGH_M is left out, since its
6 km lies above the last level.

A day is the four states 06, 12, 18 and 24 UTC. Drawn for each day and region (REGIONS), W<day-1>.webp:
    wmax_storms_<region>/    the share of the members with convective rain in a severe environment
    wmax_chance_<region>/    the share of the members with a severe environment at any of the four
    wmax_median_<region>/    the members' median of the day's highest WMAXSHEAR
    wmax_control_<region>/   the control's highest WMAXSHEAR
and assets/sst/anim/wmax_manifest.json: the loops, the run and what the fetch cost.

    python scripts/severe/wmax.py --date 20261227
"""

from __future__ import annotations

import pyproj  # noqa: F401  (load pyproj's libproj before eccodes)

import argparse
import datetime as dt
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "scripts" / "ecmwf"), str(ROOT / "scripts" / "lib")]
import house
import rangefetch as rf
import subx_maps as SM

SOURCES = ["google"]
DAYS, STEP = 10, 6
LEVELS = (500, 400, 300)  # hPa, downward in pressure
MEMBERS, BATCH = 50, 10
WMS_MIN, CAPE_MIN, SHEAR_MIN = 500.0, 150.0, 10.0  # m2 s-2, J/kg, m/s
RAIN_MIN = 0.25  # mm/h
DEPTH, HIGH_M = 6000.0, 3100.0
SOUTH = -62.0
LAT = 90.0 - 0.25 * np.arange(round((90.0 - SOUTH) / 0.25) + 1)
LAT_TROPICS = np.abs(LAT) <= 30.0
NOT_SET = 9999.0  # GRIB's missing value: a column without an unstable parcel
SURFACE = ("mucape", "10u", "10v", "cp")
KEYS = (*((p, None) for p in SURFACE), *((c, lev) for lev in LEVELS for c in "uv"))
ANIM = Path(os.environ.get("SST_SITE_ROOT", ROOT)) / "assets" / "sst" / "anim"

_REGIONAL = dict(dpi=165, states=False)
REGIONS = {
    "glb": dict(label="World", extent=(-180, 180, -58, 68), central=10, proj="merc", dpi=210, states=False),
    "na": dict(SM.DOMAINS["na"], dpi=165),
    "eur": dict(
        label="Europe", extent=(-20, 50, 30, 68), box=(-2500, 2900, -1750, 2500), central=12, proj="equal", **_REGIONAL
    ),
    "sam": dict(SM.DOMAINS["sa"], **_REGIONAL),
    "saf": dict(label="Southern Africa", extent=(5, 55, -38, 2), central=30, **_REGIONAL),
    "sas": dict(label="South and Southeast Asia", extent=(60, 125, 0, 40), central=92, **_REGIONAL),
    "eas": dict(label="East Asia", extent=(95, 150, 15, 55), central=122, **_REGIONAL),
    "aus": dict(label="Australia and New Zealand", extent=(108, 180, -48, -5), central=144, **_REGIONAL),
}
SHOWS = {
    "storms": "Chance of storms in a severe environment",
    "chance": "Chance of a severe environment, storms or not",
    "median": "WMAXSHEAR, members' median",
    "control": "WMAXSHEAR, IFS control",
}
SHARE_LEV = [5, 10, 20, 30, 40, 50, 60, 70, 80, 90]
WMS_LEV = [100, 200, 300, 400, 500, 600, 800, 1000, 1250, 1500]


# ── the index ───────────────────────────────────────────────────────────────────────────────────────────────────────
def standard_pressure(z):
    """hPa at z metres in the standard atmosphere's troposphere."""
    return 1013.25 * (1.0 - np.asarray(z) / 44330.8) ** 5.25588


def top_weights(ground):
    """Weights (level, lat, lon) of LEVELS that give the wind DEPTH above ground (metres), linear in ln p."""
    x = np.log(standard_pressure(np.clip(ground, 0.0, HIGH_M) + DEPTH))
    at = np.log(LEVELS)
    w = np.zeros((len(LEVELS), *x.shape), np.float32)
    for k in range(len(LEVELS) - 1):
        here = (x <= at[k]) & (x >= at[k + 1])
        f = (at[k] - x) / (at[k] - at[k + 1])
        w[k][here], w[k + 1][here] = (1 - f)[here], f[here]
    return w


def index(f, w):
    """(WMAXSHEAR, whether the environment is severe) of one state: f by KEYS, w from top_weights."""
    cape = np.where(f[("mucape", None)] == NOT_SET, 0.0, np.maximum(f[("mucape", None)], 0.0))
    du, dv = (sum(w[k] * f[(c, lev)] for k, lev in enumerate(LEVELS)) - f[(f"10{c}", None)] for c in "uv")
    shear = np.hypot(du, dv)
    wms = np.sqrt(2.0 * cape) * shear
    return wms.astype(np.float32), (wms > WMS_MIN) & (cape > CAPE_MIN) & (shear > SHEAR_MIN)


# ── fetch ───────────────────────────────────────────────────────────────────────────────────────────────────────────
def _key(e):
    return e["param"], int(e["levelist"]) if e.get("levtype") == "pl" else None


def _read(rel, entries, wire):
    rows = tuple(range(LAT.size))
    west = {}

    def field(v, lat, lon):
        if not west:
            if not np.allclose(lat, LAT):
                raise RuntimeError(f"{rel}: not the 0.25-degree grid from the north pole")
            west["shift"] = -int(np.argmin(np.asarray(lon) % 360.0))  # 0 E first
        return np.roll(np.asarray(v, np.float32), west["shift"], axis=1)

    return rf.fetch_rows(rel, entries, rows, sources=SOURCES, stats=wire, each=field)


def ground(date, wire):
    """The model's surface height (m), from the control's first state."""
    ((rel, idx),) = rf.oper_files(date, "00", "ifs", 0, sources=SOURCES)
    want = [e for e in idx if e["param"] == "z" and e.get("levtype") == "sfc"]
    return _read(rel, want, wire)[0] / 9.80665


def states(date, step, wire):
    """(member, fields by KEYS) of one step: the control (0), then the perturbed members."""
    ((rel, idx),) = rf.oper_files(date, "00", "ifs", step, sources=SOURCES)
    want = [e for e in idx if _key(e) in KEYS]
    if len(want) != len(KEYS):
        raise RuntimeError(f"step {step}: the control has {len(want)} of {len(KEYS)} fields")
    yield 0, dict(zip(map(_key, want), _read(rel, want, wire)))
    held: dict = {}
    for e in rf.fetch_index(date, "00", "ifs", step, "ef", sources=SOURCES):
        if e.get("type") == "pf" and _key(e) in KEYS:
            held.setdefault(int(e["number"]), []).append(e)
    full = sorted(m for m, es in held.items() if len(es) == len(KEYS))
    if len(full) != MEMBERS:
        raise RuntimeError(f"step {step}: {len(full)} complete perturbed members")
    rel = rf.path_for(date, "00", "ifs", step, "ef") + ".grib2"
    for i in range(0, len(full), BATCH):
        es = [e for m in full[i : i + BATCH] for e in held[m]]
        got = _read(rel, es, wire)
        for j, m in enumerate(full[i : i + BATCH]):
            k = slice(j * len(KEYS), (j + 1) * len(KEYS))
            yield m, dict(zip(map(_key, es[k]), got[k]))


def one_day(date, day, w, high, before, wire):
    """{show: (lat, lon)} of a day. before: every member's severe points and rain since the start of the run at the
    state the day begins with, moved on to the one it ends with."""
    shape = (MEMBERS + 1, *high.shape)
    peak = np.zeros(shape, np.float32)
    severe, storm = np.zeros(shape, bool), np.zeros(shape, bool)
    for step in range(24 * (day - 1) + STEP, 24 * day + 1, STEP):
        for m, f in states(date, step, wire):
            wms, bad = index(f, w)
            rain = f[("cp", None)] * 1000.0  # m to mm
            wet = rain - before["rain"][m] > RAIN_MIN * STEP
            np.maximum(peak[m], wms, out=peak[m])
            severe[m] |= bad
            storm[m] |= wet & (bad | before["severe"][m])
            before["severe"][m], before["rain"][m] = bad, rain
    out = {
        "storms": 100.0 * storm[1:].mean(axis=0),
        "chance": 100.0 * severe[1:].mean(axis=0),
        "median": np.median(peak[1:], axis=0),
        "control": peak[0],
    }
    return {k: np.where(high, np.nan, v).astype(np.float32) for k, v in out.items()}


# ── frames ──────────────────────────────────────────────────────────────────────────────────────────────────────────
def colours(levels):
    """White under the first level, then yellow through red to purple."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap

    ramp = plt.get_cmap("magma_r")(np.linspace(0.04, 0.88, len(levels)))
    cm = ListedColormap(ramp[:-1])
    cm.set_under("white")
    cm.set_over(ramp[-1])
    return cm


def frame(job):
    """One map -> its bytes."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    show, region, day, field, init, path = job
    house.apply()
    dom = REGIONS[region]
    share = show in ("storms", "chance")
    levels = SHARE_LEV if share else WMS_LEV
    keep = SM.in_view(LAT, dom)
    fig, ax, cax = SM.loop_figure(dom)
    ax.set_facecolor("#cfccc5")  # the ground left out
    mesh = SM.panel(ax, LAT[keep], np.arange(0, 360, 0.25), field[keep], dom, levels, colours(levels))
    valid = init + dt.timedelta(days=day - 1)
    model = "IFS control" if show == "control" else f"IFS-ENS, {MEMBERS} members"
    ax.set_title(
        f"{dom['label']} — {SHOWS[show]}\n{model}, init {init:%b %d} 00Z · day {day}, {valid:%a %d %b}",
        fontsize=11,
        fontweight="bold",
        loc="left",
        pad=6,
    )
    cb = fig.colorbar(mesh, cax=cax, orientation="horizontal", ticks=levels)
    cb.ax.xaxis.set_label_position("top")
    cb.set_label("% of members" if share else "m² s⁻², the day's highest of four states", fontsize=9)
    cb.ax.tick_params(labelsize=7.5, pad=1.5)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dom["dpi"], facecolor="white", pil_kwargs={"quality": 70, "method": 6})
    plt.close(fig)
    return path.stat().st_size


def card(field, path: Path):
    """The homepage card's picture: South America's chance, square and without words."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    dom = dict(REGIONS["sam"], extent=(-82, -34, -45, 3))
    keep = SM.in_view(LAT, dom)
    fig = plt.figure(figsize=(4.8, 4.8))
    ax = fig.add_axes([0, 0, 1, 1], projection=SM.projection(dom))
    ax.set_facecolor("#cfccc5")
    SM.panel(ax, LAT[keep], np.arange(0, 360, 0.25), field[keep], dom, SHARE_LEV, colours(SHARE_LEV))
    fig.savefig(path, dpi=100, pil_kwargs={"quality": 80, "method": 6})
    plt.close(fig)


def draw(days: dict, init: dt.datetime, out: Path, procs: int, meta: dict):
    """Every loop's frames and the manifest from {day: fields}."""
    jobs, regions = [], {}
    for show, name in SHOWS.items():
        for region, dom in REGIONS.items():
            rid = f"wmax_{show}_{region}"
            for old in (out / rid).glob("W*.webp"):
                old.unlink()
            frames = []
            for i, (day, fields) in enumerate(sorted(days.items())):
                valid = init + dt.timedelta(days=day - 1)
                fn = f"W{day - 1}.webp"
                jobs.append((show, region, day, fields[show], init, out / rid / fn))
                frames.append(
                    {"idx": i, "file": fn, "date": f"{valid:%Y-%m-%d}", "label": f"day {day} · {valid:%a %b %d}"}
                )
            regions[rid] = {"label": f"{name} · {dom['label']}", "n_frames": len(frames), "frames": frames}
    SM.fetch_features()
    with mp.get_context("fork").Pool(procs) as pool:
        size = sum(pool.imap_unordered(frame, jobs, chunksize=2))
    doc = {"ver": int(time.time()), "init": f"{init:%Y-%m-%dT%HZ}", "default": "wmax_storms_glb", **meta}
    (out / "wmax_manifest.json").write_text(json.dumps(doc | {"regions": regions}, separators=(",", ":")))
    print(f"  {len(jobs)} frames, {size / 1e6:.0f} MB", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--date", required=True, help="YYYYMMDD of the 00 UTC run")
    ap.add_argument("--days", type=int, default=DAYS)
    ap.add_argument("--procs", type=int, default=os.cpu_count() or 2)
    ap.add_argument("--out", type=Path, default=ANIM)
    ap.add_argument("--card", type=Path, help="also draw the homepage card's picture here")
    a = ap.parse_args()
    t0, wire = time.time(), {}
    z = ground(a.date, wire)
    w, high = top_weights(z), z > HIGH_M
    shape = (MEMBERS + 1, *z.shape)
    before = {"severe": np.zeros(shape, bool), "rain": np.zeros(shape, np.float32)}
    days = {}
    for day in range(1, a.days + 1):
        days[day] = one_day(a.date, day, w, high, before, wire)
        cover = [100 * np.nanmean(days[day][k][LAT_TROPICS] >= 50) for k in ("storms", "chance")]
        print(
            f"  day {day}: 30S-30N at 50 % or more, storms {cover[0]:.1f} %, environment {cover[1]:.1f} %, "
            f"{time.time() - t0:.0f} s",
            flush=True,
        )
    meta = {"members": MEMBERS, "download_MB": round(sum(wire.values()) / 1e6)}
    print(f"  {meta['download_MB']} MB fetched in {time.time() - t0:.0f} s", flush=True)
    draw(days, dt.datetime.strptime(a.date, "%Y%m%d"), a.out, a.procs, meta)
    if a.card:
        card(days[min(2, a.days)]["storms"], a.card)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
