#!/usr/bin/env python3
"""Weeks 3-5 AR outlook from the extended ensembles: how often a river is overhead, and that frequency as an anomaly against
the model's own past forecasts, shown only where the forecast is distinguishable from them.

    gefs       GEFS extended 00Z (31 members, 6-hourly); climate: the GEFSv12 reforecast (below)
    aifssubs   AIFS-SUBS 00Z (101 members, one state a day, counted by ar_subs.py where the model runs); climate: its own
               hindcast, 20 years x 2 members (release ar-clim-subs-v1, ar-clim-subs.yml)
    geps       GEPS extended 00Z, Mondays and Thursdays (21 members, 12-hourly): the frequency alone, as no GEPS reforecast
               with moisture is held

AR frequency = the fraction of the week's times a point lies inside an atmospheric river: an ardetect object
(Guan and Waliser tests, 20N and north) in the proxy IVT* = K_EXT · PWAT · V850, the day 1-15 ensembles' rule.
K_EXT is FIXED (not refitted per cycle as on the day 1-15 maps) so that the live runs and the past forecasts use
the identical definition; its value is the mean of the per-cycle GEFS fits on the control's exact IVT (ar_ens.py).
Weeks: day d = UTC day init + (d-1); week 3 = days 15-21 (steps 336..498 h), week 4 = days 22-28, week 5 = days 29-35,
and weeks 3-4 together.

GEFS climatology (release ar-clim-v2, built by `ar_ext.py clim YEAR` in ar-clim.yml): GEFSv12 reforecast 2000-2019,
Wednesday 00Z 35-day starts, control + 4 perturbed members (p01-p04), per start x member x week the count of samples in a
river on 1-deg cells (each the sum over its four 0.5-deg points, 0..112). For a forecast, every start within ±15
days of the init's day of year (any year) is used: ~85 starts x 5 members.

Significance (site rule: nothing insignificant is shown): per cell, a two-sided Mann-Whitney U test of the member
frequencies against the past forecasts' member frequencies (H0: the forecast members are draws from the model's
climatological distribution), then Benjamini-Hochberg FDR at alpha 0.10 across the domain (Wilks 2016). Only cells
that pass are shaded. "Significant" means distinguishable from the model's own climate, NOT demonstrated skill: week-3+ AR
occurrence skill is low (DeFlorio et al. 2019). The frequency maps are the forecast itself, drawn whole.

    python ar_ext.py clim 2019 --out out/                      # reforecast counts for one year -> out/arclim_2019.npz
    python ar_ext.py newest --model geps                       # the newest complete run, YYYYMMDD
    python ar_ext.py live --model gefs [--date YYYYMMDD]       # -> assets/ar/ext[f]_<model>_<week>_<region>.webp + ar_ext_<model>.json
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ardetect as ARD
import arlib as A

SITE = Path(os.environ.get("SST_SITE_ROOT", HERE.parents[1]))
ASSETS = SITE / "assets" / "ar"
# k fitted on the GEFS control's exact IVT (17 levels) by ar_ens.py: 0.923 for 2026-10-07 12Z (r 0.96); frozen at 0.92.
# Changing it means rebuilding the release (load_clim refuses a mismatch).
K_EXT = float(os.environ.get("AR_K_EXT", "0.92"))
RF = "https://noaa-gefs-retrospective.s3.amazonaws.com/GEFSv12/reforecast"
RF_MEMBERS = ("c00", "p01", "p02", "p03", "p04")
WEEKS = {"w3": (15, 21), "w4": (22, 28), "w5": (29, 35)}
STEPS = tuple(range(336, 840, 6))  # days 15..35, 84 samples
# 0.5-deg points of the domain and the 1-deg cells they are summed into (each cell = its SW-anchored 2x2 block)
LAT5 = np.arange(10.0, 70.0, 0.5)
LON5 = np.arange(120.0, 330.0, 0.5)
LAT1 = LAT5[::2] + 0.25
LON1 = LON5[::2] + 0.25
REL_TAG = "ar-clim-v2"
# what a count counts, stored in each year's file and checked on load (v1 counted every sample with IVT* >= 250)
METHOD = "ardetect objects"
REL_URL = "https://github.com/scorvec/scorvec.github.io/releases/download/" + REL_TAG + "/arclim_{y}.npz"
YEARS = range(2000, 2020)
NAME = {"gefs": "GEFS extended", "aifssubs": "AIFS-SUBS", "geps": "GEPS extended"}
LEAST = {"gefs": 25, "aifssubs": 90, "geps": 18}  # members a map is drawn from
PER = {"gefs": 112, "aifssubs": 28, "geps": 56}  # a cell's count when a river is overhead all week: times x 4 points
OFTEN = {"gefs": "6-hourly times", "aifssubs": "days", "geps": "12-hourly times"}
SUBS_RUN = "https://github.com/scorvec/scorvec.github.io/releases/download/aifs-subs-run/aifssubs_ar_{d}.npz"
SUBS_CLIM = "https://github.com/scorvec/scorvec.github.io/releases/download/ar-clim-subs-v1/arsubs_{md}.npz"
SUBS_STARTS = ("1222", "1229", "0105", "0112", "0119", "0126", "0202", "0209", "0216", "0223")
GEPS_STEPS = tuple(range(336, 840, 12))


def k_ext():
    return K_EXT


def week_of(h):
    d = h // 24 + 1
    for w, (a, b) in WEEKS.items():
        if a <= d <= b:
            return w
    return None


def to5(v):
    """Global 0.5-deg field (90 -> -90, 0 -> 359.5) -> the domain points (lat ascending)."""
    nj, ni = v.shape
    lat = np.linspace(90, -90, nj)
    lon = np.arange(ni) * 360.0 / ni
    i = A.nearest_idx(lat, LAT5)
    j = A.nearest_idx(lon, LON5)
    return v[np.ix_(i, j)]


def decode_global(b):
    import eccodes as ec

    g = ec.codes_new_from_message(b)
    try:
        nj, ni = ec.codes_get(g, "Nj"), ec.codes_get(g, "Ni")
        v = ec.codes_get_values(g).reshape(nj, ni)
        if ec.codes_get(g, "latitudeOfFirstGridPointInDegrees") < 0:
            v = v[::-1]
    finally:
        ec.codes_release(g)
    return v


def counts(pwat, u, v, steps=STEPS):
    """(steps, lat5, lon5) arrays -> uint8 (3 weeks, lat1, lon1) counts of samples inside a detected river (the
    domain is wider than the maps, so rivers are judged on more than the part shown)."""
    kw = k_ext() * pwat
    ex = np.stack(
        [ARD.objects(kw[i] * np.hypot(u[i], v[i]), kw[i] * u[i], kw[i] * v[i], LAT5, LON5) for i in range(len(kw))]
    )
    out = np.zeros((3, len(LAT1), len(LON1)), "uint8")
    for wi, w in enumerate(WEEKS):
        sel = [k for k, h in enumerate(steps) if week_of(h) == w]
        c = ex[sel].sum(0)  # (lat5, lon5)
        out[wi] = c.reshape(len(LAT1), 2, len(LON1), 2).sum((1, 3))
    return out


# ── reforecast climatology ───────────────────────────────────────────────────────────────────────────────────
def rf_member(args):
    start, mem = args
    ymd = start.strftime("%Y%m%d") + "00"
    base = f"{RF}/{start:%Y}/{ymd}/{mem}/Days:10-35"
    want = {}
    for var, fn, lev in (
        ("pwat", f"pwat_eatm_{ymd}_{mem}.grib2", "entire atmosphere (considered as a single layer)"),
        ("u", f"ugrd_pres_{ymd}_{mem}.grib2", "850 mb"),
        ("v", f"vgrd_pres_{ymd}_{mem}.grib2", "850 mb"),
    ):
        recs = A.idx_records(f"{base}/{fn}")
        if recs is None:
            return start, mem, None
        for s, e, _nm, lv, st in recs:
            if lv == lev and st.endswith("hour fcst") and st.split()[0].isdigit() and int(st.split()[0]) in STEPS:
                want[(var, int(st.split()[0]))] = (f"{base}/{fn}", s, e)
    if len(want) != 3 * len(STEPS):
        return start, mem, None
    arr = {"pwat": np.zeros((len(STEPS), len(LAT5), len(LON5)), "float32")}
    arr["u"] = arr["pwat"].copy()
    arr["v"] = arr["pwat"].copy()
    si = {h: k for k, h in enumerate(STEPS)}

    def one(item):
        (var, h), (url, s, e) = item
        b = A.http_get(url, (s, e), src="aws-s3")
        if b is None or not b.startswith(b"GRIB"):
            raise RuntimeError(f"bad range {url}")
        arr[var][si[h]] = to5(decode_global(b))

    with ThreadPoolExecutor(12) as ex:
        list(ex.map(one, want.items()))
    return start, mem, counts(arr["pwat"], arr["u"], arr["v"])


def build_clim(year: int, out: Path, procs: int):
    t0 = time.time()
    d = dt.date(year, 1, 1)
    while d.weekday() != 2:  # Wednesdays
        d += dt.timedelta(days=1)
    starts = []
    while d.year == year:
        starts.append(d)
        d += dt.timedelta(days=7)
    jobs = [(s, m) for s in starts for m in RF_MEMBERS]
    res = {}
    with ProcessPoolExecutor(procs) as ex:
        for s, m, c in ex.map(rf_member, jobs):
            res[(s, m)] = c
            if m == RF_MEMBERS[-1]:
                print(f"  {s}: {'ok' if c is not None else 'missing'} ({time.time() - t0:.0f}s)", flush=True)
    ok_starts = [s for s in starts if all(res.get((s, m)) is not None for m in RF_MEMBERS)]
    C = np.stack([np.stack([res[(s, m)] for m in RF_MEMBERS]) for s in ok_starts])  # (start, member, week, lat, lon)
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out / f"arclim_{year}.npz",
        starts=np.array([s.isoformat() for s in ok_starts]),
        counts=C,
        members=np.array(RF_MEMBERS),
        lat=LAT1,
        lon=LON1,
        k=np.array(k_ext()),
        method=np.array(METHOD),
        steps=np.array(STEPS),
    )
    print(
        f"{year}: {len(ok_starts)}/{len(starts)} starts, {C.nbytes / 1e6:.0f} MB raw, {time.time() - t0:.0f}s, "
        f"{A.LEDGER.report()}",
        flush=True,
    )


# ── live ─────────────────────────────────────────────────────────────────────────────────────────────────────
GEFS = "https://noaa-gefs-pds.s3.amazonaws.com"


def live_member(args):
    date, mem = args
    arr = {"pwat": np.zeros((len(STEPS), len(LAT5), len(LON5)), "float32")}
    arr["u"] = arr["pwat"].copy()
    arr["v"] = arr["pwat"].copy()
    jobs = []
    for k, h in enumerate(STEPS):
        url = f"{GEFS}/gefs.{date}/00/atmos/pgrb2ap5/{mem}.t00z.pgrb2a.0p50.f{h:03d}"
        recs = A.idx_records(url)
        if recs is None:
            return mem, None
        for s, e, var, lev, _st in recs:
            if var == "PWAT" and lev.startswith("entire atmosphere"):
                jobs.append(("pwat", k, url, s, e))
            elif var in ("UGRD", "VGRD") and lev == "850 mb":
                jobs.append((var[0].lower(), k, url, s, e))
    if len(jobs) != 3 * len(STEPS):
        return mem, None

    def one(j):
        var, k, url, s, e = j
        b = A.http_get(url, (s, e), src="aws-s3")
        if b is None or not b.startswith(b"GRIB"):
            raise RuntimeError(f"bad range {url}")
        arr[var][k] = to5(decode_global(b))

    with ThreadPoolExecutor(12) as ex:
        list(ex.map(one, jobs))
    return mem, counts(arr["pwat"], arr["u"], arr["v"])


def near(day, init: dt.date, window=15) -> bool:
    """Whether a start date lies within ``window`` days of the run's, whatever their years."""
    from quantmet.degdays import doy366  # here: ar_subs.py reads this module where quantmet is not installed

    dd = abs(int(doy366(str(day))) - int(doy366(init)))  # 366-slot calendar: 1 March is 60 every year
    return min(dd, 366 - dd) <= window


def checked(z, what: str):
    if abs(float(z["k"]) - k_ext()) > 1e-6:
        raise SystemExit(f"{what}: k {float(z['k'])} != live k {k_ext()}: rebuild it or fix AR_K_EXT")
    if "method" not in z.files or str(z["method"]) != METHOD:
        raise SystemExit(f"{what} does not count {METHOD!r}: rebuild it")
    return z


def load_clim(model: str, init: dt.date, cache: Path):
    """The model's past forecasts started near this date, (start, member, week, lat, lon) shares of the time, and the years they
    are from; None for a model without any."""
    if model == "geps":
        return None
    cache.mkdir(parents=True, exist_ok=True)
    if model == "gefs":
        files = {f"arclim_{y}.npz": REL_URL.format(y=y) for y in YEARS}
    else:
        md = [m for m in SUBS_STARTS if near(f"{init.year}-{m[:2]}-{m[2:]}", init)]
        files = {f"arsubs_{m}.npz": SUBS_CLIM.format(md=m) for m in md}
    samples, ys = [], []
    for name, url in files.items():
        p = cache / name
        if not p.exists():
            b = A.http_get(url, src="github-release", timeout=300)
            if b is None and model == "gefs":
                raise SystemExit(f"climatology {url} not found")
            if b is None:  # a start date of the hindcast not built yet
                continue
            p.write_bytes(b)
        z = checked(np.load(p), name)
        c, starts = z["counts"], z["starts"]
        for i, start in enumerate(starts):
            if near(start, init):
                samples.append(c[i])
                ys.append(int(str(start)[:4]))
    if len(samples) < 40:
        print(f"::warning::{NAME[model]}: {len(samples)} past forecasts near {init:%d %b}: no anomaly map")
        return None
    return np.stack(samples).astype("float32") / PER[model], ys


def geps_run(date: str, work: Path):
    """(member, week, lat, lon) counts of one extended GEPS run: every member is in each step's file."""
    sys.path.insert(0, str(HERE.parent / "geps"))
    import datamart
    import eccodes as ec

    got: dict = {}

    def one(job):
        var, h = job
        b = datamart.get(datamart.url(date, var, h))
        if b is None:
            raise SystemExit(f"GEPS {date}: {var} at {h} h is missing")
        at = 0
        while (at := b.find(b"GRIB", at)) >= 0:
            n = int.from_bytes(b[at + 8 : at + 16], "big")
            with datamart._DECODE:
                g = ec.codes_new_from_message(b[at : at + n])
                m = ec.codes_get(g, "perturbationNumber")
                ec.codes_release(g)
                got[(var, m, h)] = to5(decode_global(b[at : at + n])).astype("float32")
            at += n

    names = ("PWAT_EATM_0", "UGRD_ISBL_0850", "VGRD_ISBL_0850")
    with ThreadPoolExecutor(datamart.WORKERS) as ex:
        list(ex.map(one, [(v, h) for v in names for h in GEPS_STEPS]))
    mems = sorted({m for _, m, _ in got})
    whole = [m for m in mems if all((v, m, h) in got for v in names for h in GEPS_STEPS)]
    return np.stack(
        [counts(*(np.stack([got[(v, m, h)] for h in GEPS_STEPS]) for v in names), GEPS_STEPS) for m in whole]
    )


def newest(model: str) -> str | None:
    """The newest run of the model that reaches week 5, YYYYMMDD."""
    if model == "gefs":
        sys.path.insert(0, str(HERE.parent / "gefs"))
        import gefs_live  # the GEFS page's resolver (00Z to 840 h)

        return gefs_live.latest_cycle(None)
    today = dt.datetime.now(dt.UTC).date()
    days = [today - dt.timedelta(days=i) for i in range(6)]
    if model == "aifssubs":
        there = lambda d: A.http_get(SUBS_RUN.format(d=f"{d:%Y%m%d}"), (0, 63), src="github-release") is not None  # noqa: E731
        return next((f"{d:%Y%m%d}" for d in days if there(d)), None)
    sys.path.insert(0, str(HERE.parent / "geps"))
    import datamart

    last = [("VGRD_ISBL_0850", GEPS_STEPS[-1]), ("PWAT_EATM_0", GEPS_STEPS[-1])]
    full = [d for d in days if d.weekday() in (0, 3)]
    return next(
        (d for d in (f"{d:%Y%m%d}" for d in full) if all(datamart.exists(datamart.url(d, v, h)) for v, h in last)), None
    )


def fetch(model: str, date: str, procs: int, work: Path):
    """(member, week, lat, lon) shares of the time inside a river."""
    if model == "gefs":
        mems = ["gec00"] + [f"gep{i:02d}" for i in range(1, 31)]
        with ProcessPoolExecutor(procs) as ex:
            res = dict(ex.map(live_member, [(date, m) for m in mems]))
        c = [res[m] for m in mems if res[m] is not None]
    elif model == "geps":
        c = geps_run(date, work)
    else:
        b = A.http_get(SUBS_RUN.format(d=date), src="github-release", timeout=300)
        if b is None:
            raise SystemExit(f"no AIFS-SUBS river counts for {date}")
        p = work / f"aifssubs_ar_{date}.npz"
        p.write_bytes(b)
        z = checked(np.load(p), p.name)
        if str(z["starts"][0]).replace("-", "") != date:
            raise SystemExit(f"{p.name} holds the run of {z['starts'][0]}")
        c = z["counts"][0]
    if len(c) < LEAST[model]:
        raise SystemExit(f"only {len(c)} complete members")
    return np.stack(list(c)).astype("float32") / PER[model]


# how the maps are drawn: a conic projection per region (its central meridian and latitude, the frame in 1000 km)
VIEW = {
    "pac": dict(at=(-165, 40), box=(-5.0, 5.6, -2.35, 2.75), towns=("Tokyo", "Honolulu", "San Francisco", "Seattle", "Anchorage")),
    "na": dict(at=(-97, 39), box=(-3.5, 3.6, -1.95, 2.0), towns=("San Francisco", "Seattle", "Denver", "Houston", "Chicago", "Miami", "New York")),
}  # fmt: skip
TOWNS = {
    "Tokyo": (139.7, 35.7), "Honolulu": (-157.9, 21.3), "San Francisco": (-122.4, 37.8), "Seattle": (-122.3, 47.6),
    "Anchorage": (-149.9, 61.2), "Denver": (-105.0, 39.7), "Houston": (-95.4, 29.8), "Chicago": (-87.6, 41.9),
    "Miami": (-80.2, 25.8), "New York": (-74.0, 40.7),
}  # fmt: skip
SHARE_LEV = [5, 10, 15, 20, 25, 30, 35, 40, 50, 60]
SHARE_COL = ["#d5e9e4", "#8cc7c2", "#3f98a6", "#246a92", "#2c3f7c", "#3a1f5c", "#1f0f36"]
ANOM_LEV = [-30, -20, -15, -10, -5, -2, 2, 5, 10, 15, 20, 30]
ANOM_COL = ["#6b3a12", "#99602a", "#bf8f4f", "#dcbc86", "#efdfc0", "#fbfaf6", "#d5e9e4", "#93cbc6", "#479dab", "#26688f", "#2b3a78"]  # fmt: skip


def ext_map(
    out: Path, region: str, kicker: str, title: str, sub: str, field, key: str, sig=None, normal=None, note: str = ""
):
    """One region's map: the share of the time (``sig`` None), smooth, or the anomaly on the cells that pass, over
    the climate's own frequency in contours."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import BoundaryNorm, LinearSegmentedColormap, ListedColormap
    from scipy.ndimage import gaussian_filter

    import house

    house.apply()
    import cartopy.crs as ccrs

    pc, v = ccrs.PlateCarree(), VIEW[region]
    x0, x1, y0, y1 = v["box"]
    fig = plt.figure(figsize=(14, 1.25 * (house.MAST + 0.9) + 14 * 0.96 * (y1 - y0) / (x1 - x0)))
    w, h = fig.get_size_inches()
    proj = ccrs.LambertConformal(central_longitude=v["at"][0], central_latitude=v["at"][1], standard_parallels=(25, 55))
    ax = fig.add_axes([0.02, 0.85 / h, 0.96, 1 - (house.MAST + 0.9) / h], projection=proj)
    ax.set_xlim(1e6 * x0, 1e6 * x1)
    ax.set_ylim(1e6 * y0, 1e6 * y1)
    north = LAT1 >= 20.0
    if sig is None:
        house.land(ax)
        lev = SHARE_LEV
        cm = LinearSegmentedColormap.from_list("river", SHARE_COL)
        nm = BoundaryNorm(lev, cm.N, extend="max")
        z = np.where(north[:, None], gaussian_filter(field, 1.0), np.nan)
        pm = ax.contourf(LON1, LAT1, z, lev, cmap=cm, norm=nm, extend="max", transform=pc, zorder=2)
        if np.nanmax(z) >= lev[0]:
            ax.contour(LON1, LAT1, z, lev, colors="white", linewidths=0.6, transform=pc, zorder=3)
    else:
        house.land(ax, colour=house.LAND_PLAIN, sea=house.PAPER)
        lev = ANOM_LEV
        cm = ListedColormap(ANOM_COL)
        cm.set_under("#43230a")
        cm.set_over("#1f1748")
        nm = BoundaryNorm(lev, cm.N)
        pm = ax.pcolormesh(
            LON1, LAT1, np.where(sig, field, np.nan), cmap=cm, norm=nm, transform=pc, rasterized=True, zorder=2
        )
        z = np.where(north[:, None], gaussian_filter(normal, 1.0), np.nan)
        cs = ax.contour(LON1, LAT1, z, [5, 10, 20, 30, 40], colors=house.INK2, linewidths=0.8, transform=pc, zorder=4)
        house.halo(*ax.clabel(cs, fmt="%d%%", fontsize=9), colour=house.PAPER)
    ax.gridlines(color=house.BORDER, lw=0.4, alpha=0.45, linestyle=(0, (1, 3)), xlocs=range(-180, 181, 20), ylocs=range(20, 71, 10), zorder=5)  # fmt: skip
    for name in v["towns"]:
        x, y = proj.transform_point(*TOWNS[name], pc)
        if 1e6 * x0 < x < 1e6 * x1 and 1e6 * y0 < y < 1e6 * y1:
            ax.plot(x, y, "o", ms=4.2, color=house.INK, mec="white", mew=0.9, zorder=8)
            house.halo(ax.annotate(name, (x, y), xytext=(6, 2), textcoords="offset points", fontsize=9.6, zorder=8))
    if note:
        ax.text(0.5, 0.5, note, transform=ax.transAxes, ha="center", va="center", fontsize=12, zorder=10,
                bbox=dict(facecolor="white", edgecolor=house.EDGE, boxstyle="round,pad=0.5"))  # fmt: skip
    cax = fig.add_axes([0.03, 0.46 / h, 0.42, 0.17 / h])
    cb = fig.colorbar(
        pm, cax=cax, orientation="horizontal", ticks=lev, drawedges=True, extend="max" if sig is None else "both"
    )
    cb.dividers.set_color("white")
    cax.tick_params(length=0, labelsize=9.6)
    fig.text(0.47, 0.545 / h, key, fontsize=10.5, fontweight="semibold", va="center", linespacing=1.3)
    house.masthead(fig, kicker, title, sub, "#246a92", left=0.02 * w)
    fig.savefig(out, dpi=115, pil_kwargs={"quality": 88, "method": 6})
    plt.close(fig)


VIEWS = {"w3": [0], "w4": [1], "w5": [2], "w34": [0, 1]}
WEEK_NAME = {"w3": "week 3", "w4": "week 4", "w5": "week 5", "w34": "weeks 3–4"}


def tested(f, c):
    """(anomaly in percentage points, cells that pass, cells tested) of member shares ``f`` against past ones ``c``."""
    from quantmet.stats import benjamini_hochberg as bh
    from scipy.stats import mannwhitneyu

    a, b = f.reshape(len(f), -1), c.reshape(len(c), -1)
    # 20N and north only: ardetect finds no rivers south of it (the trade-wind moisture flux reaches 250 there
    # most of the time), so the cells there are all zero
    north = np.repeat((LAT1 >= 20.0)[:, None], len(LON1), axis=1).ravel()
    test = ((a.std(0) > 0) | (b.std(0) > 0)) & north
    p = np.full(a.shape[1], np.nan)
    if test.any():
        p[test] = mannwhitneyu(a[:, test], b[:, test], axis=0, alternative="two-sided").pvalue
    anom = 100.0 * (f.mean(0) - c.mean(0))
    anom[LAT1 < 20.0] = np.nan
    return anom, bh(p).reshape(f.shape[1:]), int(test.sum())


def live(model: str, date, work: Path, procs: int):
    t0 = time.time()
    date = date or newest(model)
    if date is None:
        raise SystemExit(f"no {NAME[model]} run reaching week 5 in the last days")
    init = dt.date(int(date[:4]), int(date[4:6]), int(date[6:]))
    print(f"== {NAME[model]} {date} 00Z, weeks 3-5, k = {k_ext()}", flush=True)
    work.mkdir(parents=True, exist_ok=True)
    F = fetch(model, date, procs, work)  # (member, week, lat1, lon1)
    clim = load_clim(model, init, work / f"clim_{model}")
    doc = {"model": model, "init": init.isoformat() + "T00Z", "members": len(F), "k": k_ext(), "weeks": {}}
    if clim:
        C, ys = clim
        doc |= {"clim_starts": len(C), "clim_years": sorted(set(ys)), "clim_samples": int(C.shape[0] * C.shape[1])}
        C = C.reshape(-1, *C.shape[2:])
    kick = f"{NAME[model]}  ·  {len(F)} members  ·  run {init:%-d %b} 00Z".upper()
    for key, wk in VIEWS.items():
        f = F[:, wk].mean(1)
        d0 = init + dt.timedelta(days=WEEKS["w3" if key == "w34" else key][0] - 1)
        d1 = init + dt.timedelta(days=(WEEKS["w4"] if key == "w34" else WEEKS[key])[1] - 1)
        when = f"{d0:%-d %b}–{d1:%-d %b}"
        wd = {
            "label": WEEK_NAME[key].capitalize(),
            "from": d0.isoformat(),
            "to": d1.isoformat(),
            "share": {},
            "files": {},
        }
        for rg in A.ENS_REGIONS:
            out = ASSETS / f"extf_{model}_{key}_{rg}.webp"
            ext_map(out, rg, kick, f"How often a river is overhead, {WEEK_NAME[key]}",
                    f"Share of the {OFTEN[model]} inside an atmospheric river, {when}, averaged over every member.",
                    100.0 * f.mean(0), "% of the time inside an atmospheric river")  # fmt: skip
            wd["share"][rg] = out.name
        if clim:
            c = C[:, wk].mean(1)
            anom, sig, n_test = tested(f, c)
            for rg in A.ENS_REGIONS:
                out = ASSETS / f"ext_{model}_{key}_{rg}.webp"
                ext_map(out, rg, kick, f"Rivers against normal, {WEEK_NAME[key]}",
                        f"Change in the share of time inside a river, {when}, against the model's own past forecasts; significant cells only.",
                        anom, "percentage points of the time\nLines: the model's normal, %", sig, 100.0 * c.mean(0),
                        "" if sig.any() else "No significant difference from the model's normal")  # fmt: skip
                wd["files"][rg] = out.name
            wd |= {"n_sig": int(sig.sum()), "n_test": n_test}
            if sig.any():
                wd |= {
                    "max_pos": round(float(max(anom[sig].max(), 0)), 1),
                    "max_neg": round(float(min(anom[sig].min(), 0)), 1),
                }
            print(
                f"  {key}: {sig.sum()}/{n_test} significant cells; anomaly {np.nanmin(anom):.1f}..{np.nanmax(anom):.1f} pp"
            )
        doc["weeks"][key] = wd
    doc |= {"generated": time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()), "runtime_s": round(time.time() - t0)}
    (ASSETS / f"ar_ext_{model}.json").write_text(json.dumps(doc, separators=(",", ":")))
    print("== ext:", json.dumps(doc), flush=True)


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    a1 = sp.add_parser("clim")
    a1.add_argument("year", type=int)
    a1.add_argument("--out", default="out")
    a1.add_argument("--procs", type=int, default=4)
    a3 = sp.add_parser("newest")
    a3.add_argument("--model", choices=sorted(NAME), required=True)
    a2 = sp.add_parser("live")
    a2.add_argument("--model", choices=sorted(NAME), required=True)
    a2.add_argument("--date")
    a2.add_argument("--work", default=str(Path(tempfile.gettempdir()) / "arx"))
    a2.add_argument("--procs", type=int, default=4)
    a = ap.parse_args()
    if a.cmd == "clim":
        build_clim(a.year, Path(a.out), a.procs)
    elif a.cmd == "newest":
        print(newest(a.model) or "")
    else:
        live(a.model, a.date, Path(a.work), a.procs)
    return 0


if __name__ == "__main__":
    rc = main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(rc or 0)
