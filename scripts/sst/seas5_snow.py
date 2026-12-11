#!/usr/bin/env python3
"""SEAS5 snowfall products for North America: 1-day snowfall threshold probabilities and monthly totals.

Data: the 6-hourly SEAS5 dataset's accumulated `snowfall` (m of water equivalent since the start) at
DAILY leadtimes for 6 months over 75N–25N, 170W–50W on the 1° grid, 51 members — one CDS request per
issue (data/seas5/sixh/na_{ym}_sf.grib, ~120 MB). Differencing consecutive days gives every member's
daily snowfall; a 10:1 snow-to-liquid ratio turns mm w.e. into cm of snow (stated on the figures).
Products per forecast month:
  * P(at least one day with ≥ T cm)      T in SNOW1D   → seas5_snow1d_{T}_{YYYY_MM}.webp
  * ensemble-mean monthly total (cm)                   → seas5_snowtot_mean_{YYYY_MM}.webp
  * P(monthly total ≥ T cm)              T in SNOWTOT  → seas5_snowtot_{T}_{YYYY_MM}.webp
  * monthly total as % of the SEAS5 1993–2016 hindcast mean (the `na_snow` monthly means the maps
    viewer already fetches; a model-consistent normal, since no gridded snowfall observation normal
    is on hand)                                          → seas5_snowtot_pct_{YYYY_MM}.webp
plus assets/sst/data/seas5_snow.json with the population-weighted table and, for the page's clickable
cities, every member's monthly total and largest 1-day fall at each city's cell. Members are not bias
corrected (no daily snowfall hindcast fetched); the % of normal map is the calibrated read.

    python seas5_snow.py fetch [--issue 202609]     # this issue's daily snowfall (Actions only)
    python seas5_snow.py build [--issue 202609]

The build reads no hindcast GRIB: seas5_ref.py reduces, once per start month, the 6-hourly snowfall
hindcast (raw key "sf:na", 6 chunks) to hc_snow_na_{MM}.npz — per lead month and cell, how many of the
600 hindcast samples reach each 1-day and monthly-total threshold, and the mean monthly total — and the
monthly `na_snow` hindcast (raw "m:na_snow") to hc_snow_normal_{MM}.npz, its mean rate per lead.
"""

from __future__ import annotations
import pyproj  # noqa: F401  first, before eccodes/xarray/cartopy load another libproj: "double free or corruption" abort at exit
import argparse
import calendar
import json
import os
import sys
import time
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cds_seq
from seas5_outlook import ASSETS, DATA, CENTRE, SYSTEM, CLIM_YEARS, L7_STATE, _client, hc_path, nleads
from seas5_build import load_field, valid_months
from seas5_popT import fetch_hc_months, month_hours, month_span, years_hours
import seas5_ref as SR
from seas5_extremes_build import CITIES

AREA = [75, -170, 25, -50]  # N, W, S, E — the na_snow box
SNOW1D = [5, 10, 20, 30]  # cm in one day
SNOWTOT = [10, 25, 50, 100]  # cm in the month
RATIO = 10.0  # cm of snow per cm of water equivalent
OUT_JSON = ASSETS / "data" / "seas5_snow.json"
MAP_W = 11.0
SIXH = DATA / "sixh"
UNIT, UNIT_NORMAL = "snow_na", "snow_normal"


def sf_path(ym: str, m7: bool = False) -> Path:
    """months 1–6 in one file; lead month 7 (from the October 2026 issue) in a second one, so an issue fetched before
    lead 7 existed keeps its file and only the 7th month is added"""
    return SIXH / (f"na_{ym}_sf_m7.grib" if m7 else f"na_{ym}_sf.grib")


def fetch(ym: str) -> bool:
    ok = _fetch(ym, False)
    if nleads(ym) >= 7:
        ok = _fetch(ym, True) and ok
    return ok


def _fetch(ym: str, m7: bool) -> bool:
    dest = sf_path(ym, m7)
    if dest.exists() and dest.stat().st_size > 0:
        return True
    dest.parent.mkdir(parents=True, exist_ok=True)
    ks = [7] if m7 else range(1, 7)
    hours = sorted({int(h) for k in ks for h in month_hours(ym, k) if int(h) % 24 == 0 and int(h) <= 5160})
    req = {
        "originating_centre": CENTRE,
        "system": SYSTEM,
        "variable": ["snowfall"],
        "year": [ym[:4]],
        "month": [ym[4:]],
        "day": ["01"],
        "leadtime_hour": [str(h) for h in hours],
        "area": AREA,
        "grid": [1.0, 1.0],
        "data_format": "grib",
    }
    tmp = dest.with_suffix(f".part{os.getpid()}")
    for attempt in range(3):
        t0 = time.time()
        try:
            print(f"  CDS snowfall NA {ym} ({len(hours)} daily steps) …", flush=True)
            if not cds_seq.held("seasonal-original-single-levels", req, tmp):
                _client().retrieve("seasonal-original-single-levels", req, str(tmp))
            if tmp.exists() and tmp.stat().st_size > 0:
                os.replace(tmp, dest)
                print(f"    done {dest.stat().st_size / 1e6:.0f} MB in {(time.time() - t0) / 60:.1f} min", flush=True)
                return True
        except cds_seq.Queued:
            return False
        except Exception as e:  # noqa: BLE001
            print(f"    attempt {attempt + 1} failed ({str(e)[:120]})", flush=True)
            time.sleep(30)
    return False


def hc_sf_path(ym: str, k: int) -> Path:
    return SIXH / f"hc_na_{ym[4:]}_m{k}_sf.grib"


def _hc_hours(month: str, k: int) -> list[str]:
    return years_hours(month, k, CLIM_YEARS, step=24, before=True)


def _hc_base(month: str) -> dict:
    """The hindcast snowfall request of a start month, without its lead hours."""
    return {
        "originating_centre": CENTRE,
        "system": SYSTEM,
        "variable": ["snowfall"],
        "year": [str(y) for y in CLIM_YEARS],
        "month": [month],
        "day": ["01"],
        "area": AREA,
        "grid": [1.0, 1.0],
        "data_format": "grib",
    }


def fetch_hindcast_all(month: str) -> bool:
    """Every hindcast month of a start month: one request for the months not held, else month by month."""
    ym, ks = _hc_issue(month), range(1, 7)
    merged = fetch_hc_months(
        _hc_base(ym[4:]),
        {k: _hc_hours(ym[4:], k) for k in ks},
        {k: hc_sf_path(ym, k) for k in ks},
        f"hindcast snowfall start {ym[4:]}",
    )
    return merged or all([fetch_hindcast(ym, k) for k in ks])  # noqa: C419  fetch every lead even after one fails


def fetch_hindcast(ym: str, k: int) -> bool:
    """Hindcast accumulated snowfall for forecast month k (25 members × 1993–2016, daily steps, plus the
    step before the month so the first day can be differenced) — the normal frequency for the ratio maps."""
    dest = hc_sf_path(ym, k)
    if dest.exists() and dest.stat().st_size > 0:
        return True
    # every start year's own month k (a leap February moves the later months by a day), plus the step before it
    hours = _hc_hours(ym[4:], k)
    req = dict(_hc_base(ym[4:]), leadtime_hour=hours)
    tmp = dest.with_suffix(f".part{os.getpid()}")
    for attempt in range(3):
        t0 = time.time()
        try:
            print(
                f"  CDS snowfall hindcast NA start {ym[4:]} month {k} ({len(hours)} steps × {len(CLIM_YEARS)} yr) …",
                flush=True,
            )
            if not cds_seq.held("seasonal-original-single-levels", req, tmp):
                _client().retrieve("seasonal-original-single-levels", req, str(tmp))
            if tmp.exists() and tmp.stat().st_size > 0:
                os.replace(tmp, dest)
                print(f"    done {dest.stat().st_size / 1e6:.0f} MB in {(time.time() - t0) / 60:.1f} min", flush=True)
                return True
        except cds_seq.Queued:
            return False
        except Exception as e:  # noqa: BLE001
            print(f"    attempt {attempt + 1} failed ({str(e)[:120]})", flush=True)
            time.sleep(30)
    return False


def _hc_issue(month: str) -> str:
    """A YYYYMM for a hindcast start month: the latest issue of that month not in the future (the request's
    leadtime hours cover every hindcast start year's own month, so its year does not set them)."""
    import datetime as _dt

    now = _dt.datetime.utcnow()
    m = int(month)
    return f"{now.year if m <= now.month else now.year - 1}{m:02d}"


def load_hindcast_daily(ym: str, k: int):
    """(sample, day, lat, lon) daily snowfall in cm of snow for forecast month k of the hindcast, samples =
    member × year, each start year on its own calendar: the daily steps of its own month k, differenced from the
    step before it (month 1 starts at 0 h: its first day is the accumulation itself). A year whose month is shorter
    (February outside a leap year) is NaN on the missing last day."""
    import xarray as xr

    ds = xr.open_dataset(hc_sf_path(ym, k), engine="cfgrib", backend_kwargs={"indexpath": ""})
    v = ds[next(iter(ds.data_vars))].sortby("step")
    dims = [d for d in v.dims if d not in ("latitude", "longitude", "step")]  # number, time (year)
    v = v.stack(sample=dims).transpose("sample", "step", "latitude", "longitude")
    acc = v.values
    hours = list((v.step.values / np.timedelta64(1, "h")).astype(int))
    yrs = np.broadcast_to(np.asarray(v["time"].values).astype("datetime64[Y]").astype(int) + 1970, (acc.shape[0],))
    spans = {int(y): month_span(f"{int(y)}{ym[4:]}", k) for y in set(yrs.tolist())}
    nd = max((min(h1, 5160) - h0) // 24 for h0, h1 in spans.values())
    daily = np.full((acc.shape[0], nd, *acc.shape[2:]), np.nan, dtype=np.float32)
    for y, (h0, h1) in spans.items():
        want = ([h0] if h0 > 0 else []) + list(range(h0 + 24, min(h1, 5160) + 1, 24))
        if any(h not in hours for h in want):
            raise ValueError(
                f"{hc_sf_path(ym, k).name}: start year {y} lacks steps of its own month {k} (a request on one calendar) — refetch"
            )
        a = acc[yrs == y][:, [hours.index(h) for h in want]]
        if h0 == 0:
            a = np.concatenate([np.zeros_like(a[:, :1]), a], axis=1)
        d = np.diff(a, axis=1)
        daily[yrs == y, : d.shape[1]] = np.clip(d, 0, None) * 1000.0 / 10.0 * RATIO
    return daily, v.latitude.values, v.longitude.values


# ── derived hindcast tables (seas5_ref) ──────────────────────────────────────
def derive_hc(month: str) -> None:
    """hc_snow_na_{MM}.npz: per lead month k, counts (uint16) of hindcast samples whose largest 1-day fall
    reaches each SNOW1D threshold (n1d_{T}) and whose monthly total reaches each SNOWTOT threshold (ntot_{T}),
    the mean monthly total (tot_mean, float32) and the sample count n — the build's former hmx/htot
    statistics, exactly (a share is count / n)."""
    ym = _hc_issue(month)
    arrs = {}
    meta = {"leads": [], "n": {}}
    lat = lon = None
    for k in [7] if L7_STATE["on"] else range(1, 7):  # the lead-7 table (seas5_ref L7 unit) reads only month 7
        if not hc_sf_path(ym, k).exists():
            continue
        hd, hlat, hlon = load_hindcast_daily(ym, k)
        if hd.shape[1] < 20:
            continue
        hmx = np.nanmax(hd, axis=1)
        htot = np.nansum(hd, axis=1)
        del hd  # NaN: days past a shorter month's end
        lat, lon = hlat, hlon
        for T in SNOW1D:
            arrs[f"m{k}_n1d_{T}"] = (hmx >= T).sum(axis=0).astype(np.uint16)
        for T in SNOWTOT:
            arrs[f"m{k}_ntot_{T}"] = (htot >= T).sum(axis=0).astype(np.uint16)
        arrs[f"m{k}_tot_mean"] = htot.mean(axis=0).astype(np.float32)
        meta["leads"].append(k)
        meta["n"][str(k)] = int(hmx.shape[0])
        print(f"    hindcast month {k}: {hmx.shape[0]} samples", flush=True)
    if not meta["leads"]:
        raise FileNotFoundError(f"no snowfall hindcast chunks for start month {month}")
    SR.save(SR.hc_ref(UNIT, month), meta=meta, lat=lat, lon=lon, **arrs)


def derive_normal(month: str) -> None:
    """hc_snow_normal_{MM}.npz: mean of the monthly `na_snow` hindcast (mtsfr, m w.e. s-1) per lead."""
    hc, lat, lon = load_field(hc_path("na_snow", f"{int(month):02d}"), "mtsfr")
    SR.save(SR.hc_ref(UNIT_NORMAL, month), lat=lat, lon=lon, normal=np.nanmean(hc, axis=0).astype(np.float32))


REF_UNITS = {UNIT: dict(raw=["sf:na"], fn=derive_hc), UNIT_NORMAL: dict(raw=["m:na_snow"], fn=derive_normal)}
RAW_HC = {
    "sf:na": (
        (lambda month: [hc_sf_path(_hc_issue(month), k) for k in range(1, 7)]),
        fetch_hindcast_all,
        True,  # waits in the CDS queue
    ),
    "sf7:na": (
        (lambda month: [hc_sf_path(_hc_issue(month), 7)]),
        (lambda month: fetch_hindcast(_hc_issue(month), 7)),
        True,
    ),
}


def load_daily(ym: str):
    """(member, day, lat, lon) daily snowfall in cm of snow, plus the valid date of each day."""
    import xarray as xr
    import pandas as pd

    ds = xr.open_dataset(sf_path(ym), engine="cfgrib", backend_kwargs={"indexpath": ""})
    v = ds[next(iter(ds.data_vars))]  # sf, m w.e. accumulated
    if sf_path(ym, True).exists():  # lead month 7: continues the accumulation
        d7 = xr.open_dataset(sf_path(ym, True), engine="cfgrib", backend_kwargs={"indexpath": ""})
        v7 = d7[next(iter(d7.data_vars))]
        v = xr.concat([v, v7.sel(step=[s for s in v7.step.values if s not in v.step.values])], dim="step")
    v = v.sortby("step")
    acc = v.values  # (number, step, lat, lon)
    if acc.ndim == 3:
        acc = acc[None]
    daily = np.diff(np.concatenate([np.zeros_like(acc[:, :1]), acc], axis=1), axis=1)
    daily = np.clip(daily, 0, None) * 1000.0 / 10.0 * RATIO  # m w.e. → mm w.e. → cm w.e. → cm snow
    init = pd.Timestamp(f"{ym[:4]}-{ym[4:]}-01")
    dates = pd.DatetimeIndex(
        [
            init + pd.Timedelta(hours=int(h)) - pd.Timedelta(hours=1)
            for h in (v.step.values / np.timedelta64(1, "h")).astype(int)
        ]
    )
    return daily.astype(np.float32), dates, v.latitude.values, v.longitude.values


def map_box():
    W = MAP_W
    H = W * (AREA[0] - AREA[2]) / (AREA[3] - AREA[1]) + 2.1
    return W, H, [0.03, 0.95 / H, 0.94, (H - 2.1) / H]


_PX = {}


def draw_map(field, lat, lon, levels, colors, label, title, sub, out: Path, extend="max", hatch=None):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import house

    house.apply()
    import textwrap
    from matplotlib.colors import BoundaryNorm, ListedColormap
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature

    pc = ccrs.PlateCarree()
    W, H, box = map_box()
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes(box, projection=pc)
    ax.set_extent([AREA[1], AREA[3], AREA[2], AREA[0]], crs=pc)
    ax.add_feature(cfeature.LAND, facecolor="#f4f4f1", zorder=0)
    m = ax.pcolormesh(
        lon,
        lat,
        field,
        cmap=ListedColormap(colors),
        norm=BoundaryNorm(levels, len(colors)),
        transform=pc,
        shading="auto",
        zorder=1,
    )
    if hatch is not None:
        ax.contourf(
            lon,
            lat,
            np.ma.masked_invalid(hatch),
            levels=[0.5, 1.5],
            colors="none",
            hatches=["////"],
            transform=pc,
            zorder=2,
        )
    ax.add_feature(cfeature.OCEAN, facecolor="#ffffff", zorder=2)
    ax.add_feature(cfeature.LAKES, facecolor="#ffffff", zorder=2)
    ax.coastlines(resolution="50m", linewidth=0.5, color="#333", zorder=3)
    ax.add_feature(cfeature.BORDERS.with_scale("50m"), linewidth=0.3, edgecolor="#666", zorder=3)
    ax.add_feature(cfeature.STATES.with_scale("50m"), linewidth=0.2, edgecolor="#6f6b64", zorder=3)
    ax.apply_aspect()
    for city in CITIES["us"]:  # no labels or dots on these maps;
        name, la, lo, _side = city[:4]  # the page overlays its own clickable markers at these fractions
        if name not in _PX:
            x, y = ax.transData.transform((lo, la))
            _PX[name] = (round(float(x / fig.bbox.width), 4), round(float(1 - y / fig.bbox.height), 4))
    fig.text(0.03, 1 - 0.14 / H, title, fontsize=13, fontweight="bold", va="top")
    fig.text(
        0.03,
        1 - 0.50 / H,
        "\n".join(textwrap.wrap(sub, int(W * 13))),
        fontsize=8.4,
        color="#444",
        va="top",
        linespacing=1.3,
    )
    cax = fig.add_axes([0.25, 0.40 / H, 0.50, 0.14 / H])
    cb = fig.colorbar(m, cax=cax, orientation="horizontal", extend=extend)
    cb.set_label(label, fontsize=8.5)
    cb.ax.tick_params(labelsize=7)
    fig.savefig(out, dpi=120, pil_kwargs={"quality": 86, "method": 6})
    plt.close(fig)


PROB_LEVELS = [0, 5, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100.01]
PROB_COLORS = [
    "#f4f4f1",
    "#e3ecf5",
    "#c9dcee",
    "#a9c8e4",
    "#86b1d8",
    "#6197c8",
    "#437bb3",
    "#2f629c",
    "#214b82",
    "#163665",
    "#0c224a",
]
TOT_LEVELS = [0, 1, 2.5, 5, 10, 15, 25, 40, 60, 90, 130, 200, 300]
TOT_COLORS = [
    "#f4f4f1",
    "#e8f0f7",
    "#d3e2f1",
    "#b6d0e8",
    "#94bcdd",
    "#6fa4cf",
    "#4f8bc0",
    "#396fa8",
    "#2b578c",
    "#213f6d",
    "#1a2e52",
    "#12203a",
]
PCT_LEVELS = [0, 25, 50, 75, 90, 110, 125, 150, 200, 300, 400]
PCT_COLORS = [
    "#8f2a0d",
    "#c8451c",
    "#e8703c",
    "#fbc39c",
    "#f4f4f1",
    "#dbe9f6",
    "#b7d2ec",
    "#8ab6df",
    "#5c95cd",
    "#3672b6",
]


def build(ym: str) -> dict:
    t0 = time.time()
    daily, dates, lat, lon = load_daily(ym)
    issue_lbl = f"{calendar.month_name[int(ym[4:])]} {ym[:4]} issue"
    ci = [(c[0], int(np.abs(lat - c[1]).argmin()), int(np.abs(lon - c[2]).argmin())) for c in CITIES["us"]]
    # hindcast normal: monthly-mean snowfall rate (m w.e. s-1) × seconds → cm snow, per forecast month
    normal = None
    nref = SR.load(SR.hc_ref(UNIT_NORMAL, ym[4:]))
    if nref is None:
        print(f"  {SR.hc_ref(UNIT_NORMAL, ym[4:]).name} missing — % of the hindcast normal skipped", flush=True)
    else:
        hlat, hlon = nref["lat"], nref["lon"]
        if hlat.shape == lat.shape and hlon.shape == lon.shape and np.allclose(hlat, lat) and np.allclose(hlon, lon):
            normal = nref["normal"]  # (lead, lat, lon)
    href = SR.load(SR.hc_ref(UNIT, ym[4:]))
    if href is None:
        print(f"  {SR.hc_ref(UNIT, ym[4:]).name} missing — ratio-of-normal maps skipped", flush=True)
    elif not (href["lat"].shape == lat.shape and href["lon"].shape == lon.shape):
        href = None
    doc = {
        "generated": time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()),
        "issue": ym,
        "ratio": RATIO,
        "thr1d": SNOW1D,
        "thrtot": SNOWTOT,
        "months": {},
        "cities": {},
    }
    for city in CITIES["us"]:
        name, la, lo, side = city[:4]
        doc["cities"][name] = {"lat": la, "lon": lo, "side": side, "months": {}}
    vms = valid_months(ym)
    for k, vm in enumerate(vms, start=1):
        sel = (dates.year == int(vm[:4])) & (dates.month == int(vm[5:]))
        if sel.sum() < 20:
            continue
        d = daily[:, sel]  # (member, day, lat, lon)
        mx = d.max(axis=1)
        tot = d.sum(axis=1)  # (member, lat, lon)
        mo = int(vm[5:])
        plabel = f"{calendar.month_abbr[mo]} {vm[:4]}"
        key = vm.replace("-", "_")
        rec = {
            "days": int(sel.sum()),
            "snow1d": {},
            "snowtot": {},
            "snow1d_pct": {},
            "snowtot_pct": {},
            "mean_total": None,
            "pct": None,
        }
        sub = f"SEAS5 51 members, daily snowfall from the accumulated field, {RATIO:.0f}:1 snow-to-liquid ratio, 1° cells, no bias correction. {issue_lbl}."
        hn = None  # hindcast threshold shares (derived table)
        if href is not None and k in href["meta"]["leads"]:
            n = href["meta"]["n"][str(k)]
            hn = {
                "1d": {T: href[f"m{k}_n1d_{T}"] / n for T in SNOW1D},
                "tot": {T: href[f"m{k}_ntot_{T}"] / n for T in SNOWTOT},
                "tot_mean": href[f"m{k}_tot_mean"],
            }
            print(f"    hindcast month {k}: {n} samples (derived table)", flush=True)
        subr = f"Share of the 51 members divided by the same share in SEAS5's own 1993–2016 hindcast (25 members × 24 years, same start month and lead), so the model's snowfall bias cancels; hatched where the normal chance is under 5 %. {RATIO:.0f}:1 ratio. {issue_lbl}."
        for T in SNOW1D:
            pf = (mx >= T).mean(axis=0)
            p = 100.0 * pf
            out = ASSETS / f"seas5_snow1d_{T}_{key}.webp"
            draw_map(
                p,
                lat,
                lon,
                PROB_LEVELS,
                PROB_COLORS,
                "probability (%)",
                f"SEAS5 · chance of a day with ≥ {T} cm of snow · {plabel}",
                sub,
                out,
                extend="neither",
            )
            rec["snow1d"][str(T)] = out.name
            if hn is not None:
                ph = hn["1d"][T]
                r = np.where(ph >= 0.05, np.clip(100.0 * pf / np.maximum(ph, 1e-6), 0, 9999), np.nan)
                out = ASSETS / f"seas5_snow1d_{T}_pct_{key}.webp"
                draw_map(
                    r,
                    lat,
                    lon,
                    PCT_LEVELS,
                    PCT_COLORS,
                    "% of the normal chance",
                    f"SEAS5 · chance of a day with ≥ {T} cm, as % of normal · {plabel}",
                    subr,
                    out,
                    extend="max",
                    hatch=np.where(ph < 0.05, 1.0, np.nan),
                )
                rec["snow1d_pct"][str(T)] = out.name
        mean_tot = tot.mean(axis=0)
        out = ASSETS / f"seas5_snowtot_mean_{key}.webp"
        draw_map(
            mean_tot,
            lat,
            lon,
            TOT_LEVELS,
            TOT_COLORS,
            "cm of snow",
            f"SEAS5 · ensemble-mean monthly snowfall · {plabel}",
            sub,
            out,
            extend="max",
        )
        rec["mean_total"] = out.name
        for T in SNOWTOT:
            pf = (tot >= T).mean(axis=0)
            p = 100.0 * pf
            out = ASSETS / f"seas5_snowtot_{T}_{key}.webp"
            draw_map(
                p,
                lat,
                lon,
                PROB_LEVELS,
                PROB_COLORS,
                "probability (%)",
                f"SEAS5 · chance the month's snowfall reaches {T} cm · {plabel}",
                sub,
                out,
                extend="neither",
            )
            rec["snowtot"][str(T)] = out.name
            if hn is not None:
                ph = hn["tot"][T]
                r = np.where(ph >= 0.05, np.clip(100.0 * pf / np.maximum(ph, 1e-6), 0, 9999), np.nan)
                out = ASSETS / f"seas5_snowtot_{T}_pct_{key}.webp"
                draw_map(
                    r,
                    lat,
                    lon,
                    PCT_LEVELS,
                    PCT_COLORS,
                    "% of the normal chance",
                    f"SEAS5 · chance the month reaches {T} cm, as % of normal · {plabel}",
                    subr,
                    out,
                    extend="max",
                    hatch=np.where(ph < 0.05, 1.0, np.nan),
                )
                rec["snowtot_pct"][str(T)] = out.name
        if normal is not None and k - 1 < normal.shape[0]:
            nrm = (
                normal[k - 1] * 86400.0 * calendar.monthrange(int(vm[:4]), mo)[1] * 100.0 * RATIO
            )  # m w.e./s → cm snow per month
            pct = np.where(nrm >= 1.0, np.clip(100.0 * mean_tot / np.maximum(nrm, 1e-6), 0, 9999), np.nan)
            out = ASSETS / f"seas5_snowtot_pct_{key}.webp"
            draw_map(
                pct,
                lat,
                lon,
                PCT_LEVELS,
                PCT_COLORS,
                "% of the hindcast normal",
                f"SEAS5 · monthly snowfall as % of the model's 1993–2016 normal · {plabel}",
                f"Ensemble-mean monthly snowfall against the mean of SEAS5's own 1993–2016 hindcast for the same start month and lead (25 members × 24 years), so the model's snowfall bias cancels. Hatched: normal under 1 cm a month. {issue_lbl}.",
                out,
                extend="max",
                hatch=np.where(nrm < 1.0, 1.0, np.nan),
            )
            rec["pct"] = out.name
        for name, i, j in ci:
            doc["cities"][name]["months"][vm] = {
                "tot": [round(float(v), 1) for v in tot[:, i, j]],
                "max1d": [round(float(v), 1) for v in mx[:, i, j]],
                "h1d": ({str(T): round(float(hn["1d"][T][i, j]), 3) for T in SNOW1D} if hn is not None else None),
                "htot": ({str(T): round(float(hn["tot"][T][i, j]), 3) for T in SNOWTOT} if hn is not None else None),
                "htot_mean": (round(float(hn["tot_mean"][i, j]), 1) if hn is not None else None),
                "normal": (
                    round(
                        float(normal[k - 1][i, j] * 86400.0 * calendar.monthrange(int(vm[:4]), mo)[1] * 100.0 * RATIO),
                        1,
                    )
                    if normal is not None and k - 1 < normal.shape[0]
                    else None
                ),
            }
        doc["months"][vm] = rec
        print(
            f"  {vm}: {sel.sum()} days, mean total at Chicago {tot[:, ci[12][1], ci[12][2]].mean():.1f} cm", flush=True
        )
    for name, (fx, fy) in _PX.items():
        doc["cities"][name]["x"], doc["cities"][name]["y"] = fx, fy
    OUT_JSON.write_text(json.dumps(doc, separators=(",", ":")))
    print(f"wrote {OUT_JSON} in {(time.time() - t0) / 60:.1f} min", flush=True)
    return doc


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["fetch", "hindcast", "build"])
    ap.add_argument("--issue", default=None)
    a = ap.parse_args()
    import datetime as _dt

    ym = a.issue or _dt.datetime.utcnow().strftime("%Y%m")
    if a.cmd == "fetch":
        sys.exit(0 if fetch(ym) else 1)
    if a.cmd == "hindcast":
        sys.exit(
            "the hindcast is handled by seas5_ref.py (units snow_na, snow_normal): python seas5_ref.py hindcast --month MM --only snow_na snow_normal"
        )
    build(ym)
