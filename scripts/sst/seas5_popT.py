#!/usr/bin/env python3
"""Population-weighted 2 m temperature distributions from SEAS5's 6-hourly members.

For the United States (CONUS) and Brazil: every member's 6-hourly 2 m temperature
on a 1° grid, population-weighted into one national series per member, averaged
to daily means, and pooled month by month into a distribution — 51 members ×
~30 days ≈ 1,500 daily values per month. This issue is drawn against the
previous issue for the months both cover, so the reader sees how the whole
distribution moved, not just the mean: a shift, a widening, a fatter warm tail.

Two rows per country. Top: the model's own temperatures (°F for the US, °C for
Brazil), which carry SEAS5's bias but compare cleanly issue to issue. Bottom:
anomalies against the model's 1993–2016 hindcast monthly mean at each grid point
(the monthly hindcast already pulled for the tercile maps), so drift and bias
are removed and the two issues are on the same footing at their different leads.

Population: geonames cities15000 (places ≥ 15,000 people), feature codes for
populated places and capitals only — PPLX "sections of populated place" are
excluded because they duplicate their parent city — summed into the 1° cells
of the CDS grid. National series = Σ pop·T / Σ pop over the country's cells.

Data: seasonal-original-single-levels, 2m_temperature, leadtime_hour 6..4416
in monthly chunks, cached under scripts/sst/data/seas5/sixh/. ~120 MB per
country per issue. Fetched in GitHub Actions only, this issue only.

Derived tables (seas5_ref.py; the build never reads the raw hindcast,
the geonames file or the ERA5 store):
  obs_popT_pop.npz        population per 1° cell of each region's CDS grid (from geonames)
  obs_popT_era5.npz       observed population-weighted normals/records per calendar month
                          (ERA5 daily store, 1.5°)
  hc_popT_hc_{MM}.npz     hindcast 1993–2016 mean 2 m temperature per lead on the region grids
  is_popT_issue_{ym}.npz  each member's population-weighted daily series + the hindcast month
                          mean, per region and lead — next month's "previous issue" curves

    python scripts/sst/seas5_popT.py fetch [--issue 202609]   # this issue (Actions only)
    python scripts/sst/seas5_popT.py build [--issue 202609]
    python scripts/sst/seas5_popT.py       # both
"""

from __future__ import annotations

import pyproj  # noqa: F401  first, before eccodes/xarray/cartopy load another libproj: "double free or corruption" abort at exit
import argparse
import calendar
import contextlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
from localdirs import env_dir
import cds_seq
from seas5_outlook import ASSETS, DATA, CENTRE, SYSTEM, _client, hc_path, nleads, previous_issues
from seas5_build import valid_months
import seas5_ref as R

SIXH = DATA / "sixh"
OUT_JSON = ASSETS / "data" / "seas5_popT.json"

REGIONS = {
    # key: (label, country code, CDS area [N, W, S, E], display unit)
    "us": ("United States (CONUS)", "US", [50, -125, 25, -66], "F"),
    "br": ("Brazil", "BR", [6, -74, -34, -34], "C"),
}
PPL_CODES = {"PPL", "PPLA", "PPLA2", "PPLA3", "PPLA4", "PPLA5", "PPLC", "PPLG", "PPLS"}
MONTHS = 6  # the monthly hindcast's leads; an issue's forecast chunks run to nleads(ym) (7 from Oct 2026)
_HC_CACHE: dict = {}


# ── lead hours per forecast month ────────────────────────────────────────────
def month_span(ym: str, k: int) -> tuple[int, int]:
    """(H0, H1): lead hours of the start and end of forecast month k (1-based) of a run started on the 1st of ym,
    from that run's own calendar (a leap February moves every later boundary by 24 h)."""
    y, m = int(ym[:4]), int(ym[4:])
    days_before = 0
    for j in range(1, k):
        mm = (m - 1 + j - 1) % 12 + 1
        yy = y + (m - 1 + j - 1) // 12
        days_before += calendar.monthrange(yy, mm)[1]
    mm = (m - 1 + k - 1) % 12 + 1
    yy = y + (m - 1 + k - 1) // 12
    ndays = calendar.monthrange(yy, mm)[1]
    return days_before * 24, (days_before + ndays) * 24


def month_hours(ym: str, k: int) -> list[str]:
    """6-hourly leadtime hours covering forecast month k (1-based) of an issue
    starting on the 1st: day d's mean uses the 06, 12, 18 and next-00 UTC steps."""
    h0, h1 = month_span(ym, k)
    return [str(h) for h in range(h0 + 6, h1 + 1, 6)]


def years_hours(month: str, k: int, years, step: int = 6, before: bool = False) -> list[str]:
    """The leadtime hours a request for forecast month k needs to cover that month in every start year of `years`
    (one year: the issue; 1993–2016: the hindcast), every `step` hours: each year's own (H0, H1] — the hindcast mixes
    calendars, and one year's hours would put the month a day off in the others. `before` adds each year's H0 (> 0),
    the step an accumulation is differenced from."""
    hs = set()
    for y in years:
        h0, h1 = month_span(f"{y}{int(month):02d}", k)
        hs.update(range(h0 + step, h1 + 1, step))
        if before and h0 > 0:
            hs.add(h0)
    return [str(h) for h in sorted(hs) if h <= 5160]


def in_month(hours, ym: str, k: int) -> np.ndarray:
    """Mask of the steps (lead hours) inside forecast month k, (H0, H1], of a run started on the 1st of ym."""
    h0, h1 = month_span(ym, k)
    hours = np.asarray(hours, dtype=int)
    return (hours > h0) & (hours <= h1)


CDS_FIELDS = 10000  # the CDS limit on one request: lead hours x start days x years x variables


def fetch_hc_months(base: dict, hours: dict[int, list], dests: dict[int, Path], label: str) -> bool:
    """The hindcast chunks of several forecast months in as few requests as the CDS field limit allows, split into
    dests[k] by lead hour. A daily request waits hours in the CDS queue and then runs in minutes, so six months in one
    request cost one wait, not six. base: the request without its lead hours; hours[k]: the lead hours of month k's
    own request. Each chunk holds exactly the messages that request would have returned (a lead hour two months ask
    for goes to both). False when a request did not come or a month came back short: the caller then asks month by
    month."""
    need = {k: d for k, d in dests.items() if not (d.exists() and d.stat().st_size > 0)}
    if not need:
        return True
    R.guard_fetch("Copernicus CDS")
    want = {k: {int(h) for h in hours[k]} for k in need}
    per_hour = len(base["year"]) * len(base["day"]) * len(base["variable"])
    groups: list[list[int]] = []  # consecutive months, each group within the limit
    for k in sorted(need):
        if groups and len(set().union(*(want[q] for q in [*groups[-1], k]))) * per_hour <= CDS_FIELDS:
            groups[-1].append(k)
        else:
            groups.append([k])
    return all([_fetch_hc_group(base, {k: want[k] for k in g}, need, label) for g in groups])  # noqa: C419  ask for every group even after one fails


def _fetch_hc_group(base: dict, want: dict[int, set], dests: dict[int, Path], label: str) -> bool:
    import eccodes
    from cds_seq import retrieve

    first = dests[min(want)]
    src = first.with_name(f"{first.stem}_months.grib")
    src.unlink(missing_ok=True)  # one a stopped run left may hold other months
    req = dict(base, leadtime_hour=[str(h) for h in sorted(set().union(*want.values()))])
    span = f"month {min(want)}" if len(want) == 1 else f"months {min(want)}-{max(want)}"
    if not retrieve("seasonal-original-single-levels", req, src, f"{label} {span}"):
        return False
    parts = {k: dests[k].with_name(dests[k].name + ".part") for k in want}
    seen = {k: set() for k in want}
    with contextlib.ExitStack() as stack:
        out = {k: stack.enter_context(open(q, "wb")) for k, q in parts.items()}
        f = stack.enter_context(open(src, "rb"))
        while (h := eccodes.codes_grib_new_from_file(f)) is not None:
            try:
                end = int(eccodes.codes_get(h, "endStep"))
                for k in want:
                    if end in want[k]:
                        out[k].write(eccodes.codes_get_message(h))
                        seen[k].add(end)
            finally:
                eccodes.codes_release(h)
    src.unlink()
    if any(seen[k] != want[k] for k in want):
        short = {k: len(want[k] - seen[k]) for k in want if seen[k] != want[k]}
        print(f"    {label} {span}: lead hours missing per month {short} - asking month by month", flush=True)
        for q in parts.values():
            q.unlink(missing_ok=True)
        return False
    for k, q in parts.items():
        q.replace(dests[k])
    print(f"    {label} {span}: {len(want)} month chunk(s) written", flush=True)
    return True


def chunk_path(region: str, ym: str, k: int) -> Path:
    return SIXH / f"{region}_{ym}_m{k}.grib"


def fetch_chunk(region: str, ym: str, k: int) -> bool:
    dest = chunk_path(region, ym, k)
    if dest.exists() and dest.stat().st_size > 0:
        return True
    dest.parent.mkdir(parents=True, exist_ok=True)
    hours = month_hours(ym, k)
    if int(hours[-1]) > 5160:  # SEAS5 6-hourly runs to 215 days
        hours = [h for h in hours if int(h) <= 5160]
    req = {
        "originating_centre": CENTRE,
        "system": SYSTEM,
        "variable": ["2m_temperature"],
        "year": [ym[:4]],
        "month": [ym[4:]],
        "day": ["01"],
        "leadtime_hour": hours,
        "area": REGIONS[region][2],
        "grid": [1.0, 1.0],
        "data_format": "grib",
    }
    tmp = dest.with_suffix(".part")
    for attempt in range(3):
        t0 = time.time()
        try:
            print(f"  CDS 6-hourly {region} {ym} month {k} ({len(hours)} steps) …", flush=True)
            if not cds_seq.held("seasonal-original-single-levels", req, tmp):
                _client().retrieve("seasonal-original-single-levels", req, str(tmp))
            if tmp.exists() and tmp.stat().st_size > 0:
                os.replace(tmp, dest)
                print(f"    done {dest.stat().st_size / 1e6:.0f} MB in {(time.time() - t0) / 60:.1f} min", flush=True)
                return True
        except cds_seq.Queued:
            return False
        except Exception as e:  # noqa: BLE001
            msg = str(e).replace("\n", " ")
            if "no data" in msg.lower() or (
                "not found" in msg.lower() and "/jobs/" not in msg
            ):  # a 404 on the CDS job URL = a dropped job, retry
                print(f"    {region} {ym} m{k}: no data on the CDS ({msg[:80]})", flush=True)
                return False
            print(f"    {region} {ym} m{k}: attempt {attempt + 1} failed ({msg[:120]})", flush=True)
            time.sleep(30)
    return False


def fetch(ym: str, regions=None, issues=None) -> dict:
    """This issue's 6-hourly chunks only: the previous issue's series are kept as is_popT_issue_{ym}
    (written by build), so they are never fetched twice. Sequential — one CDS key, never parallel."""
    got = {}
    for iss in issues or (ym,):
        for region in regions or list(REGIONS):
            for k in range(1, nleads(iss) + 1):
                got[(iss, region, k)] = fetch_chunk(region, iss, k)
    return got


# ── population grid ──────────────────────────────────────────────────────────
def region_grid(region: str):
    """The 1° CDS grid of a region box: latitude N→S, longitude W→E (what every chunk carries)."""
    n_, w_, s_, e_ = REGIONS[region][2]
    return np.arange(n_, s_ - 0.5, -1.0), np.arange(w_, e_ + 0.5, 1.0)


def pop_grid(region: str, lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    """Population per 1° cell of the region's CDS grid, from the derived table obs_popT_pop
    (built once from geonames, offline)."""
    t = R.need(R.obs_ref("popT_pop"), "population grid")
    glat, glon = t[f"lat_{region}"], t[f"lon_{region}"]
    if (
        glat.shape != np.shape(lat)
        or glon.shape != np.shape(lon)
        or not (np.allclose(glat, lat) and np.allclose(glon, lon))
    ):
        raise ValueError(f"{region}: chunk grid differs from the obs_popT_pop grid")
    return t[f"w_{region}"].astype(np.float64)


def pop_grid_from_file(region: str, lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    """Population per cell of any (lat, lon) grid, from geonames cities15000 (derivation only)."""
    _, cc, area, _ = REGIONS[region]
    grid = np.zeros((lat.size, lon.size))
    n = 0
    with open(env_dir("DATA_ARCHIVE", "geonames", "cities15000.txt"), encoding="utf-8") as fh:
        for line in fh:
            f = line.rstrip("\n").split("\t")
            if len(f) < 15 or f[8] != cc or f[6] != "P" or f[7] not in PPL_CODES:
                continue
            try:
                la, lo, pop = float(f[4]), float(f[5]), int(f[14])
            except ValueError:
                continue
            if not (area[2] <= la <= area[0] and area[1] <= lo <= area[3]):
                continue
            i = int(np.argmin(np.abs(lat - la)))
            j = int(np.argmin(np.abs(lon - lo)))
            grid[i, j] += pop
            n += 1
    print(f"  {region}: {n} places, {grid.sum() / 1e6:.1f} M people on the grid", flush=True)
    return grid


# ── series ───────────────────────────────────────────────────────────────────
def daily_series(region: str, ym: str, k: int, w: np.ndarray | None = None):
    """→ (daily [member, day] in K, lat, lon, w) for forecast month k."""
    import xarray as xr

    ds = xr.open_dataset(chunk_path(region, ym, k), engine="cfgrib", backend_kwargs={"indexpath": ""})
    t = ds["t2m"].transpose("number", "step", "latitude", "longitude").values.astype(np.float32)
    lat, lon = ds.latitude.values, ds.longitude.values
    ds.close()
    if w is None:
        w = pop_grid(region, lat, lon)
    wn = w / w.sum()
    series = np.tensordot(t, wn, axes=([2, 3], [0, 1]))  # [member, step]
    nstep = series.shape[1] - series.shape[1] % 4
    daily = series[:, :nstep].reshape(series.shape[0], -1, 4).mean(axis=2)
    return daily, lat, lon, w


def hindcast_month_mean(ym: str, region: str, k: int, w: np.ndarray, lat: np.ndarray, lon: np.ndarray) -> float | None:
    """Population-weighted hindcast mean 2 m temperature (K) for forecast month k, from the
    derived table hc_popT_hc_{MM} (the monthly sfc hindcast's mean, on the region grid)."""
    key = ym[4:]
    if key not in _HC_CACHE:
        _HC_CACHE[key] = R.load(R.hc_ref("popT_hc", key))
        if _HC_CACHE[key] is None:
            print(f"  hc_popT_hc_{key} missing — no hindcast reference", flush=True)
    t = _HC_CACHE[key]
    if t is None:
        return None
    if k > t[f"clim_{region}"].shape[0]:
        return None  # no lead-7 hindcast table: month not drawn
    sub = t[f"clim_{region}"][k - 1]
    if sub.shape != (lat.size, lon.size):
        raise ValueError(f"{region}: hc_popT_hc grid {sub.shape} vs chunk {(lat.size, lon.size)}")
    wn = w / w.sum()
    return float(np.nansum(sub * wn))


def derive_hc(month: str) -> None:
    """hc_popT_hc_{MM}: the 1993–2016 hindcast mean t2m (K) per lead, nearest-selected onto each region's
    1° grid exactly as the build used to select it from the Americas monthly hindcast."""
    from seas5_build import load_field

    hc, hlat, hlon = load_field(hc_path("sfc", month), "t2m")
    clim_all = np.nanmean(hc, axis=0)  # [lead, lat, lon] float32
    del hc
    arrs = {}
    for region in REGIONS:
        lat, lon = region_grid(region)
        ilat = np.array([int(np.argmin(np.abs(hlat - v))) for v in lat])
        ilon = np.array([int(np.argmin(np.abs(hlon - v))) for v in lon])
        arrs[f"clim_{region}"] = clim_all[:, ilat][:, :, ilon]
    R.save(
        R.hc_ref("popT_hc", month),
        meta={"source": "SEAS5 hindcast 1993-2016, monthly sfc t2m mean", "start_month": month},
        **arrs,
    )


def derive_pop() -> None:
    arrs = {}
    for region in REGIONS:
        lat, lon = region_grid(region)
        arrs[f"lat_{region}"], arrs[f"lon_{region}"] = lat, lon
        arrs[f"w_{region}"] = pop_grid_from_file(region, lat, lon)
    R.save(
        R.obs_ref("popT_pop"),
        meta={"source": "GeoNames cities15000 (CC BY 4.0), populated places, summed per 1 deg cell"},
        **arrs,
    )


def derive_era5() -> None:
    refs = {}
    for region in REGIONS:
        lat, lon = region_grid(region)
        r = era5_pop_reference(region, None, lat, lon)
        if r is not None:
            refs[region] = r
    R.save(
        R.obs_ref("popT_era5"),
        meta={"source": "ERA5 (Copernicus C3S), daily store, daily 2 m temperature", "regions": refs},
    )


def era5_pop_reference(region: str, w: np.ndarray, lat: np.ndarray, lon: np.ndarray) -> dict | None:
    """Observed population-weighted 2 m temperature for the region from the ERA5 daily store
    (daily 1.5°): monthly normals (1991–2020, 2016–2025), the 1993–2016 mean that aligns
    the model, and records — the warmest/coldest MONTH and the warmest/coldest DAY of each
    calendar month, with their years. The US box uses the 0–90°N set back to 1959; Brazil
    the global set from 1991. → dict keyed by calendar month, plus the daily series."""
    import era5_local

    _, _cc, area, _ = REGIONS[region]
    nh = area[2] >= 0
    da = era5_local.daily_t2m(1959 if nh else 1991, 2026, nh=nh)
    if da is None:
        return None
    da = era5_local.to_lon180(da).sel(latitude=slice(area[2], area[0]), longitude=slice(area[1], area[3]))
    # population on the store's 1.5° cells (same geonames places, regridded by nearest cell)
    w15 = pop_grid_from_file(region, da.latitude.values, da.longitude.values)
    wn = w15 / w15.sum()
    series = np.tensordot(da.values.astype(np.float64), wn, axes=([1, 2], [0, 1]))  # daily K
    t = pd.to_datetime(da.time.values)
    ser = pd.Series(series, index=t).dropna()
    ser = ser[ser.index < pd.Timestamp.now("UTC").tz_localize(None).replace(day=1)]  # complete months only
    mon = ser.resample("MS").mean()
    out = {"daily_years": f"{ser.index.year.min()}–{ser.index.year.max()}", "by_month": {}}
    for m in range(1, 13):
        mm = mon[mon.index.month == m]
        dd = ser[ser.index.month == m]
        y = mm.index.year.values
        v = mm.values

        def span_mean(a, b, y=y, v=v):
            sel = (y >= a) & (y <= b)
            return float(v[sel].mean()) if sel.any() else float("nan")

        iw, ic = int(np.argmax(v)), int(np.argmin(v))
        dw, dc = dd.idxmax(), dd.idxmin()
        out["by_month"][m] = dict(
            normal30=span_mean(1991, 2020),
            normal10=span_mean(2016, 2025),
            mean9316=span_mean(1993, 2016),
            record_warm=(float(v[iw]), int(y[iw])),
            record_cold=(float(v[ic]), int(y[ic])),
            day_warm=(float(dd.max()), dw.strftime("%Y-%m-%d")),
            day_cold=(float(dd.min()), dc.strftime("%Y-%m-%d")),
            n_years=len(y),
        )
    return out


def observed_reference(region: str) -> dict | None:
    """The derived obs_popT_era5 entry for the region (JSON round trip: month keys are strings)."""
    t = R.load(R.obs_ref("popT_era5"))
    if t is None:
        print("  obs_popT_era5 missing — drawing in model space", flush=True)
        return None
    r = t["meta"]["regions"].get(region)
    if r is None:
        return None
    return {"daily_years": r["daily_years"], "by_month": {int(m): v for m, v in r["by_month"].items()}}


def issue_summary(ym: str, save: bool = True) -> dict:
    """{region: {k: (daily [member, day] K, clim K | None)}} for an issue from its chunks and the
    hc_popT_hc table of its start month; saved as is_popT_issue_{ym} for next month's build."""
    out, arrs = {}, {}
    for region in REGIONS:
        w = None
        for k in range(1, nleads(ym) + 1):
            if not chunk_path(region, ym, k).exists():
                continue
            daily, lat, lon, w = daily_series(region, ym, k, w)
            clim = hindcast_month_mean(ym, region, k, w, lat, lon)
            out.setdefault(region, {})[k] = (daily, clim)
            arrs[f"{region}_m{k}_daily"] = daily
            arrs[f"{region}_m{k}_clim"] = np.array(np.nan if clim is None else clim)
    if save and arrs:
        R.save(R.is_ref("popT_issue", ym), meta={"issue": ym}, **arrs)
    return out


def load_issue_summary(ym: str) -> dict:
    t = R.load(R.is_ref("popT_issue", ym))
    if t is None:
        print(f"  is_popT_issue_{ym} missing — no previous-issue curves", flush=True)
        return {}
    out = {}
    for key in t:
        if key.endswith("_daily"):
            region, mk = key.split("_")[:2]
            k = int(mk[1:])
            c = float(t[f"{region}_{mk}_clim"])
            out.setdefault(region, {})[k] = (t[key], c if np.isfinite(c) else None)
    return out


def to_unit(k_arr, unit):
    c = np.asarray(k_arr) - 273.15
    return c * 9 / 5 + 32 if unit == "F" else c


# ── build ────────────────────────────────────────────────────────────────────
def build(ym: str, replot: bool = False) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import house

    house.apply()
    from scipy.stats import gaussian_kde

    prev = previous_issues(ym, 1)[0]
    vm_now, vm_prev = valid_months(ym), valid_months(prev)
    summary = {
        "generated": time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()),
        "issue": ym,
        "previous": prev,
        "regions": {},
    }
    ASSETS.mkdir(parents=True, exist_ok=True)
    (ASSETS / "data").mkdir(parents=True, exist_ok=True)

    # this issue from its chunks (and saved for next month); the previous issue from its saved summary.
    # replot: this issue from its saved summary too (is_popT_issue_{ym}, release seas5-ref-v1) -- no chunks, no CDS.
    cur_all = load_issue_summary(ym) if replot else issue_summary(ym)
    prev_all = load_issue_summary(prev)
    if not any(clim is not None for leads in cur_all.values() for _, clim in leads.values()):
        raise SystemExit(f"popT {ym}: no lead with its hindcast mean yet; {OUT_JSON.name} stays as published")
    for region, (label, _cc, _area, unit) in REGIONS.items():
        # gather: {calendar month: {issue: (daily_values_unit, monthly_means_unit, clim_unit or None)}}
        data = {}
        for iss, vm, src in ((ym, vm_now, cur_all), (prev, vm_prev, prev_all)):
            for k, (daily, clim) in sorted(src.get(region, {}).items()):
                data.setdefault(vm[k - 1], {})[iss] = (daily, clim)
        months = [m for m in vm_now if m in data and ym in data[m]]
        if not months:
            print(f"  {region}: nothing to draw", flush=True)
            continue

        ref = observed_reference(region)
        # Panels wrap at four per row (a 7-wide strip is ~2,500 px and its stat lines run into the next panel at page
        # width). Fixed inches per panel, so the layout holds for any lead count.
        n = len(months)
        ncol = n if n <= 4 else 4
        nrow = -(-n // ncol)
        pw, gap, ah, below, top_in, bot_in, left_in = 3.45, 0.42, 2.45, 1.60, 1.25, 0.30, 0.55
        fw = left_in + ncol * pw + (ncol - 1) * gap + 0.25
        fh = top_in + nrow * (ah + below) + bot_in
        fig = plt.figure(figsize=(fw, fh))
        axes = np.empty((1, n), dtype=object)
        for i in range(n):
            r_, c_ = divmod(i, ncol)
            x0 = left_in + c_ * (pw + gap)
            y0 = fh - top_in - r_ * (ah + below) - ah
            axes[0, i] = fig.add_axes([x0 / fw, y0 / fh, pw / fw, ah / fh])
        reg = {"label": label, "unit": unit, "months": {}, "observed_space": ref is not None}
        conv = (9 / 5) if unit == "F" else 1.0
        for col, mon in enumerate(months):
            entry = data[mon]
            cm = int(mon[5:])
            rm = ref["by_month"][cm] if ref else None
            for row, mode in enumerate(("monthly",)):
                ax = axes[row, col]
                xs_all, stat_lines = [], []
                for iss, colr, name, z in (
                    (prev, "#3f7fbf", f"{calendar.month_abbr[int(prev[4:])]} issue", 1),
                    (ym, "#b8860b", f"{calendar.month_abbr[int(ym[4:])]} issue", 2),
                ):
                    if iss not in entry:
                        continue
                    daily, clim = entry[iss]
                    if clim is None and ref is not None:
                        continue
                    if ref is not None:
                        # observed space: member − hindcast month mean + ERA5 1993–2016 month mean (all population-weighted)
                        corrected = daily - clim + rm["mean9316"]
                        vals = to_unit(corrected, unit)
                    else:
                        if mode == "abs":
                            vals = to_unit(daily, unit)
                        else:
                            if clim is None:
                                continue
                            vals = (daily - clim) * conv
                    # top row: every member-day; bottom row: each member's monthly mean (51 values)
                    flat = vals.ravel() if mode == "abs" else vals.mean(axis=1)
                    xs_all.append(flat)
                    kde = gaussian_kde(
                        flat, bw_method=0.55 if mode == "monthly" else None
                    )  # 51 samples: a narrow kernel invents modes
                    lo, hi = np.percentile(flat, [0.2, 99.8])
                    pad = (0.35 if mode == "monthly" else 0.1) * (hi - lo)
                    x = np.linspace(lo - pad, hi + pad, 240)
                    ax.fill_between(x, kde(x), color=colr, alpha=0.22, zorder=z)
                    ax.plot(x, kde(x), color=colr, lw=1.6, label=name, zorder=z + 2)
                    ax.axvline(flat.mean(), color=colr, lw=1.1, ls="--", zorder=z + 2)
                    if mode == "monthly":  # the 51 members themselves, as ticks
                        ax.plot(
                            flat,
                            np.full(flat.shape, -0.012 * kde(x).max() * (1 if iss == ym else 2.2)),
                            "|",
                            color=colr,
                            ms=5,
                            mew=0.8,
                            alpha=0.7,
                            zorder=z + 2,
                            clip_on=False,
                        )
                    key = f"{mode}_{iss}"
                    ent = dict(
                        mean=round(float(flat.mean()), 2),
                        p10=round(float(np.percentile(flat, 10)), 2),
                        p50=round(float(np.percentile(flat, 50)), 2),
                        p90=round(float(np.percentile(flat, 90)), 2),
                        sd=round(float(flat.std()), 2),
                    )
                    if ref is not None and mode == "monthly":
                        ent.update(
                            p_above_normal30=round(float(np.mean(flat > to_unit(rm["normal30"], unit))), 3),
                            p_above_normal10=round(float(np.mean(flat > to_unit(rm["normal10"], unit))), 3),
                            p_record_warm=round(float(np.mean(flat > to_unit(rm["record_warm"][0], unit))), 3),
                        )
                    reg["months"].setdefault(mon, {})[key] = ent
                # observed normals and records as vertical marks (observed space only)
                if ref is not None:
                    n30, n10 = to_unit(rm["normal30"], unit), to_unit(rm["normal10"], unit)
                    if mode == "abs":
                        rw, rc, yw, yc = (
                            to_unit(rm["day_warm"][0], unit),
                            to_unit(rm["day_cold"][0], unit),
                            rm["day_warm"][1][:4],
                            rm["day_cold"][1][:4],
                        )
                    else:
                        rw, rc, yw, yc = (
                            to_unit(rm["record_warm"][0], unit),
                            to_unit(rm["record_cold"][0], unit),
                            str(rm["record_warm"][1]),
                            str(rm["record_cold"][1]),
                        )
                    ax.axvline(n30, color="#222", lw=1.0, zorder=4)
                    ax.axvline(n10, color="#222", lw=1.0, ls=(0, (4, 3)), zorder=4)
                    ax.axvline(rw, color="#b0352a", lw=0.9, ls=":", zorder=4)
                    ax.axvline(rc, color="#2a5da8", lw=0.9, ls=":", zorder=4)
                    # record-year labels in a headroom band above the curves, clear of the peaks
                    ylim = ax.get_ylim()[1]
                    ax.set_ylim(top=ylim * 1.14)
                    house.halo(  # (each year stands on its own dotted line)
                        ax.text(rw, ylim * 1.12, yw, color="#b0352a", fontsize=7.4, ha="center", va="top", zorder=5),
                        ax.text(rc, ylim * 1.12, yc, color="#2a5da8", fontsize=7.4, ha="center", va="top", zorder=5),
                    )
                    if mode == "monthly" and len(xs_all):
                        cur = xs_all[-1]
                        stat_lines = [
                            f"Warmer than the 1991–2020 normal: {np.mean(cur > n30):.0%} of members",
                            f"Warmer than the 2016–2025 normal: {np.mean(cur > n10):.0%}",
                            f"Warmer than the record month: {np.mean(cur > rw):.0%}",
                        ]
                    reg["months"].setdefault(mon, {})["reference"] = dict(
                        normal30=round(float(to_unit(rm["normal30"], unit)), 2),
                        normal10=round(float(to_unit(rm["normal10"], unit)), 2),
                        record_warm_month=[round(float(to_unit(rm["record_warm"][0], unit)), 2), rm["record_warm"][1]],
                        record_cold_month=[round(float(to_unit(rm["record_cold"][0], unit)), 2), rm["record_cold"][1]],
                        record_warm_day=[round(float(to_unit(rm["day_warm"][0], unit)), 2), rm["day_warm"][1]],
                        record_cold_day=[round(float(to_unit(rm["day_cold"][0], unit)), 2), rm["day_cold"][1]],
                        years=ref["daily_years"],
                    )
                if len(xs_all):
                    cur = xs_all[-1]
                    lines = [
                        f"Forecast mean {cur.mean():.1f}°{unit}"
                        + (f"  ({cur.mean() - to_unit(rm['normal30'], unit):+.1f} vs 1991–2020 normal)" if ref else "")
                    ]
                    if len(xs_all) == 2:
                        lines.append(
                            f"Change since the {calendar.month_abbr[int(prev[4:])]} issue: {cur.mean() - xs_all[0].mean():+.1f}°{unit}"
                        )
                    elif mon not in vm_prev:
                        lines.append(
                            f"No change: the {calendar.month_abbr[int(prev[4:])]} issue did not reach this month"
                        )
                    ax.text(
                        0.0,
                        -0.16,
                        "\n".join(lines + stat_lines),
                        transform=ax.transAxes,
                        ha="left",
                        va="top",
                        fontsize=7.8,
                        color="#222",
                        linespacing=1.45,
                    )
                if row == 0:
                    ax.set_title(f"{calendar.month_abbr[int(mon[5:])]} {mon[:4]}", fontsize=12, loc="left")

                ax.set_yticks([])
                ax.spines[["left", "top", "right"]].set_visible(False)
                ax.tick_params(labelsize=8.5)
                if mode == "monthly" and ref is None:
                    ax.axvline(0, color="#666", lw=0.8)
                if col % ncol == 0:
                    ax.set_ylabel("share of members", fontsize=9)
        handles, labels = axes[0, 0].get_legend_handles_labels()
        if ref is not None:
            from matplotlib.lines import Line2D

            handles += [
                Line2D([], [], color="#222", lw=1.0),
                Line2D([], [], color="#222", lw=1.0, ls=(0, (4, 3))),
                Line2D([], [], color="#b0352a", lw=0.9, ls=":"),
                Line2D([], [], color="#2a5da8", lw=0.9, ls=":"),
            ]
            labels += ["1991–2020 normal", "2016–2025 normal", "warmest month on record", "coldest month on record"]
        fig.legend(
            handles,
            labels,
            loc="lower center",
            ncol=len(labels),
            fontsize=8.5,
            frameon=False,
            bbox_to_anchor=(0.5, 0.06 / fh),
        )
        fig.suptitle(
            f"{label}: SEAS5 forecast of the monthly mean population-weighted temperature (°{unit}), {calendar.month_name[int(ym[4:])]} {ym[:4]} issue",
            x=0.2 / fw,
            y=1 - 0.12 / fh,
            ha="left",
            va="top",
            fontsize=13,
        )
        if ref is not None:
            note = (
                f"Each curve is the spread of the 51 members' monthly means (gold: this issue; blue: last month's issue), built from the 6-hourly member fields, population-weighted, "
                f"bias-corrected to observations. Black lines: what a normal month is, 1991–2020 (solid) and 2016–2025 (dashed). Dotted: the warmest and coldest month on record in ERA5 {ref['daily_years']}, year labelled."
            )
        else:
            note = "Each curve is the spread of the 51 members' monthly means (gold: this issue; blue: last month's issue) in the model's own temperature."
        import textwrap

        fig.text(
            0.2 / fw,
            1 - 0.46 / fh,
            "\n".join(textwrap.wrap(note, int(fw * 14.5))),
            fontsize=8.8,
            color="#444",
            va="top",
            linespacing=1.35,
        )
        out = ASSETS / f"seas5_popT_{region}.webp"
        fig.savefig(out, dpi=110, pil_kwargs={"quality": 84, "method": 6})
        plt.close(fig)
        reg["file"] = out.name
        summary["regions"][region] = reg
        print(f"  wrote {out.name}", flush=True)
    OUT_JSON.write_text(json.dumps(summary, separators=(",", ":")))
    print(f"wrote {OUT_JSON}", flush=True)


REF_UNITS = {"popT_hc": dict(raw=["m:sfc"], fn=derive_hc)}
ISSUE_UNITS = {"popT_issue": issue_summary}
OBS_UNITS = {"popT_pop": derive_pop, "popT_era5": derive_era5}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", nargs="?", default="all", choices=["fetch", "build", "all"])
    ap.add_argument("--issue", default=None)
    ap.add_argument("--region", choices=list(REGIONS), help="fetch only this region (parallel workers)")
    ap.add_argument("--only-issue", help="fetch only this issue YYYYMM (parallel workers)")
    ap.add_argument(
        "--replot", action="store_true", help="build: redraw from the saved issue summaries only (no chunks, no CDS)"
    )
    a = ap.parse_args(argv)
    import datetime as _dt

    if a.replot:  # the published issue, redrawn from its saved summary
        build(a.issue or json.loads(OUT_JSON.read_text())["issue"], replot=True)
        return 0
    ym = a.issue or _dt.datetime.utcnow().strftime("%Y%m")
    if a.cmd in ("fetch", "all"):
        got = fetch(ym, [a.region] if a.region else None, [a.only_issue] if a.only_issue else None)
        bad = [k for k, v in got.items() if not v]
        print(f"6-hourly fetch {ym}: {len(got) - len(bad)} ok, {len(bad)} missing", flush=True)
    if a.cmd in ("build", "all"):
        build(ym)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
