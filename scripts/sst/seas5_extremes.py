#!/usr/bin/env python3
"""Threshold-day frequencies from SEAS5's 6-hourly members, as % of the observed normal.

North America (CONUS box): cold days (daily minimum 2 m temperature at or below a threshold)
and hot days (daily maximum at or above one); Brazil: hot days and cool nights. The thresholds
are in THRESH. For every member and month the count of threshold days per grid cell is
compared with the CPC 1991–2020 frequency of the same event on the same calendar month, after shifting each
member by the model's monthly mean bias (hindcast month mean minus the CPC (Tmax+Tmin)/2
month mean at the cell, 1993–2016) so a warm-biased model does not read as
fewer freezes. Products: per-month maps of % of normal, and population-weighted national
series (expected threshold days per month, normal, member spread).

Data:
  * SEAS5 seasonal-original-single-levels, maximum/minimum 2 m temperature in the last 24 h,
    6-hourly, in the same monthly chunks as seas5_popT (files `{region}_{ym}_m{k}_x.grib`).
  * NOAA CPC Global Unified daily Tmax/Tmin (0.5°, land), 1991–2020, the two boxes, pulled once
    from PSL OPeNDAP into data/seas5/cpc/{tx|tn}_{region}_{year}.nc and kept there. The build
    reads the compact tables derived from that store (seas5_extremes_build.OBS_UNITS,
    seas5_runs.OBS_UNITS), so CPC is never downloaded again.
  * The hindcast extremes (25 members × 1993–2016, daily steps) per start month are a RAW_HC kind
    ("x:us", "x:br") of seas5_ref.py: fetched once per start month in Actions, reduced to quantile
    tables (hc_xdays_{region}_{MM}.npz) and deleted.

    python seas5_extremes.py fetch [--issue 202609]     # this issue's SEAS5 chunks (Actions only)
    python seas5_extremes.py build [--issue 202609]
"""

from __future__ import annotations
import pyproj  # noqa: F401  first, before eccodes/xarray/cartopy load another libproj: "double free or corruption" abort at exit
import argparse
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cds_seq
from seas5_outlook import DATA, CENTRE, SYSTEM, CLIM_YEARS, _client, nleads
from seas5_popT import REGIONS, SIXH, MONTHS, fetch_hc_months, month_hours, years_hours

YEARS = list(range(1991, 2021))
# threshold sets per region: (set key, daily statistic, label, thresholds °C, operator); both tails per region
THRESH = {
    "us": [
        ("cold", "tn", "cold days, T min ≤", [5, 0, -5, -10, -15, -20], "le"),
        ("hot", "tx", "hot days, T max ≥", [30, 35, 38, 40], "ge"),
    ],
    "br": [
        ("hot", "tx", "hot days, T max ≥", [30, 32, 35, 37, 40], "ge"),
        ("cool", "tn", "cool nights, T min ≤", [15, 10, 5], "le"),
    ],
}


def xchunk_path(region: str, ym: str, k: int) -> Path:
    return SIXH / f"{region}_{ym}_m{k}_x.grib"


def fetch_chunk(region: str, ym: str, k: int) -> bool:
    dest = xchunk_path(region, ym, k)
    if dest.exists() and dest.stat().st_size > 0:
        return True
    dest.parent.mkdir(parents=True, exist_ok=True)
    hours = [h for h in month_hours(ym, k) if int(h) <= 5160]
    req = {
        "originating_centre": CENTRE,
        "system": SYSTEM,
        "variable": ["maximum_2m_temperature_in_the_last_24_hours", "minimum_2m_temperature_in_the_last_24_hours"],
        "year": [ym[:4]],
        "month": [ym[4:]],
        "day": ["01"],
        "leadtime_hour": hours,
        "area": REGIONS[region][2],
        "grid": [1.0, 1.0],
        "data_format": "grib",
    }
    tmp = dest.with_suffix(f".part{os.getpid()}")
    for attempt in range(3):
        t0 = time.time()
        try:
            print(f"  CDS extremes {region} {ym} month {k} ({len(hours)} steps) …", flush=True)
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


def hchunk_path(region: str, month: str, k: int) -> Path:
    return SIXH / f"hc_{region}_{month}_m{k}_x.grib"


def _hc_hours(month: str, k: int) -> list[str]:
    return years_hours(month, k, CLIM_YEARS, step=24)  # every start year's own month k (leap Februaries differ)


def _hc_base(region: str, month: str) -> dict:
    """The hindcast extremes request of a start month, without its lead hours."""
    return {
        "originating_centre": CENTRE,
        "system": SYSTEM,
        "variable": ["maximum_2m_temperature_in_the_last_24_hours", "minimum_2m_temperature_in_the_last_24_hours"],
        "year": list(CLIM_YEARS),
        "month": [month],
        "day": ["01"],
        "area": REGIONS[region][2],
        "grid": [1.0, 1.0],
        "data_format": "grib",
    }


def fetch_hindcast_all(region: str, month: str) -> bool:
    """Every hindcast month of a start month: one request for the months not held, else month by month."""
    ks = range(1, MONTHS + 1)
    merged = fetch_hc_months(
        _hc_base(region, month),
        {k: _hc_hours(month, k) for k in ks},
        {k: hchunk_path(region, month, k) for k in ks},
        f"hindcast extremes {region} start {month}",
    )
    return merged or all([fetch_hindcast(region, _hc_issue(month), k) for k in ks])  # noqa: C419  fetch every lead even after one fails


def fetch_hindcast(region: str, ym: str, k: int) -> bool:
    """SEAS5 hindcast (1993–2016, 25 members) daily max/min for forecast month k of this start
    month — the model's own Tmin/Tmax climatology, so thresholds can be quantile-mapped per cell
    (the mean bias understates the Tmin bias: SEAS5's diurnal range is too small)."""
    dest = hchunk_path(region, ym[4:], k)
    if dest.exists() and dest.stat().st_size > 0:
        return True
    hours = _hc_hours(ym[4:], k)
    req = dict(_hc_base(region, ym[4:]), leadtime_hour=hours)
    tmp = dest.with_suffix(f".part{os.getpid()}")
    for attempt in range(3):
        t0 = time.time()
        try:
            print(
                f"  CDS hindcast extremes {region} start {ym[4:]} month {k} ({len(hours)} days × {len(CLIM_YEARS)} yr) …",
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
            msg = str(e).replace("\n", " ")
            print(f"    hindcast {region} {ym[4:]} m{k}: attempt {attempt + 1} failed ({msg[:120]})", flush=True)
            time.sleep(30)
    return False


def fetch(ym: str, regions=None, issues=None) -> dict:
    """This issue's forecast chunks only (the build does not use the previous issue). The hindcast
    is seas5_ref's business (RAW_HC below): fetched only while hc_xdays_{region}_{MM} is missing."""
    got = {}
    for iss in issues or (ym,):
        for region in regions or list(REGIONS):
            for k in range(1, nleads(iss) + 1):
                got[(iss, region, k)] = fetch_chunk(region, iss, k)
    return got


def _hc_issue(month: str) -> str:
    """The issue that names the hindcast request's start month: SEAS5_ISSUE when it is this start month (the
    workflow sets it), else this UTC year. Its year does not set the lead hours: the request covers every start
    year's own month (years_hours)."""
    iss = os.environ.get("SEAS5_ISSUE", "")
    if len(iss) == 6 and iss[4:] == month:
        return iss
    import datetime as _dt

    return f"{_dt.datetime.utcnow().year}{month}"


def _raw_hc(region):
    return (
        (lambda month: [hchunk_path(region, f"{int(month):02d}", k) for k in range(1, MONTHS + 1)]),
        (lambda month: fetch_hindcast_all(region, f"{int(month):02d}")),
        True,  # waits in the CDS queue
    )


def _raw_hc7(region):
    """lead month 7: the same CDS daily hindcast request for the 7th month only (seas5_ref unit xdays_{region}_L7)"""
    return (
        (lambda month: [hchunk_path(region, f"{int(month):02d}", 7)]),
        (lambda month: fetch_hindcast(region, _hc_issue(f"{int(month):02d}"), 7)),
        True,
    )


# raw hindcast kinds for seas5_ref (fetched one start month at a time in Actions, then discarded)
RAW_HC = {**{f"x:{r}": _raw_hc(r) for r in REGIONS}, **{f"x7:{r}": _raw_hc7(r) for r in REGIONS}}


CPC = DATA / "cpc"  # the CPC store; read only when deriving the obs_ tables (offline)


def cpc_path(stat: str, region: str, year: int) -> Path:
    return CPC / f"{stat}_{region}_{year}.nc"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["fetch", "cpc", "build"])  # "cpc" kept as a no-op for old callers
    ap.add_argument("--issue", default=None)
    ap.add_argument("--region", nargs="*", default=None)
    ap.add_argument("--years", nargs="*", type=int, default=None)
    ap.add_argument("--stat", nargs="*", default=None, help="tx and/or tn")
    a = ap.parse_args(argv)
    import datetime as _dt

    ym = a.issue or _dt.datetime.utcnow().strftime("%Y%m")
    if a.cmd == "fetch":
        got = fetch(ym, a.region)
        bad = [k for k, v in got.items() if not v]
        print(f"fetch {ym}: {len(got) - len(bad)} ok, {len(bad)} missing {bad}", flush=True)
    elif a.cmd == "cpc":
        print(
            "cpc: the CPC record is never fetched again; the build reads obs_xdays_cpc_* / "
            "obs_runs_cpc_* derived from the CPC store by `seas5_ref.py obs`",
            flush=True,
        )
    else:
        from seas5_extremes_build import build  # written separately

        build(ym)
    return 0


if __name__ == "__main__":
    sys.exit(main())
