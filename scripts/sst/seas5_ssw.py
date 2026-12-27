#!/usr/bin/env python3
"""SEAS5's daily polar-vortex wind: the files behind ECMWF's part of the season ahead (season_ahead.py).

Zonal-mean zonal wind at 10 hPa, 90-30N on 2-degree rows, a daily mean for every member:
  forecast  CDS seasonal-original-pressure-levels, 12-hourly steps 12...5160 h, 51 members (one request per issue); a
            day's mean = its 12 UTC and next 00 UTC steps, the right-closed rule that reproduces the CDS monthly means.
  hindcast  the AWS SEAS5 daily copy (seas5_aws), 25 members x 1981-2016, zonal mean of every cell row 89.5-29.5N,
            interpolated to the 2-degree latitudes (60N = mean of the 60.5 and 59.5 rows); its monthly 60N mean is the
            CDS monthly hindcast's (rms 5e-5 of the member spread).

    python seas5_ssw.py hindcast --month 10      # AWS -> data/seas5/ssw/aws_u10_{MM}.npz (Actions, Python 3.12)
    python seas5_ssw.py fetch --issue 202610     # CDS forecast
"""

from __future__ import annotations

import pyproj  # noqa: F401  first, before eccodes/xarray/cartopy load another libproj
import argparse
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from seas5_outlook import CENTRE, DATA, SYSTEM
import seas5_ref as R

DIR = DATA / "ssw"
HC_YEARS = list(range(1981, 2017))  # every SEAS5 hindcast start on the AWS copy (36 winters)
NDAYS = 215
SEC_LATS = np.arange(90.0, 29.0, -2.0)  # 90 … 30 °N, the forecast request's 2° rows
HOURS = [str(h) for h in range(12, 5161, 12)]


# ── hindcast from AWS ────────────────────────────────────────────────────────
def aws_path(month: str) -> Path:
    return DIR / f"aws_u10_{int(month):02d}.npz"


def hindcast(month: str) -> bool:
    """Daily zonal-mean u at 10 hPa, 30–90°N, every member and start year → aws_u10_{MM}.npz [year, member, day, lat]."""
    import seas5_aws

    dest = aws_path(month)
    if dest.exists():
        return True
    t0 = time.time()
    root, _ = seas5_aws.open_root("hindcast")
    g = root["pressure/1platx1plon"]
    a = g["u"]
    it = pd.Timestamp(g["init_time"].attrs["units"].split("since ")[1]) + pd.to_timedelta(g["init_time"][:], "D")
    il = [float(x) for x in g["pressure_level"][:]].index(10.0)
    lat = g["lat"][:]
    rows = np.where(lat >= 29.0)[0]  # 89.5 … 29.5
    nm = a.shape[0]
    out = np.full((len(HC_YEARS), nm, NDAYS, len(rows)), np.nan, np.float32)

    def one(job):
        yi, y, m0, m1 = job
        k = int(np.where((it.year == y) & (it.month == int(month)) & (it.day == 1))[0][0])
        blk = np.asarray(a[m0:m1, k, :, il, rows[0] : rows[-1] + 1, :], dtype=np.float32)  # (m, day, lat, lon)
        return yi, m0, m1, np.nanmean(blk, axis=-1)

    jobs = [(yi, y, m0, min(m0 + 10, nm)) for yi, y in enumerate(HC_YEARS) for m0 in range(0, nm, 10)]
    with ThreadPoolExecutor(max_workers=4) as ex:
        for yi, m0, m1, zm in ex.map(one, jobs):
            out[yi, m0:m1] = zm
    clat = lat[rows]
    # cell rows → the 2° latitudes: a whole-degree latitude is the mean of the two rows around it, 90°N the top row
    sec = np.stack(
        [
            out[..., 0]
            if L >= 89.9
            else out[..., [int(np.argmin(np.abs(clat - (L + 0.5)))), int(np.argmin(np.abs(clat - (L - 0.5))))]].mean(-1)
            for L in SEC_LATS
        ],
        axis=-1,
    )
    DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(dest, sec=sec.astype(np.float32), lats=SEC_LATS, years=np.array(HC_YEARS), month=int(month))
    print(
        f"  AWS u10 hindcast start {month}: {sec.shape} in {(time.time() - t0) / 60:.1f} min, finite {np.isfinite(sec).mean():.3f}",
        flush=True,
    )
    return np.isfinite(sec).mean() > 0.99


def derive_hc(month: str) -> None:
    """hc_ssw_{MM}: the AWS daily section."""
    z = np.load(aws_path(month))
    R.save(
        R.hc_ref("ssw", month),
        meta=dict(month=int(month), source="AWS Planette SEAS5 daily u 10 hPa, zonal mean"),
        sec=z["sec"].astype(np.float32),
        lats=z["lats"],
        years=z["years"],
    )


REF_UNITS = {"ssw": dict(raw=["ssw:aws"], fn=derive_hc)}
RAW_HC = {"ssw:aws": ((lambda month: [aws_path(month)]), (lambda month: hindcast(f"{int(month):02d}")))}


# ── forecast ─────────────────────────────────────────────────────────────────
def fc_path(ym: str) -> Path:
    return DIR / f"fc_u10_{ym}.grib"


def fetch(ym: str) -> bool:
    import seas5_lead7 as L7

    req = {
        "originating_centre": CENTRE,
        "system": SYSTEM,
        "variable": ["u_component_of_wind"],
        "pressure_level": ["10"],
        "year": [ym[:4]],
        "month": [ym[4:]],
        "day": ["01"],
        "leadtime_hour": HOURS,
        "area": [90, -180, 30, 180],
        "grid": [2.0, 2.0],
        "data_format": "grib",
    }
    return L7._cds("seasonal-original-pressure-levels", req, fc_path(ym), f"u10 daily 30-90N {ym}")


def forecast_daily(ym: str):
    """→ (sec [member, day, lat] daily-mean zonal-mean u10 on SEC_LATS, dates)."""
    import xarray as xr

    ds = xr.open_dataset(fc_path(ym), engine="cfgrib", backend_kwargs={"indexpath": ""})
    v = ds["u"].transpose("number", "step", "latitude", "longitude").sortby("step")
    hrs = (v.step.values / np.timedelta64(1, "h")).astype(int)
    zm = v.values.astype(np.float32).mean(-1)  # (member, step, lat)
    lat = ds.latitude.values
    ds.close()
    day = (hrs - 1) // 24  # 12 h and 24 h → day 0 (right-closed)
    out = np.stack([zm[:, day == d].mean(1) for d in range(NDAYS)], axis=1)
    order = [int(np.argmin(np.abs(lat - L))) for L in SEC_LATS]
    assert np.allclose(lat[order], SEC_LATS)
    return out[..., order], pd.date_range(f"{ym[:4]}-{ym[4:]}-01", periods=NDAYS, freq="D")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("cmd", choices=["hindcast", "fetch"])
    ap.add_argument("--issue", help="fetch: YYYYMM")
    ap.add_argument("--month", help="hindcast: start month")
    a = ap.parse_args()
    return 0 if (hindcast(f"{int(a.month):02d}") if a.cmd == "hindcast" else fetch(a.issue)) else 1


if __name__ == "__main__":
    sys.exit(main())
