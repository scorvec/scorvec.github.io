#!/usr/bin/env python3
"""Build the reference behind the Kelvin wave trigger watch (kelvin_trigger.py): ERA5 1991-2020, offline, from the
daily ERA5 store, NOAA's interpolated OLR and the BoM RMM.

  passages   convectively coupled Kelvin waves crossing 90W: the impacts study's detector (mjo_impacts.kelvin_filter,
             kelvin_days) on NOAA interpolated OLR averaged over 15S-15N
  field      daily 200 hPa meridional wind over 40S-10N, 180-40W (1.5 degrees), less its normal (three harmonics of
             the common-year day): no filter a forecast could not also apply
  pattern    the field's mean 3-4 days before the May-September passages on days the MJO is quiet (RMM amplitude
             under 1): a wave train along 20-35S whose northern end reaches the equator near 110-100W
  index      a day's field projected on the pattern (cos-latitude weighted), standardised over the May-September days;
             the threshold is the top fifth of those days

Kept in the file's attributes: how often a passage crosses 90W 2-5 days after a day above the threshold and on the
other days, May-September, with the pattern from the other half of the years (odd/even), on every day and on the
MJO-quiet days, with a 95 % interval from resampling the years; and the same at other leads.
Writes scripts/mjo/data/reference/kelvin_trigger_ref.nc (committed). Run by hand; no workflow runs it.

    python src/build_kelvin_trigger.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "lib"))
import mjo_impacts as M
from kelvin_trigger import HARM, harmonics
from localdirs import env_dir

Y0, Y1 = 1991, 2020
LAT, LON = (-40.0, 10.0), (180.0, 320.0)
SEASON = (5, 6, 7, 8, 9)
LEADS = (-4, -3)  # days before the passage the pattern is taken from
AHEAD = (2, 5)  # days after a precursor day in which a passage counts
TOP = 80  # percentile of the May-September index: the threshold
OUT = Path(__file__).resolve().parents[1] / "data" / "reference" / "kelvin_trigger_ref.nc"


def v200() -> xr.DataArray:
    parts = []
    for y in range(Y0, Y1 + 1):
        with xr.open_dataset(env_dir("ERA5_STORE", "wb2_1p5_daily_global", "v200") / f"v200_{y}.nc") as d:
            a = d["v200"].transpose("time", "latitude", "longitude")
            parts.append(a.sel(latitude=slice(*LAT), longitude=slice(*LON)).load())
    return xr.concat(parts, "time")


def passages(dates: pd.DatetimeIndex) -> np.ndarray:
    """Kelvin passages at 90W on `dates` (bool), from the OLR of 1991-2022 (the filter's edges fall outside)."""
    parts = []
    for y in range(Y0, 2023):
        with xr.open_dataset(env_dir("DATA_ARCHIVE", "wk") / f"noaa_olr_{y}.nc") as d:
            parts.append(d.olr.sel(lat=slice(-15, 15)).mean("lat").load())
    o = xr.concat(parts, "time")
    od = pd.DatetimeIndex(o.time.values)
    ok = np.ones(len(od), bool)
    ok[:60] = ok[-60:] = False
    kd = M.kelvin_days(M.kelvin_filter(o.values), o.lon.values, ok)
    return pd.Series(kd[M.KW_BASES.index(270.0)], index=od).reindex(dates, fill_value=False).values


def ahead(ev: np.ndarray, a: int, b: int) -> np.ndarray:
    out = np.zeros(len(ev), bool)
    for L in range(a, b + 1):
        out[: len(ev) - L] |= ev[L:]
    return out


def main() -> int:
    v = v200()
    dates = pd.DatetimeIndex(v.time.values)
    n = len(dates)
    lat, lon = v.latitude.values, v.longitude.values
    H = harmonics(dates)
    Y = v.values.reshape(n, -1).astype(np.float64)
    coef, *_ = np.linalg.lstsq(H, Y, rcond=None)
    A = Y - H @ coef
    w = np.repeat(np.sqrt(np.cos(np.deg2rad(lat))), lon.size)
    ev = passages(dates)
    rmm = pd.read_csv(env_dir("DATA_ARCHIVE", "cmip6_mjo", "obs") / "rmm_bom.csv", parse_dates=["date"])
    quiet = (rmm.set_index("date")["amp"].reindex(dates) < 1).values
    season = np.isin(dates.month, SEASON)
    inner = np.zeros(n, bool)
    inner[10:-10] = True
    years = dates.year.values

    def pattern(ys) -> np.ndarray:
        sel = np.flatnonzero(ev & quiet & season & inner & np.isin(years, ys))
        p = np.mean([A[sel + L] for L in LEADS], axis=(0, 1)) * w
        return p / np.linalg.norm(p)

    # the reference: the pattern from every year, as the forecast uses it
    pat = pattern(np.arange(Y0, Y1 + 1))
    eff = pat * w  # index = anomaly . eff
    proj = A @ eff
    mean, std = proj[season].mean(), proj[season].std()
    z = (proj - mean) / std
    thr = float(np.percentile(z[season], TOP))

    # the test: each half of the years scored with the other half's pattern
    zc = np.full(n, np.nan)
    for half in (np.arange(Y0, Y1 + 1)[::2], np.arange(Y0, Y1 + 1)[1::2]):
        p = pattern(np.setdiff1d(np.arange(Y0, Y1 + 1), half)) * w
        m = np.isin(years, half)
        pr = A[m] @ p
        zc[m] = (pr - pr[season[m]].mean()) / pr[season[m]].std()
    hi = zc >= np.nanpercentile(zc[season], TOP)
    rng = np.random.default_rng(20261205)
    yrs = np.arange(Y0, Y1 + 1)

    def odds(base: np.ndarray, a: int, b: int, ndraw: int = 2000) -> dict:
        fut = ahead(ev, a, b)
        ok = base & season & inner

        def rates(ys):
            idx = np.concatenate([np.flatnonzero(ok & (years == y)) for y in ys])
            return fut[idx][hi[idx]].mean(), fut[idx][~hi[idx]].mean()

        pa, pb = (float(r) for r in rates(yrs))
        boot = [np.divide(*rates(rng.choice(yrs, yrs.size))) for _ in range(ndraw)]
        lo, up = (float(q) for q in np.percentile(boot, [2.5, 97.5]))
        return {"after": round(pa, 3), "otherwise": round(pb, 3), "ratio": round(pa / pb, 2),
                "ci95": [round(lo, 2), round(up, 2)], "days": int((ok & hi).sum())}  # fmt: skip

    stats = {
        "passages_may_sep": int((ev & season).sum()),
        "pattern_passages": int((ev & quiet & season & inner).sum()),
        "all_days": odds(np.ones(n, bool), *AHEAD),
        "mjo_quiet": odds(quiet, *AHEAD),
        "by_lead_all_days": {f"{a}-{b}": odds(np.ones(n, bool), a, b, 500) for a, b in ((0, 1), (2, 5), (6, 9))},
    }
    for k in ("all_days", "mjo_quiet"):
        s = stats[k]
        print(f"{k}: a passage at 90W within 2-5 days {s['after']:.0%} after a day above the line vs "
              f"{s['otherwise']:.0%}; ratio {s['ratio']} {s['ci95']} ({s['days']} days)")  # fmt: skip
    print("by lead:", {k: (v["after"], v["otherwise"], v["ci95"]) for k, v in stats["by_lead_all_days"].items()})
    ds = xr.Dataset(
        {
            "coef": (("harmonic", "latitude", "longitude"), coef.reshape(-1, lat.size, lon.size).astype("float32")),
            "pattern": (("latitude", "longitude"), eff.reshape(lat.size, lon.size).astype("float32")),
        },
        coords={"latitude": lat, "longitude": lon},
        attrs={
            "mean": float(mean),
            "std": float(std),
            "threshold": thr,
            "season": json.dumps(SEASON),
            "harmonics": HARM,
            "years": json.dumps([Y0, Y1]),
            "stats": json.dumps(stats),
            "note": "ERA5 200 hPa v; index = (anomaly . pattern - mean) / std; harmonics of the common-year day",
        },
    )
    OUT.parent.mkdir(parents=True, exist_ok=True)
    ds.to_netcdf(OUT)
    print(f"wrote {OUT}: threshold {thr:.2f} sd")
    return 0


if __name__ == "__main__":
    sys.exit(main())
