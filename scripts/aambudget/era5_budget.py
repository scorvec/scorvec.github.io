"""ERA5's own angular-momentum budget over a span of days, from ARCO-ERA5 (Google's public bucket): the reference the
forecasts' budgets are set against, and the calibration of the bulk friction estimate.

Hourly: sp, 10u, 10v and the mean eastward turbulent and gravity-wave surface stresses -> mountain torque, bulk
        friction torque, ERA5's own turbulent and gravity-wave torques, the mass term and the mass.
00 UTC: u, v on all 37 levels -> the wind term on the forecasts' 13 levels and on all 37, and the flux of it across
        the equator; z at 500 hPa on 1.5 degrees.
06/12/18 UTC u, v on the first --sub-days days: a check on taking the flux from one hour a day.

    python era5_budget.py --start 2026-09-01 --end 2026-11-22 --out /tmp/era5_budget.npz
"""

from __future__ import annotations

import argparse
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parent))
import budget_core as bc

STORE = "gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", required=True, help="first day, YYYY-MM-DD")
    ap.add_argument("--end", required=True, help="last 00 UTC, YYYY-MM-DD")
    ap.add_argument("--sub-days", type=int, default=30)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    ds = xr.open_zarr(STORE, chunks=None, storage_options={"token": "anon"})
    last = pd.Timestamp(ds.attrs.get("valid_time_stop_era5t") or ds.attrs["valid_time_stop"])
    if pd.Timestamp(a.end) > last:
        raise SystemExit(f"ERA5 in the store ends {last}; --end {a.end} is past it")
    times = pd.to_datetime(ds.time.values)
    lat, lon = ds.latitude.values, ds.longitude.values
    gr = bc.Grid(lat, lon)
    h, lsm = bc.era5_orography(lat, lon), bc.lsm_for(lat, lon)
    lev37 = ds.level.values.astype(int)
    i13 = np.array([list(lev37).index(lev) for lev in bc.LEVELS])
    p13, p37 = np.array(bc.LEVELS) * 100.0, lev37 * 100.0
    order = np.argsort(p37)
    i500 = list(lev37).index(500)

    def index(t) -> int:
        i = int(np.searchsorted(times, pd.Timestamp(t)))
        assert times[i] == pd.Timestamp(t)
        return i

    def get(var, i) -> np.ndarray:
        return np.asarray(ds[var].isel(time=i).values, dtype=np.float32)

    def hourly(t):
        i = index(t)
        sp, u10, v10 = get("surface_pressure", i), get("10m_u_component_of_wind", i), get("10m_v_component_of_wind", i)
        ew = get("mean_eastward_turbulent_surface_stress", i)
        gw = get("mean_eastward_gravity_wave_surface_stress", i)
        if not (np.isfinite(sp).all() and np.isfinite(ew).all()):
            return t, None
        tb = gr.bulk_stress(u10, v10, sp, bc.cd_field(lat, lon, pd.Timestamp(t).month))
        return t, dict(
            MO=gr.mass_aam(sp),
            mass=gr.mass(sp),
            Tm=gr.mountain(sp, h),
            Tfb=gr.friction_from_stress(tb),
            Tfb_lo=gr.friction_parts(tb, lsm),
            Tf_lo=gr.friction_parts(ew, lsm),
            Tf=gr.friction_from_stress(ew),
            Tg=gr.friction_from_stress(gw),
            gmean_sp=float(np.mean(sp)),
        )

    def upper(t, full=True):
        i = index(t)
        u, v, sp = get("u_component_of_wind", i), get("v_component_of_wind", i), get("surface_pressure", i)
        r = {"Mr13": gr.rel_aam(u[i13], p13, sp), "Fuv13": gr.eq_uv_flux(u[i13], v[i13], p13, sp)}
        if full:
            r["Mr37"] = gr.rel_aam(u[order], p37[order], sp)
            r["Fuv37"] = gr.eq_uv_flux(u[order], v[order], p37[order], sp)
            z = np.asarray(ds["geopotential"].isel(time=i, level=i500).values) / bc.G
            r["z500"] = gr.coarse15(z).astype(np.float32)
        return t, r

    t0 = time.time()
    hrs = pd.date_range(a.start, a.end, freq="1h")
    days = pd.date_range(a.start, a.end, freq="1D")
    sub = [d + pd.Timedelta(hours=hh) for d in days[: a.sub_days] for hh in (6, 12, 18)]
    with ThreadPoolExecutor(max_workers=16) as ex:
        hourly_ = dict(ex.map(hourly, hrs))
    print(f"hourly fields done, {time.time() - t0:.0f} s", flush=True)
    with ThreadPoolExecutor(max_workers=8) as ex:
        upper_ = dict(ex.map(upper, days))
        print(f"daily winds done, {time.time() - t0:.0f} s", flush=True)
        sub_ = dict(ex.map(lambda t: upper(t, full=False), sub))
    bad = [t for t, r in hourly_.items() if r is None]
    print(f"hours with missing values: {len(bad)} {bad[:5]}", flush=True)
    stamp = "datetime64[s]"
    pack = {"hours": np.array(hrs, dtype=stamp), "days": np.array(days, dtype=stamp), "sub": np.array(sub, dtype=stamp)}
    for k in ("MO", "mass", "Tm", "Tfb", "Tf", "Tg", "Tfb_lo", "Tf_lo"):
        n = 6 if k.endswith("_lo") else 3
        pack[k] = np.array([hourly_[t][k] if hourly_[t] else (np.nan,) * n for t in hrs])
    pack["gmean_sp"] = np.array([hourly_[t]["gmean_sp"] if hourly_[t] else np.nan for t in hrs])
    for k in ("Mr13", "Mr37", "Fuv13", "Fuv37"):
        pack[k] = np.array([upper_[t][k] for t in days])
    pack["z500"] = np.stack([upper_[t]["z500"] for t in days])
    pack["Fuv13_sub"] = np.array([sub_[t]["Fuv13"] for t in sub])
    pack["Mr13_sub"] = np.array([sub_[t]["Mr13"] for t in sub])
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **pack)
    print(f"wrote {out}: {len(hrs)} hours, {len(days)} days, {time.time() - t0:.0f} s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
