#!/usr/bin/env python3
"""Build the velocity-potential MJO index (VPM, after Ventrice et al. 2013): the Wheeler-Hendon RMM with OLR replaced
by 200 hPa velocity potential. ERA5 1991-2020, offline, from the daily ERA5 store.

  fields     daily 15°S-15°N means of χ200 (the χ chart's solver, walker_chi.chi_strip), u850 and u200, on the RMM's
             2.5° longitudes
  anomaly    less a mean and three annual harmonics (fitted over the record), then less the mean of the previous
             WINDOW days, as the RMM is filtered; each field divided by the square root of its variance averaged over
             longitude
  EOFs       the leading two of the three fields together; signs and order set so that each PC correlates positively
             with the observed RMM1 and RMM2 (rmm_era5.nc), so the phases read as the RMM's
  ENSO       the PCs' regression on dN34, Niño-3.4 (ERSST v6) minus its mean over the filter's window, as for the
             site's cleaned RMM (enso_rmm.py); a component is applied only where its whole-year bootstrap interval
             excludes zero

Printed, and kept in the file's attributes: the variance each mode explains, each field's share of it, the PCs'
correlation with the observed RMM and the phase agreement on days both are active (EOFs refitted with five-year
blocks left out), and the share of active days in strong El Niño winters against the RMM's, before and after the
ENSO correction.

The band means are cached (MJO_CACHE/vpm_bands_1991_2020.nc); the χ solve is the slow part (~1 h).
Writes scripts/mjo/data/reference/vpm_ref.nc (committed). Run by hand; no workflow runs it.

    python src/build_vpm.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "lib"))
import enso_rmm
import vpm
import walker_chi as wc
from localdirs import env_dir

Y0, Y1 = 1991, 2020
BLOCK = 5  # years left out together in the cross-validation
BOOT = 2000  # whole-year resamples for the ENSO slope's interval
STRONG_NINO = ("1997-12", "2015-12")  # the strong El Niño winters in the record: DJF starting in these Decembers


def daily(var: str, year: int) -> xr.DataArray:
    ds = xr.open_dataset(env_dir("ERA5_STORE", "wb2_1p5_daily_global", var) / f"{var}_{year}.nc")
    da = ds[next(iter(ds.data_vars))]
    da = da.assign_coords(
        latitude=np.round(da.latitude.values.astype("float64"), 3),
        longitude=np.round(da.longitude.values.astype("float64"), 3),
    )
    return da.transpose("time", "latitude", "longitude").sortby("latitude").load()


def bands() -> xr.Dataset:
    """Daily band means of chi200 (1e6 m2 s-1), u850 and u200 (m s-1) on vpm.LON, Y0-Y1, cached."""
    cache = env_dir("MJO_CACHE") / f"vpm_bands_{Y0}_{Y1}.nc"
    if cache.exists():
        return xr.open_dataset(cache).load()
    t0 = time.time()
    parts = []
    for year in range(Y0, Y1 + 1):
        u2, v2, u8 = daily("u200", year), daily("v200", year), daily("u850", year)
        lat, lon = u2.latitude.values, u2.longitude.values
        chi = []
        for k in range(u2.sizes["time"]):
            c, clat, clon = wc.chi_strip(u2.isel(time=k), v2.isel(time=k))
            chi.append(vpm.to_grid(vpm.band(c[:, :-1].astype(float), clat) / 1e6, clon[:-1]))  # 360° repeats 0°
        parts.append(
            xr.Dataset(
                {
                    "chi200": (("time", "lon"), np.array(chi)),
                    "u850": (("time", "lon"), vpm.to_grid(vpm.band(u8.values, lat), lon)),
                    "u200": (("time", "lon"), vpm.to_grid(vpm.band(u2.values, lat), lon)),
                },
                coords={"time": pd.DatetimeIndex(u2.time.values).normalize(), "lon": vpm.LON},
            )
        )
        print(f"  {year}: {sum(p.sizes['time'] for p in parts)} days ({time.time() - t0:.0f}s)", flush=True)
    ds = xr.concat(parts, "time")
    cache.parent.mkdir(parents=True, exist_ok=True)
    ds.to_netcdf(cache)
    return ds


def harmonics(t: pd.DatetimeIndex, x: np.ndarray) -> np.ndarray:
    """Least-squares mean and vpm.NHARM annual harmonics of x (time, lon) -> coefficients (2 NHARM + 1, lon)."""
    coef, *_ = np.linalg.lstsq(vpm.design(t), x, rcond=None)
    return coef


def agreement(est: np.ndarray, ref: np.ndarray, sel: np.ndarray) -> dict:
    act = sel & (np.hypot(*est.T) >= 1) & (np.hypot(*ref.T) >= 1)
    d = (enso_rmm.phase_of(*est[act].T) - enso_rmm.phase_of(*ref[act].T) + 4) % 8 - 4
    return {
        "days": int(act.sum()),
        "same": round(float((d == 0).mean()), 3),
        "within_one": round(float((np.abs(d) <= 1).mean()), 3),
    }


def eofs(x: np.ndarray, rmm: np.ndarray, ok: np.ndarray):
    """x (day, 3 lon) normalised anomalies -> (eof (2, 3 lon), explained (2,)), signs and order set by the RMM."""
    _, s, vt = np.linalg.svd(x[ok] - x[ok].mean(0), full_matrices=False)
    var = s**2 / (s**2).sum()
    e, ev = vt[:2], var[:2]
    pc = x[ok] @ e.T
    r = np.array([[np.corrcoef(pc[:, i], rmm[ok, j])[0, 1] for j in range(2)] for i in range(2)])
    if abs(r[1, 0]) + abs(r[0, 1]) > abs(r[0, 0]) + abs(r[1, 1]):  # mode 2 is the RMM1-like one
        e, ev, r = e[::-1], ev[::-1], r[::-1]
    return e * np.sign(np.diag(r))[:, None], ev


def main() -> int:
    ds = bands()
    t = pd.DatetimeIndex(ds.time.values)
    raw = {f: ds[f].values for f in vpm.FIELDS}
    coef = {f: harmonics(t, raw[f]) for f in vpm.FIELDS}
    anom = {f: raw[f] - vpm.design(t) @ coef[f] for f in vpm.FIELDS}
    filt = {f: vpm.less_window(anom[f]) for f in vpm.FIELDS}
    ok = np.isfinite(filt["u850"]).all(1)
    norm = {f: float(np.sqrt(np.nanvar(filt[f][ok], 0).mean())) for f in vpm.FIELDS}
    x = np.concatenate([filt[f] / norm[f] for f in vpm.FIELDS], 1)

    r = xr.open_dataset(Path(vpm.REF) / "rmm_era5.nc")
    rmm = pd.DataFrame({"a": r.rmm1.values, "b": r.rmm2.values}, index=pd.DatetimeIndex(r.time.values).normalize())
    rmm = rmm[~rmm.index.duplicated()].reindex(t).values
    ok &= np.isfinite(rmm).all(1)

    e, ev = eofs(x, rmm, ok)
    pc = x @ e.T
    pc_std = pc[ok].std(0)
    nlon = vpm.LON.size
    share = {
        f: [round(float((e[m, i * nlon : (i + 1) * nlon] ** 2).sum()), 3) for m in range(2)]
        for i, f in enumerate(vpm.FIELDS)
    }
    print(f"  explained {ev.round(3)}; each field's share of each EOF's squared weight {share}", flush=True)

    # the PCs with the EOFs from other years
    est = np.full((t.size, 2), np.nan)
    for y in range(Y0, Y1 + 1, BLOCK):
        out = (t.year >= y) & (t.year < y + BLOCK)
        eb, _ = eofs(x, rmm, ok & ~out)
        est[out] = (x[out] @ eb.T) / (x[ok & ~out] @ eb.T).std(0)
    winter = np.isin(t.month, (11, 12, 1, 2, 3, 4))
    skill = {
        "r_rmm": [round(float(np.corrcoef(est[ok, k], rmm[ok, k])[0, 1]), 3) for k in (0, 1)],
        "all": agreement(est, rmm, ok),
        "Nov-Apr": agreement(est, rmm, ok & winter),
        "May-Oct": agreement(est, rmm, ok & ~winter),
        "active_share": round(float((np.hypot(*est[ok].T) >= 1).mean()), 3),
        "rmm_active_share": round(float((np.hypot(*rmm[ok].T) >= 1).mean()), 3),
    }
    print(f"  cross-validated: {skill}", flush=True)

    # ENSO: the PCs' slope on dN34 (the RMM's own, rmm_era5, carries no ENSO removal either: the same treatment)
    vp = pc / pc_std
    dn = enso_rmm.window_dn34(enso_rmm.ersst_n34(), t, t - pd.Timedelta(days=1))
    fit = ok & np.isfinite(dn)
    years = np.unique(t.year[fit])
    rng = np.random.default_rng(1)

    def slope(sel):
        return np.linalg.lstsq(np.c_[dn[sel], np.ones(sel.sum())], vp[sel], rcond=None)[0][0]

    c = slope(fit)
    boot = np.array(
        [slope(fit & np.isin(t.year, rng.choice(years, years.size)) & ok) for _ in range(BOOT)]
    )  # whole years resampled (a year drawn twice counts once: a conservative, wider interval)
    lo, hi = np.percentile(boot, [2.5, 97.5], 0)
    applied = np.where((lo > 0) | (hi < 0), c, 0.0)
    print(f"  ENSO slope per K of dN34 {c.round(3)}, 95 % {lo.round(3)}..{hi.round(3)}; applied {applied}", flush=True)

    strong = {}
    for dec in STRONG_NINO:
        d0 = pd.Timestamp(dec + "-01")
        s = (t >= d0) & (t < d0 + pd.DateOffset(months=3)) & ok
        clean = vp[s] - np.outer(dn[s], applied)
        strong[dec[:4]] = {
            "vpm_active": round(float((np.hypot(*vp[s].T) >= 1).mean()), 2),
            "vpm_clean_active": round(float((np.hypot(*clean.T) >= 1).mean()), 2),
            "rmm_active": round(float((np.hypot(*rmm[s].T) >= 1).mean()), 2),
            "vpm_mean": vp[s].mean(0).round(2).tolist(),
            "vpm_clean_mean": clean.mean(0).round(2).tolist(),
        }
    print(f"  strong El Niño DJFs: {strong}", flush=True)

    out = xr.Dataset(
        {
            "eof": (("mode", "field", "lon"), e.reshape(2, len(vpm.FIELDS), nlon)),
            "harmonics": (("field", "coef", "lon"), np.stack([coef[f] for f in vpm.FIELDS])),
            "norm": ("field", [norm[f] for f in vpm.FIELDS]),
            "pc_std": ("mode", pc_std),
            "explained": ("mode", ev),
            "enso_c": ("mode", applied),
            "enso_c_fitted": ("mode", c),
        },
        coords={"mode": [1, 2], "field": list(vpm.FIELDS), "lon": vpm.LON, "coef": np.arange(2 * vpm.NHARM + 1)},
        attrs={
            "title": "Velocity-potential MJO index (VPM, after Ventrice et al. 2013): EOFs of chi200, u850, u200",
            "use": "vpm.project: band means less harmonics and the previous-window mean, / norm, @ eof, / pc_std",
            "units": "chi200 1e6 m2 s-1, winds m s-1 (band means 15S-15N)",
            "period": f"ERA5 {Y0}-{Y1} daily means (WeatherBench2 1.5 deg); observed RMM from rmm_era5.nc",
            "window": vpm.WINDOW,
            "skill": json.dumps(skill),
            "enso": json.dumps(
                {"fitted": c.round(4).tolist(), "lo": lo.round(4).tolist(), "hi": hi.round(4).tolist(), **strong}
            ),
            "share": json.dumps(share),
            "builder": "scripts/mjo/src/build_vpm.py",
        },
    )
    out.to_netcdf(vpm.REF_FILE)
    print(f"  wrote {vpm.REF_FILE.name} ({vpm.REF_FILE.stat().st_size / 1e3:.0f} kB)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
