#!/usr/bin/env python3
"""Global & hemispheric atmospheric angular momentum (AAM) from IFS-ENS.

Relative (wind) AAM:  M = (a³/g) ∫∫∫ u·cos²φ dλ dφ dp  — the axial angular
momentum carried by the winds. Computed globally and per hemisphere from the
14-level zonal wind, mass-weighted in the vertical with surface pressure as the
lower bound (so sub-surface levels over terrain are excluded), for each of the 50
IFS-ENS perturbed members (open data, Google Cloud mirror; there is no control at
pressure levels) → an absolute forecast plume. A physics model: its change of AAM
closes against its own torques, where AIFS-ENS's does not (aifs-aam-budget.html),
so the torque budget (torque_map_anim.py) is read from the same runs.

    python src/aam.py --date 20260601 --time 00 --out plots/aam.webp
"""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "lib"))
import house

house.apply()

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "ecmwf"))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "era5"))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "lib"))
import rangefetch as rf
import store as ecmwf  # shared ECMWF download manager
import era5_store  # persistent ARCO-ERA5 cache
from localdirs import env_dir
from doycal import noleap_doy  # common-year day of year (29 Feb = 59.5)

# 14 levels incl. 10 hPa: with midpoint layer edges the top layer spans 0–30 hPa,
# so the integral covers the FULL column (validated vs 37-level ERA5: adding 10 hPa
# cut the truncation error from ±1.0×10²⁵ — the winter polar-night jet — to ≲0.5,
# the remainder being the unsampled 20–30 hPa QBO shear zone; open data has no
# levels between 10 and 50).
LEVELS = [10, 50, 100, 150, 200, 250, 300, 400, 500, 600, 700, 850, 925, 1000]
DAILY_STEPS = [0, *range(24, 361, 24)]  # analysis + days 1..15
# 12-hourly sp: the AAM's daily steps and the torque's window means at the climatology's 00/12 UTC sampling
SP_STEPS = tuple(range(0, 361, 12))
A = 6.371e6
G = 9.80665
OMEGA = 7.292115e-5
SCALE = 1e25  # plot units: 10²⁵ kg m² s⁻¹


def fields(date: str, time: str):
    """IFS-ENS u on LEVELS (number, step, isobaricInhPa, latitude, longitude) at DAILY_STEPS and sp (number, step,
    latitude, longitude) at the same steps, both lazy, one member a chunk, through the shared store. The sp file is
    12-hourly (SP_STEPS) and shared with the torque budget."""
    cyc = ecmwf.Cycle(date, time)
    up = ecmwf.ensure(cyc, ecmwf.Spec("ifs", "pf", "u", "pl", tuple(LEVELS), tuple(DAILY_STEPS)))
    spp = ecmwf.ensure(cyc, ecmwf.Spec("ifs", "pf", "sp", "sfc", (), SP_STEPS))
    kw = dict(engine="cfgrib", backend_kwargs={"indexpath": ""}, chunks={"number": 1})
    u = xr.open_dataset(up, **kw)["u"].sortby("isobaricInhPa")
    sp = xr.open_dataset(spp, **kw)["sp"].sel(step=u.step)
    return u, sp


def member_mean(da: xr.DataArray) -> np.ndarray:
    """The members' mean of a lazy (number, ...) field, one member at a time: a dask mean over 50 chunks of a
    (step, lev, lat, lon) field holds several at once and ran a 16 GB runner out of memory."""
    acc = None
    for m in da.number.values:
        x = da.sel(number=m).values.astype(np.float64)
        acc = x if acc is None else acc + x
    return acc / da.sizes["number"]


def _vert_weights(p_pa: np.ndarray, sp: np.ndarray) -> np.ndarray:
    """Mass-layer thickness Δp (Pa) per level, clipped to the surface pressure
    so sub-surface layers vanish. p ascending; sp (lat,lon). -> (lev,lat,lon)."""
    edges = np.empty(len(p_pa) + 1)
    edges[1:-1] = 0.5 * (p_pa[1:] + p_pa[:-1])
    edges[0] = max(p_pa[0] - 0.5 * (p_pa[1] - p_pa[0]), 0.0)
    edges[-1] = p_pa[-1] + 0.5 * (p_pa[-1] - p_pa[-2])
    lo = np.minimum(edges[:-1][:, None, None], sp)
    hi = np.minimum(edges[1:][:, None, None], sp)
    return np.clip(hi - lo, 0.0, None)


def aam_of(u, p_pa, sp, lat, dlon, dlat):
    """(global, NH, SH) relative AAM for one (lev,lat,lon) field.
    The φ=0 row (present on the 0.25°/1.5° grids, and carrying maximal cos²
    weight) is split half-and-half so NH + SH = global exactly — excluding it
    from both sides dropped ~0.3% of the global integral from the hemispheres."""
    Uint = np.sum(u * _vert_weights(p_pa, sp), axis=0)  # ∫u dp (lat,lon)
    cos2 = np.cos(np.deg2rad(lat)) ** 2
    dens = (A**3 / G) * Uint * cos2[:, None] * dlon * dlat
    eq_half = 0.5 * dens[np.isclose(lat, 0.0)].sum()
    return (dens.sum(), dens[lat > 0].sum() + eq_half, dens[lat < 0].sum() + eq_half)


def mass_of(sp, lat, dlon, dlat):
    """(global, NH, SH) mass-term AAM, Omega a^4/g sum p_s cos^3(phi) dlam dphi, for one (lat,lon) surface pressure;
    the equator row split as in aam_of."""
    dens = OMEGA * A**4 / G * sp * (np.cos(np.deg2rad(lat)) ** 3)[:, None] * dlon * dlat
    eq_half = 0.5 * dens[np.isclose(lat, 0.0)].sum()
    return (dens.sum(), dens[lat > 0].sum() + eq_half, dens[lat < 0].sum() + eq_half)


def compute(u, sp):
    """-> ({global/nh/sh: members x steps relative AAM}, the same for the mass term, valid step hours)."""
    p_pa = u.isobaricInhPa.values * 100.0
    lat = u.latitude.values
    dlon = np.deg2rad(abs(float(u.longitude[1] - u.longitude[0])))
    dlat = np.deg2rad(abs(float(lat[1] - lat[0])))
    steps_h = (u.step / np.timedelta64(1, "h")).values.astype(int)
    rows = {"global": [], "nh": [], "sh": []}
    mass = {"global": [], "nh": [], "sh": []}
    for m in u.number.values:  # one member at a time
        um = u.sel(number=m).values  # (step,lev,lat,lon)
        spm = sp.sel(number=m).values  # (step,lat,lon)
        rel = [aam_of(um[k], p_pa, spm[k], lat, dlon, dlat) for k in range(um.shape[0])]
        mas = [mass_of(spm[k], lat, dlon, dlat) for k in range(um.shape[0])]
        for out, vals in ((rows, rel), (mass, mas)):
            for j, key in enumerate(("global", "nh", "sh")):
                out[key].append([v[j] for v in vals])
    print(f"  IFS-ENS: processed {u.sizes['number']} members", flush=True)
    return {k: np.array(v) / SCALE for k, v in rows.items()}, {k: np.array(v) / SCALE for k, v in mass.items()}, steps_h


CLIM_PATH = Path(__file__).resolve().parent.parent / "data" / "reference" / "aam_clim.nc"
REG = (("global", "Global"), ("nh", "Northern Hemisphere"), ("sh", "Southern Hemisphere"))


def eval_clim(coef, doy):
    """Harmonic climatology at common-year day `doy` (doycal.noleap_doy, as in build_aam_clim.py)."""
    w = 2 * np.pi * np.asarray(doy) / 365.25
    X = np.column_stack([np.ones_like(w), np.cos(w), np.sin(w), np.cos(2 * w), np.sin(2 * w)])
    return X @ coef


ARCO = "gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3"
HIST_PATH = Path(__file__).resolve().parent.parent / "data" / "reference" / "aam_history.nc"

# ── GFZ ESMGFZ wind-term AAM: the independent full-column reference ──────────
# χ3_motion (dimensionless, anomaly vs 2003-2014) → M_r [kg m² s⁻¹]:
#   M_r = (χ3 + GFZ_CHI3_MEAN) × Ω·C/α3.  Files issued 2023+ print a wrong
# subtracted-mean header line — ALWAYS add this constant, never the header's.
GFZ_URL = "https://datacenter.iers.org/products/geofluids/atmosphere/eamf/GGFC2010/GFZ/ESMGFZ_AAM_v1.0_03h_{year}.asc"
GFZ_CHI3_MEAN = 2.734436408977633e-8
GFZ_TO_KGM2S = 5.2092e33


def gfz_series(year):
    """Daily-mean global relative AAM from GFZ's operational ESMGFZ effective
    angular momentum functions (ECMWF full model column, 3-hourly) — the
    external verification trace. Returns a pd.Series (date → ×10²⁵ kg m² s⁻¹)
    or None; network failure falls back to the cached copy."""
    import requests

    cache = env_dir("MJO_CACHE", "aam_validation", f"esmgfz_{year}.asc")
    cache.parent.mkdir(parents=True, exist_ok=True)
    try:
        r = requests.get(GFZ_URL.format(year=year), timeout=25)
        r.raise_for_status()
        cache.write_text(r.text)
        text = r.text
    except Exception as e:  # noqa: BLE001
        if not cache.exists():
            print(f"  GFZ reference unavailable ({str(e)[:50]})")
            return None
        text = cache.read_text()
        print("  GFZ reference: using cached file")
    rows = []
    for line in text.splitlines():
        c = line.split()
        if len(c) < 11 or not (c[0].isdigit() and len(c[0]) == 4):
            continue
        try:
            rows.append((pd.Timestamp(int(c[0]), int(c[1]), int(c[2])), float(c[-1])))  # z-motion term
        except ValueError:
            continue
    if not rows:
        return None
    df = pd.DataFrame(rows, columns=["date", "chi3"])
    daily = df.groupby("date")["chi3"].mean()
    return (daily + GFZ_CHI3_MEAN) * GFZ_TO_KGM2S / SCALE


def _aam_era5(t):
    """One observed AAM sample, via the persistent ERA5 cache (streams
    from ARCO only on first touch; cached netCDF afterwards)."""
    u = era5_store.get_u(t, LEVELS)
    sp = era5_store.get_sp(t)
    lat = u.latitude.values
    dlon = np.deg2rad(abs(float(u.longitude[1] - u.longitude[0])))
    dlat = np.deg2rad(abs(float(lat[1] - lat[0])))
    return [x / SCALE for x in aam_of(u.values, u.level.values * 100.0, sp.values, lat, dlon, dlat)]


def observed_history(year):
    """This-year observed AAM (global/NH/SH) from ERA5, cached + incrementally
    extended (ERA5 lags ~5 days, so it stops a few days short of the init)."""
    from concurrent.futures import ThreadPoolExecutor

    try:
        xr.open_zarr(ARCO, chunks=None, storage_options={"token": "anon"})  # ARCO reachability probe
    except Exception as e:  # noqa: BLE001
        print(f"  ERA5 history unavailable ({repr(e)[:60]})")
        return None
    # ARCO-ERA5's time axis is padded with NaNs out to ~2050, so ds.time[-1] is NOT the
    # data edge — cap at today. ERA5 itself backfills ~5–14 days late.
    today = pd.Timestamp(np.datetime64("today", "D"))
    end = min(today, pd.Timestamp(year, 12, 31))
    want = pd.date_range(pd.Timestamp(year, 1, 1), end, freq="3D")
    have = pd.DataFrame(columns=["global", "nh", "sh"])
    if HIST_PATH.exists():
        h = xr.open_dataset(HIST_PATH).to_dataframe()
        h.index = pd.to_datetime(h.index)
        have = h
    # Retry any wanted date that's missing OR cached as NaN: recent 3-day slots that were
    # empty on an earlier run (data not yet in ERA5) must be re-fetched as it backfills,
    # otherwise the observed history freezes a couple weeks short of the init.
    cached_ok = set(have.dropna(how="all").index)
    todo = [d for d in want if d not in cached_ok]
    if todo:
        print(f"  computing {len(todo)} ERA5 history day(s) for {year} …", flush=True)
        with ThreadPoolExecutor(max_workers=8) as ex:
            res = list(ex.map(lambda d: _aam_era5(d.strftime("%Y-%m-%dT12:00")), todo))
        new = pd.DataFrame(res, columns=["global", "nh", "sh"], index=pd.DatetimeIndex(todo))
        have = pd.concat([have[~have.index.isin(new.index)], new]).sort_index()
        have = have[~have.index.duplicated(keep="last")]
        have = have.dropna(how="all")  # never persist not-yet-available days as permanent NaN
        HIST_PATH.parent.mkdir(parents=True, exist_ok=True)
        xr.Dataset(
            {k: ("time", have[k].values) for k in ("global", "nh", "sh")}, coords={"time": have.index}
        ).to_netcdf(HIST_PATH)
    return have[have.index.year == year].sort_index()


def _interp_doy(clim, key, region, doy):
    xp = clim.doy.values
    fp = clim[key].sel(region=region).values
    return np.interp(doy, np.concatenate([xp - 365, xp, xp + 365]), np.concatenate([fp, fp, fp]))


def plot(data, steps_h, init, hist, out: Path, gfz=None):
    valid = pd.to_datetime([init + pd.Timedelta(hours=int(h)) for h in steps_h])
    vdoy = noleap_doy(valid)  # x axis: common-year day, as the climatology
    clim = xr.open_dataset(CLIM_PATH) if CLIM_PATH.exists() else None
    doy_year = np.arange(1, 366)
    mticks = [1, 32, 60, 91, 121, 152, 182, 213, 244, 274, 305, 335]
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    for j, (key, title) in enumerate(REG):
        arr = data[key]
        a0, a1 = axes[0, j], axes[1, j]
        coef = clim["coeffs"].sel(region=key).values if clim is not None else None
        # ---- row 1: absolute on the seasonal cycle (record range, ±1σ, mean) ----
        if clim is not None:
            cmean = eval_clim(coef, doy_year)
            if "min" in clim:
                a0.fill_between(
                    doy_year,
                    _interp_doy(clim, "min", key, doy_year),
                    _interp_doy(clim, "max", key, doy_year),
                    color="0.86",
                    label="1991–2020 record range",
                )
            if "std" in clim:
                cstd = _interp_doy(clim, "std", key, doy_year)
                a0.fill_between(doy_year, cmean - cstd, cmean + cstd, color="0.62", alpha=0.55, label="±1σ")
            a0.plot(doy_year, cmean, color="0.3", lw=1.5, label="climatology mean")
        if hist is not None and len(hist):
            hd = noleap_doy(hist.index)
            a0.plot(hd, hist[key].values, color="k", lw=1.7, label=f"{init.year} observed")
        if gfz is not None and key == "global":
            gd = noleap_doy(gfz.index)
            a0.plot(gd, gfz.values, color="#2e7d32", lw=1.1, alpha=0.85, label="GFZ ESMGFZ (independent)")
        a0.plot(vdoy, arr.T, color="#c62828", lw=0.3, alpha=0.10)
        a0.plot(vdoy, arr.mean(0), color="#b71c1c", lw=2.4, label="forecast")
        a0.axvline(vdoy[0], color="0.5", lw=0.8, ls=":")
        a0.set_title(title, fontsize=11, fontweight="bold")
        a0.set_xticks(mticks)
        a0.set_xticklabels(list("JFMAMJJASOND"), fontsize=8)
        a0.set_xlim(1, 365)
        a0.grid(True, alpha=0.2)
        # ---- row 2: anomaly + % of climatology ----
        if clim is not None:
            cbase = eval_clim(coef, vdoy)
            anom = arr - cbase[None, :]
            a1.plot(valid, anom.T, color="#c62828", lw=0.4, alpha=0.10)
            lo, hi = np.percentile(anom, [10, 90], axis=0)
            a1.fill_between(valid, lo, hi, color="#c62828", alpha=0.15, label="members 10–90 % (raw spread)")
            a1.plot(valid, anom.mean(0), color="#b71c1c", lw=2.4)
            if hist is not None and len(hist):
                ha = hist[key].values - eval_clim(coef, noleap_doy(hist.index))
                a1.plot(hist.index, ha, color="k", lw=1.4)
            if gfz is not None and key == "global":
                ga = gfz.values - eval_clim(coef, noleap_doy(gfz.index))
                a1.plot(gfz.index, ga, color="#2e7d32", lw=1.0, alpha=0.85)
            a1.axhline(0, color="0.5", lw=0.9)
            a1.grid(True, alpha=0.2)
            for lab in a1.get_xticklabels():
                lab.set_rotation(45)
                lab.set_ha("right")
                lab.set_fontsize(7)
            # right axis: the anomaly as % of the normal averaged over the FORECAST days. One fixed scale, so it does
            # not apply to the observed months to the left (the normal swings through the year, and through zero in
            # the NH summer); |normal| keeps the axis's sign the anomaly's.
            base = float(np.nanmean(cbase))
            if abs(base) > 0.1:
                ax2 = a1.twinx()
                lo_, hi_ = a1.get_ylim()
                ax2.set_ylim(lo_ / abs(base) * 100, hi_ / abs(base) * 100)
                ax2.set_ylabel(f"% of the {valid[0]:%-d %b}–{valid[-1]:%-d %b} normal (forecast days)", fontsize=8)
                ax2.tick_params(labelsize=7)
    axes[0, 0].set_ylabel("Absolute AAM (10²⁵ kg m² s⁻¹)")
    axes[1, 0].set_ylabel("AAM anomaly (10²⁵ kg m² s⁻¹)")
    axes[0, 0].legend(fontsize=7, loc="lower left", ncol=2, framealpha=0.9)
    if axes[1, 0].get_legend_handles_labels()[0]:
        axes[1, 0].legend(fontsize=7, loc="lower left", framealpha=0.9)
    fig.suptitle(
        f"Atmospheric angular momentum (relative/wind term) — IFS-ENS init {init:%Y-%m-%d %HZ}\n"
        f"top: {init.year} observed + forecast on the seasonal cycle (mean, ±1σ, record range)   ·   "
        f"bottom: anomaly vs. 1991–2020",
        fontsize=12,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.text(
        0.5,
        0.001,
        "M = (a³/g)∫∫∫ u cos²φ dλ dφ dp, full column via 14 pressure levels (10–1000 hPa; top layer 0–30 hPa) · "
        "green = GFZ ESMGFZ wind term (ECMWF full model column, independent of this pipeline) — the ongoing external verification",
        ha="center",
        fontsize=7.5,
        color="0.42",
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=120, bbox_inches="tight")
    plt.close(fig)
    g0 = data["global"].mean(0)
    print(f"saved {out} (global AAM init {g0[0]:.1f} → day15 {g0[-1]:.1f} ×10²⁵)")


# IFS-ENS runs only (the AIFS-ENS runs before 2026-10-17 are not mixed in)
ARCHIVE_PATH = Path(__file__).resolve().parent.parent / "data" / "reference" / "aam_forecast_archive_ifs.nc"


def tidy(da: xr.DataArray) -> xr.DataArray:
    """A decoded field on ascending latitude and 0..360 longitude."""
    da = da.sortby("latitude")
    if float(da.longitude.min()) < 0:
        da = da.assign_coords(longitude=da.longitude % 360).sortby("longitude")
    return da


def decode(blob: bytes) -> xr.DataArray:
    """The messages of one parameter (GRIB bytes) as a (step, latitude, longitude) field."""
    with tempfile.NamedTemporaryFile(suffix=".grib2") as f:
        f.write(blob)
        f.flush()
        ds = xr.open_dataset(f.name, engine="cfgrib", backend_kwargs={"indexpath": ""}).load()
    da = ds[next(iter(ds.data_vars))]
    if "step" not in da.dims:
        da = da.expand_dims("step")
    return tidy(da.drop_vars([c for c in da.coords if c not in da.dims], errors="ignore"))


def model_orography(date: str, hh: str, resol: str = "0p25") -> tuple[xr.DataArray, str]:
    """The model's own orography in metres at `resol`: the surface geopotential of the control's analysis (stream oper;
    the ensemble files carry none, and the ensemble has run on the control's grid since cycle 48r1)."""
    for path, idx in rf.oper_files(date, hh, "ifs", 0, resol=resol, levtypes=("sfc",)):
        for prm in ("z", "orog"):  # the surface geopotential (m2 s-2), or the height itself (m)
            want = [e for e in idx if e.get("param") == prm and e.get("levtype", "sfc") == "sfc"]
            if want:
                h = decode(rf.fetch_ranges(path, rf.coalesce(want[:1]))).isel(step=0, drop=True)
                return (h / G if prm == "z" else h), f"{prm}, oper +0 h"
    raise SystemExit(f"IFS {date} {hh}Z at {resol}: no surface geopotential in the control's 0 h file")


def append_run(path: Path, run: xr.Dataset) -> int:
    """Add one run (a dataset with a scalar `init` coordinate) to the archive at `path`, replacing that run if the
    archive holds it already; returns the number of runs held."""
    init = pd.Timestamp(run.init.values)
    run = run.expand_dims("init")
    if path.exists():
        with xr.open_dataset(path) as ds:
            old = ds.load()
        if init in pd.to_datetime(old.init.values):
            old = old.drop_sel(init=init)
        run = xr.concat([old, run], dim="init").sortby("init")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.nc")
    run.to_netcdf(tmp, encoding={"init": {"units": "hours since 2000-01-01"}})  # 00 and 12 UTC runs, exactly
    os.replace(tmp, path)
    return run.sizes["init"]


def archive_forecast(init, data, steps_h):
    """Append this run's ensemble-mean AAM (per lead, per region) to the archive,
    so successive forecasts can be overlaid to show the run-to-run trend."""
    leads = (np.array(steps_h) / 24.0).round().astype(int)
    means = np.stack([data[k].mean(0) for k in ("global", "nh", "sh")])  # (region, lead)
    run = xr.Dataset(
        {"fc_mean": (("region", "lead"), means)},
        coords={"region": ["global", "nh", "sh"], "lead": leads, "init": pd.Timestamp(init)},
    )
    n = append_run(ARCHIVE_PATH, run)
    print(f"  archived forecast {pd.Timestamp(init):%Y-%m-%d %HZ} ({n} runs total)")


def write_members(init, data, mass, steps_h, out: Path):
    """The angular-momentum page's forecast fragment (aam_page.py): every member's relative AAM and its anomaly on
    the 1991-2020 climatology, and the mass term (its change from the start only: the model's orography is not
    ERA5's, so its level is not comparable), global and per hemisphere, x 10^25 kg m^2 s^-1."""
    import json

    valid = pd.to_datetime([init + pd.Timedelta(hours=int(h)) for h in steps_h])
    clim = xr.open_dataset(CLIM_PATH)
    doc = {
        "model": "IFS-ENS",
        "init": init.strftime("%Y-%m-%dT%H:%MZ"),
        "valid": [v.strftime("%Y-%m-%dT%H:%M") for v in valid],
    }
    for key, _ in REG:
        base = eval_clim(clim["coeffs"].sel(region=key).values, noleap_doy(valid))
        doc[key] = {
            "mr": np.round(data[key], 3).tolist(),
            "mr_clim": np.round(base, 3).tolist(),
            "mm_change": np.round(mass[key] - mass[key][:, :1], 3).tolist(),
        }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, separators=(",", ":")))
    print(f"  wrote {out}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", required=True)
    ap.add_argument("--time", default="00")
    ap.add_argument("--out", default="plots/aam.webp")
    ap.add_argument("--members-out", help="the members fragment for aam_page.py (JSON)")
    args = ap.parse_args()
    init = pd.Timestamp(f"{args.date}T{args.time}:00")
    data, mass, steps_h = compute(*fields(args.date, args.time))
    hist = observed_history(init.year)
    plot(data, steps_h, init, hist, Path(args.out), gfz=gfz_series(init.year))
    archive_forecast(init, data, steps_h)
    if args.members_out:
        write_members(init, data, mass, steps_h, Path(args.members_out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
