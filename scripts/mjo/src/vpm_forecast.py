#!/usr/bin/env python3
"""The velocity-potential MJO index (VPM, vpm.py) of the AIFS-ENS and IFS-ENS forecasts and of the analyses, for the
MJO page's phase diagram (assets/mjo/vpm_models.json, the layout of rmm_models.json).

  analyses   a daily record of the 15°S-15°N band means at 00 UTC (data/reference/vpm_analysis.nc): χ200, u850 and
             u200 of each 00 UTC run's AIFS-ENS control at 0 h. Where the record has no day yet, χ200 comes from the χ
             history (walker_chi, the AIFS-ENS analyses) and the winds from ERA5 (the RMM filter's ARCO cache), so a
             cold start still has its WINDOW days. The observed index of each day with a full window before it is
             kept in the record, so the observed track grows past the length of the inputs
  forecast   every member's band means at the 00 UTC valid times, χ by the χ chart's solver, less the reference's
             harmonics and less the mean of the WINDOW analysis days up to the run, held at every lead as for the RMM
  ENSO       dN34 (OISST Niño-3.4 minus its mean over the window) and the reference's slope c, which the page applies
             in the browser as for the cleaned RMM; c is 0 where its fit was not significant

The winds are the fields the run's RMM and velocity-potential products fetched (the store's cache); IFS-ENS v200 is
fetched here. IFS-ENS open data has no control at 0.25°, so its 50 perturbed members are used. GEPS
(assets/geps/data/geps_vpm.json) and GEFS (assets/gefs/data/gefs_vpm.json) are each less their hindcast drift, in the
frame of their RMM. The members' χ200 also makes the maps of the MJO (mjo_chi_map.model_maps) of IFS-ENS, GEPS and
GEFS; the AIFS-ENS maps come from mjo_chi.py.

    python src/vpm_forecast.py --date 20261209 --time 00
    python src/vpm_forecast.py --geps 20261207          # in geps.yml, after forecast.py
    python src/vpm_forecast.py --gefs gefs2_20261209.npz --date 20261209 --cache CLIM   # in gefs.yml, after the fetch
    python src/vpm_forecast.py --aifssubs DIR --date 20261223 --history FILE   # in aifs-subs.yml
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pyproj  # noqa: F401  before xarray/eccodes: the χ solver's module loads cartopy, and eccodes would preload its own PROJ
import xarray as xr

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO / "scripts" / "ecmwf"))
import enso_rmm
import rmm_export
import vpm
import walker_chi as wc

RECORD = vpm.REF / "vpm_analysis.nc"
ARCO = vpm.REF / "arco_uwind_cache.nc"  # refresh_map120.py: ERA5 00 UTC band-mean u850/u200 on vpm.LON
KEEP = 200  # days of band means kept in the record (the window and a margin)
MIN_WINDOW = 110  # of the WINDOW days that must hold all three fields
GAP = 3  # missing days in a row filled by interpolation
OBS_DAYS = 60  # days of the observed index shown and recomputed each run
INDEX_NOTE = "VPM: chi200 + u850 + u200 (after Ventrice et al. 2013), previous 120-day mean removed"


# ---- band means of a run --------------------------------------------------------------------- #
def wind_files(model: str, date: str, hh: str):
    """{(type, param): DataArray (…, step, lat, lon)} at the RMM's steps, the store's cached files."""
    import download_aifs
    import store as ecmwf

    steps = tuple(download_aifs.rmm_steps(hh))
    cyc = ecmwf.Cycle(date, hh)
    types = ("cf", "pf") if model == "aifs-ens" else ("pf",)
    out = {}
    for typ in types:
        for par, lev in (("u", ecmwf.LEVELS_RMM), ("v", (200,))):
            out[typ, par] = xr.open_dataset(
                ecmwf.ensure(cyc, ecmwf.Spec(model, typ, par, "pl", lev, steps)),
                engine="cfgrib",
                backend_kwargs={"indexpath": ""},
            )[par]
    return out


def level(da: xr.DataArray, p: int) -> xr.DataArray:
    return da.sel(isobaricInhPa=p) if "isobaricInhPa" in da.dims else da


def bands_at(u: xr.DataArray, v: xr.DataArray) -> tuple[np.ndarray, np.ndarray]:
    """One step's fields, members first or one field -> (member, field, lon) band means on vpm.LON, and each member's
    χ200 on the χ history's strip (member, lat, lon), both χ in 1e6 m2 s-1."""
    if "number" not in u.dims:
        u, v = u.expand_dims("number"), v.expand_dims("number")
    lat, lon = u.latitude.values, u.longitude.values
    u850, u200 = level(u, 850).values, level(u, 200).values
    out = np.empty((u850.shape[0], len(vpm.FIELDS), vpm.LON.size))
    out[:, 1] = vpm.to_grid(vpm.band(u850, lat), lon)
    out[:, 2] = vpm.to_grid(vpm.band(u200, lat), lon)
    strips = []
    for k in range(u850.shape[0]):
        uk = level(u, 200).isel(number=k)
        vk = level(v, 200).isel(number=k)
        chi, clat, clon = wc.chi_strip(uk, vk)
        strips.append(chi[:, :-1].astype("float32") / 1e6)  # 360° repeats 0°
        out[k, 0] = vpm.to_grid(vpm.band(strips[-1], clat), clon[:-1])
    return out, np.stack(strips)


def run_bands(model: str, date: str, hh: str, init: pd.Timestamp):
    """-> (valid days, band means (lead, member, field, lon), χ200 (lead, member, lat, lon) on the χ history's strip) at
    the run's 00 UTC valid times; the AIFS-ENS control first."""
    w = wind_files(model, date, hh)
    steps = [int(s / np.timedelta64(1, "h")) for s in w["pf", "u"].step.values]
    keep = [h for h in steps if (init + pd.Timedelta(hours=h)).hour == 0]
    rows, strips = [], []
    for h in keep:
        step = np.timedelta64(h, "h")
        parts = [bands_at(w["cf", "u"].sel(step=step), w["cf", "v"].sel(step=step))] if ("cf", "u") in w else []
        # one step's members at a time: the whole run at once is several GB
        parts.append(bands_at(w["pf", "u"].sel(step=step).load(), w["pf", "v"].sel(step=step).load()))
        rows.append(np.concatenate([p[0] for p in parts], 0))
        strips.append(np.concatenate([p[1] for p in parts], 0))
        print(f"  vpm {model}: +{h} h, {rows[-1].shape[0]} members", flush=True)
    return pd.DatetimeIndex([init + pd.Timedelta(hours=h) for h in keep]), np.stack(rows), np.stack(strips)


# ---- the analysis record --------------------------------------------------------------------- #
def read_record() -> xr.Dataset | None:
    return xr.open_dataset(RECORD).load() if RECORD.exists() else None


def fallback(days: pd.DatetimeIndex, history: Path) -> dict[str, pd.DataFrame]:
    """The band means the record does not hold yet: χ200 from the χ history's 00 UTC analyses, winds from ERA5."""
    out = {}
    hist = wc.load_history(history)
    if hist is not None:
        h = hist.sel(level=200)
        t = pd.DatetimeIndex(h.time.values)
        h = h.isel(time=t.hour == 0)
        lon = h.longitude.values
        x = vpm.band(h.values.astype(float), h.latitude.values) / 1e6
        if np.isclose(lon[-1] - lon[0], 360.0):
            x, lon = x[:, :-1], lon[:-1]
        out["chi200"] = pd.DataFrame(vpm.to_grid(x, lon), index=pd.DatetimeIndex(h.time.values).normalize())
    if ARCO.exists():
        a = xr.open_dataset(ARCO)
        t = pd.DatetimeIndex(a.time.values).normalize()
        for f in ("u850", "u200"):
            out[f] = pd.DataFrame(vpm.to_grid(a[f].values, a.lon.values), index=t)
    return {f: d[~d.index.duplicated(keep="last")].reindex(days) for f, d in out.items()}


def series(rec: xr.Dataset | None, days: pd.DatetimeIndex, history: Path) -> dict[str, np.ndarray]:
    """{field: (day, lon)} on `days`, the record first, then the fallback; up to GAP missing days in a row filled."""
    fb = fallback(days, history)
    out = {}
    for f in vpm.FIELDS:
        d = pd.DataFrame(np.nan, index=days, columns=range(vpm.LON.size))
        if f in fb:
            d = d.fillna(fb[f].set_axis(d.columns, axis=1))
        if rec is not None:
            r = pd.DataFrame(rec[f].values, index=pd.DatetimeIndex(rec.time.values)).reindex(days)
            d = r.set_axis(d.columns, axis=1).combine_first(d)
        out[f] = d.interpolate(limit=GAP, limit_area="inside").values
    return out


def window_mean(ref: xr.Dataset, days: pd.DatetimeIndex, x: dict[str, np.ndarray], end: int) -> dict | None:
    """The mean anomaly of the WINDOW days ending at index `end` (inclusive), or None when fewer than MIN_WINDOW hold
    every field."""
    s = slice(end - vpm.WINDOW + 1, end + 1)
    if s.start < 0:
        return None
    a = {f: vpm.anomaly(ref, f, days[s], x[f][s]) for f in vpm.FIELDS}
    ok = np.all([np.isfinite(a[f]).all(1) for f in vpm.FIELDS], 0)
    if ok.sum() < MIN_WINDOW:
        return None
    return {f: a[f][ok].mean(0) for f in vpm.FIELDS}


def observed(ref: xr.Dataset, days: pd.DatetimeIndex, x: dict[str, np.ndarray]) -> pd.DataFrame:
    """The observed index on the last OBS_DAYS of `days` that have a full window before them."""
    rows = {}
    for i in range(max(0, len(days) - OBS_DAYS), len(days)):
        m = window_mean(ref, days, x, i - 1)
        if m is None or not all(np.isfinite(x[f][i]).all() for f in vpm.FIELDS):
            continue
        a = {f: vpm.anomaly(ref, f, days[i : i + 1], x[f][i : i + 1])[0] - m[f] for f in vpm.FIELDS}
        rows[days[i]] = vpm.components(ref, a)
    return pd.DataFrame(rows, index=["vpm1", "vpm2"]).T


def write_record(rec: xr.Dataset | None, days: pd.DatetimeIndex, x: dict[str, np.ndarray], obs: pd.DataFrame):
    """The band means of `days` (the record's own, else the fallback's: the record then stands alone, as the GEPS job
    reads it) over the record's earlier days, the band means kept KEEP days; the observed index kept for every day."""
    new_t = pd.DatetimeIndex(days)
    old_t = pd.DatetimeIndex(rec.time.values) if rec is not None else pd.DatetimeIndex([])
    idx = pd.DataFrame({k: rec[k].values for k in ("vpm1", "vpm2")}, index=old_t) if rec is not None else None
    idx = obs if idx is None else obs.combine_first(idx.dropna())
    t = old_t.union(new_t).union(idx.index)
    bands = {f: np.full((t.size, vpm.LON.size), np.nan) for f in vpm.FIELDS}
    full = np.all([np.isfinite(x[f]).all(1) for f in vpm.FIELDS], 0)  # a day goes in with all three fields
    for f in vpm.FIELDS:
        if rec is not None:
            bands[f][t.get_indexer(old_t)] = rec[f].values
        bands[f][t.get_indexer(new_t[full])] = x[f][full]
        bands[f][t <= t[-1] - pd.Timedelta(days=KEEP)] = np.nan
    ds = xr.Dataset(
        {f: (("time", "lon"), bands[f].astype("float32")) for f in vpm.FIELDS}
        | {k: ("time", idx[k].reindex(t).values) for k in ("vpm1", "vpm2")},
        coords={"time": t, "lon": vpm.LON},
        attrs={
            "title": "VPM analysis record: 15S-15N band means at 00 UTC and the observed index",
            "source": "AIFS-ENS control 0 h (χ by walker_chi.chi_strip); before the record, the χ history and ERA5",
            "units": "chi200 1e6 m2 s-1, winds m s-1",
            "builder": "scripts/mjo/src/vpm_forecast.py",
        },
    )
    tmp = RECORD.with_suffix(".tmp.nc")
    ds.to_netcdf(tmp, encoding={f: {"zlib": True, "complevel": 5} for f in vpm.FIELDS})
    tmp.replace(RECORD)


# ---- the forecast ---------------------------------------------------------------------------- #
def maps(label: str, init: pd.Timestamp, valid, chi: np.ndarray, out: Path, extended=False, show=None) -> None:
    """The model's maps of the MJO (mjo_chi_map.model_maps) from its members' χ200 strips (lead, member, lat, lon):
    `extended` for the 35-day runs of daily means, `show` for other days than the model's usual ones; a failure leaves
    the previous maps and the index stands."""
    import mjo_chi_map

    usual, at00 = (mjo_chi_map.SHOW_EXT, False) if extended else (mjo_chi_map.SHOW_DAYS, True)
    show = show or usual
    try:
        mjo_chi_map.model_maps(label, init, valid, chi, out, show=show, at00=at00)
    except SystemExit as ex:
        print(f"::warning::{ex}", flush=True)


def track(ref, valid, b, init: pd.Timestamp, mean: dict, label: str) -> dict:
    """Band means (lead, member, field, lon) -> the model's track (rmm_export.track's layout)."""
    a = {f: vpm.anomaly(ref, f, valid, b[:, :, k].transpose(1, 0, 2)) - mean[f] for k, f in enumerate(vpm.FIELDS)}
    c = vpm.components(ref, a)  # (member, lead, 2)
    leads = ((valid - init) / pd.Timedelta(days=1)).to_numpy()
    return rmm_export.track(c[..., 0], c[..., 1], leads, valid, label, init.strftime("%Y-%m-%d %HZ"))


# ---- GEPS ------------------------------------------------------------------------------------ #
def geps_clim_band(refpack, tag: str, L: float, doys) -> list[xr.DataArray]:
    """The GEPS8 hindcast climatology of `tag` at lead L (days) on each common-year day of `doys`, as 2-D fields."""
    cv = refpack.clim(tag).squeeze(drop=True).sel(L=L, method="nearest")
    return [cv.interp(doy=float(d)).rename({"Y": "latitude", "X": "longitude"}) for d in doys]


def geps(cycle: str) -> int:
    """GEPS (Mon/Thu, days 1-35, 21 members) -> assets/geps/data/geps_vpm.json, in the frame of its RMM (mjo_geps.py):
    each member's field less the hindcast climatology at its lead (F - M(L), the model's drift out), plus the
    climatology at day 1 less the observed normal (M(0) - O, the model's mean bias kept, as the analyses carry it).
    χ is linear in the wind, so χ(F - M(L)) is solved from the members' wind anomalies. Day L is the UTC day base + L - 1;
    the window is the record's, the WINDOW days up to the cycle's date."""
    sys.path.insert(0, str(REPO / "scripts" / "geps"))
    import mjo_geps
    import paths
    import refpack

    base = pd.Timestamp(cycle)
    ref = vpm.load()
    bands, L = mjo_geps.member_bands(cycle, base, vpm.LON)
    valid = pd.DatetimeIndex([base + pd.Timedelta(days=int(x) - 1) for x in L])
    doy = refpack.noleap_doy(valid)
    init_doy = float(refpack.noleap_doy(base))
    a = {}
    for f in ("u850", "u200"):
        mc = mjo_geps._model_clim_band(f, vpm.LON, L, init_doy)  # M(L)
        m0 = np.stack(
            [
                vpm.to_grid(vpm.band(m.values, m.latitude.values), m.longitude.values)
                for m in geps_clim_band(refpack, f, 0.5, doy)
            ]
        )
        a[f] = bands[f] - mc[:, None] + (m0 - vpm.design(valid) @ ref.harmonics.sel(field=f).values)[:, None]

    wa = {p: xr.open_dataset(paths.LIVE / f"geps_members_{p}_{cycle}.nc")[f"{p}_anom"].load() for p in ("u200", "v200")}
    keep = [int(x) for x in L if x in wa["u200"].L.values]
    if len(keep) != len(L):
        raise SystemExit(f"vpm_forecast: GEPS member winds hold {len(keep)} of {len(L)} leads")
    nmem = wa["u200"].sizes["number"]
    strips = []  # (lead, member, lat, lon): χ(F - M(L)) + χ(M(0)), the maps' forecast
    for i, x in enumerate(L):
        strips.append([])
        for k in range(nmem):
            u, v = (wa[p].sel(L=x).isel(number=k) for p in ("u200", "v200"))
            c, clat, clon = wc.chi_strip(u, v)
            strips[i].append(c[:, :-1].astype("float32") / 1e6)
    strips = np.array(strips)
    for i, (mu, mv) in enumerate(
        zip(geps_clim_band(refpack, "u200", 0.5, doy), geps_clim_band(refpack, "v200", 0.5, doy), strict=True)
    ):
        c, clat, clon = wc.chi_strip(mu, mv)
        strips[i] += c[:, :-1].astype("float32") / 1e6
    clon = clon[:-1]
    a["chi200"] = (
        vpm.to_grid(vpm.band(strips, clat), clon)
        - (vpm.design(valid) @ ref.harmonics.sel(field="chi200").values)[:, None]
    )

    rec = read_record()
    if rec is None:
        raise SystemExit("vpm_forecast: no analysis record (vpm_analysis.nc); the previous GEPS file stays")
    days = pd.date_range(base - pd.Timedelta(days=vpm.WINDOW + 10), base)
    x = series(rec, days, REPO / "assets/sst/anim/walker" / wc.HIST_NAME)
    mean = window_mean(ref, days, x, len(days) - 1)
    if mean is None:
        raise SystemExit("vpm_forecast: fewer than MIN_WINDOW analysis days before the GEPS cycle")
    c = vpm.components(ref, {f: a[f] - mean[f] for f in vpm.FIELDS})  # (lead, member, 2)
    t = rmm_export.track(c[..., 0].T, c[..., 1].T, L, valid, "GEPS", f"{base:%Y-%m-%d} 00Z", note=INDEX_NOTE)
    out = paths.SITE_ASSETS / "data" / "geps_vpm.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(t, separators=(",", ":")))
    print(
        f"  vpm_forecast: GEPS {cycle}, {nmem} members, day 1 amplitude {np.hypot(t['r1'][0], t['r2'][0]):.2f}, "
        f"day {int(L[-1])} {np.hypot(t['r1'][-1], t['r2'][-1]):.2f}",
        flush=True,
    )
    maps("GEPS", base, valid, strips, paths.SITE_ASSETS / "mjo_chi_map.webp", extended=True)
    return 0


# ---- GEFS ------------------------------------------------------------------------------------ #
def gefs(npz: Path, date: str, cache: Path, site: Path = REPO) -> int:
    """GEFS (daily 00Z, days 1-35, 31 members) -> assets/gefs/data/gefs_vpm.json and its maps, in GEPS's frame: each
    member less the GEFSv12 reforecast climatology (gefs_live.clim2_fields) at its lead on the run's day of year (M(L),
    the drift out), plus the climatology at day 1 on the valid day less the observed normal (M(1) - O). The members'
    daily χ200 on the χ history's strip and band-mean winds come from the fetch (gefs_live.mjo_fields); χ is linear in
    the wind, so χ(M) is solved from the climatology's winds. Day L is the UTC day base + L - 1, as for its RMM."""
    sys.path.insert(0, str(REPO / "scripts" / "gefs"))
    import gefs_live
    import gefs_reforecast as R

    base = pd.Timestamp(date)
    z = np.load(npz)
    if "chi200" not in z.files:
        raise SystemExit(f"vpm_forecast: {npz.name} holds no χ200 (see the fetch log); no GEFS VPM")
    chi = z["chi200"].astype(float).transpose(1, 0, 2, 3)  # (lead, member, lat, lon), 1e6 m2 s-1
    wind = z["vwind"].astype(float).transpose(2, 0, 1, 3)  # (lead, member, [u850, u200], lon)
    L = np.arange(1, chi.shape[0] + 1)
    valid = pd.DatetimeIndex([base + pd.Timedelta(days=int(x) - 1) for x in L])
    tags = ("u850", "u200", "v200")
    ml = gefs_live.clim2_fields(base.date(), tags, cache)  # M(L): (lead, lat, lon)

    def chi_of(f, i):
        return vpm.chi200(f["u200"][i], f["v200"][i], R.LAT, R.LON)

    def wband(f, i):
        return np.stack([vpm.to_grid(vpm.band(f[t][i], R.LAT), R.LON) for t in ("u850", "u200")])

    shift_chi, shift_w = [], []
    for i, d in enumerate(valid):
        m1 = gefs_live.clim2_fields(d.date(), tags, cache, lead=0)  # M(1) on the valid day: (1, lat, lon)
        c1, clat, clon = chi_of(m1, 0)
        shift_chi.append(c1 - chi_of(ml, i)[0])
        shift_w.append(wband(m1, 0) - wband(ml, i))
    if chi.shape[2:] != c1.shape:
        raise SystemExit(f"vpm_forecast: GEFS χ {chi.shape[2:]} is not on walker_chi's strip {c1.shape}")
    strips = (chi + np.array(shift_chi)[:, None]).astype("float32")
    wind = wind + np.array(shift_w)[:, None]

    ref = vpm.load()
    a = {"chi200": vpm.to_grid(vpm.band(strips, clat), clon)}
    a["u850"], a["u200"] = wind[:, :, 0], wind[:, :, 1]
    a = {f: x - (vpm.design(valid) @ ref.harmonics.sel(field=f).values)[:, None] for f, x in a.items()}
    rec = read_record()
    if rec is None:
        raise SystemExit("vpm_forecast: no analysis record (vpm_analysis.nc); the previous GEFS file stays")
    days = pd.date_range(base - pd.Timedelta(days=vpm.WINDOW + 10), base)
    x = series(rec, days, REPO / "assets/sst/anim/walker" / wc.HIST_NAME)
    mean = window_mean(ref, days, x, len(days) - 1)
    if mean is None:
        raise SystemExit("vpm_forecast: fewer than MIN_WINDOW analysis days before the GEFS cycle")
    c = vpm.components(ref, {f: a[f] - mean[f] for f in vpm.FIELDS})  # (lead, member, 2)
    t = rmm_export.track(c[..., 0].T, c[..., 1].T, L, valid, "GEFS", f"{base:%Y-%m-%d} 00Z", note=INDEX_NOTE)
    out = site / "assets/gefs/data/gefs_vpm.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(t, separators=(",", ":")))
    print(
        f"  vpm_forecast: GEFS {date}, {chi.shape[1]} members, day 1 amplitude {np.hypot(t['r1'][0], t['r2'][0]):.2f}, "
        f"day {int(L[-1])} {np.hypot(t['r1'][-1], t['r2'][-1]):.2f}",
        flush=True,
    )
    maps("GEFS", base, valid, strips, site / "assets/gefs/mjo_chi_map.webp", extended=True)
    return 0


# ---- AIFS-SUBS ------------------------------------------------------------------------------- #
def aifssubs(date: str, work: Path, history: Path, site: Path = REPO) -> int:
    """AIFS-SUBS (daily 00Z, days 1-46, 101 members) -> assets/aifssubs/data/aifssubs_vpm.json, its maps and its
    time-longitude chart. Its fields are 00 UTC states as the ECMWF runs' are, less the drift measured in its own hindcast
    (scripts/aifssubs/chi_drift.py) where that covers the start date. `work` holds the run's aifssubs_chi_<date>.npz and
    aifssubs2_<date>.npz (release aifs-subs-run) and aifssubs_chi_drift.npz (release aifs-subs-ref-v1)."""
    sys.path.insert(0, str(REPO / "scripts" / "aifssubs"))
    import hindcast
    import mjo_chi
    import mjo_chi_map

    init = pd.Timestamp(date)
    z, table = np.load(work / f"aifssubs_chi_{date}.npz"), np.load(work / "aifssubs_chi_drift.npz")
    chi = (z["q"] / float(z["scale"])).transpose(1, 0, 2, 3).astype("float32")  # (lead, member, lat, lon)
    band = np.load(work / f"aifssubs2_{date}.npz")["band"].astype(float)  # (member, [olr, u200, u850], lead, lon)
    wind = vpm.to_grid(band[:, [2, 1]], np.arange(0, 360, 1.5)).transpose(
        2, 0, 1, 3
    )  # (lead, member, [u850, u200], lon)
    label = "AIFS-SUBS"
    drift = {k: hindcast.drift_at(init, table, k) for k in ("chi", "wind")}
    if drift["chi"] is None:
        label += " (drift not removed)"
        print("  vpm_forecast: the AIFS-SUBS hindcast does not cover this start date: its drift stays in", flush=True)
    else:
        chi -= mjo_chi_map.from_coef(drift["chi"], chi.shape[-1])[:, None].astype("float32")
        wind -= drift["wind"][:, None]
    leads = np.arange(1, chi.shape[0] + 1)
    valid = pd.DatetimeIndex(init + pd.to_timedelta(leads, "D"))

    rec, hist = read_record(), wc.load_history(history)
    if rec is None or hist is None:
        raise SystemExit("vpm_forecast: no analysis record or no χ history; the previous AIFS-SUBS files stay")
    hist = hist.isel(longitude=slice(0, chi.shape[-1]))
    lat, lon = hist.latitude.values, hist.longitude.values
    if chi.shape[2:] != (lat.size, lon.size):
        raise SystemExit(
            f"vpm_forecast: AIFS-SUBS χ {chi.shape[2:]} is not on the history's strip {lat.size, lon.size}"
        )
    ref = vpm.load()
    days = pd.date_range(init - pd.Timedelta(days=vpm.WINDOW + 10), init)
    mean = window_mean(ref, days, series(rec, days, history), len(days) - 1)
    if mean is None:
        raise SystemExit("vpm_forecast: fewer than MIN_WINDOW analysis days before the AIFS-SUBS run")
    b = np.concatenate([vpm.to_grid(vpm.band(chi, lat), lon)[:, :, None], wind], 2)
    t = track(ref, valid, b, init, mean, "AIFS-SUBS") | {"note": INDEX_NOTE}
    out = site / "assets/aifssubs"
    (out / "data").mkdir(parents=True, exist_ok=True)
    (out / "data" / "aifssubs_vpm.json").write_text(json.dumps(t, separators=(",", ":")))
    print(
        f"  vpm_forecast: AIFS-SUBS {date}, {chi.shape[1]} members, day 1 amplitude {np.hypot(t['r1'][0], t['r2'][0]):.2f}, "
        f"day {leads[-1]} {np.hypot(t['r1'][-1], t['r2'][-1]):.2f}",
        flush=True,
    )
    maps(label, init, valid, chi, out / "aifssubs_mjo_chi_map.webp", show=mjo_chi_map.SHOW_SUBS)

    try:
        d, day, _, doff = mjo_chi.observed(hist, init)
    except LookupError as ex:
        raise SystemExit(f"vpm_forecast: {ex}; the previous AIFS-SUBS chart stays") from None
    sst = mjo_chi.nino34(mjo_chi_map.ENSO, xr.open_dataset(vpm.REF / "walker_basins_clim.nc"))
    fc = mjo_chi.band_mean(chi * 1e6, lat) - doff
    clim = xr.open_dataset(mjo_chi.K.CLIM)
    mjo_chi.chart(label, init, d, day, valid, fc, sst, clim, lat, lon, out / "aifssubs_mjo_chi_hov.webp")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", help="run date, YYYYMMDD")
    ap.add_argument("--time", default="00")
    ap.add_argument("--history", default=str(REPO / "assets/sst/anim/walker" / wc.HIST_NAME))
    ap.add_argument("--out", default=str(REPO / "assets/mjo/vpm_models.json"))
    ap.add_argument("--no-ifs", action="store_true", help="the AIFS-ENS only")
    ap.add_argument("--map-ifs", default=str(REPO / "assets/mjo/chi_map_ifs.webp"), help="the IFS-ENS maps")
    ap.add_argument("--geps", metavar="CYCLE", help="the GEPS cycle (YYYYMMDD) instead of the ECMWF run")
    ap.add_argument("--gefs", metavar="NPZ", help="the GEFS run's members (gefs_live.py --stage fetch) instead")
    ap.add_argument("--aifssubs", metavar="DIR", help="the directory of an AIFS-SUBS run's files instead")
    ap.add_argument("--cache", help="with --gefs: the reforecast climatology's cache (gefs_live.py's)")
    a = ap.parse_args()
    if a.geps:
        return geps(a.geps)
    if a.aifssubs:
        return aifssubs(a.date, Path(a.aifssubs), Path(a.history))
    if a.gefs:
        return gefs(Path(a.gefs), a.date, Path(a.cache))
    init = pd.Timestamp(f"{a.date[:4]}-{a.date[4:6]}-{a.date[6:]}T{int(a.time):02d}:00")
    ref = vpm.load()
    rec = read_record()
    day0 = init.normalize()

    valid, b, _ = run_bands("aifs-ens", a.date, a.time, init)  # its maps come from mjo_chi.py
    today = b[0, 0] if init.hour == 0 else None  # the control's analysis
    days = pd.date_range(day0 - pd.Timedelta(days=vpm.WINDOW + OBS_DAYS + 10), day0)
    x = series(rec, days, Path(a.history))
    if today is not None:
        for k, f in enumerate(vpm.FIELDS):
            x[f][-1] = today[k]
    end = len(days) - 1 if today is not None else len(days) - 2
    mean = window_mean(ref, days, x, end)
    if mean is None:
        raise SystemExit("vpm_forecast: fewer than MIN_WINDOW analysis days in the window; the previous file stays")
    write_record(rec, days, x, observed(ref, days, x))

    models = {"aifs": track(ref, valid, b, init, mean, "AIFS-ENS")}
    if not a.no_ifs:
        try:
            iv, ib, ichi = run_bands("ifs", a.date, a.time, init)
            models["ifs"] = track(ref, iv, ib, init, mean, "IFS-ENS")
        except Exception as e:  # noqa: BLE001
            ichi = None
            print(f"::warning::vpm_forecast: IFS-ENS not available ({repr(e)[:100]})")

    rec = read_record()
    o = rec[["vpm1", "vpm2"]].to_dataframe().dropna().iloc[-OBS_DAYS:]
    n34 = enso_rmm.n34_smoothed()
    dn = enso_rmm.delta_n34(n34, init, days[end]) if n34 is not None else float("nan")
    c = ref.enso_c.values
    obs_t = pd.DatetimeIndex(o.index)
    out = {
        "updated": datetime.now(UTC).strftime("%Y-%m-%d %H:%MZ"),
        "init": init.strftime("%Y-%m-%d %HZ"),
        "index": INDEX_NOTE,
        "dn34": round(float(dn), 3) if np.isfinite(dn) else None,
        "c": rmm_export._r(c, 4) if np.any(c) else None,
        "ddmi": None,
        "d": None,
        "obs": {
            "t": [d.strftime("%Y-%m-%dT00") for d in obs_t],
            "r1": rmm_export._r(o.vpm1.values),
            "r2": rmm_export._r(o.vpm2.values),
            "dn": rmm_export._r(
                [enso_rmm.delta_n34(n34, d, d - pd.Timedelta(days=1)) if n34 is not None else np.nan for d in obs_t]
            ),
        },
        "models": models,
    }
    Path(a.out).write_text(json.dumps(out, separators=(",", ":")))
    if not a.no_ifs and ichi is not None:
        maps("IFS-ENS", init, iv, ichi, Path(a.map_ifs))
    last = o.iloc[-1] if len(o) else None
    print(
        f"  vpm_forecast: {len(o)} observed days"
        + (f", {obs_t[-1]:%Y-%m-%d} amplitude {np.hypot(last.vpm1, last.vpm2):.2f}" if last is not None else "")
        + "; "
        + "; ".join(
            f"{m['label']} {m['n']} members, day {m['lead'][-1]:.0f} amplitude {np.hypot(m['r1'][-1], m['r2'][-1]):.2f}"
            for m in models.values()
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
