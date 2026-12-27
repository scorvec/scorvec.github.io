"""
Maps of the MJO's band in 200 hPa velocity potential: the time-longitude chart's filter (mjo_chi.py) run at every
latitude of the χ history's tropical strip instead of on the 15°S-15°N mean, so the chart's slopes become places.

  record     the χ history's AIFS-ENS 0-h analyses, each day the mean of its 00 and 12 UTC fields (mjo_chi.observed)
  forecast   the control and the 50 perturbed members at each 00 UTC valid time to day 15 (mjo_chi.member_forecast),
             with the run day's 00-minus-12 UTC offset; NOT corrected for the model's drift. The drift at each
             latitude (the mean error of the runs of the last DRIFT_WINDOW days, a quadratic in lead time through zero,
             zonal wavenumbers ≤ DRIFT_KMAX) is not stable from one set of runs to the next: two halves of eleven
             51-member runs (27 Oct-24 Nov 2026) agree at r 0.54 at day 5 and 0.21 at day 15, and differ by more than
             the drift itself, so subtracting it adds about as much error as it removes. Each run's ensemble mean is
             archived in those wavenumbers (MAP_DRIFT_NAME, beside the χ history; a seed of 51-member runs from
             build_mjo_chi_drift.py --map covers its first weeks) and the halves' agreement is logged, so the
             correction can be taken up once it holds
  El Niño    removed as on the chart, by latitude: the ERA5 normal and trend, the walker_chi_clim.nc regression on
             Niño-3.4 and on Niño-3.4 three months earlier, then the record's own mean at each point

What remains is filtered member by member in wavenumber and frequency (eastward wavenumbers 1-5, periods of 30-96 days),
one latitude row at a time; the member mean is drawn where the members agree on its sign (mjo_chi.agreed: two-sided
sign test, false discovery rate over the cells of the forecast days, and separately over the last analysis days the
forecast still shapes).

The other ensembles go through the same record, filter and test (model_maps), from vpm_forecast.py, which solves their
members' χ for the VPM index anyway:
  IFS-ENS    the 50 perturbed members at 00 UTC to day 15, not corrected for drift, as AIFS-ENS
  AIFS-SUBS  the 101 members at 00 UTC to day 46, less the drift measured in its own hindcast
  GEPS/GEFS  daily means to day 35 (21 and 31 members), each less its hindcast (GEPS) or reforecast (GEFS) climatology
             at its lead and the run's day of year, plus that climatology at day 1 on the valid day: the drift of a
             20-year hindcast, which is stable where a few weeks of runs are not

Output: assets/mjo/chi_map.webp (called from mjo_chi.py after the chart, on the members it loaded),
assets/mjo/chi_map_ifs.webp, assets/geps/mjo_chi_map.webp, assets/gefs/mjo_chi_map.webp,
assets/aifssubs/aifssubs_mjo_chi_map.webp.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

import kelvin_tracker as K  # first: it puts scripts/lib on the path and selects the Agg backend
import mjo_chi as M
import walker_chi as wc

import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from matplotlib.colors import BoundaryNorm

import house

MAP_DRIFT_NAME = "mjo_chi_drift_map.nc"
MAP_SEED = M.REF / "mjo_chi_drift_map_seed.nc"
COEF = np.arange(2 * (M.DRIFT_KMAX + 1))  # the archive's zonal wavenumbers 0..DRIFT_KMAX, real parts then imaginary
SHOW_DAYS = (0, 3, 6, 9, 12, 15)  # forecast days drawn; 0 is the last analysis
SHOW_EXT = (0, 6, 12, 18, 24, 30)  # the same for the 35-day GEPS and GEFS
SHOW_SUBS = (*SHOW_EXT, 36, 42)  # and for the 46-day AIFS-SUBS
EDGE = 20  # degrees of latitude drawn either side of the equator
BASINS = (
    (22, "Africa"),
    (75, "Indian Ocean"),
    (120, "Maritime Continent"),
    (175, "W Pacific"),
    (235, "E Pacific"),
    (300, "Americas"),
    (338, "Atlantic"),
)
HISTORY = M.REPO / "assets/sst/anim/walker" / wc.HIST_NAME
ENSO = M.REPO / "assets/sst/data/enso_daily.json"
LAT_ROWS = 8  # latitude rows filtered at once (memory: all the members of the whole record)
SHADE = [-6, -4, -3, -2, -1, -0.5, 0.5, 1, 2, 3, 4, 6]  # 10⁶ m² s⁻¹


def to_coef(x: np.ndarray) -> np.ndarray:
    """x (..., lon) -> its zonal wavenumbers 0..DRIFT_KMAX (..., COEF.size), real parts then imaginary."""
    f = np.fft.rfft(x, axis=-1)[..., : M.DRIFT_KMAX + 1]
    return np.concatenate([f.real, f.imag], -1).astype("float32")


def from_coef(c: np.ndarray, nlon: int) -> np.ndarray:
    """to_coef's inverse: (..., COEF.size) -> (..., nlon), wavenumbers above DRIFT_KMAX zero."""
    k = M.DRIFT_KMAX + 1
    f = np.zeros((*c.shape[:-1], nlon // 2 + 1), complex)
    f[..., :k] = c[..., :k] + 1j * c[..., k:]
    return np.fft.irfft(f, nlon, axis=-1)


def drift_entry(init: pd.Timestamp, hours: np.ndarray, mean: np.ndarray, lat: np.ndarray, members: int) -> xr.Dataset:
    """One run's archive entry: its χ200 (lead, lat, lon) in 10⁶ m² s⁻¹ as wavenumbers on mjo_chi.LEADS, NaN at the
    leads the run does not hold, and the number of members behind it."""
    full = np.full((1, M.LEADS.size, lat.size, COEF.size), np.nan, "float32")
    full[0, np.searchsorted(M.LEADS, hours)] = to_coef(mean)
    return xr.Dataset(
        {
            "fc": (("init", "lead", "latitude", "coef"), full),
            "members": (("init",), np.array([members], "int16")),
        },
        coords={"init": [init], "lead": M.LEADS, "latitude": lat, "coef": COEF},
        attrs={
            "units": "1e6 m2 s-1",
            "note": f"AIFS-ENS 200 hPa velocity potential by lead hour, zonal wavenumbers 0-{M.DRIFT_KMAX} "
            "(numpy rfft of the longitudes: real parts, then imaginary)",
        },
    )


def filtered(x: np.ndarray) -> np.ndarray:
    """x (time, member, lat, lon) -> its MJO band, a few latitude rows at a time."""
    out = np.empty(x.shape, "float32")
    for j in range(0, x.shape[2], LAT_ROWS):
        out[:, :, j : j + LAT_ROWS] = K.wave_filter(x[:, :, j : j + LAT_ROWS], M.mjo_mask, M.PAD, M.RAMP)
    return out


def stability(arc: xr.Dataset, a00c: xr.DataArray, init, hours: np.ndarray, nlon: int) -> None:
    """Log line: the drift fitted on the earlier and on the later half of the window's runs, their correlation and
    the drift's size at days 5, 10 and 15. Each half needs DRIFT_MIN / 2 runs verified to day 14."""
    t = pd.DatetimeIndex(arc.init.values)
    use = arc.init.values[(t >= init - pd.Timedelta(days=M.DRIFT_WINDOW)) & (t < init)]
    halves = [arc.sel(init=h) for h in np.array_split(use, 2)]
    fits = [M.drift_fit(h, a00c, init, hours, smooth=False, need=M.DRIFT_MIN // 2) for h in halves]
    if any(f[0] is None for f in fits):
        print(f"  mjo_chi_map: drift stability: {[f[2] for f in fits]} runs to day 14 in the two halves", flush=True)
        return
    a, b = (from_coef(f[0], nlon) for f in fits)
    out = []
    for d in (5, 10, 15):
        i = int(np.argmin(np.abs(hours - 24 * d)))
        r = np.corrcoef(a[i].ravel(), b[i].ravel())[0, 1]
        out.append(f"day {d} r {r:.2f}, rms {np.sqrt(((a[i] + b[i]) ** 2 / 4).mean()):.2f}")
    print(f"  mjo_chi_map: drift, earlier against later half of the runs: {'; '.join(out)}", flush=True)


def run(init, hours, fc, hist, sst, clim, drift_path: Path, out: Path) -> None:
    """fc: the AIFS-ENS run's members (lead, member, lat, lon) in m² s⁻¹ on the χ history's strip (hist, the 360° column
    dropped). Writes `out`; raises SystemExit when the record cannot carry it."""
    lat, lon = hist.latitude.values, hist.longitude.values
    nmem = fc.shape[1]
    arc = M.update_drift(drift_path, drift_entry(init, hours, fc.mean(1) / 1e6, lat, nmem), seed=MAP_SEED)
    try:
        days, day, a00, doff = M.observed(hist, init, reduce=lambda x, _lat: x / 1e6)
    except LookupError as ex:
        raise SystemExit(f"mjo_chi_map: {ex}; the previous maps stay") from None
    a00c = xr.DataArray(to_coef(a00.values), dims=("time", "latitude", "coef"), coords={"time": a00.time.values})
    stability(arc, a00c, init, hours, lon.size)
    fdays = pd.DatetimeIndex(init + pd.to_timedelta(hours, "h"))
    draw("AIFS-ENS", init, days, day, fdays, fc / 1e6 - doff, sst, clim, lat, lon, SHOW_DAYS, out)


def model_maps(label: str, init: pd.Timestamp, fdays, fc: np.ndarray, out: Path, show=SHOW_DAYS, at00=True) -> None:
    """Another model's maps on the same record: fc (lead, member, lat, lon) in 10⁶ m² s⁻¹ on the χ history's strip at
    the valid days `fdays`. at00: the fields are 00 UTC fields (the record's 00-minus-day offset comes off, as for
    AIFS-ENS); else daily means. The record runs to the run's day, or to the day before the first forecast day where
    that comes first (the extended models' day 1 is their run's day)."""
    hist = wc.load_history(HISTORY)
    if hist is None:
        raise SystemExit("mjo_chi_map: no χ history; the previous maps stay")
    if np.isclose(float(hist.longitude[-1] - hist.longitude[0]), 360.0):
        hist = hist.isel(longitude=slice(0, -1))
    lat, lon = hist.latitude.values, hist.longitude.values
    if fc.shape[2:] != (lat.size, lon.size):
        raise SystemExit(f"mjo_chi_map: {label}'s χ {fc.shape[2:]} is not on the history's strip {lat.size, lon.size}")
    fdays = pd.DatetimeIndex(fdays)
    keep = fdays > init.normalize() if at00 else np.ones(fdays.size, bool)
    fdays, fc = fdays[keep], fc[keep]
    try:
        days, day, _a00, doff = M.observed(
            hist, min(init, fdays[0] - pd.Timedelta(hours=12)), reduce=lambda x, _lat: x / 1e6
        )
    except LookupError as ex:
        raise SystemExit(f"mjo_chi_map: {ex}; the previous {label} maps stay") from None
    sst = M.nino34(ENSO, xr.open_dataset(M.REF / "walker_basins_clim.nc"))
    if sst.index[-1] < init.normalize() - pd.Timedelta(days=M.SST_STALE):
        raise SystemExit(f"mjo_chi_map: the SST record ends {sst.index[-1]:%Y-%m-%d}; the previous {label} maps stay")
    clim = xr.open_dataset(K.CLIM)
    draw(label, init, days, day, fdays, fc - doff if at00 else fc, sst, clim, lat, lon, show, out)


def draw(label, init, days, day, fdays, fc, sst, clim, lat, lon, show, out: Path) -> None:
    """The record's days (day: (time, lat, lon)) and the forecast (fc: (lead, member, lat, lon), the 00 UTC offset
    already off), both in 10⁶ m² s⁻¹, less the normal and the El Niño part, filtered, sign-tested and drawn."""
    nmem = fc.shape[1]
    coefs = [clim.coef.sel(pred=p).values[..., : lon.size] / 1e6 for p in ("n34", "n34_lag3")]
    r_obs = day - K.chi_normal(days, clim, lat, lon) / 1e6 - M.enso_part(days, sst, coefs)[0]
    r_fc = fc - (K.chi_normal(fdays, clim, lat, lon) / 1e6 + M.enso_part(fdays, sst, coefs)[0])[:, None]
    left = r_obs.mean(0)
    x = np.concatenate([np.repeat((r_obs - left)[:, None], nmem, 1), r_fc - left], 0).astype("float32")
    alld, n_an = days.append(fdays), len(days)
    if days[-1] < fdays[0] - pd.Timedelta(days=1):  # the run day's analysis is missing: halfway between its neighbours
        x = np.insert(x, n_an, (x[n_an - 1] + x[n_an]) / 2, 0)
        alld = alld.insert(n_an, days[-1] + pd.Timedelta(days=1))
    del r_fc
    mjo = filtered(x)
    del x

    nt, cells = len(alld), lat.size * lon.size
    ok = np.ones((nt, lat.size, lon.size), bool)
    t0 = max(0, n_an - M.TEST_BACK)
    for a, b in ((n_an, nt), (t0, n_an)):
        if b > a:
            ok[a:b] = M.agreed(mjo[a:b].reshape(b - a, nmem, cells)).reshape(b - a, lat.size, lon.size)
    mean = np.ma.masked_where(~ok, mjo.mean(1))
    print(
        f"  mjo_chi_map: {label}, {n_an} analysis days, {nmem} members; cells drawn on the forecast days "
        f"{100 * ok[n_an:].mean():.0f} %",
        flush=True,
    )
    render(label, alld, n_an, lat, lon, mean, init, nmem, show, out)


def render(label, days, n_an, lat, lon, mean, init, nmem, show, out: Path) -> None:
    """One map under another on the time-longitude chart's axis, 0° to 0°, so that the MJO's eastward progress reads
    down the page: the day in the margin, the basins over the first map, the longitudes under the last."""
    from matplotlib.patches import Patch

    rows = [n_an - 1 + d for d in show if n_an - 1 + d < len(days)]
    fw, left, right = 12.0, 1.45, 0.2
    pw = fw - left - right
    ph, gap, top, bottom = pw * 2 * EDGE / 360, 0.1, 1.25, 1.12
    fh = top + len(rows) * (ph + gap) + bottom
    fig = plt.figure(figsize=(fw, fh))
    norm = BoundaryNorm(SHADE, K.VP_CMAP.N, extend="both")
    lon_p = np.r_[lon, lon[0] + 360]
    for i, k in enumerate(rows):
        y = fh - top - (i + 1) * (ph + gap) + gap
        ax = fig.add_axes([left / fw, y / fh, pw / fw, ph / fh], projection=ccrs.PlateCarree(central_longitude=180))
        z = np.ma.concatenate([mean[k], mean[k][:, :1]], -1)
        ax.add_feature(cfeature.LAND.with_scale("110m"), facecolor="#efede8", edgecolor="none", zorder=0)
        ax.contourf(lon_p, lat, z, levels=SHADE, cmap=K.VP_CMAP, norm=norm, extend="both", transform=ccrs.PlateCarree())
        house.coasts(ax)
        ax.set_extent([0, 359.99, -EDGE, EDGE], ccrs.PlateCarree())
        ax.plot([0, 359.99], [0, 0], color=house.MUTED, lw=0.5, ls=(0, (4, 4)), transform=ccrs.PlateCarree())
        ax.spines["geo"].set(edgecolor=house.RULE, linewidth=0.8)
        d = k - (n_an - 1)
        mid = y + ph / 2
        fig.text(
            0.12 / fw, (mid + 0.02) / fh, f"Day {d}" if d else "Analysis", fontsize=12, fontweight="bold", va="bottom"
        )
        fig.text(0.12 / fw, (mid - 0.03) / fh, f"{days[k]:%a %-d %b}", fontsize=10.5, color=house.MUTED, va="top")
        if i == 0:
            for at, name in BASINS:
                ax.text(at - 180, EDGE + 2, name, ha="center", va="bottom", fontsize=10.5, color=house.MUTED)
    at = np.arange(0, 360, 30)
    ax.set_xticks(at, crs=ccrs.PlateCarree())
    ax.set_xticklabels([f"{x}°E" if 0 < x < 180 else f"{360 - x}°W" if x > 180 else f"{x}°" for x in at], fontsize=10.5)
    ax.tick_params(length=3)

    fig.text(
        0.12 / fw,
        1 - 0.14 / fh,
        f"MJO in the 200 hPa velocity potential · {label}, run of {init:%-d %b %Y %H} UTC",
        fontsize=15,
        fontweight="bold",
        va="top",
    )
    fig.legend(
        handles=[
            Patch(fc=K.VP_CMAP(0.12), label="rising air (rain)"),
            Patch(fc=K.VP_CMAP(0.88), label="sinking air (dry)"),
            Patch(fc="white", ec=house.RULE, label=f"the {nmem} members do not agree"),
        ],
        loc="upper left",
        bbox_to_anchor=(0.02 / fw, 1 - 0.46 / fh),
        ncol=3,
        fontsize=11,
        frameon=False,
        handlelength=1.8,
        columnspacing=1.8,
    )
    cax = fig.add_axes([(left + 0.2 * pw) / fw, 0.6 / fh, 0.6 * pw / fw, 0.15 / fh])
    cb = fig.colorbar(plt.cm.ScalarMappable(norm, K.VP_CMAP), cax=cax, orientation="horizontal", ticks=SHADE)
    cb.set_label("El Niño's pattern removed, 10⁶ m² s⁻¹", fontsize=10.5)
    cb.ax.tick_params(labelsize=10)
    house.clear(fig, 110)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=110, facecolor="white", pil_kwargs={"quality": 88, "method": 6})
    plt.close(fig)
    print(f"  mjo_chi_map: wrote {out}", flush=True)
