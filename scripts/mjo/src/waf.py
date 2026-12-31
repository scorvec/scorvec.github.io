#!/usr/bin/env python3
"""How much of the northern wave pattern is El Niño, and where the rest is heading: three stills of the 250 hPa flow.

ψ′ is the 250 hPa streamfunction less its ERA5 1991-2020 normal for the day (build_waf_clim.py), so a standing wave
stays in it, and less its own mean around each latitude (waves()): the flux is not indifferent to a constant added to
ψ′, and a shift of the whole hemisphere, real or the model's drift, is no wave. The past is the AIFS-ENS 0-h control of each cycle (waf_basic.py), the forecast every member of the newest
AIFS-ENS run (50 perturbed and the control), a field a day.

  wave_share.webp    the pattern El Niño brings at its present strength (wave_nino.nc, build_wave_nino.py), the last
                     30 days' mean, the difference, and the same three by region
  wave_next.webp     the last 5 days and days 1-5, 6-10 and 11-15: ψ′ with the Takaya-Nakamura (2001) wave-activity
                     flux, hatched and without arrows where the members' signs do not agree (sign test, BH-FDR)
  wave_heat.webp     the same windows beside the wave train that has followed tropical outflow like that of the ten days
                     before each (wave_heat.nc, build_wave_heat.py), with that outflow drawn along the equator
  wave_swi.webp      the normal stationary wave beside the last 5 days and days 1-5 and 6-10, and the stationary wave
                     index of zonal waves 1 to 3 (swi(); wave_swi.nc, build_wave_swi.py), analyses and every member
  wave_regions.webp  day by day, the match with El Niño's pattern and ψ′ in each region, past and forecast

El Niño's pattern is drawn only in the months it holds up in years left out of the fit (heldout_t >= T_MIN), and in a
region only where that region's own regression is significant.

The flux is quadratic in ψ′, so it is made per member from the 5-day mean ψ′ (the theory is for quasi-stationary
waves) and then averaged; W and its mask come from quantmet.waf.tn01_flux, about the climatological wind.

    python src/waf.py --date 20260718 --time 00 --history assets/sst/anim/waf --out-dir assets/sst
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import xarray as xr

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.path import Path as Path2D

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "lib"))
import house

house.apply()
import cartopy.crs as ccrs
import pyshtools as pysh

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "ecmwf"))
import store as ecmwf
import waf_basic as wb
import walker_chi as wc
from doycal import noleap_doy  # common-year day of year (29 Feb = 59.5)
from quantmet.stats import benjamini_hochberg, sign_test
from quantmet.waf import tn01_flux
from wind200_vpot import _ddlon, _padded, _to_0360

A = 6.371e6
LMAX = 63  # ψ truncation (~2.8°): synoptic + planetary
LEVEL = 250
UMIN, LATMIN = 5.0, 20.0  # basic-state wind and latitude below which the flux is not drawn
FDR_Q = 0.10  # the sign tests' false discovery rate over each map
PAST = 30  # days of the standing wave
MIN_PAST = 20  # analyses it needs
SHOWN = 45  # past days on the regions figure
T_MIN = 2.5  # t of the held-out pattern correlations for El Niño's pattern to be drawn
REF = Path(__file__).resolve().parent.parent / "data" / "reference"
CLIM = REF / f"waf_clim_coeffs_{LEVEL}.nc"  # U, V, ψ harmonic clims on the DH2 grid
PATTERN = REF / "wave_nino.nc"
HEAT = REF / "wave_heat.nc"  # the wave train that follows the tropical outflow (build_wave_heat.py)
SWI = REF / "wave_swi.nc"  # the stationary wave index's mean and spread by calendar day (build_wave_swi.py)
SWI_WAVES = (1, 2, 3)
SWI_LAT = (20.0, 80.0)
HEAT_LAT = 15.0  # the source: the outflow this near the equator
NINO = Path(__file__).resolve().parents[3] / "assets" / "sst" / "data" / "nino_history.json"
SECTOR = (20.0, 80.0, 150.0, 300.0)  # south, north, west, east: where the match with El Niño's pattern is taken
REGIONS = {  # south, north, west, east
    "Gulf of Alaska": (45, 60, 190, 220),
    "Subtropical Pacific": (20, 28, 200, 240),
    "Western Canada": (48, 62, 232, 258),
    "Southeast US": (27, 38, 265, 285),
    "North Atlantic": (45, 60, 310, 340),
}
WINDOWS = ((1, 5), (6, 10), (11, 15))
LEVELS = np.arange(-24, 25, 3)
WHOLE_LEVELS = np.arange(-48, 49, 6)  # the whole wave, normal included
HEAT_LEVELS = np.arange(-12, 12.1, 1.5)
HEAT_MONTHS = (11, 12, 1, 2, 3)  # the months wave_heat.nc was tested in (enso_site.SEASONS shows the view then)
OUTFLOW = np.arange(-12, 12.1, 2)  # 1e-6 s-1
EL_NINO = "#2a7f62"  # El Niño's share, on every figure
UNIT = "250 hPa ridge (+) and trough (−), 10⁶ m² s⁻¹"


def streamfunction_psi(u2d: xr.DataArray, v2d: xr.DataArray, lmax: int = LMAX):
    """ψ (m² s⁻¹) on a regular DH2 grid from 2-D u, v: invert ∇²ψ = ζ in spherical
    harmonics on a pole-free Gauss–Legendre grid (mirror of velocity_potential)."""
    u2d = _padded(_to_0360(u2d))
    v2d = _padded(_to_0360(v2d))  # longitude wrap + pole rows
    glat, glon = pysh.expand.GLQGridCoord(lmax)
    ug = u2d.interp(latitude=glat, longitude=glon).values
    vg = v2d.interp(latitude=glat, longitude=glon).values
    latr = np.deg2rad(glat)
    cosp = np.cos(latr)[:, None]
    vort = (_ddlon(vg, glon) - np.gradient(ug * cosp, latr, axis=0)) / (A * cosp)  # periodic at the seam
    clm = pysh.SHGrid.from_array(vort, grid="GLQ").expand()
    l = np.arange(clm.lmax + 1, dtype=float)
    fac = np.zeros_like(l)
    fac[1:] = -(A**2) / (l[1:] * (l[1:] + 1))
    psi_clm = clm.copy()
    psi_clm.coeffs *= fac[None, :, None]
    g = psi_clm.expand(grid="DH2")
    return g.data, np.array(g.lats()), np.array(g.lons())


def _seam_filled(c: xr.Dataset) -> xr.Dataset:
    """waf_clim_coeffs*.nc built before 2026-10-12 hold NaN U, V coefficients in the two DH2 columns past the 1.5 deg
    ERA5 input's last longitude (358.6 and 360 E): build_waf_clim.py interpolated without a longitude wrap, so the
    basic state -- and with it the flux and its divergence -- had a NaN strip along the prime meridian. Fill them
    periodically: linear in longitude across the seam on the open circle (as the builder's own interpolation), the
    360 column then copying the 0 column it duplicates. A no-op for a clim rebuilt with the wrapped builder."""
    c = c.load()
    lon = c.longitude.values
    closed = np.isclose(lon[-1] - lon[0], 360.0)
    lc = lon[:-1] if closed else lon
    for v in ("U", "V"):
        a = c[v].values
        core = (a[..., :-1] if closed else a).copy()
        flat = core.reshape(-1, lc.size)
        for r in np.flatnonzero(np.isnan(flat).any(1) & np.isfinite(flat).any(1)):
            ok = np.isfinite(flat[r])
            flat[r, ~ok] = np.interp(lc[~ok], lc[ok], flat[r, ok], period=360.0)
        core = flat.reshape(core.shape)
        c[v] = (c[v].dims, np.concatenate([core, core[..., :1]], axis=-1) if closed else core)
    return c


def eval_clim(coefs: np.ndarray, doy: float) -> np.ndarray:
    """Harmonic climatology at common-year day `doy` (doycal.noleap_doy, as in build_waf_clim.py)."""
    w = 2 * np.pi * doy / 365.25
    b = np.array([1.0, np.cos(w), np.sin(w), np.cos(2 * w), np.sin(2 * w)])
    return np.tensordot(b, coefs, axes=(0, 0))


def waves(f: np.ndarray) -> np.ndarray:
    """f (..., lat, lon) on a closed circle (the last column repeats the first) less its mean around each latitude."""
    return f - f[..., :-1].mean(-1, keepdims=True)


def heat_source(chi: np.ndarray, lat: np.ndarray, lon: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The 200 hPa divergence (1e-6 s-1) within HEAT_LAT of the equator, in boxes of two rows and two columns, from χ
    (..., lat, lon; m2/s) on walker_chi.py's strip, whose last column repeats the first; with the boxes' lat, lon."""
    chi = np.asarray(chi, "float64")[..., : lon.size - 1]
    dy, dx = np.deg2rad(lat[1] - lat[0]), np.deg2rad(lon[1] - lon[0])
    cos = np.cos(np.deg2rad(lat))[:, None]
    half = np.cos(np.deg2rad((lat[1:] + lat[:-1]) / 2))[:, None]
    flow = half * np.diff(chi, axis=-2) / dy
    d = np.diff(flow, axis=-2) / dy / cos[1:-1]
    d = d + ((np.roll(chi, -1, -1) - 2 * chi + np.roll(chi, 1, -1)) / dx**2 / cos**2)[..., 1:-1, :]
    keep = np.abs(lat[1:-1]) <= HEAT_LAT
    keep[np.flatnonzero(keep)[len(np.flatnonzero(keep)) // 2 * 2 :]] = False  # whole pairs of rows
    d, la = d[..., keep, :] / A**2 * 1e6, lat[1:-1][keep]
    boxes = d.reshape(*d.shape[:-2], la.size // 2, 2, (lon.size - 1) // 2, 2).mean((-3, -1))
    return boxes, la.reshape(-1, 2).mean(1), lon[:-1].reshape(-1, 2).mean(1)


def box_mean(f: np.ndarray, lat: np.ndarray, lon: np.ndarray, box: tuple) -> np.ndarray:
    """Area mean of f (..., lat, lon) over (south, north, west, east)."""
    s, n, w, e = box
    i, j = (lat >= s) & (lat <= n), (lon >= w) & (lon <= e)
    c = np.cos(np.deg2rad(lat[i]))
    return (f[..., i, :][..., j].mean(-1) * c).sum(-1) / c.sum()


def swi(anomaly: np.ndarray, normal: np.ndarray, lat: np.ndarray) -> np.ndarray:
    """Stationary wave index (..., wave), not yet scaled: `anomaly` (..., lat, lon) projected on the normal stationary
    wave over SWI_LAT, one zonal wavenumber at a time, over the normal's own square (after Goss et al. 2016). 0 is the
    normal wave, 1 twice it, -1 none of it. Both are waves() on a closed circle."""
    j = (lat >= SWI_LAT[0]) & (lat <= SWI_LAT[1])
    c = np.cos(np.deg2rad(lat[j]))[:, None]
    a, n = (np.fft.rfft(f[..., j, :-1], axis=-1)[..., list(SWI_WAVES)] for f in (anomaly, normal))
    return (c * (a * n.conj()).real).sum(-2) / (c * np.abs(n) ** 2).sum(-2)


def match(f: np.ndarray, pattern: np.ndarray, lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    """Pattern correlation of f (..., lat, lon) with `pattern` over SECTOR."""
    s, n, w, e = SECTOR
    i, j = (lat >= s) & (lat <= n), (lon >= w) & (lon <= e)
    c = np.cos(np.deg2rad(lat[i]))[:, None] * np.ones(j.sum())
    a, b = f[..., i, :][..., j], pattern[i][:, j]
    a = a - (a * c).sum((-2, -1), keepdims=True) / c.sum()
    b = b - (b * c).sum() / c.sum()
    return (a * b * c).sum((-2, -1)) / np.sqrt((a * a * c).sum((-2, -1)) * (b * b * c).sum())


class ElNino:
    """El Niño's pattern on a date at the newest month's Niño-3.4: ψ′ and p on the grid, the regions' values."""

    def __init__(self, day: pd.Timestamp, lat: np.ndarray, lon: np.ndarray):
        h = json.loads(NINO.read_text())
        series = h["series"]["nino34"]["anom"]
        k = max(i for i, v in enumerate(series) if v is not None)
        self.nino, self.month = series[k], h["months"][k]
        ds = xr.open_dataset(PATTERN).load()
        # the two months whose middles bracket the day, weighted by how near each is
        mid = pd.Timestamp(day.year, day.month, 15)
        other = mid + pd.DateOffset(months=1 if day >= mid else -1)
        far = abs((day - mid).days) / abs((other - mid).days)
        w = {mid.month: 1 - far, other.month: far}
        t = dict(zip(ds.month.values.tolist(), ds.attrs["heldout_t"], strict=True))
        self.reliable = all(t[m] >= T_MIN for m, v in w.items() if v > 0.05)
        near = max(w, key=w.get)  # significance is the nearer month's own
        mean = lambda v: sum(ds[v].sel(month=m) * f for m, f in w.items())  # noqa: E731
        grid = {}
        for v, f in (("slope", mean("slope")), ("p", ds["p"].sel(month=near))):
            whole = xr.concat([f, f.isel(lon=0).assign_coords(lon=360.0)], dim="lon")
            grid[v] = whole.interp(lat=lat, lon=lon).values
        self.psi, self.p = grid["slope"] * self.nino, grid["p"]
        r, p = mean("region_slope"), ds["region_p"].sel(month=near)
        self.region = {
            k: float(r.sel(region=k)) * self.nino if self.reliable and float(p.sel(region=k)) < 0.05 else None
            for k in REGIONS
        }

    @property
    def label(self) -> str:
        return f"Niño-3.4 {self.nino:+.1f} °C in {pd.Timestamp(self.month + '-01'):%B}".replace("-3.4 -", "-3.4 −")


class Tropics:
    """The outflow anomaly along the equator, day by day: the analyses up to the run's start, then every member; and
    the wave train that has followed outflow like it."""

    def __init__(self, history: Path, cyc: ecmwf.Cycle, init: pd.Timestamp):
        self.ref = xr.open_dataset(HEAT).load()
        hist = wc.load_history(history)
        lat, lon = hist.latitude.values, hist.longitude.values
        now, ahead = members_chi(cyc, init, lat, lon)
        t = pd.DatetimeIndex(hist.time.values)
        first = init.normalize() - pd.Timedelta(days=self.ref.attrs["days"] + 5)
        keep = (t.hour == 0) & (t <= init) & (t > first)
        past = self.anomaly(hist.sel(level=200).values[keep], t[keep], lat, lon)
        days = pd.date_range(first + pd.Timedelta(days=1), init.normalize(), freq="D")
        da = xr.DataArray(past, coords={"time": t[keep]}, dims=("time", "lat", "lon"))
        if init.hour == 0:  # the run's own analysis: the job that adds it to the history runs beside this one
            da = da.sel(time=da.time != np.datetime64(init))
            own = self.anomaly(now[None], pd.DatetimeIndex([init]), lat, lon)
            da = xr.concat([da, da[:1].copy(data=own).assign_coords(time=[init])], "time")
        past = da.reindex(time=days).interpolate_na("time", limit=2).values
        if not np.isfinite(past).all():
            raise ValueError(f"{int(keep.sum())} of {len(days)} days of tropical outflow")
        fc = np.stack([self.anomaly(chi, pd.DatetimeIndex([d] * len(chi)), lat, lon) for d, chi in ahead.items()], 1)
        self.days = days.append(pd.DatetimeIndex(list(ahead)))
        self.field = np.concatenate([np.broadcast_to(past, (len(fc), *past.shape)), fc], 1)  # member, day, lat, lon

    def anomaly(self, chi, times, lat, lon) -> np.ndarray:
        d, slat, slon = heat_source(chi, lat, lon)
        assert np.allclose(slat, self.ref.slat) and np.allclose(slon, self.ref.slon), "the outflow's boxes moved"
        w = 2 * np.pi * (noleap_doy(times) - 0.5) / 365
        terms = np.stack([np.ones(len(w))] + [f(k * w) for k in (1, 2, 3) for f in (np.cos, np.sin)], 1)
        return d - np.tensordot(terms, self.ref.normal.values, (1, 0))

    def before(self, day: pd.Timestamp) -> np.ndarray:
        """Each member's mean outflow over the days before `day`."""
        k = (day - self.days[0]).days
        return self.field[:, k - self.ref.attrs["days"] : k].mean(1)

    def wave(self, source: np.ndarray) -> np.ndarray:
        """The pattern (member, lat, lon; 1e6 m2/s, on the reference's grid) that has followed `source`."""
        r = self.ref
        return np.tensordot(np.tensordot(source, r.axes.values, ((1, 2), (1, 2))), r.pattern.values, (1, 0))


def members_chi(cyc: ecmwf.Cycle, init: pd.Timestamp, lat, lon) -> tuple[np.ndarray, dict]:
    """χ200 on the strip: the run's analysis, and {day: every member at 00 UTC} to the last day the third window's
    source needs."""
    steps = [int((d - init) / pd.Timedelta(hours=1)) for d in pd.date_range(init.normalize(), periods=11)[1:]]
    pick = lambda da: da.sel(isobaricInhPa=200) if "isobaricInhPa" in da.dims else da  # noqa: E731
    out = {}
    w = {}
    for kind in ("pf", "cf"):
        for v, levels in (("u", ecmwf.LEVELS_RMM), ("v", (200,))):
            path = ecmwf.ensure(cyc, ecmwf.Spec("aifs-ens", kind, v, "pl", levels, rmm_days(cyc.time)))
            w[kind, v] = pick(xr.open_dataset(path, engine="cfgrib", backend_kwargs={"indexpath": ""})[v])
    start = {v: w["cf", v].sel(step=np.timedelta64(0, "h")).load() for v in "uv"}
    for h in steps:
        at = {k: f.sel(step=np.timedelta64(h, "h")).load() for k, f in w.items()}
        n = at["pf", "u"].sizes["number"]
        pairs = [(at["pf", "u"].isel(number=k), at["pf", "v"].isel(number=k)) for k in range(n)]
        chi = [wc.chi_strip(*uv) for uv in [*pairs, (at["cf", "u"], at["cf", "v"])]]
        assert np.allclose(chi[0][1], lat) and np.allclose(chi[0][2], lon), (
            "the members' χ is not on the history's grid"
        )
        out[init + pd.Timedelta(hours=h)] = np.stack([c[0] for c in chi])
    return wc.chi_strip(start["u"], start["v"])[0], out


def rmm_days(hour: str) -> tuple:
    import download_aifs

    return tuple(download_aifs.rmm_steps(hour))


def flux(psi: np.ndarray, day: pd.Timestamp, clim: xr.Dataset, lat: np.ndarray, lon: np.ndarray):
    """(wx, wy) of ψ′ (..., lat, lon; 1e6 m2/s) about the day's climatological wind."""
    doy = float(noleap_doy(day))
    u, v = eval_clim(clim["U"].values, doy), eval_clim(clim["V"].values, doy)
    r = tn01_flux(psi.astype("float64") * 1e6, u, v, lat, lon, p_hpa=LEVEL, umin=UMIN, lat_min=LATMIN)
    return r.wx, r.wy


def analyses(hist: xr.Dataset, init: pd.Timestamp, clim: xr.Dataset, lat, lon) -> tuple[pd.DatetimeIndex, np.ndarray]:
    """ψ′ (1e6 m2/s) of the 00 UTC analyses up to the run's start, one a day, gaps of a day or two filled in time."""
    t = pd.DatetimeIndex(hist.time.values)
    keep = np.flatnonzero((t.hour == 0) & (t <= init) & (t > init - pd.Timedelta(days=SHOWN + 5)))
    f = np.stack(
        [
            (wb.from3(hist.psi.values[i], lat, lon) - eval_clim(clim["psi"].values, float(noleap_doy(t[i])))) / 1e6
            for i in keep
        ]
    )
    da = xr.DataArray(f, coords={"time": t[keep]}, dims=("time", "lat", "lon"))
    full = pd.date_range(t[keep][0], init.normalize(), freq="D")
    da = da.reindex(time=full).interpolate_na("time", limit=2)
    return full, waves(da.values.astype("float32"))


def panel(fig, cell, lat, lon, psi, title, faded=None, arrows=None, boxes=False):
    """One map, 20-80 N from East Asia to the Atlantic; `faded` hatches the points it marks."""
    pc = ccrs.PlateCarree()
    proj = ccrs.PlateCarree(central_longitude=225)
    ax = fig.add_subplot(cell, projection=proj)
    ax.set_extent([-105, 120, 20, 80], crs=proj)
    n = lat >= 18
    kw = dict(transform=pc)
    cf = ax.contourf(lon, lat[n], psi[n], levels=LEVELS, cmap="RdBu_r", extend="both", **kw)
    ax.contour(lon, lat[n], psi[n], levels=LEVELS[LEVELS != 0], colors="#6a6a6a", linewidths=0.5, **kw)
    if faded is not None:
        ax.contourf(lon, lat[n], faded[n].astype(float), levels=[0.5, 1.5], colors="none", hatches=["///"], **kw)
    if arrows is not None:
        wx, wy, show = arrows
        s = (slice(None, None, 4), slice(None, None, 4))
        wx, wy = np.where(show, wx, np.nan)[s], np.where(show, wy, np.nan)[s]
        q = ax.quiver(lon[::4], lat[::4], wx, wy, color="#111", scale=1100, width=0.0024, headwidth=3.8, zorder=6, **kw)
        ax.quiverkey(q, 0.88, 1.055, 20, "20 m² s⁻²", labelpos="E", fontproperties={"size": 10})
    if boxes:
        for s0, n0, w0, e0 in REGIONS.values():
            ax.plot([w0, e0, e0, w0, w0], [s0, s0, n0, n0, s0], color=house.INK, lw=1.4, zorder=7, **kw)
    ax.set_aspect(1.4)  # the shapes of about 45 N
    house.coasts(ax, zorder=5, scale="50m")
    ax.set_title(title, fontsize=12)
    return cf


def colour_bar(fig, cf, rect) -> None:
    cb = fig.colorbar(cf, cax=fig.add_axes(rect), orientation="horizontal", ticks=LEVELS[::2])
    cb.set_label(UNIT)


def signed(v: float) -> str:
    return f"{v:+.0f}".replace("-", "−") if round(v) else "0"


def share_figure(el: ElNino, past: np.ndarray, days: int, end, lat, lon, out: Path) -> None:
    fig = plt.figure(figsize=(16, 8.6))
    gs = fig.add_gridspec(2, 2, left=0.02, right=0.985, top=0.9, bottom=0.14, hspace=0.12, wspace=0.05)
    seen = past[-days:].mean(0)
    if el.reliable:
        faded = np.where(np.isfinite(el.p), el.p >= 0.05, False)
        cf = panel(fig, gs[0], lat, lon, el.psi, f"What El Niño usually brings ({el.label})", faded, boxes=True)
        panel(fig, gs[1], lat, lon, seen, f"What the last {days} days brought", boxes=True)
        panel(fig, gs[2], lat, lon, seen - el.psi, "The difference: not El Niño's usual share", boxes=True)
    else:
        cf = panel(fig, gs[0, :], lat, lon, seen, f"What the last {days} days brought", boxes=True)
    ax = fig.add_subplot(gs[3] if el.reliable else gs[1, :])
    y = np.arange(len(REGIONS))[::-1]
    for i, (name, box) in zip(y, REGIONS.items(), strict=True):
        v = float(box_mean(seen, lat, lon, box))
        ax.barh(i - 0.19, v, 0.34, color=house.INK2)
        ax.annotate(signed(v), (v, i - 0.19), (5 if v >= 0 else -5, 0), textcoords="offset points",
                    ha="left" if v >= 0 else "right", va="center", fontsize=10.5)  # fmt: skip
        e = el.region[name]
        if e is not None:
            ax.barh(i + 0.19, e, 0.34, color=EL_NINO)
            ax.annotate(signed(e), (e, i + 0.19), (5 if e >= 0 else -5, 0),
                        textcoords="offset points", ha="left" if e >= 0 else "right", va="center", fontsize=10.5)  # fmt: skip
        elif el.reliable:
            ax.annotate("no clear El Niño signal", (0, i + 0.19), (6, 0), textcoords="offset points", va="center",
                        fontsize=10, color=house.MUTED)  # fmt: skip
    ax.axvline(0, color=house.EDGE, lw=1)
    ax.set_yticks(y, list(REGIONS))
    ax.margins(x=0.16)
    ax.xaxis.set_major_locator(plt.MaxNLocator(6, integer=True))
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("10⁶ m² s⁻¹")
    ax.set_title("By region", fontsize=12)
    if el.reliable:
        hands = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (EL_NINO, house.INK2)]
        ax.legend(
            hands,
            ["El Niño's usual share", f"Last {days} days"],
            loc="lower right",
            bbox_to_anchor=(1.0, 1.0),
            ncol=2,
            fontsize=10,
        )
    p = ax.get_position()
    ax.set_position([p.x0 + 0.115, p.y0 + 0.03, p.width - 0.125, p.height - 0.06])
    colour_bar(fig, cf, [0.13, 0.085, 0.27, 0.018])
    r = f" · match with El Niño's pattern {match(seen, el.psi, lat, lon):+.2f}" if el.reliable else ""
    title = "How much of the pattern is El Niño?" if el.reliable else "The standing wave"
    fig.text(0.02, 0.975, f"{title} · {end - pd.Timedelta(days=days - 1):%-d %b} to {end:%-d %b %Y}{r.replace('-', '−')}",
             fontsize=15, fontweight="semibold", va="top")  # fmt: skip
    house.source(fig, "ECMWF AIFS-ENS analyses · ERA5 1970–2026 (El Niño's pattern), normal 1991–2020")
    house.clear(fig)
    fig.savefig(out, dpi=110)
    plt.close(fig)


def next_figure(past, fc, dates, init, clim, lat, lon, out: Path) -> None:
    fig = plt.figure(figsize=(16, 8.6))
    gs = fig.add_gridspec(2, 2, left=0.02, right=0.985, top=0.9, bottom=0.14, hspace=0.12, wspace=0.05)
    now = past[-5:].mean(0)
    wx, wy = flux(now, init, clim, lat, lon)
    strong = np.nanpercentile(np.hypot(wx, wy)[lat > LATMIN], 60)  # weaker flux is left out, alike in every panel
    north = (lat > LATMIN)[:, None]
    panel(
        fig,
        gs[0],
        lat,
        lon,
        now,
        f"Last 5 days (to {init:%-d %b})",
        arrows=(wx, wy, (np.hypot(wx, wy) > strong) & north),
    )
    for k, (a, b) in enumerate(WINDOWS, 1):
        psi = fc[:, a - 1 : b].mean(1)
        mid = dates[(a + b) // 2 - 1]
        mx, my = flux(psi, mid, clim, lat, lon)
        wx, wy = mx.mean(0), my.mean(0)
        size = np.hypot(wx, wy)
        along = (mx * wx + my * wy) / np.maximum(size, 1e-9)  # each member's flux along the mean's direction
        ok = [
            benjamini_hochberg(np.where(np.isfinite(f[0]), sign_test(f, axis=0).p, np.nan), FDR_Q) for f in (psi, along)
        ]
        title = f"Days {a}–{b} ({dates[a - 1]:%-d %b} to {dates[b - 1]:%-d %b})"
        cf = panel(fig, gs[k], lat, lon, psi.mean(0), title, ~ok[0], (wx, wy, ok[1] & (size > strong) & north))
    colour_bar(fig, cf, [0.35, 0.08, 0.3, 0.018])
    fig.text(0.02, 0.975, f"Where the waves are heading · AIFS-ENS, {init:%-d %b %Y %HZ} run", fontsize=15,
             fontweight="semibold", va="top")  # fmt: skip
    house.source(fig, f"ECMWF AIFS-ENS, {fc.shape[0]} members · normal ERA5 1991–2020 · flux: Takaya & Nakamura (2001)")
    house.clear(fig)
    fig.savefig(out, dpi=110)
    plt.close(fig)


def heat_figure(tropics: Tropics, past, fc, dates, init, lat, lon, out: Path) -> None:
    """Each window's waves beside the wave train that has followed the tropical outflow of the ten days before it, that
    outflow along the foot."""
    ref = tropics.ref
    pc = ccrs.PlateCarree()
    proj = ccrs.PlateCarree(central_longitude=225)
    windows = [("Last 5 days", init.normalize() - pd.Timedelta(days=4), init.normalize(), past[-5:].mean(0)[None])]
    windows += [(f"Days {a}–{b}", dates[a - 1], dates[b - 1], fc[:, a - 1 : b].mean(1)) for a, b in WINDOWS]
    fig = plt.figure(figsize=(14.5, 16.4))
    shades = {}
    gs = fig.add_gridspec(4, 2, left=0.025, right=0.985, top=0.915, bottom=0.105, hspace=0.17, wspace=0.03)
    rlat, rlon = ref.lat.values, np.append(ref.lon.values, 360.0)
    slon = np.append(ref.slon.values, ref.slon.values[0] + 360)
    robust = benjamini_hochberg(ref.p.values, FDR_Q)
    robust = np.concatenate([robust, robust[:, :1]], 1)
    size = lambda f: float(np.sqrt(np.average(f**2)))  # noqa: E731
    for k, (name, a, b, psi) in enumerate(windows):
        source = tropics.before(a)
        wave = waves_closed(tropics.wave(source))
        span = f"{a:%-d %b} to {b:%-d %b}"
        seen = xr.DataArray(psi.mean(0), coords={"lat": lat, "lon": lon}, dims=("lat", "lon"))
        r = float(match(seen.sel(lat=rlat, lon=rlon, method="nearest").values, wave.mean(0), rlat, rlon))
        for col, (la, lo, f, title) in enumerate(
            (
                (lat, lon, psi.mean(0), f"{name} ({span}): the waves"),
                (rlat, rlon, wave.mean(0), f"What the tropical outflow brings · match {r:+.2f}".replace("-", "−")),
            )
        ):
            ax = fig.add_subplot(gs[k, col], projection=proj)
            ax.set_extent([-165, 120, -14, 80], crs=proj)
            n = la >= 20
            cf = ax.contourf(
                lo, la[n], f[n], levels=LEVELS if col == 0 else HEAT_LEVELS, cmap="RdBu_r", extend="both", transform=pc
            )
            lines = LEVELS if col == 0 else HEAT_LEVELS
            ax.contour(lo, la[n], f[n], levels=lines[lines != 0], colors="#6a6a6a", linewidths=0.5, transform=pc)
            s = source.mean(0)
            cs = ax.contourf(
                slon,
                ref.slat,
                np.concatenate([s, s[:, :1]], 1),
                levels=OUTFLOW,
                cmap="BrBG",
                extend="both",
                transform=pc,
            )
            if col:
                house.dots(ax, rlat, rlon, robust & (rlat >= 20)[:, None])
            house.coasts(ax, zorder=5, scale="50m")
            ax.set_aspect(1.25)
            ax.set_title(title, fontsize=12)
            shades[col] = cf
            shades[2] = cs
        print(f"  heat {name}: match {r:+.2f}, wave {size(wave.mean(0)[:, :-1]):.1f}, outflow {size(s):.2f}")
    for cf, rect, ticks, text in (
        (shades[0], [0.05, 0.07, 0.26, 0.011], LEVELS[::2], "waves: ridge (+), trough (−), 10⁶ m² s⁻¹"),
        (shades[1], [0.37, 0.07, 0.26, 0.011], HEAT_LEVELS[::2], "brought by the outflow (half the range)"),
        (shades[2], [0.69, 0.07, 0.26, 0.011], OUTFLOW[::2], "tropical outflow, 10⁻⁶ s⁻¹ (green: more rain)"),
    ):
        fig.colorbar(cf, cax=fig.add_axes(rect), orientation="horizontal", ticks=ticks).set_label(text)
    fig.text(0.025, 0.984, f"What the tropical heating drives · AIFS-ENS, {init:%-d %b %Y %HZ} run", fontsize=15,
             fontweight="semibold", va="top")  # fmt: skip
    fig.text(
        0.025, 0.96,
        "Along the equator: the outflow over tropical rain in the ten days before each window. Right: the waves that have followed outflow like it.",
        fontsize=10.5, va="top", color=house.MUTED,
    )  # fmt: skip
    house.source(
        fig, "Dots: the link holds in winters left out of the fit · ERA5 1991–2020, November–March · ECMWF AIFS-ENS"
    )
    house.clear(fig)
    fig.savefig(out, dpi=110)
    plt.close(fig)


def swi_figure(past, pdays, fc, dates, init, clim, lat, lon, out: Path) -> None:
    days = pdays[-PAST:].append(dates)
    normal = np.stack([waves(eval_clim(clim["psi"].values, float(noleap_doy(d)))) / 1e6 for d in days])
    with xr.open_dataset(SWI) as d:
        ref = d.sel(doy=[int(noleap_doy(t)) for t in days]).load()
    n = len(days) - len(dates)
    whole = np.concatenate([np.broadcast_to(past[-n:], (fc.shape[0], n, *fc.shape[2:])), fc], axis=1)
    index = np.stack([swi(whole[:, i], normal[i], lat) for i in range(len(days))], axis=1)
    index = (index - ref["mean"].values) / ref["sd"].values

    fig = plt.figure(figsize=(16, 10.4))
    pc = ccrs.PlateCarree()
    turn = np.linspace(0, 2 * np.pi, 200)
    disc = Path2D(np.c_[np.sin(turn), np.cos(turn)] * 0.5 + 0.5)
    north = lat >= 15
    recent = slice(n - 5, n)
    maps = [
        ("Normal stationary wave", f"ERA5 1991–2020, {days[n - 5]:%-d} to {days[n - 1]:%-d %b}", normal[recent].mean(0), None),
        ("Last 5 days", f"{days[n - 5]:%-d %b} to {days[n - 1]:%-d %b}", (past[-5:] + normal[recent]).mean(0), None),
    ]  # fmt: skip
    for a, b in WINDOWS[:2]:
        psi = fc[:, a - 1 : b].mean(1)
        agree = benjamini_hochberg(sign_test(psi, axis=0).p, FDR_Q)
        mean = psi.mean(0) + normal[n + a - 1 : n + b].mean(0)
        maps.append((f"Days {a}–{b}", f"{dates[a - 1]:%-d %b} to {dates[b - 1]:%-d %b}", mean, ~agree))
    for i, (name, when, f, faded) in enumerate(maps):
        rect = [0.01 + 0.285 * (i % 2), 0.515 - 0.405 * (i // 2), 0.27, 0.35]
        ax = fig.add_axes(rect, projection=ccrs.NorthPolarStereo(central_longitude=-90))
        ax.set_extent([-180, 180, SWI_LAT[0], 90], pc)
        ax.set_boundary(disc, transform=ax.transAxes)
        kw = dict(transform=pc)
        cf = ax.contourf(lon, lat[north], f[north], levels=WHOLE_LEVELS, cmap="RdBu_r", extend="both", **kw)
        ax.contour(lon, lat[north], f[north], levels=WHOLE_LEVELS[WHOLE_LEVELS != 0], colors="#6a6a6a", linewidths=0.5, **kw)  # fmt: skip
        if faded is not None:
            ax.contourf(lon, lat[north], faded[north].astype(float), levels=[0.5, 1.5], colors="none", hatches=["///"], **kw)  # fmt: skip
        house.coasts(ax, zorder=5)
        ax.set_title(f"{name}\n{when}", fontsize=12)
    cb = fig.colorbar(cf, cax=fig.add_axes([0.1, 0.075, 0.36, 0.014]), orientation="horizontal", ticks=WHOLE_LEVELS[::2])  # fmt: skip
    cb.set_label(UNIT)

    c = house.MODEL["aifs"]
    top = max(3.0, float(np.abs(np.percentile(index, [2, 98], axis=0)).max()) * 1.05)
    first = None
    for i, k in enumerate(SWI_WAVES):
        ax = fig.add_axes([0.645, 0.655 - 0.273 * i, 0.34, 0.2], sharex=first)
        first = first or ax
        v = index[..., i]
        lo, q1, md, q3, hi = np.percentile(v[:, n - 1 :], [10, 25, 50, 75, 90], axis=0)
        ax.fill_between(days[n - 1 :], lo, hi, color=c, alpha=0.18, lw=0)
        ax.fill_between(days[n - 1 :], q1, q3, color=c, alpha=0.3, lw=0)
        ax.plot(days[n - 1 :], md, color=c, lw=2.4)
        ax.plot(days[:n], v[0, :n], color=house.INK, lw=2.4)
        ax.axhline(0, color=house.EDGE, lw=1)
        ax.axvline(init, color=house.MUTED, lw=1, ls=":")
        ax.set_ylim(-top, top)
        ax.set_title(f"Wave {k}: {round(float(v[0, n - 1]), 1) + 0.0:+.1f} now".replace("-", "−"), fontsize=12)
        ax.set_ylabel("Std. deviations")
        ax.xaxis.set_major_locator(mdates.DayLocator(bymonthday=(1, 10, 20)))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%-d %b"))
        ax.spines[["top", "right"]].set_visible(False)
    hands = [plt.Line2D([], [], color=house.INK, lw=2.4), plt.Line2D([], [], color=c, lw=2.4),
             plt.Rectangle((0, 0), 1, 1, color=c, alpha=0.35)]  # fmt: skip
    names = ["Analyses", "AIFS-ENS median", "half and 80% of members"]
    fig.legend(hands, names, loc="upper right", bbox_to_anchor=(0.985, 0.985), ncol=3, fontsize=10.5)
    fig.text(
        0.02, 0.975, f"The stationary wave · {init:%-d %b %Y %HZ} run", fontsize=15, fontweight="semibold", va="top"
    )
    fig.text(0.645, 0.925, "Stationary wave index: + strengthens the normal wave", fontsize=12, fontweight="semibold", va="top")  # fmt: skip
    house.source(fig, f"ECMWF AIFS-ENS analyses and forecast, {fc.shape[0]} members · normal ERA5 1991–2020 · index after Goss et al. (2016)")  # fmt: skip
    house.clear(fig)
    fig.savefig(out, dpi=110)
    plt.close(fig)


def waves_closed(f: np.ndarray) -> np.ndarray:
    """f (..., lat, lon) with its first column repeated at the end."""
    return np.concatenate([f, f[..., :1]], -1)


def regions_figure(el: ElNino, past, pdays, fc, dates, init, lat, lon, out: Path) -> None:
    n = len(pdays)
    days = pdays.append(dates)
    # each member's own series: the analyses, then its forecast, as centred 5-day means
    whole = np.concatenate([np.broadcast_to(past, (fc.shape[0], *past.shape)), fc], axis=1)
    whole = np.stack([whole[:, i - 2 : i + 3].mean(1) for i in range(2, whole.shape[1] - 2)], axis=1)
    days = days[2:-2]
    split = n - 5  # the last mean of analyses only
    views = {k: box_mean(whole, lat, lon, b) for k, b in REGIONS.items()}
    if el.reliable:
        views = {"Match with El Niño's pattern": match(whole, el.psi, lat, lon), **views}
    fig, axes = plt.subplots(2, 3, figsize=(16, 8.4), sharex=True)
    fig.subplots_adjust(left=0.05, right=0.985, top=0.87, bottom=0.12, hspace=0.24, wspace=0.17)
    for ax in axes.flat[len(views) :]:
        ax.set_visible(False)
    top = max(np.nanpercentile(np.abs(v), 99.5) for k, v in views.items() if k in REGIONS) * 1.05
    for ax, (name, v) in zip(axes.flat, views.items(), strict=False):
        c = house.MODEL["aifs"]
        lo, q1, md, q3, hi = np.nanpercentile(v[:, split:], [10, 25, 50, 75, 90], axis=0)
        ax.fill_between(days[split:], lo, hi, color=c, alpha=0.18, lw=0)
        ax.fill_between(days[split:], q1, q3, color=c, alpha=0.3, lw=0)
        ax.plot(days[split:], md, color=c, lw=2.4)
        ax.plot(days[: split + 1], v[0, : split + 1], color=house.INK, lw=2.4)
        ax.axhline(0, color=house.EDGE, lw=1)
        ax.axvline(init, color=house.MUTED, lw=1, ls=":")
        if name in REGIONS:
            ax.set_ylim(-top, top)
            if el.region[name] is not None:
                ax.axhline(el.region[name], color=EL_NINO, lw=2, ls="--")
        else:
            ax.set_ylim(-1, 1)
        ax.set_title(name if name not in REGIONS or el.region[name] is not None or not el.reliable
                     else f"{name} (no clear El Niño signal)", fontsize=12)  # fmt: skip
        ax.xaxis.set_major_locator(mdates.DayLocator(bymonthday=(1, 15)))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%-d %b"))
        ax.tick_params(labelbottom=True)
        ax.spines[["top", "right"]].set_visible(False)
    for ax in axes[:, 0]:
        ax.set_ylabel("10⁶ m² s⁻¹")
    if el.reliable:
        axes[0, 0].set_ylabel("Pattern correlation")
    hands = [plt.Line2D([], [], color=house.INK, lw=2.4), plt.Line2D([], [], color=house.MODEL["aifs"], lw=2.4),
             plt.Rectangle((0, 0), 1, 1, color=house.MODEL["aifs"], alpha=0.35)]  # fmt: skip
    names = ["Analyses", "AIFS-ENS median", "half and 80% of members"]
    if el.reliable:
        hands.append(plt.Line2D([], [], color=EL_NINO, lw=2, ls="--"))
        names.append("El Niño's usual share")
    fig.legend(hands, names, loc="upper right", bbox_to_anchor=(0.985, 0.985), ncol=len(hands), fontsize=10.5)
    fig.text(0.05, 0.975, f"Region by region, 5-day means · {init:%-d %b %Y %HZ} run", fontsize=15, fontweight="semibold",
             va="top")  # fmt: skip
    house.source(fig, "ECMWF AIFS-ENS analyses and forecast · normal ERA5 1991–2020")
    house.clear(fig)
    fig.savefig(out, dpi=110)
    plt.close(fig)


def winds(cyc: ecmwf.Cycle, kind: str, steps: tuple) -> tuple[xr.DataArray, xr.DataArray]:
    """u and v at LEVEL of the members ("pf") or the control ("cf"), a time axis first."""
    out = []
    for v in ("u", "v"):
        path = ecmwf.ensure(cyc, ecmwf.Spec("aifs-ens", kind, v, "pl", (LEVEL,), steps))
        out.append(xr.open_dataset(path, engine="cfgrib", backend_kwargs={"indexpath": ""})[v].squeeze(drop=True))
    return out[0], out[1]


def forecast(cyc: ecmwf.Cycle, init: pd.Timestamp, clim: xr.Dataset, lat, lon) -> tuple[pd.DatetimeIndex, np.ndarray]:
    """ψ′ (member, day, lat, lon; 1e6 m2/s) at 00 UTC of the 15 days after the run's start, the control last."""
    import download_aifs

    steps = [s for s in download_aifs.rmm_steps(cyc.time)[:16] if init + pd.Timedelta(hours=s) > init.normalize()]
    dates = [init + pd.Timedelta(hours=s) for s in steps]
    dates = pd.DatetimeIndex([d for d in dates if d > init and d.hour == 0][:15])
    steps = tuple(int((d - init) / pd.Timedelta(hours=1)) for d in dates)
    assert len(steps) == 15, f"{len(steps)} of 15 forecast days"
    pu, pv = winds(cyc, "pf", steps)
    cu, cv = winds(cyc, "cf", steps)
    fields = [(pu.sel(number=k), pv.sel(number=k)) for k in pu.number.values] + [(cu, cv)]
    out = np.empty((len(fields), len(steps), lat.size, lon.size), dtype="float32")
    for i, d in enumerate(dates):
        ref = eval_clim(clim["psi"].values, float(noleap_doy(d)))
        lead = np.timedelta64(steps[i], "h")
        for m, (u, v) in enumerate(fields):
            out[m, i] = (streamfunction_psi(u.sel(step=lead), v.sel(step=lead))[0] - ref) / 1e6
    return dates, waves(out)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", required=True)
    ap.add_argument("--time", default="00")
    ap.add_argument("--history", type=Path, default=Path("assets/sst/anim/waf"), help="folder of the analyses' record")
    ap.add_argument("--tropics", type=Path, default=Path("assets/sst/anim/walker") / wc.HIST_NAME, help="χ200 analyses")
    ap.add_argument("--out-dir", type=Path, default=Path("assets/sst"))
    a = ap.parse_args()
    clim = _seam_filled(xr.open_dataset(CLIM))
    lat, lon = clim.latitude.values, clim.longitude.values
    init = pd.Timestamp(f"{a.date}T{a.time}:00")
    cyc = ecmwf.Cycle(a.date, a.time)
    u, v = winds(cyc, "cf", (0,))
    psi, plat, plon = streamfunction_psi(u, v)
    assert np.allclose(plat, lat) and np.allclose(plon, lon), "the normal's grid is not the live one: rebuild it"
    hist = wb.update_history(a.history / wb.HIST_NAME, wb.record(wb.to3(psi, plat, plon), init, LEVEL))
    dates, fc = forecast(cyc, init, clim, lat, lon)
    draw(hist, a.tropics, cyc, dates, fc, init, clim, lat, lon, a.out_dir)
    return 0


def draw(hist, tropics: Path, cyc, dates, fc, init, clim, lat, lon, out: Path) -> None:
    pdays, past = analyses(hist, init, clim, lat, lon)
    days = min(PAST, len(pdays))
    if days < MIN_PAST or not np.isfinite(past).all():
        raise SystemExit(f"{len(pdays)} days of analyses, some missing: the previous figures stay")
    end = pdays[-1]
    el = ElNino(end - pd.Timedelta(days=days // 2), lat, lon)
    share_figure(el, past, days, end, lat, lon, out / "wave_share.webp")
    next_figure(past, fc, dates, init, clim, lat, lon, out / "wave_next.webp")
    swi_figure(past, pdays, fc, dates, init, clim, lat, lon, out / "wave_swi.webp")
    try:  # the other figures stand without it
        if init.month in HEAT_MONTHS:
            heat_figure(Tropics(tropics, cyc, init), past, fc, dates, init, lat, lon, out / "wave_heat.webp")
    except Exception as ex:  # noqa: BLE001
        print(f"::warning::the tropical heating figure was not drawn: {type(ex).__name__}: {str(ex)[:150]}")
    regions_figure(el, past, pdays, fc, dates, init, lat, lon, out / "wave_regions.webp")
    shares = {k: None if v is None else round(v, 1) for k, v in el.region.items()}
    print(f"  {el.label}; El Niño's pattern {'drawn' if el.reliable else 'not reliable in this season'}: {shares}")


if __name__ == "__main__":
    raise SystemExit(main())
