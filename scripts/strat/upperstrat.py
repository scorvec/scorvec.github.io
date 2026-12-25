#!/usr/bin/env python3
"""Upper stratosphere, 100 -> 1 hPa: render side of the stratosphere page's "Upper stratosphere".

Reads what upperstrat_data.py left in --data (one npz per model that fetched; AIFS-SUBS's is written with its run by
scripts/aifssubs/reduce.py; a missing model is skipped, never faked), the GEOS FP analysis tail (reference seed +
assets/sst/data/upperstrat_tail.json), the MERRA-2 climatology (reference/upperstrat_clim.nc, build_upperstrat_clim.py)
and the temperature normal of the maps, MERRA-2 as well (reference/upper_t_clim.nc, build_upper_t_clim.py). Writes, under --out:

  upperstrat_ts_all_{hemi}.webp        every model: u(60) and polar-cap T at 1 and 5 hPa, tail + forecast on MERRA-2
  upperstrat_sec_{model}_{hemi}.webp   height-time section of u(60) and the cap-T anomaly with the cap's isentropes
  anim/upperstrat_{model}_{hemi}/      height and the temperature's departure from normal at 1 and 5 hPa (AIFS-SUBS 2
                                       and 5), every day of the run; an ensemble's are its members' mean, hatched where
                                       that is not significantly different from normal
  anim/upperstrat_sink_{model}_{hemi}/ the 1 hPa temperature anomaly beside the vertical motion at 1 hPa (GEFS, GFS)
  anim/upperstrat_isen_{model}_{hemi}/ isentropes across the pole and in the zonal mean, the day's against the run's
                                       first
  anim/upperstrat_pole_{model}_{hemi}/ streamlines of the residual circulation on four slices across the pole, 1000 to
                                       1 hPa (GEFS, GFS)
  anim/upperstrat_maps_manifest.json   the loops' frames
  data/upperstrat.json                 the numbers: day 0/5/10/last per level
model = gefs | aifssubs | gfs, and gdps for the first maps; GEOS FP is drawn on the every-model chart alone.

Everything is RAW model output: no model's drift is removed. GEFS's 12Z run stops at day 16, so after it the 35-day
loops of the 00Z run stay. Nothing above 1 hPa is drawn: GEFS and GDPS publish nothing higher, and the top levels of
every model are damped.

    python upperstrat.py --data scripts/strat/data/upperstrat --out assets/sst
"""

from __future__ import annotations

import argparse
import contextlib
import itertools
from functools import partial
import json
import sys
from pathlib import Path

import pyproj  # noqa: F401  (load pyproj's libproj before xarray/eccodes)
import numpy as np
import pandas as pd
import xarray as xr
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
import house
import palette

house.apply()
import matplotlib.dates as mdates
from scipy.stats import t as student_t
from matplotlib.patheffects import withStroke
from matplotlib.colors import BoundaryNorm, ListedColormap

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
import harmonic_clim as HC
import upperstrat_data as UD

CLIM = HERE / "reference" / "upperstrat_clim.nc"
T_NORMAL = HERE / "reference" / "upper_t_clim.nc"
ORDER = ["gefs", "aifssubs", "gfs", "geos", "gdps"]
ENSEMBLES = ("gefs", "aifssubs")
OWN = ("gefs", "aifssubs", "gfs")  # the models with sections of their own
MAPPED = (*OWN, "gdps")  # those with maps
NAME = {"gefs": "GEFS", "aifssubs": "AIFS-SUBS", "gfs": "GFS", "geos": "GEOS FP", "gdps": "GDPS"}
COL = {m: palette.MODEL[m] for m in ORDER}
INK, MUTED, GRID, CLIMC, BAND = "#1c2430", "#6f6b64", "#d9dde2", "#6f6b64", "#e6e8ec"
TS_LEVELS = [1.0, 5.0]
JSON_LEVELS = [1.0, 5.0, 10.0]
TAIL_TS, TAIL_SEC = 30, 30
X_AHEAD = 46  # every time series runs to day 46, the longest model's last, so the toggle keeps its axes
U_LEV = np.arange(-60, 101, 10)
TA_LEV = np.arange(-20, 21, 2)
A_MAP = np.array([*range(-50, 0, 5), *range(5, 51, 5)])  # K, white within 5 K of normal
Q_LEV = [-20, -10, -5, -2, -1, -0.5, 0.5, 1, 2, 5, 10, 20]  # K a day
C_SEC = np.array([-70, -60, -50, -40, -30, -20, -10, -5, 5, 10, 20, 30, 40, 50, 60, 70])  # K, the sections' change
W_LEV = np.array([-3, -2, -1, -0.5, -0.2, -0.1, 0.1, 0.2, 0.5, 1, 2, 3])  # hPa a day, positive down
W10_LEV = np.array([-20, -10, -6, -4, -2, -1, 1, 2, 4, 6, 10, 20])  # the same at 10 hPa
G_LEV = np.array([-100, -60, -40, -20, -10, 10, 20, 40, 60, 100])  # m/s a day
RES_D = 3  # days of the residual circulation the sections' arrows span
THETA = [400, 500, 600, 700, 850, 1000, 1200, 1400, 1700, 2000, 2400]  # K
KAPPA = 0.2854
Z_INT = {10.0: 300.0, 5.0: 200.0, 2.0: 250.0, 1.0: 250.0}  # m


def log(*a):
    print(*a, flush=True)


def cyc(t: pd.Timestamp, year: bool = False) -> str:
    """A run's cycle as printed on the figures: "20 Oct 12Z" (or "20 Oct 2026 12Z")."""
    return f"{t:%d %b %Y} {t:%H}Z" if year else f"{t:%d %b} {t:%H}Z"


# ---------------------------------------------------------------------------------------------------- inputs ---
def load_models(d: Path) -> dict:
    out = {}
    for m in ORDER:
        p = d / f"{m}.npz"
        if not p.exists():
            log(f"  {m}: no data this run")
            continue
        z = np.load(p, allow_pickle=False)
        init = pd.Timestamp(str(z["init"]))
        leads_h = np.asarray(z["leads_h"]).astype(int)
        out[m] = dict(
            init=init,
            levels=[float(x) for x in z["levels"]],
            days=leads_h // 24,
            valid=pd.DatetimeIndex([init + pd.Timedelta(hours=int(h)) for h in leads_h]),
            members=[str(x) for x in z["members"]],
            u60=z["u60"].astype("float64"),
            capT=z["capT"].astype("float64"),
            maps=z["maps"] if "maps" in z.files else None,
            sd_t=z["sd_t"] if m in ENSEMBLES else None,
            map_levels=[float(x) for x in z["map_levels"]] if "map_levels" in z.files else [],
            **{
                k: z[k] if k in z.files else None
                for k in (
                    "w",
                    "sd_w",
                    "ageo",
                    "sd_w10",
                    "cut",
                    "zonal",
                    "vres",
                    "ores",
                    "sd_ores",
                    "pole",
                    "pole_ps",
                    "sd_pole",
                )
            },
            note=str(z["note"]),
        )
        log(
            f"  {m}: init {cyc(init, True)}, {len(out[m]['members'])} member(s), days {leads_h[0] // 24}-{leads_h[-1] // 24}, "
            f"{len(out[m]['levels'])} levels"
        )
    return out


def load_tail(live: Path) -> dict:
    h = UD.load_tail(live)
    if not h:
        return {}
    idx = pd.DatetimeIndex(sorted(h))
    return {
        hemi: {
            var: pd.DataFrame([h[k][hemi][var] for k in sorted(h)], index=idx, columns=UD.LEV_ALL)
            for var in ("u60", "capT")
        }
        for hemi in UD.HEMIS
    }


class Clim:
    def __init__(self):
        self.ds = xr.open_dataset(CLIM).load() if CLIM.exists() else None
        self.attrs = self.ds.attrs if self.ds is not None else {}

    def at(self, hemi, var, stat, dates, L):
        if self.ds is None:
            return np.full(len(dates), np.nan)
        dates = pd.DatetimeIndex(dates)
        v = self.ds[stat].sel(hemi=hemi, var=var, lev=L).values
        out = v[UD_doy(dates)]
        f29 = np.asarray((dates.month == 2) & (dates.day == 29))
        out[f29] = 0.5 * (v[58] + v[59])  # 29 Feb: halfway between 28 Feb and 1 March on the 365-day reference
        return out

    def grid(self, hemi, var, stat, dates, levels):
        return np.column_stack([self.at(hemi, var, stat, dates, L) for L in levels])  # (date, level)


def UD_doy(t: pd.DatetimeIndex) -> np.ndarray:
    """Slot 0..364 of the 365-day reference (1 March = 59 in every year; Clim.at interpolates 29 Feb)."""
    d = t.dayofyear.values - 1
    return np.where(t.is_leap_year & (t.month > 2), d - 1, d)


def hemi_i(h):
    return 0 if h == "nh" else 1


def series(M, m, hemi, var, L, kind="det"):
    """(valid, values) of one model/hemisphere/variable/level; an ensemble: kind = mean | p10 | p90."""
    if L not in M[m]["levels"]:
        return None, None
    j = M[m]["levels"].index(L)
    a = M[m][var][hemi_i(hemi), :, :, j]  # (member, lead)
    if kind == "det":
        v = a[0]
    elif kind == "mean":
        v = a.mean(0)
    else:
        v = np.percentile(a, 10 if kind == "p10" else 90, axis=0)
    return M[m]["valid"], v


# ------------------------------------------------------------------------------------------------ plot helpers ---
def style(ax):
    ax.grid(color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#9aa3ad")
    ax.tick_params(colors=INK, labelsize=9)


def date_axis(ax, x0, x1):
    ax.set_xlim(x0, x1)
    ax.xaxis.set_major_locator(mdates.AutoDateLocator(minticks=5, maxticks=9))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %-d"))


def diverging(levels, cmap="RdBu_r"):
    """A BoundaryNorm colormap whose white sits at zero even when the levels are asymmetric."""
    base = plt.get_cmap(cmap)
    lo, hi = levels[0], levels[-1]
    span = max(-lo, hi)
    mids = 0.5 * (levels[:-1] + levels[1:])
    cols = [base(0.5 + 0.5 * m / span) for m in mids]
    cm = ListedColormap(cols)
    cm.set_under(base(0.5 + 0.5 * lo / span * 1.05))
    cm.set_over(base(min(1.0, 0.5 + 0.5 * hi / span * 1.05)))
    return cm, BoundaryNorm(levels, cm.N)


def hemi_word(h):
    return "Northern" if h == "nh" else "Southern"


def ns(h):
    return "N" if h == "nh" else "S"


# ------------------------------------------------------------------------------------------------ time series ---
def render_ts(M, tail, clim, hemi, path):
    init = max(M[m]["init"] for m in M)
    x0, x1 = init - pd.Timedelta(days=TAIL_TS), init + pd.Timedelta(days=X_AHEAD)
    span = pd.date_range(x0, x1)
    fig = plt.figure(figsize=(13.2, 7.4), dpi=110)
    gs = fig.add_gridspec(2, 2, hspace=0.32, wspace=0.17, left=0.055, right=0.985, top=0.79, bottom=0.06)
    title = f"Every model · {hemi_word(hemi)} Hemisphere, 1 and 5 hPa"
    fig.suptitle(title, x=0.055, y=0.985, ha="left", fontsize=15, fontweight="bold", color=INK)
    sub = " · ".join(f"{NAME[m]} {cyc(M[m]['init'])}" for m in M) + " · raw output"
    fig.text(0.055, 0.94, sub, fontsize=10, color=MUTED, va="top")
    handles = {}
    for r, L in enumerate(TS_LEVELS):
        for c, var in enumerate(("u60", "capT")):
            ax = fig.add_subplot(gs[r, c])
            style(ax)
            lo, hi = clim.at(hemi, var, "p10", span, L), clim.at(hemi, var, "p90", span, L)
            handles["band"] = ax.fill_between(span, lo, hi, color=BAND, lw=0, label="Normal range (80 %)")
            (handles["clim"],) = ax.plot(
                span, clim.at(hemi, var, "mean", span, L), color=CLIMC, lw=1.4, ls="--", label="Normal"
            )
            shown = [lo, hi]
            if tail:
                t = tail[hemi][var][L]
                t = t[(t.index >= x0) & (t.index < init + pd.Timedelta(days=1))]
                if len(t):
                    (handles["obs"],) = ax.plot(t.index, t.values, color=INK, lw=2.2, label="Analysis")
                    shown.append(t.values)
            for m in M:
                many = m in ENSEMBLES
                v, y = series(M, m, hemi, var, L, "mean" if many else "det")
                if v is None:
                    continue
                if many:
                    ends = [series(M, m, hemi, var, L, k)[1] for k in ("p10", "p90")]
                    ax.fill_between(v, *ends, color=COL[m], alpha=0.16, lw=0)
                    shown += ends
                label = f"{NAME[m]} mean and 80 % of members" if many else NAME[m]
                (handles[m],) = ax.plot(v, y, color=COL[m], lw=2.6 if many else 1.8, label=label)
                shown.append(y)
            ax.axvline(init, color="#9aa3ad", lw=0.9, ls=":")
            if var == "u60":
                ax.axhline(0, color=INK, lw=0.8)
            date_axis(ax, x0, x1)
            what = f"wind at 60°{ns(hemi)}, m/s" if var == "u60" else f"polar-cap temperature, 60–90°{ns(hemi)}, K"
            ax.set_title(f"{L:g} hPa {what}", loc="left", fontsize=11.5, fontweight="bold", color=INK)
            low, high = min(np.nanmin(x) for x in shown), max(np.nanmax(x) for x in shown)
            pad = 0.05 * (high - low)
            ax.set_ylim(low - pad, high + pad)
    order = [k for k in ("obs", "clim", "band", *ORDER) if k in handles]
    fig.legend(
        [handles[k] for k in order],
        [handles[k].get_label() for k in order],
        loc="upper left",
        bbox_to_anchor=(0.05, 0.92),
        ncol=4,
        fontsize=9,
        frameon=False,
        handlelength=2.2,
    )
    fig.savefig(path, format="webp", pil_kwargs={"quality": 86, "method": 6})
    plt.close(fig)


def period(clim, hemi):
    a = clim.attrs.get(hemi, "")
    import re

    m = re.search(r"(\d{4})-(\d{4})", a)
    return f"{m.group(1)}–{m.group(2)}" if m else "climatology"


# ----------------------------------------------------------------------------------------------- section (z-t) ---
def isentropes(ax, x, levels, T, label=True, **kw):
    """The isentropes of a temperature section T (level, x)."""
    p = np.array(levels)[:, None]
    cs = ax.contour(
        x, -np.log(p[:, 0]), T * (1000.0 / p) ** KAPPA, levels=THETA, **{"colors": INK, "linewidths": 0.9, **kw}
    )
    if label:
        for t in ax.clabel(cs, fmt="%d", fontsize=7.5, inline=True, inline_spacing=2):
            t.set_path_effects([withStroke(linewidth=2.5, foreground="white")])


def section_panel(ax_u, ax_t, M, m, tail, clim, hemi, cm_u, cm_t):
    init = M[m]["init"]
    lv = M[m]["levels"]
    valid = M[m]["valid"]
    a_u = M[m]["u60"][hemi_i(hemi)].mean(0)  # (lead, level); an ensemble: its mean
    a_t = M[m]["capT"][hemi_i(hemi)].mean(0) - clim.grid(hemi, "capT", "mean", valid, lv)
    lp = -np.log(np.array(lv))
    xs = mdates.date2num(valid)
    ms = []
    if tail:
        tu = tail[hemi]["u60"]
        tt = tail[hemi]["capT"]
        sel = (tu.index >= init - pd.Timedelta(days=TAIL_SEC)) & (tu.index < init)
        if sel.sum() >= 2:
            xt = mdates.date2num(tu.index[sel])
            lpt = -np.log(np.array(UD.LEV_ALL))
            ms.append(ax_u.contourf(xt, lpt, tu.values[sel].T, levels=U_LEV, cmap=cm_u[0], norm=cm_u[1], extend="both"))
            ax_u.contour(xt, lpt, tu.values[sel].T, levels=[0], colors=INK, linewidths=1.2)
            an = tt.values[sel] - clim.grid(hemi, "capT", "mean", tu.index[sel], UD.LEV_ALL)
            ax_t.contourf(xt, lpt, an.T, levels=TA_LEV, cmap=cm_t[0], norm=cm_t[1], extend="both")
            isentropes(ax_t, xt, UD.LEV_ALL, tt.values[sel].T, label=False)
    cu = ax_u.contourf(xs, lp, a_u.T, levels=U_LEV, cmap=cm_u[0], norm=cm_u[1], extend="both")
    ax_u.contour(xs, lp, a_u.T, levels=[0], colors=INK, linewidths=1.2)
    ct = ax_t.contourf(xs, lp, a_t.T, levels=TA_LEV, cmap=cm_t[0], norm=cm_t[1], extend="both")
    isentropes(ax_t, xs, lv, M[m]["capT"][hemi_i(hemi)].mean(0).T)
    x0 = mdates.date2num(init - pd.Timedelta(days=TAIL_SEC))
    for ax in (ax_u, ax_t):
        ax.set_xlim(x0, xs[-1])
        ax.set_ylim(-np.log(100.0), -np.log(1.0))
        ax.axvline(xs[0], color=INK, lw=1.2)
        ticks = [100, 50, 30, 20, 10, 5, 3, 2, 1]
        ax.set_yticks(-np.log(ticks))
        ax.set_yticklabels([f"{t:g}" for t in ticks])
        ax.tick_params(labelsize=8.5, colors=INK)
        # the model's own levels, as ticks on the right edge: anything between them is interpolated
        for L in lv:
            ax.plot(
                [1.0, 1.012],
                [(-np.log(L) + np.log(100)) / (np.log(100) - np.log(1))] * 2,
                transform=ax.transAxes,
                color=INK,
                lw=1.0,
                clip_on=False,
            )
        ndays = xs[-1] - x0
        ax.xaxis.set_major_locator(mdates.DayLocator(interval=max(3, int(np.rint(ndays / 4.0)))))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %-d"))
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    return cu, ct


def render_sec(M, tail, clim, m, hemi, path):
    cm_u, cm_t = diverging(U_LEV), diverging(TA_LEV)
    fig = plt.figure(figsize=(13.2, 8.8), dpi=110)
    gs = fig.add_gridspec(2, 1, hspace=0.25, left=0.07, right=0.9, top=0.875, bottom=0.07)
    au, at = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])
    cu, ct = section_panel(au, at, M, m, tail, clim, hemi, cm_u, cm_t)
    many = ", ensemble mean" if m in ENSEMBLES else ""
    for ax, text in (
        (au, f"Zonal-mean wind at 60°{ns(hemi)}{many} (black contour: u = 0)"),
        (at, f"Polar-cap temperature 60–90°{ns(hemi)}, anomaly from MERRA-2 {period(clim, hemi)}, and isentropes (K)"),
    ):
        ax.set_title(text, loc="left", fontsize=11.5, fontweight="bold", color=INK)
        ax.set_ylabel("hPa", fontsize=9.5, color=INK)
    title = f"{NAME[m]} {cyc(M[m]['init'], True)} · height and time, {hemi_word(hemi)} Hemisphere"
    sub = f"GEOS FP analyses left of the black line, {NAME[m]} to day {int(M[m]['days'][-1])} · raw output"
    sub += f" · {M[m]['note']}" if M[m]["note"] else ""
    fig.suptitle(title, x=0.07, y=0.985, ha="left", fontsize=14.5, fontweight="bold", color=INK)
    fig.text(0.07, 0.95, sub, fontsize=10, color=MUTED, va="top")
    for cs, (y0, y1), lab, lev in ((cu, (0.49, 0.865), "u, m/s", U_LEV), (ct, (0.07, 0.425), "T anomaly, K", TA_LEV)):
        cb = fig.colorbar(cs, cax=fig.add_axes([0.915, y0 + 0.02, 0.012, y1 - y0 - 0.04]), ticks=lev[::2])
        cb.ax.tick_params(labelsize=8)
        cb.set_label(lab, fontsize=9)
    fig.savefig(path, format="webp", pil_kwargs={"quality": 86, "method": 6})
    plt.close(fig)


# ------------------------------------------------------------------------------------------------------- maps ---
class Native:
    """A regular grid in the polar-stereographic plane (the map's own coordinates) covering 20-90 deg, and the
    bilinear weights from the lat/lon grid onto it. Shading and contours are drawn on it WITHOUT a transform: no seam
    at the dateline, no singular row at the pole, and contour lengths come out in metres (a contour drawn with
    transform=PlateCarree split at 180 and ringed the pole)."""

    def __init__(self, north, lat, lon, n=420):
        import cartopy.crs as ccrs
        from scipy.interpolate import RegularGridInterpolator

        self.proj = ccrs.NorthPolarStereo() if north else ccrs.SouthPolarStereo()
        r = self.proj.transform_point(0.0, 20.0 if north else -20.0, ccrs.PlateCarree())
        R = float(np.hypot(*r))
        self.x = np.linspace(-R, R, n)
        self.y = np.linspace(-R, R, n)
        X, Y = np.meshgrid(self.x, self.y)
        ll = ccrs.PlateCarree().transform_points(self.proj, X, Y)
        self.lon, self.lat = ll[..., 0] % 360, ll[..., 1]
        self.out = np.hypot(X, Y) > R
        o = np.argsort(lat)
        self._lat, self._o = lat[o], o
        ol = np.argsort(lon % 360)
        self._ol = ol
        self._lon = np.append((lon % 360)[ol], (lon % 360)[ol][0] + 360)
        self._RGI = RegularGridInterpolator
        self._pts = np.column_stack([np.clip(self.lat.ravel(), self._lat[0], self._lat[-1]), self.lon.ravel()])

    def __call__(self, f):
        g = f[self._o][:, self._ol]
        g = np.concatenate([g, g[:, :1]], axis=1)
        v = self._RGI((self._lat, self._lon), g, bounds_error=False, fill_value=np.nan)(self._pts).reshape(
            self.lat.shape
        )
        v[self.out] = np.nan
        return v


_NAT = {}


def native(north):
    if north not in _NAT:
        lat = UD.LAT_N if north else -UD.LAT_N
        _NAT[north] = Native(north, lat, UD.LON_1, n=360)
    return _NAT[north]


class Normal:
    """The MERRA-2 temperature normal of a day on the maps' grid."""

    def __init__(self):
        with xr.open_dataset(T_NORMAL) as d:
            c = d["coef"].assign_coords(longitude=d.longitude % 360).sortby("longitude").sel(longitude=UD.LON_1)
            self.coef = {
                (h, float(L)): c.sel(level=L, latitude=s * UD.LAT_N).values
                for h, s in (("nh", 1.0), ("sh", -1.0))
                for L in d.level.values
            }

    def __call__(self, hemi, L, valid):
        return HC.evaluate(self.coef[(hemi, L)], HC.times_of([valid]))[0]


def map_panel(fig, rect, north, Z, A, L, title, sure=None, levels=A_MAP, cmap="RdBu_r", warm=None):
    """Height contoured over A, hatched outside `sure` (False where an ensemble's mean is not significant). A is on the
    latitude-longitude grid or already on the map's own, as `warm`, a temperature anomaly outlined at +10 and -10 K."""
    import cartopy.feature as cfeature
    import cartopy.crs as ccrs
    import matplotlib.path as mpath

    nat = native(north)
    ax = fig.add_axes(rect, projection=nat.proj)
    ax.set_xlim(nat.x[0], nat.x[-1])
    ax.set_ylim(nat.y[0], nat.y[-1])
    th = np.linspace(0, 2 * np.pi, 240)
    ax.set_boundary(mpath.Path(np.column_stack([np.sin(th), np.cos(th)]) * 0.5 + 0.5), transform=ax.transAxes)
    ax.spines["geo"].set_edgecolor("#9aa3ad")
    ax.set_title(title, fontsize=10, fontweight="bold", color=INK, pad=3)
    cm = ListedColormap(plt.get_cmap(cmap)(np.linspace(0.02, 0.98, len(levels) + 1)))
    norm = BoundaryNorm(levels, cm.N, extend="both")
    z = nat(Z)
    shade = A if A.shape == z.shape else nat(A)
    m = ax.contourf(nat.x, nat.y, shade, levels=levels, cmap=cm, norm=norm, extend="both")
    if warm is not None:
        ax.contour(
            nat.x, nat.y, warm, levels=[-10, 10], colors=["#1f5fa8", "#c0201c"], linestyles="solid", linewidths=2.2
        )
    if sure is not None and not sure.all():
        with plt.rc_context({"hatch.linewidth": 0.5, "hatch.color": "#6f6b64"}):
            ax.contourf(nat.x, nat.y, nat(sure.astype(float)), levels=[-1, 0.5], colors="none", hatches=["////"])
    dz = Z_INT[L] * (1 if warm is None else 2)
    zl = np.arange(np.floor(np.nanmin(z) / dz) * dz, np.nanmax(z) + dz, dz)
    cs = ax.contour(nat.x, nat.y, z, levels=zl, colors="#14202e", linewidths=0.75)
    with contextlib.suppress(Exception):  # noqa: BLE001
        ax.clabel(cs, cs.levels[::2], fmt=lambda v: f"{v / 10:.0f}", fontsize=6.5, inline=True, inline_spacing=2)
    ax.add_feature(cfeature.COASTLINE.with_scale("110m"), lw=0.4, edgecolor="#4a5563")
    ax.gridlines(
        crs=ccrs.PlateCarree(), lw=0.3, color="#9aa3ad", ylocs=[60 if north else -60], xlocs=[], draw_labels=False
    )
    return m


def at_day(g, valid):
    """The index of the run's day that verifies at `valid`."""
    return list(g["days"]).index((valid - g["init"]).days)


def map_fields(M, m, hemi, valid, normal):
    """{level: (height, temperature anomaly, where it is significant or None)} of the day that verifies at `valid`; an
    ensemble's mean has a two-sided t test at 5 % over its members."""
    g = M[m]
    k, h = at_day(g, valid), hemi_i(hemi)
    out = {}
    for L in sorted(g["map_levels"]):
        i = g["map_levels"].index(L)
        a = g["maps"][h, k, 1, i].astype("float64") - normal(hemi, L, valid)
        sure = None
        if m in ENSEMBLES:
            n = len(g["members"])
            sure = np.abs(a) >= student_t.ppf(0.975, n - 1) * g["sd_t"][h, k, i] / np.sqrt(n)
        out[L] = (g["maps"][h, k, 0, i].astype("float64"), a, sure)
    return out


def colour_bar(
    fig, mappable, rect, ticks=range(-50, 51, 10), label="temperature against the MERRA-2 2005–2019 normal, K"
):
    cb = fig.colorbar(mappable, cax=fig.add_axes(rect), orientation="horizontal", ticks=ticks, format="%g")
    cb.ax.tick_params(labelsize=8)
    cb.set_label(label, fontsize=9)


def heading(fig, title, sub, x, y):
    fig.suptitle(title, x=x, y=y, ha="left", fontsize=12.5, fontweight="bold", color=INK)
    fig.text(x, y - 0.06, sub, fontsize=9, color=MUTED)


def run_title(M, m, hemi, valid, lead):
    return (
        f"{NAME[m]}{' mean' if m in ENSEMBLES else ''} {cyc(M[m]['init'])} · {hemi_word(hemi)} Hemisphere · "
        f"{lead}, valid {valid:%a %d %b %H}Z"
    )


def model_maps(m, M, hemi, normal, valid, lead):
    """One model's temperature anomaly at its two levels."""
    fields = map_fields(M, m, hemi, valid, normal)
    fig = plt.figure(figsize=(10.4, 5.9), dpi=100)
    for c, (L, (z, a, sure)) in enumerate(fields.items()):
        shaded = map_panel(fig, [0.015 + c * 0.5, 0.155, 0.47, 0.70], hemi == "nh", z, a, L, f"{L:g} hPa", sure)
    colour_bar(fig, shaded, [0.25, 0.105, 0.5, 0.022])
    steps = " and ".join(f"{Z_INT[L] / 10:.0f} dam ({L:g} hPa)" for L in fields)
    sub = f"Lines: height, every {steps}" + (" · hatched: not significantly different" if m in ENSEMBLES else "")
    heading(fig, run_title(M, m, hemi, valid, lead), sub, 0.015, 0.975)
    return fig


def smooth(nat, f, metres=300e3):
    """A latitude-longitude field on the map's grid, smoothed to the planetary waves' motion, not gravity waves'."""
    from scipy.ndimage import gaussian_filter

    f = nat(f)
    seen, sigma = np.isfinite(f), metres / (nat.x[1] - nat.x[0])
    v = gaussian_filter(np.where(seen, f, 0.0), sigma) / np.maximum(gaussian_filter(seen.astype(float), sigma), 1e-6)
    return np.where(seen, v, np.nan)


def on_map(nat, north, u, v):
    """An east and north wind (LAT_N, LON_1) as smoothed components along the map's x and y."""
    th = np.deg2rad(UD.LON_1) - np.deg2rad(nat.proj.proj4_params.get("lon_0", 0.0))
    s = 1.0 if north else -1.0
    x, y = u * np.cos(th) - s * v * np.sin(th), s * u * np.sin(th) + v * np.cos(th)
    for q in (x, y):
        q[-1] = q[-2].mean()  # the pole: east and north turn round it, x and y do not
    return smooth(nat, x), smooth(nat, y)


def strength_arrows(ax, nat, u, v, scale, key, apart=1.15e6):
    """Arrows of (u, v), `scale` m/s to the axes' width, with a key of `key` m/s below the map."""
    n = max(round(apart / (nat.x[1] - nat.x[0])), 1)
    at = np.s_[n // 2 :: n, n // 2 :: n]
    x, y = np.meshgrid(nat.x[at[1]], nat.y[at[0]])
    ok = np.isfinite(u[at]) & (np.hypot(x, y) < 0.92 * nat.x.max()) & (np.hypot(u[at], v[at]) > 0.15 * key)
    q = ax.quiver(
        x[ok], y[ok], u[at][ok], v[at][ok], color="#0b6e4f", pivot="mid", units="width", scale=scale, width=0.0068,
        headwidth=4, headlength=4.2, headaxislength=3.9, ec="white", lw=0.6, zorder=6,
    )  # fmt: skip
    ax.quiverkey(q, 0.9, 0.03, key, f"{key} m/s", labelpos="N", fontproperties={"size": 9})


def ageo_maps(m, M, hemi, valid, lead):
    """The 10 hPa ageostrophic wind over the speeding up it gives the wind, and its converging part over omega.
    Following the air, d|V|/dt = -V . grad(gz) / |V|: the ageostrophic wind across the height lines, times f."""
    g = M[m]
    k, h, north = at_day(g, valid), hemi_i(hemi), hemi == "nh"
    ua, va, uc, vc, z, w = g["ageo"][h, k].astype("float64")
    nat = native(north)
    f = 2 * 7.292e-5 * np.sin(np.deg2rad(UD.LAT_N if north else -UD.LAT_N))[:, None]
    x, y = np.deg2rad(UD.LON_1), np.deg2rad(UD.LAT_N if north else -UD.LAT_N)
    zx = np.gradient(np.pad(z, ((0, 0), (1, 1)), mode="wrap"), x[1] - x[0], axis=1)[:, 1:-1]
    zy = np.gradient(z, y, axis=0)
    ug = -zy * 9.80665 / (f * UD.A_EARTH)
    vg = zx * 9.80665 / (f * UD.A_EARTH * np.maximum(np.cos(y), 1e-9)[:, None])
    speed = np.maximum(np.hypot(ug + ua, vg + va), 5.0)
    gain = f * ((ug + ua) * vg - (vg + va) * ug) / speed * -86400.0
    gain[-1] = gain[-2].mean()
    sure = None
    if g["sd_w10"] is not None:
        n = len(g["members"])
        sure = np.abs(w) >= student_t.ppf(0.975, n - 1) * g["sd_w10"][h, k] / np.sqrt(n)
    fig = plt.figure(figsize=(10.4, 5.9), dpi=100)
    rects = [[0.015 + c * 0.5, 0.155, 0.47, 0.70] for c in (0, 1)]
    left = map_panel(
        fig, rects[0], north, z, smooth(nat, gain), 10.0, "Ageostrophic wind (arrows, m/s), 10 hPa", levels=G_LEV
    )
    strength_arrows(fig.axes[-1], nat, *on_map(nat, north, ua, va), 210, 20)
    right = map_panel(
        fig, rects[1], north, z, smooth(nat, w * 864.0), 10.0, "Divergent ageostrophic wind (arrows, m/s), 10 hPa", sure, levels=W10_LEV, cmap="PuOr_r"
    )  # fmt: skip
    strength_arrows(fig.axes[-1], nat, *on_map(nat, north, uc, vc), 62, 5)
    colour_bar(fig, left, [0.045, 0.105, 0.41, 0.022], ticks=G_LEV, label="acceleration along the flow, m/s per day")
    colour_bar(
        fig,
        right,
        [0.545, 0.105, 0.41, 0.022],
        ticks=W10_LEV,
        label="vertical velocity ω, hPa per day (positive: down)",
    )
    sub = "Ageostrophic wind: total minus geostrophic · black: geopotential height, dam"
    sub += " · hatched: ω not significant" if m in ENSEMBLES else ""
    heading(fig, run_title(M, m, hemi, valid, lead), sub, 0.015, 0.975)
    return fig


def sinking_maps(m, M, hemi, normal, valid, lead):
    """The 1 hPa temperature anomaly beside omega there, the pressure the air gains (sinking, positive) or loses in a
    day at the rate of the hour shown: what compresses and warms it."""
    g = M[m]
    k, h = at_day(g, valid), hemi_i(hemi)
    z, a, sure = map_fields(M, m, hemi, valid, normal)[1.0]
    nat = native(hemi == "nh")
    w, warm = smooth(nat, g["w"][h, k] * 864.0), smooth(nat, a)
    fig = plt.figure(figsize=(10.4, 5.9), dpi=100)
    rects = [[0.015 + c * 0.5, 0.155, 0.47, 0.70] for c in (0, 1)]
    shaded = map_panel(fig, rects[0], hemi == "nh", z, a, 1.0, "Temperature anomaly, 1 hPa", sure)
    sure_w = None
    if g["sd_w"] is not None:
        n = len(g["members"])
        sure_w = np.abs(g["w"][h, k]) >= student_t.ppf(0.975, n - 1) * g["sd_w"][h, k] / np.sqrt(n)
    motion = map_panel(
        fig,
        rects[1],
        hemi == "nh",
        z,
        w,
        1.0,
        "Vertical velocity ω, 1 hPa",
        sure_w,
        levels=W_LEV,
        cmap="PuOr_r",
        warm=warm,
    )
    colour_bar(fig, shaded, [0.045, 0.105, 0.41, 0.022], label="difference from the MERRA-2 2005–2019 normal, K")
    colour_bar(
        fig, motion, [0.545, 0.105, 0.41, 0.022], ticks=W_LEV, label="vertical velocity ω, hPa per day (positive: down)"
    )
    sub = "Red, blue lines: temperature anomaly of +10, −10 K · black: geopotential height, dam"
    sub += " · hatched: not significant" if m in ENSEMBLES else ""
    heading(fig, run_title(M, m, hemi, valid, lead), sub, 0.015, 0.975)
    return fig


def section_arrows(ax, x, levels, down, along, sure):
    """Arrows to the panel's own scale, centred on their place and smoothed over 2 deg: `down` is the ln p the air gains and `along` the degrees
    it moves toward larger x (level, place) in the time the panel's title gives; only where `sure` (None: everywhere)."""
    from scipy.ndimage import gaussian_filter1d

    lnp = np.log(np.array(levels))
    order = np.argsort(lnp)
    at_y, at_x = np.linspace(np.log(1.5), np.log(70), 8), np.arange(-56.0, x[-1], 7.5)

    def grid(f):
        cols = np.stack(
            [np.interp(at_x, x, row) for row in gaussian_filter1d(np.where(np.isfinite(f), f, 0.0), 2.0)[order]]
        )
        return np.stack([np.interp(at_y, lnp[order], c) for c in cols.T], axis=1)

    d, a = grid(down), grid(along)
    ok = (np.abs(d) > 0.03) & (True if sure is None else grid(sure.astype(float)) > 0.5)
    gx, gy = np.meshgrid(at_x, -at_y)
    ax.quiver(
        gx[ok], gy[ok], a[ok], -d[ok], color="#0b6e4f", angles="xy", scale_units="xy", scale=1, pivot="mid", units="inches",
        width=0.036, headwidth=3.6, headlength=3.8, headaxislength=3.5, minlength=0, minshaft=1.4, ec="white", lw=0.6,
        zorder=5,
    )  # fmt: skip


def isentrope_sections(m, M, hemi, valid, lead):
    """Isentropes across the pole and in the zonal mean: the day's, and the run's first day's dashed, over the temperature
    change between the two. Arrows on the zonal mean, for the models with a pressure velocity: the residual
    circulation, sinking and moving poleward. The slice has none: vertical motion there is mostly the wind through it
    following the wave, which rises again just downwind of the warmest air."""
    g = M[m]
    k, h = at_day(g, valid), hemi_i(hemi)
    moves = g["ores"] is not None
    p = np.array(g["levels"])[:, None] * 100.0
    y = -np.log(np.array(g["levels"]))
    cm = ListedColormap(plt.get_cmap("RdBu_r")(np.linspace(0.02, 0.98, len(C_SEC) + 1)))
    norm = BoundaryNorm(C_SEC, cm.N, extend="both")
    fig = plt.figure(figsize=(12.4, 6.6), dpi=100)
    side = ns(hemi)
    colat = 90.0 - UD.LAT_N
    for rect, name, x, title in (
        (
            [0.06, 0.2, 0.44, 0.64],
            "zonal",
            -colat,
            "Zonal mean" + moves * f" · arrows: the air's path over {RES_D} days",
        ),
        ([0.555, 0.2, 0.43, 0.64], "cut", np.concatenate([-colat, colat[-2::-1]]), "Across the pole, 90°E to 90°W"),
    ):
        ax = fig.add_axes(rect)
        T, T0 = g[name][h, k].astype("float64"), g[name][h, 0].astype("float64")
        shaded = ax.contourf(x, y, T - T0, levels=C_SEC, cmap=cm, norm=norm, extend="both")
        isentropes(ax, x, g["levels"], T0, label=False, colors=MUTED, linewidths=1.0, linestyles="--")
        isentropes(ax, x, g["levels"], T, linewidths=1.5)
        if moves and name == "zonal":
            down = g["ores"][h, k] / p * 86400.0 * RES_D
            along = np.rad2deg(g["vres"][h, k] / UD.A_EARTH) * 86400.0 * RES_D
            sure = None
            if g["sd_ores"] is not None:
                n = len(g["members"])
                sure = np.abs(g["ores"][h, k]) >= student_t.ppf(0.975, n - 1) * g["sd_ores"][h, k] / np.sqrt(n)
            section_arrows(ax, x, g["levels"], down, along, sure)
        ends = (-60, 60) if name == "cut" else (-60, 0)
        ax.set_xlim(*ends)
        ax.set_xticks(np.arange(ends[0], ends[1] + 1, 15 if name == "zonal" else 30))
        ax.set_xticklabels([f"{90 - abs(int(t))}°{side}" for t in ax.get_xticks()])
        if name == "cut":
            ax.axvline(0, color=INK, lw=0.8, ls=":")
        ax.set_ylim(y[0], y[-1])
        ticks = [t for t in (100, 50, 30, 20, 10, 5, 3, 2, 1) if t >= min(g["levels"])]
        ax.set_yticks(-np.log(ticks))
        ax.set_yticklabels([f"{t:g}" for t in ticks])
        ax.tick_params(labelsize=8.5, colors=INK)
        ax.set_title(title, loc="left", fontsize=11, fontweight="bold", color=INK)
        if name == "zonal":
            ax.set_ylabel("hPa", fontsize=9.5, color=INK)
    first = "the analysis" if g["days"][0] == 0 else f"day {g['days'][0]}"
    colour_bar(fig, shaded, [0.25, 0.09, 0.5, 0.022], ticks=C_SEC, label=f"temperature change since {first}, K")
    heading(
        fig,
        run_title(M, m, hemi, valid, lead),
        f"Solid: isentropes (potential temperature, K) on this day · dashed: the same isentropes at {first}",
        0.015,
        0.975,
    )
    return fig


def pole_sections(m, M, hemi, valid, lead):
    """The residual circulation on four slices across the pole, 1000 to 1 hPa: its streamlines over the warming its
    vertical part gives."""
    g = M[m]
    k, h = at_day(g, valid), hemi_i(hemi)
    x = np.arange(-UD.POLE_REACH, UD.POLE_REACH + 1.0)
    levels = np.array(UD.POLE_LEVELS)
    y = -np.log(levels)
    fine = np.linspace(y[0], y[-1], 70)  # streamplot wants even steps
    cm = ListedColormap(plt.get_cmap("RdBu_r")(np.linspace(0.02, 0.98, len(Q_LEV) + 1)))
    norm = BoundaryNorm(Q_LEV, cm.N, extend="both")
    ticks = [1000, 500, 200, 100, 50, 20, 10, 5, 2, 1]
    fig = plt.figure(figsize=(12.4, 10.2), dpi=100)

    def even(f):
        return np.stack([np.interp(fine, y, c) for c in f.T], axis=1)

    for n, lon in enumerate(UD.POLE_LON):
        ax = fig.add_axes([0.06 + 0.49 * (n % 2), 0.535 - 0.405 * (n // 2), 0.435, 0.335])
        w, v, q = g["pole"][h, k, n].astype("float64")
        ground = -np.log(g["pole_ps"][h, k, n])
        shaded = ax.contourf(x, y, q, levels=Q_LEV, cmap=cm, norm=norm, extend="both")
        if g["sd_pole"] is not None:
            count = len(g["members"])
            sure = np.abs(q) >= student_t.ppf(0.975, count - 1) * g["sd_pole"][h, k, n] / np.sqrt(count)
            with plt.rc_context({"hatch.linewidth": 0.5, "hatch.color": "#6f6b64"}):
                ax.contourf(x, y, sure.astype(float), levels=[-1, 0.5], colors="none", hatches=["////"])
        # degrees and scale heights a day: the lines run along the motion as the panel is drawn
        along, up = even(np.rad2deg(v / UD.A_EARTH) * 86400.0), even(-w / (levels[:, None] * 100.0) * 86400.0)
        under = fine[:, None] < ground
        along, up = np.ma.array(along, mask=under), np.ma.array(up, mask=under)
        ax.streamplot(x, fine, along, up, color=INK, density=(1.0, 1.15), linewidth=1.2, arrowsize=1.3)
        ax.fill_between(x, y[0], np.maximum(ground, y[0]), color="#8d877d", lw=0, zorder=4)
        ax.axvline(0, color=INK, lw=0.8, ls=":")
        ax.set_xlim(x[0], x[-1])
        ax.set_ylim(y[0], y[-1])
        ax.set_yticks(-np.log(ticks), [str(t) for t in ticks])
        ax.set_xticks(range(-40, 41, 20), [f"{90 - abs(t)}°{ns(hemi)}" for t in range(-40, 41, 20)])
        ax.tick_params(labelsize=8.5, colors=INK)
        far = "180°" if lon == 0 else f"{180 - lon}°W"
        ax.set_title(
            f"{lon}°{'E' if lon else ''} (left) to {far} (right)", loc="left", fontsize=11, fontweight="bold", color=INK
        )
        if n % 2 == 0:
            ax.set_ylabel("hPa", fontsize=9.5, color=INK)
    label = "temperature tendency from the residual vertical velocity ω*, K per day"
    colour_bar(fig, shaded, [0.25, 0.055, 0.5, 0.015], ticks=Q_LEV, label=label)
    sub = (
        "Three-day mean, smoothed · lines: streamlines of the residual circulation (v*, ω*) in the slice"
        + " · hatched: ω* not significant" * (m in ENSEMBLES)
    )
    fig.suptitle(
        run_title(M, m, hemi, valid, lead), x=0.015, y=0.985, ha="left", fontsize=12.5, fontweight="bold", color=INK
    )
    fig.text(0.015, 0.945, sub, fontsize=9, color=MUTED)
    return fig


def write_loop(d: Path, init, days, draw):
    """The frames draw(valid, lead) gives for each day of a run, and their manifest entries."""
    d.mkdir(parents=True, exist_ok=True)
    for old in d.glob("F*.webp"):
        old.unlink()
    frames = []
    for day in days:
        valid = init + pd.Timedelta(days=int(day))
        lead = "analysis" if day == 0 else f"day {day}"
        fig = draw(valid, lead)
        fp = d / f"F{day:02d}.webp"
        # loop frames: WebP q65 m6
        fig.savefig(fp, format="webp", facecolor="white", pil_kwargs={"quality": 65, "method": 6})
        plt.close(fig)
        label = f"{lead} · {valid:%a %d %b %H}Z"
        frames.append({"idx": len(frames), "file": fp.name, "date": f"{valid:%Y-%m-%d}", "label": label})
    return frames


# -------------------------------------------------------------------------------------------------------- main ---
def summary(M, tail, clim):
    doc = {
        "source": "upperstrat.py: GEFS/GFS (NOAA S3), AIFS-SUBS (ECMWF model, run by this site), GDPS (MSC Datamart), GEOS FP (NASA GMAO NCCS OPeNDAP); "
        "MERRA-2 climatology; raw model output, not drift-corrected",
        "levels_shown": JSON_LEVELS,
        "climatology": {h: clim.attrs.get(h) for h in UD.HEMIS},
        "models": {},
    }
    for m in M:
        g = M[m]
        e = {
            "init": f"{g['init']:%Y-%m-%d %H}Z",
            "members": len(g["members"]),
            "last_day": int(g["days"][-1]),
            "levels": g["levels"],
            "note": g["note"],
            "hemis": {},
        }
        for hemi in UD.HEMIS:
            e["hemis"][hemi] = {}
            for var in ("u60", "capT"):
                e["hemis"][hemi][var] = {}
                for L in JSON_LEVELS:
                    if L not in g["levels"]:
                        continue
                    row = {}
                    for day in sorted({0, 5, 10, int(g["days"][-1])}):
                        if day not in g["days"]:
                            continue
                        a = g[var][hemi_i(hemi), :, list(g["days"]).index(day), g["levels"].index(L)]
                        vd = g["init"] + pd.Timedelta(days=day)  # init hour kept: a 12Z run verifies at 12Z
                        c = clim.at(hemi, var, "mean", [vd], L)[0]
                        r = {
                            "valid": f"{vd:%Y-%m-%d}",
                            "value": round(float(a.mean() if m in ENSEMBLES else a[0]), 2),
                            "clim_mean": round(float(c), 2) if np.isfinite(c) else None,
                        }
                        if m in ENSEMBLES:
                            r.update(
                                p10=round(float(np.percentile(a, 10)), 2),
                                p90=round(float(np.percentile(a, 90)), 2),
                                frac_below_0=round(float((a < 0).mean()), 3),
                            )
                        row[f"d{day}"] = r
                    e["hemis"][hemi][var][f"{L:g}"] = row
        doc["models"][m] = e
    if tail:
        last = tail["nh"]["u60"].index[-1]
        doc["analysis_tail"] = {
            "last_day": f"{last:%Y-%m-%d}",
            "days": len(tail["nh"]["u60"]),
            **{
                h: {
                    v: {f"{L:g}": round(float(tail[h][v][L].iloc[-1]), 2) for L in JSON_LEVELS} for v in ("u60", "capT")
                }
                for h in UD.HEMIS
            },
        }
    return doc


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(HERE / "data" / "upperstrat"))
    ap.add_argument("--out", default=str(REPO / "assets" / "sst"))
    ap.add_argument("--tail", default=str(REPO / "assets" / "sst" / "data" / "upperstrat_tail.json"))
    ap.add_argument("--only", default="", help="comma list of ts,sec,maps (default all)")
    a = ap.parse_args()
    out = Path(a.out)
    out = out if out.is_absolute() else REPO / out
    only = set(a.only.split(",")) if a.only else {"ts", "sec", "maps"}
    M = load_models(Path(a.data))
    if not M:
        log("no model data at all; nothing rendered")
        return 1
    tail = load_tail(Path(a.tail))
    clim = Clim()
    (out / "data").mkdir(parents=True, exist_ok=True)
    own = [m for m in OWN if m in M]
    for hemi in UD.HEMIS:
        if "ts" in only:
            render_ts(M, tail, clim, hemi, out / f"upperstrat_ts_all_{hemi}.webp")
        for m in own if "sec" in only else ():
            render_sec(M, tail, clim, m, hemi, out / f"upperstrat_sec_{m}_{hemi}.webp")
    if "maps" in only:
        mpath = out / "anim" / "upperstrat_maps_manifest.json"
        man = json.loads(mpath.read_text()) if mpath.exists() else {"regions": {}}
        man.update({"ver": f"{max(M[m]['init'] for m in M):%Y%m%d%H}", "selectorLabel": "Model"})
        man["default"] = "upperstrat_gefs_nh"
        man["regions"] = {k: v for k, v in man["regions"].items() if k.split("_")[-2] in MAPPED}
        normal = Normal()
        for m, hemi in itertools.product([m for m in MAPPED if m in M and M[m]["maps"] is not None], UD.HEMIS):
            loops = {"": partial(model_maps, m, M, hemi, normal)}
            if M[m]["cut"] is not None:
                loops["isen_"] = partial(isentrope_sections, m, M, hemi)
            if M[m]["w"] is not None:
                loops["sink_"] = partial(sinking_maps, m, M, hemi, normal)
                loops["ageo_"] = partial(ageo_maps, m, M, hemi)
            if M[m]["pole"] is not None:
                loops["pole_"] = partial(pole_sections, m, M, hemi)
            for kind, draw in loops.items():
                key = f"upperstrat_{kind}{m}_{hemi}"
                held = man["regions"].get(key, {}).get("n_frames", 0)
                if m == "gefs" and len(M[m]["days"]) < held:
                    log(f"  {key} keeps its {held} frames (this run is shorter)")
                    continue
                fr = write_loop(out / "anim" / key, M[m]["init"], M[m]["days"], draw)
                name = f"{NAME[m]}, {hemi_word(hemi)} Hemisphere"
                man["regions"][key] = {"label": name, "n_frames": len(fr), "frames": fr}
                log(f"  {key}: {len(fr)} frames")
        mpath.parent.mkdir(parents=True, exist_ok=True)
        mpath.write_text(json.dumps(man))
    (out / "data" / "upperstrat.json").write_text(json.dumps(summary(M, tail, clim), separators=(",", ":")))
    log(f"wrote {out / 'data' / 'upperstrat.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
