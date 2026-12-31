#!/usr/bin/env python3
"""Render the GEPS subseasonal anomaly maps for North and South America.

Three views of the same de-drifted anomalies:
  daily   one frame per lead day 1-35, for the site's frame player
  weekly  week 1-5 means as a single panel figure
  change  weekly means of this cycle minus the previous extended cycle, on
          the valid days both forecast (see change())

Anomalies come from forecast.py: forecast minus the GEPS8 hindcast climatology
at the SAME lead, so the model's own drift is removed rather than being read as
signal.

One deliberate asymmetry between fields. Height carries a real climate offset
between the 2001-2020 hindcast epoch and today — a flat +16 to +17 m at every
lead, measured — which would sit over every map as a uniform ridge. For z500 the
per-lead global mean is therefore removed so the CIRCULATION shows. For t2m and
precipitation the raw anomaly is kept, because there the departure from the
2001-2020 climate is part of what you want to see. Both choices are stated on
the figures.

(That offset used to be measured as +17 m at day 1 GROWING to +34 m by day 35.
The growth was not climate: it was forecast.py reading the start-indexed
climatology at the valid day-of-year, so long leads were differenced against
runs started weeks later. Fixed 2026-08-29; the residual is flat, as a climate
offset should be.)

    python render_maps.py --cycle 20260827
"""

from __future__ import annotations

import sys
import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))

import house
import subx_maps as SM

house.apply()
import cartopy.crs as ccrs
import cartopy.feature as cfeature

import sys


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import paths
import archive
import refpack  # (noleap_doy: the day-of-year key)

LIVE = paths.LIVE
FIGS = paths.FIGS

DOMAINS = dict(SM.DOMAINS)
# tag -> (title, units, colourmap, remove per-lead global mean, scale factor)
# The global mean is removed only for height, where the 2001-2020-to-now climate
# trend would otherwise sit over every map as a uniform ridge. Everywhere else the
# raw anomaly is the quantity of interest.
# OLR uses BrBG_r so NEGATIVE anomaly (enhanced convection) reads green, the
# convention used on MJO diagnostics.
FIELDS = {
    "t2m": ("2 m temperature", "°C", "RdBu_r", False, 1.0),
    "pr": ("Precipitation", "mm/day", "BrBG", False, 86400.0),
    "zg500": ("500 hPa height", "m", "RdBu_r", True, 1.0),
    # demean: the live operational GEPS radiates 7.6-8.4 W/m2 less than the
    # GEPS8 reforecast the climatology was built on — flat across all 35 leads, so
    # it is a model-version offset, not signal, and it tinted every map green.
    "olr": ("Outgoing longwave", "W m⁻²", "BrBG_r", True, 1.0),
    "u850": ("850 hPa zonal wind", "m/s", "PuOr_r", False, 1.0),
    "u200": ("200 hPa zonal wind", "m/s", "PuOr_r", False, 1.0),
    "v850": ("850 hPa meridional wind", "m/s", "PuOr_r", False, 1.0),
    "v200": ("200 hPa meridional wind", "m/s", "PuOr_r", False, 1.0),
    "mslp": ("Mean sea-level pressure", "hPa", "RdBu_r", False, 0.01),
}
# Re-basing 2001-2020 -> 1991-2020.
#
# The hindcast only spans 2001-2020, so the model's 1991-2020 climatology does not
# exist and has to be ESTIMATED. It is estimated by shifting the model climatology
# by the observed change between the two periods:
#
#     M_1991-2020  ~=  M_2001-2020 + [ ERA5_1991-2020 - ERA5_2001-2020 ]
#
# so the anomaly becomes  [F(L) - M(L)] - [ERA5_9120 - ERA5_0120].
#
# Note what this deliberately does NOT do. Differencing straight against ERA5
# would also be "vs 1991-2020", but it puts the model's mean BIAS back into the
# anomaly — measured here at +0.55 mm/day for precipitation and +9.7 W/m2 for
# outgoing longwave, which would swamp the signal. Re-basing keeps the bias and
# drift removal that the hindcast provides and changes only the reference period,
# which is a small, smooth, physical correction: two decades of climate change.
# Only the DIFFERENCE of the two ERA5 normals is ever used, so the reference ships it precomputed
# (make_reference.py -> era5_shift.nc: 1 deg lat/lon for the surface fields, 1.5 deg lat_u/lon_u for the rest).
ERA5_SHIFT = "era5_shift.nc"
BASE_FROM, BASE_TO = (2001, 2020), (1991, 2020)
# the animator loops these, per domain, in this order
ANIM_ORDER = ["t2m", "pr", "mslp", "zg500", "olr", "u850", "u200", "v850", "v200"]
WEEKS = [(1, 7), (8, 14), (15, 21), (22, 28), (29, 35)]


def reref(tag: str, a, base: pd.Timestamp):
    """Shift an anomaly from the 2001-2020 model base onto the 1991-2020 normal.

    The hindcast spans 2001-2020 only, so the model's 1991-2020 climatology does
    not exist. It is estimated as M_9120 ~= M_0120 + (ERA5_9120 - ERA5_0120), which
    makes the anomaly

        [F(L) - M_0120(L)]  -  (ERA5_9120 - ERA5_0120)

    — the existing drift- and bias-corrected anomaly, minus the observed change
    between the two reference periods. Only the period moves; the model's own bias
    stays removed, which is the whole value of having a hindcast. Differencing
    straight against ERA5 would also be "vs 1991-2020" but would hand the bias back
    (+0.55 mm/day on precipitation, +9.7 W/m2 on outgoing longwave)."""
    q = paths.CLIM / ERA5_SHIFT
    if not q.exists():
        raise SystemExit(f"need {q} — the geps-ref reference set (make_reference.py)")
    es = xr.open_dataset(q)
    if tag not in es:
        es.close()
        return None
    d = es[tag].load()  # observed period change, ERA5 BASE_TO minus BASE_FROM
    if "lat_u" in d.dims:
        d = d.rename({"lat_u": "lat", "lon_u": "lon"})
    dw = xr.concat(
        [d.isel(doy=-1).assign_coords(doy=d.doy[-1] - 365), d, d.isel(doy=0).assign_coords(doy=d.doy[0] + 365)],
        dim="doy",
    )
    step = float(d.lon[1] - d.lon[0])
    dw = xr.concat([dw, dw.isel(lon=0).assign_coords(lon=float(dw.lon[-1]) + step)], dim="lon")  # close the seam
    lat = "latitude" if "latitude" in a.dims else "lat"
    lon = "longitude" if "longitude" in a.dims else "lon"
    tgt_lat, tgt_lon = a[lat].values, np.sort(a[lon].values % 360)
    out = []
    for L in a.L.values:
        v = base + pd.Timedelta(days=int(L) - 1)  # day L (the 24 h ending at L) is the UTC day base + L - 1
        o = (
            dw.interp(doy=float(refpack.noleap_doy(v)))
            .rename({"lat": lat, "lon": lon})
            .interp({lat: tgt_lat, lon: tgt_lon})
        )
        out.append(-o.values)  # subtract the period change
    es.close()
    r = xr.DataArray(np.stack(out), dims=a.dims, coords=a.coords)
    if bool(np.isnan(r.values).any()):
        raise SystemExit(f"{tag}: NaN in the re-basing — check the seam wrap")
    return r


def load_fc(tag: str, cycle: str):
    """The ensemble-mean field itself, for contouring over the anomaly."""
    p = LIVE / f"geps_live_{tag}_{cycle}.nc"
    if not p.exists() or tag not in SM.CONTOUR:
        return None
    d = xr.open_dataset(p)
    return d[f"{tag}_fc"] * FIELDS[tag][4]


def load(tag: str, cycle: str, base_kind: str = "model", base=None):
    p = LIVE / f"geps_live_{tag}_{cycle}.nc"
    if p.exists():
        a = xr.open_dataset(p)[f"{tag}_anom"]
    else:
        # an earlier cycle (the change panels): its compact 1 deg archive, rebuilt onto the 0.5 deg grid exactly as
        # forecast.anomaly did (archive.py)
        a = archive.load_anom(tag, cycle)
        if a is None:
            return None
    _, _, _, demean, scale = FIELDS[tag]
    if base_kind == "era5":
        r = reref(tag, a, base)
        if r is None:
            print(f"    {tag}: no ERA5 normal — staying on the model base")
        else:
            a = a + r
    if demean and "global_mean" in a.coords:
        a = a - xr.DataArray(a.global_mean.values, dims="L", coords={"L": a.L})
    return a * scale


def _panel(ax, a, dom, levels, cmap, over=None, clev=None, clw=0.5):
    return SM.panel(ax, a.latitude.values, a.longitude.values, a.values, dom, levels, cmap, over, clev, clw)


def in_view(a, dom):
    """The rows of a the view needs."""
    return a.isel(latitude=SM.in_view(a.latitude.values, dom))


def previous_cycle(tag: str, cycle: str) -> str | None:
    """The newest archived cycle older than `cycle` for this field."""
    have = sorted(
        {q.name.split("_")[-1][:8] for q in LIVE.glob(f"geps_live_{tag}_*.nc")}
        | set(archive.cycles(f"geps_anom1_{tag}"))
    )
    older = [c for c in have if c < cycle]
    return older[-1] if older else None


def change(tag, cycle, base, base_kind="model", only=None, prev=None):
    """Weekly means of (this cycle - previous cycle) on the COMMON valid days.

    The previous extended cycle started 3 or 4 days earlier (Mon/Thu), so its
    forecast for a given calendar day sits at a longer lead. Both anomalies are
    aligned on the VALID date and differenced where both exist: with a 3-day
    gap that is this cycle's days 1-32, so week 5 is a 4-day mean and says so
    in its title. Nothing is drawn where only one cycle has a forecast — a
    partial week padded with zeros would read as "no change" where the truth
    is "no comparison". Same colour map as the field, symmetric scale from the
    differences themselves."""
    prev = prev or previous_cycle(tag, cycle)
    if prev is None:
        print(f"  {tag}: no earlier cycle archived — no change panel")
        return []
    a = load(tag, cycle, base_kind, base)
    pbase = pd.Timestamp(prev)
    b = load(tag, prev, base_kind, pbase)
    if a is None or b is None:
        return []
    gap = int((base - pbase).days)
    # previous cycle's lead for this cycle's day L is L + gap
    common = [int(L) for L in a.L.values if (int(L) + gap) in {int(x) for x in b.L.values}]
    if not common:
        print(f"  {tag}: no common valid days with {prev}")
        return []
    bb = b.sel(L=[L + gap for L in common]).assign_coords(L=common)
    d = a.sel(L=common) - bb
    title, unit, cmap, _, _ = FIELDS[tag]
    out = []
    for key, dom in DOMAINS.items():
        if only and key != only:
            continue
        sub = in_view(d, dom)
        weeks = []
        for w0, w1 in WEEKS:
            days = [L for L in common if w0 <= L <= w1]
            if not days:
                continue
            weeks.append((w0, days[-1], len(days), sub.sel(L=days).mean("L")))
        levels = SM.bands(
            SM.limit([m.values for *_, m in weeks], sub.latitude, sub.longitude, dom, tag), tag, change=True
        )
        proj = SM.projection(dom)
        stack = dom.get("stack", False)
        fig, rects, cax_rect, note_y, title_y = SM.weekly_grid(dom, len(weeks))
        for i, ((w0, w1, nd, mn), rect) in enumerate(zip(weeks, rects)):
            ax = fig.add_axes(rect, projection=proj)
            mesh = _panel(ax, mn, dom, levels, cmap)
            d0 = base + pd.Timedelta(days=w0 - 1)
            d1 = base + pd.Timedelta(days=w1 - 1)
            part = f" ({nd} common days)" if nd < 7 else ""
            ax.set_title(
                (
                    f"Week {i + 1}   {d0:%b %d} – {d1:%b %d}{part}"
                    if stack
                    else f"Week {i + 1}{part}\n{d0:%b %d} – {d1:%b %d}"
                ),
                fontsize=10.5,
                fontweight="bold",
                pad=4,
                loc="left" if stack else "center",
            )
        SM.colorbar(fig, mesh, fig.add_axes(cax_rect), f"{title}: this run minus previous run ({unit})")
        fig.suptitle(
            f"{dom['label']} — {title}, change vs previous run · GEPS init {base:%Y-%m-%d} minus {pbase:%Y-%m-%d}",
            fontsize=13.5,
            fontweight="bold",
            y=title_y,
            va="top",
        )
        fig.text(
            0.5,
            note_y,
            f"weekly means over the valid days both cycles forecast (days 1–{common[-1]} of this run)",
            ha="center",
            va="bottom",
            fontsize=8.5,
            color="#6f6b64",
        )
        FIGS.mkdir(parents=True, exist_ok=True)
        p = FIGS / f"geps_{key}_{tag}_change.webp"
        fig.savefig(p, dpi=dom.get("dpi", SM.DPI), facecolor="white", pil_kwargs={"quality": 82, "method": 6})
        plt.close(fig)
        out.append(p.name)
        print(f"  {p.name}")
    return out


TC = paths.TC_REF
# The skill test of a gridpoint anomaly correlation r: one-sided t-test of r > 0 at ALPHA on N_EFF - 2 degrees of
# freedom, and a Benjamini-Hochberg discovery at FDR_Q over its map. N_EFF is the number of hindcast YEARS, not the
# ~1,100 pairs behind r: the starts are 1-3 days apart, so their weekly windows overlap, and a season can be no more
# dependent than one sample a year - the count of years bounds the effective sample size without an estimate of the
# serial correlation (one-sided 5 % at 20 years: r >= 0.378). The GEFS page (gefs_skill.noskill) tests the same way.
ALPHA = 0.05
FDR_Q = 0.10
N_EFF = 20  # 2001-2020
TEST_NOTE = f"one-sided {ALPHA:.0%}, {N_EFF} hindcast yrs, FDR {FDR_Q:.2f}"
NO_TRUTH = "#a6a29a"  # the light cross-hatching where there is nothing to verify against


def noskill(r, n_eff=N_EFF):
    """True where a finite r is NOT significant skill (the test above); a map is the last two axes, NaN (no truth)
    is never flagged."""
    from quantmet.stats import benjamini_hochberg
    from scipy.stats import t as tdist

    r = np.asarray(r, dtype=float)
    df = n_eff - 2
    ok = np.isfinite(r)
    with np.errstate(invalid="ignore", divide="ignore"):
        p = np.where(ok, tdist.sf(r * np.sqrt(df / np.clip(1.0 - r * r, 1e-12, None)), df), np.nan)
    maps = p.reshape(-1, *p.shape[-2:]) if p.ndim >= 2 else p[None]
    disc = np.stack([benjamini_hochberg(m, FDR_Q) for m in maps]).reshape(p.shape)
    return ok & ~(disc & (p <= ALPHA))


def skill_mask(tag, base):
    """(lat, lon, r, noskill), r and noskill (week, lat, lon), from
    hindcast_maps.py for this init month; None if the field was never
    scored."""
    q = TC / f"map_skill_{tag}.nc"
    if not q.exists():
        return None
    ds = xr.open_dataset(q)
    if ds.attrs.get("dedrift") != "leave-one-year-out":
        print(f"::warning::{q.name} is scored in sample - no skill mask (rebuild hindcast_maps.py)")
        return None
    r = ds["r"].sel(month=base.month).values  # (week, lat, lon)
    return ds.lat.values, ds.lon.values, r, noskill(r)


def mark_skill(ax, mask, i):
    """Dot a weekly panel where the hindcast says the week has significant skill (house.stipple), and cross-hatch
    it, light, where there is no verification data at all (xxxx): the map's colours show everywhere."""
    lat, lon, r, ns = mask
    house.stipple(ax, lon, lat, np.isfinite(r[i]) & ~ns[i], transform=ccrs.PlateCarree())
    none = ~np.isfinite(np.concatenate([r[i], r[i][:, :1]], axis=1))
    if none.any():
        cs = ax.contourf(np.r_[lon, 360.0], lat, none.astype(float), levels=[0.5, 1.5], colors="none",
                         hatches=["xxxx"], transform=ccrs.PlateCarree())  # fmt: skip
        cs.set_edgecolor(NO_TRUTH)
        cs.set_linewidth(0.0)


def weekly(tag, cycle, base, base_kind="model", only=None, masked=False):
    a = load(tag, cycle, base_kind, base)
    if a is None:
        return []
    mask = skill_mask(tag, base) if masked else None
    if masked and mask is None:
        return []
    fc = load_fc(tag, cycle)
    title, unit, cmap, demean, _ = FIELDS[tag]
    out = []
    for key, dom in DOMAINS.items():
        if only and key != only:
            continue
        sub = in_view(a, dom)
        means = [sub.sel(L=slice(w0, w1)).mean("L") for w0, w1 in WEEKS]
        fcm = None
        if fc is not None:
            fsub = fc.sel(latitude=sub.latitude)
            fcm = [fsub.sel(L=slice(w0, w1)).mean("L").values for w0, w1 in WEEKS]
        levels = SM.bands(SM.limit([m.values for m in means], sub.latitude, sub.longitude, dom, tag), tag)
        proj = SM.projection(dom)
        stack = dom.get("stack", False)
        fig, rects, cax_rect, note_y, title_y = SM.weekly_grid(dom, len(WEEKS))
        for i, ((w0, w1), mn) in enumerate(zip(WEEKS, means)):
            ax = fig.add_axes(rects[i], projection=proj)
            clev, clw = SM.CONTOUR.get(tag, (None, 0.5))
            mesh = _panel(ax, mn, dom, levels, cmap, over=(fcm[i] if fcm else None), clev=clev, clw=clw)
            if mask is not None:
                mark_skill(ax, mask, i)
            d0 = base + pd.Timedelta(days=w0 - 1)
            d1 = base + pd.Timedelta(days=w1 - 1)
            ax.set_title(
                f"Week {i + 1}   {d0:%b %d} – {d1:%b %d}" if stack else f"Week {i + 1}\n{d0:%b %d} – {d1:%b %d}",
                fontsize=10.5,
                fontweight="bold",
                pad=4,
                loc="left" if stack else "center",
            )
        SM.colorbar(
            fig,
            mesh,
            fig.add_axes(cax_rect),
            f"{title} anomaly vs 1991\u20132020 ({unit})"
            + ("   ·   contours: ensemble mean" if tag in SM.CONTOUR else ""),
        )
        # Only note the thing a reader cannot infer from the colourbar. The
        # colourbar already says "anomaly"; what the anomaly is measured against
        # belongs on the page, not repeated on every figure. The global-mean
        # removal DOES need saying, because it changes what the numbers mean.
        note = "global mean removed per lead" if demean else ""
        if mask is not None:
            note = (
                (note + "   ·   " if note else "")
                + f"dots: significant hindcast skill for this week and season ({TEST_NOTE})"
                + ("; cross-hatched: no gauge truth (ocean)" if tag == "pr" else "")
            )
        fig.suptitle(
            f"{dom['label']} — {title}, weekly means · GEPS init {base:%Y-%m-%d}",
            fontsize=15,
            fontweight="bold",
            y=title_y,
            va="top",
        )
        if note:
            fig.text(0.5, note_y, note, ha="center", va="bottom", fontsize=8.5, color="#6f6b64")
        FIGS.mkdir(parents=True, exist_ok=True)
        p = FIGS / f"geps_{key}_{tag}_weekly{'_masked' if mask is not None else ''}.webp"
        fig.savefig(p, dpi=dom.get("dpi", SM.DPI), facecolor="white", pil_kwargs={"quality": 82, "method": 6})
        plt.close(fig)
        if dom.get("single") and mask is None:
            clev, clw = SM.CONTOUR.get(tag, (None, 0.5))
            for i, ((w0, w1), mn) in enumerate(zip(WEEKS, means)):
                d0, d1 = (base + pd.Timedelta(days=w - 1) for w in (w0, w1))
                SM.week_map(
                    dom,
                    mn.latitude.values,
                    mn.longitude.values,
                    mn.values,
                    levels,
                    cmap,
                    f"{dom['label']} — {title} anomaly, GEPS init {base:%Y-%m-%d}\nWeek {i + 1}, {d0:%b %d} – {d1:%b %d}",
                    SM.loop_label(tag, unit),
                    FIGS / f"geps_{key}_{tag}_w{i + 1}.webp",
                    over=fcm[i] if fcm else None,
                    clev=clev,
                    clw=clw,
                )
        out.append(p.name)
        print(f"  {p.name}")
    return out


def daily(tag, cycle, base, base_kind="model", only=None):
    a = load(tag, cycle, base_kind, base)
    if a is None:
        return {}
    fc = load_fc(tag, cycle)
    title, unit, cmap, _demean, _ = FIELDS[tag]
    man = {}
    for key, dom in DOMAINS.items():
        if only and key != only:
            continue
        sub = in_view(a, dom)
        fsub = fc.sel(latitude=sub.latitude) if fc is not None else None
        clev, clw = SM.CONTOUR.get(tag, (None, 0.5))
        levels = SM.bands(SM.limit(sub.values, sub.latitude, sub.longitude, dom, tag), tag)
        # flat "<domain>_<field>" directories, not nested: the site's frame player
        # only routes a base ending in /anim to the frames branch, so the region id
        # has to carry the domain (see sst_anim.html ON_FRAMES_BRANCH)
        d = FIGS / "anim" / f"{key}_{tag}"
        d.mkdir(parents=True, exist_ok=True)
        frames = []
        for i, L in enumerate(sub.L.values):
            fig, ax, cax = SM.loop_figure(dom)
            mesh = _panel(
                ax,
                sub.sel(L=L),
                dom,
                levels,
                cmap,
                over=(fsub.sel(L=L).values if fsub is not None else None),
                clev=clev,
                clw=clw,
            )
            valid = base + pd.Timedelta(days=int(L) - 1)
            ax.set_title(
                f"{dom['label']} — {title} anomaly\nGEPS init {base:%b %d} · day {int(L)}, valid {valid:%a %d %b}",
                fontsize=11,
                fontweight="bold",
                pad=6,
            )
            SM.colorbar(
                fig,
                mesh,
                cax,
                SM.loop_label(tag, unit),
                9,
            )
            f = d / f"F{i:02d}.webp"
            # loop frames: WebP q65 method 6 (2026-10-05 encode study: ~30-35 % fewer bytes than q82, text/contours/colour bars unchanged at 1x)
            fig.savefig(
                f, dpi=dom.get("loop_dpi", SM.LOOP_DPI), facecolor="white", pil_kwargs={"quality": 65, "method": 6}
            )
            plt.close(fig)
            frames.append(
                {"idx": i, "file": f.name, "date": valid.strftime("%Y-%m-%d"), "label": f"day {int(L)} · {valid:%b %d}"}
            )
        man[f"{key}_{tag}"] = {"label": title, "frames": frames}
        print(f"  {key}_{tag}: {len(frames)} frames")
    return man


def _job(spec):
    """One (field, domain) unit of work, run in its own process.

    The unit is a whole field/domain rather than a single frame: each worker
    opens the one netCDF it needs and renders all 35 leads, so the only thing
    crossing the process boundary is the small manifest that comes back. Frame-
    level tasks would pickle the field array 35 times for no gain.

    Rendering is the only part of the daily cycle worth parallelising — the
    downloads are network-bound and adding processes there just contends.
    """
    tag, key, cycle, base, base_kind, skip_daily, prev = spec
    import matplotlib

    matplotlib.use("Agg")
    weekly(tag, cycle, base, base_kind, only=key)
    weekly(tag, cycle, base, base_kind, only=key, masked=True)  # no-op without a skill file
    change(tag, cycle, base, base_kind, only=key, prev=prev)
    if skip_daily:
        return {}
    return daily(tag, cycle, base, base_kind, only=key)


def fetch_features() -> None:
    """The coastlines, borders and states the maps draw, on disk before the render processes start: cartopy downloads
    a missing Natural Earth shapefile on first use, and processes doing that at once read each other's half-written
    files (struct.error in shapefile.py)."""
    for feature in (cfeature.COASTLINE, cfeature.BORDERS, cfeature.STATES):
        next(iter(feature.with_scale("50m").geometries()), None)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cycle", required=True)
    ap.add_argument("--tags", default=",".join(FIELDS))
    ap.add_argument("--skip-daily", action="store_true")
    ap.add_argument("--workers", type=int, default=8, help="render processes; frames are independent so this scales")
    ap.add_argument("--domains", default=",".join(DOMAINS), help="restrict to some domains, e.g. --domains glb")
    ap.add_argument(
        "--prev",
        help="cycle to difference against for the change panels (default: the newest archived cycle before --cycle)",
    )
    ap.add_argument(
        "--base",
        default="era5",
        choices=("model", "era5"),
        help="anomaly reference: the ERA5 1991-2020 WMO normal (default) or the raw GEPS hindcast base",
    )
    a = ap.parse_args()
    base = pd.Timestamp(a.cycle)
    want = [d.strip() for d in a.domains.split(",") if d.strip()]
    for k in list(DOMAINS):
        if k not in want:
            DOMAINS.pop(k)
    FIGS.mkdir(parents=True, exist_ok=True)
    regions = {}
    tags = [t.strip() for t in a.tags.split(",") if t.strip()]
    tags = [t for t in tags if (LIVE / f"geps_live_{t}_{a.cycle}.nc").exists()]
    specs = [(t, k, a.cycle, base, a.base, a.skip_daily, a.prev) for t in tags for k in DOMAINS]
    n = min(a.workers, len(specs)) or 1
    fetch_features()
    print(f"rendering {len(specs)} field/domain units on {n} processes", flush=True)
    t0 = time.time()
    if n == 1:
        for sp in specs:
            regions.update(_job(sp))
    else:
        with ProcessPoolExecutor(max_workers=n) as ex:
            for i, r in enumerate(ex.map(_job, specs), 1):
                regions.update(r)
                if i % 5 == 0 or i == len(specs):
                    el = time.time() - t0
                    print(
                        f"  {i}/{len(specs)}  {el / 60:.1f} min elapsed  "
                        f"~{(len(specs) - i) * el / i / 60:.1f} min left",
                        flush=True,
                    )
    if regions:
        ver = int(pd.Timestamp.now().timestamp())
        for key in DOMAINS:
            sub = {k: v for k, v in regions.items() if k.startswith(key + "_")}
            if not sub:
                continue
            order = [f"{key}_{t}" for t in ANIM_ORDER if f"{key}_{t}" in sub]
            man = {"ver": ver, "selectorLabel": "Field", "regions": {t: sub[t] for t in order}, "default": order[0]}
            out = FIGS / "anim" / f"geps_{key}_manifest.json"
            out.write_text(json.dumps(man))
            print(f"  {out.name}: {len(order)} fields")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
