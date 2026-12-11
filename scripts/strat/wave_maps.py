#!/usr/bin/env python3
"""
Planetary waves 1 and 2 in geopotential height: 500, 100 and 10 hPa, one hemisphere per frame.

Three polar panels, bottom-up from left to right - 500 hPa (the tropospheric source), 100 hPa (where wave driving
reaches the vortex) and 10 hPa (the vortex) - showing one zonal wavenumber of geopotential height (shaded) with the
FULL height field contoured over it. One loop for wave-1 and one for wave-2, rendered from the same fetch.

Why a map and not an amplitude series. Amplitude answers "how big", which is the least interesting half of the
question. What actually matters for the vortex is WHERE the ridges sit and whether they are vertically coherent: a wave
that leans westward with height is actively driving the vortex, while one that sits over the same longitude at every
level is not doing much. An amplitude curve cannot show either. Three levels on one figure, with phase visible
directly, can.

The wave-k field is extracted per latitude by an FFT in longitude, keeping only that k and transforming back. It is an
anomaly by construction - the zonal mean is k=0 and is discarded - so the map needs no climatology and means the same
on any single cycle. The normals (reference/wave_clim.nc) are used only for the "× normal" label, the amplified / weak
word (the outer fifths of the days' amplitudes for the date) and the normal ridge markers. An ensemble's amplitude is
the mean of its members' amplitudes: the amplitude of the mean map shrinks as the members' phases spread.

Shading is symmetric about zero with a per-level scale, the SAME for wave-1 and wave-2 (at 55-65 deg the two have
similar amplitudes at 500 and 100 hPa in ERA5, October-March), so a colour means the same height in both loops. Wave
amplitude grows with height, so the levels cannot share one; NH and SH share a scale at each level.

A wave-k ridge recurs every 360/k degrees of longitude, so the westward tilt is read in phase: a wave-2 ridge that
moves 30 deg west between two levels has turned as far as a wave-1 ridge moving 60 deg.

IFS-ENS: --model ifs maps the mean of ALL 50 IFS-ENS perturbed members from the shared IFS-ENS gh files (ifs_ens.py,
Google Cloud mirror only) into wave{1,2}_ifs_{nh,sh}/. The ensemble files carry no control at pressure levels, so its
analysis frame is the IFS control's step 0 - the analysis the ensemble starts from.

IFS control: --model hres maps the single unperturbed run (its own open-data stream, the shared control gh file) into
wave{1,2}_hres_{nh,sh}/, analysis to day 15. One run, so no stippling and no phase agreement - and past the first week
its wave phases are one realisation of many (see fetch), which the frames say. --model aifsc does the same for the
AIFS-ENS control (member 0, its z at the three levels) into wave{1,2}_aifsc_{nh,sh}/, and --model aifs1 for AIFS single
(ECMWF's deterministic AIFS run: gh at the three levels from the shared files of its stratosphere products,
aifs_single.py) into wave{1,2}_aifs1_{nh,sh}/.

GEFS and GEPS: --model gefs / geps map the mean of every member (control + 30 / control + 20) from the shared fetch
(strat_ens.py, part "waves": the members' heights at 500/100/10 hPa on 1 deg, daily) into wave{1,2}_{gefs,geps}_{nh,sh}/;
their analysis frame is the control at step 0.

The wave compass: an ensemble's live run (not --record-only, not the single runs) also writes every member's 500 hPa
wave-1 and wave-2 band coefficient at 500 and 100 hPa to data/wave_compass_<model>.json (compass(), wave_compass.py),
for stratosphere.html#compass and the checklist on ssw.html.

Usage (frames under --anim-dir: wave{k}[_<model>]_{nh,sh}/ and wave{k}_maps[_<model>]_manifest.json for k = 1, 2; no
suffix for AIFS-ENS):
  python wave_maps.py --date 20260829 --time 12 --anim-dir assets/sst/anim
  python wave_maps.py --model ifs --date 20260927 --time 00 --anim-dir assets/sst/anim
  python wave_maps.py --model hres --date 20261021 --time 12 --anim-dir assets/sst/anim
  python wave_maps.py --model gefs --date 20261020 --time 00 --anim-dir assets/sst/anim
  python wave_maps.py --model ifs --date 20261010 --time 00 --record-only     # the record only (strat-backfill.yml)
"""

from __future__ import annotations

import argparse
import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
import house

house.apply()
import matplotlib.path as mpath
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from cartopy.util import add_cyclic_point
import xarray as xr
from quantmet.degdays import doy366

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts" / "ecmwf"))
sys.path.insert(0, str(REPO / "scripts" / "lib"))
import store as ecmwf
import frame_pool as FP

PC = ccrs.PlateCarree()
G = 9.80665
LEVELS = (500, 100, 10)  # left to right, bottom-up
ROLE = {500: "troposphere (the source)", 100: "lower stratosphere", 10: "middle stratosphere (the vortex)"}
LAT_EDGE = 20.0

WAVES = (1, 2)
# Symmetric per-level shading levels in geopotential metres, fixed so a colour
# means the same wave amplitude every day and for both wavenumbers. 100 hPa runs
# roughly twice 500 hPa. Amplitudes inside the innermost pair are left WHITE
# rather than tinted. A pale wash over a whole summer hemisphere reads as
# "something is happening here" when nothing is; blanking the weak values makes
# the hemisphere that is actually active obvious at a glance, and stops the eye
# chasing noise in the other one.
#
# Written out rather than computed with linspace so the colourbar carries round
# numbers a reader can actually use - an evenly divided range gave ticks like
# 116.7 and 343.3.
POS = {10: [100, 200, 300, 450, 600, 800], 100: [60, 100, 150, 200, 300, 400], 500: [30, 50, 75, 100, 150, 200]}
# Contour interval for the FULL height field drawn over the shading.
FULL_CI = {10: 160.0, 100: 120.0, 500: 60.0}
CMAP = "RdBu_r"
RAYLEIGH_P = 0.05  # the members' phases must reject "no preferred phase" at this level for a ridge to be marked


MODEL = {
    "aifs": "AIFS-ENS",
    "aifsc": "AIFS-ENS control",
    "aifs1": "AIFS single",
    "ifs": "IFS-ENS",
    "hres": "IFS control",
    "gefs": "GEFS",
    "geps": "GEPS",
}
CENTRE = dict.fromkeys(("aifs", "aifsc", "aifs1", "ifs", "hres"), "ECMWF") | {"gefs": "NOAA", "geps": "ECCC"}
SINGLE = ("aifsc", "aifs1", "hres")  # one run: no member agreement to show


def _suffix(model: str) -> str:
    return "" if model == "aifs" else f"_{model}"  # the AIFS-ENS loops keep their original names


def prefix(model: str, k: int) -> str:
    """Frame-directory / region prefix: wave1_nh/, wave2_ifs_sh/, wave1_gefs_nh/, ..."""
    return f"wave{k}{_suffix(model)}"


def manifest_name(model: str, k: int) -> str:
    return f"wave{k}_maps{_suffix(model)}_manifest.json"


def open_level(path, lev: int, short: str = "z"):
    """The whole forecast for one level, step dimension intact.

    Opened once per level rather than once per (level, step): the animation
    walks 16 steps and re-opening the grib for each would decode the same file
    16 times.
    """
    ds = xr.open_dataset(
        path, engine="cfgrib", backend_kwargs=dict(filter_by_keys={"shortName": short, "level": lev}, indexpath="")
    )
    da = ds[short] if short in ds else ds[next(iter(ds.data_vars))]
    # z is geopotential (m2 s-2), gh already geopotential metres; split() converts by this factor.
    da.attrs["gpm_per_unit"] = 1.0 if short == "gh" else 1.0 / G
    # Perturbed files carry a member dimension; the ensemble MEAN is what is
    # plotted, so collapse it here and everything downstream is unchanged.
    #
    # Taking the mean before the wave extraction is not an approximation: the
    # FFT is linear, so the wave-k of the mean IS the mean of the members'
    # wave-k. It is simply the cheaper order.
    # The members are KEPT: the maps stipple where they disagree on the wave's sign and quote their
    # phase agreement. Subsampled to 1 deg first - k <= 2 needs nothing finer - so members x steps x levels stays small.
    out = da.isel(latitude=slice(None, None, 4), longitude=slice(None, None, 4))
    out.attrs["gpm_per_unit"] = da.attrs["gpm_per_unit"]
    return out


def at_step(da, step_h: int):
    if "step" not in da.dims:
        return da
    steps = (da.step.values / np.timedelta64(1, "h")).astype(int)
    if step_h not in set(steps):
        raise SystemExit(f"step {step_h}h not available (have {steps.min()}..{steps.max()})")
    return da.isel(step=int(np.where(steps == step_h)[0][0]))


def fetch(date: str, time: str):
    """Geopotential at the three levels, as the ENSEMBLE MEAN.

    z is not in the store's bulk list (~0.5 GB a cycle that nothing else
    consumes), so this pulls its own.

    Why the mean and not the control: the control is one realisation, and by
    day 10 its wave phases are largely noise. The ensemble mean is the part of
    the wave the forecast actually agrees on, which is the only part worth
    reading a phase off. The cost is real - one member per level per step, so
    N members is N times member 0 - and AIFS-ENS publishes no `em` product
    to shortcut it (probed 2026-08-30: only cf and pf exist for z).

    ECMWF open data may not have every member at every step; if the perturbed
    pull fails outright we fall back to the control rather than lose the
    figure, and the subtitle says which was used.
    """
    cyc = ecmwf.Cycle(date, time)
    try:
        path = ecmwf.ensure(cyc, ecmwf.Spec("aifs-ens", "pf", "z", "pl", LEVELS, tuple(ecmwf.STEPS)))
        return {lev: open_level(path, lev) for lev in LEVELS}, f"ensemble mean ({ecmwf.PF_MEMBERS} members)"
    except Exception as e:  # noqa: BLE001
        print(f"  perturbed pull failed ({type(e).__name__}: {e}); falling back to the control", flush=True)
        path = ecmwf.ensure(cyc, ecmwf.Spec("aifs-ens", "cf", "z", "pl", LEVELS, tuple(ecmwf.STEPS)))
        return {lev: open_level(path, lev) for lev in LEVELS}, "control"


def fetch_ifs(date: str, time: str):
    """IFS-ENS: ALL 50 perturbed members of gh at 500/100/10 hPa from the shared IFS-ENS files (ifs_ens.py)."""
    import ifs_ens as IE

    if not IE.published(date, time):
        raise SystemExit(f"IFS-ENS {date} {time}Z is not on the Google mirror yet")
    cyc = IE.E.Cycle(date, time)
    return {lev: open_level(IE.ensure(cyc, IE.gh_spec(lev)), lev, "gh") for lev in LEVELS}, (
        f"ensemble mean ({IE.MEMBERS} members)"
    )


def fetch_hres(date: str, time: str):
    """The IFS control: gh at 500/100/10 hPa, daily 0-360 h, from the shared control file (ifs_ens.py ctrl_gh). Its
    step 0 is the analysis, for the IFS-ENS loops as well (the ensemble files carry no control at pressure levels)."""
    import ifs_ens as IE

    if not IE.ctrl_published(date, time):
        raise SystemExit(f"IFS control {date} {time}Z is not on the Google mirror yet")
    path = IE.ensure(IE.E.Cycle(date, time), IE.spec_ctrl_gh())
    return {lev: open_level(path, lev, "gh") for lev in LEVELS}


def fetch_aifsc(date: str, time: str):
    """The AIFS-ENS control (member 0): z at 500/100/10 hPa, daily 0-360 h (the polar-cap step's file); its step 0 is
    the analysis."""
    path = ecmwf.ensure(ecmwf.Cycle(date, time), ecmwf.Spec("aifs-ens", "cf", "z", "pl", LEVELS, tuple(ecmwf.STEPS)))
    return {lev: open_level(path, lev) for lev in LEVELS}


def fetch_aifs1(date: str, time: str):
    """AIFS single: gh at 500/100/10 hPa from the shared files (aifs_single.py: 500 hPa daily, 100 and 10 hPa
    12-hourly, of which the loops take the daily steps); its step 0 is the analysis."""
    import aifs_single as A1

    cyc = ecmwf.Cycle(date, time)
    return {lev: open_level(A1.height(cyc, lev), lev, "gh") for lev in LEVELS}


def fetch_shared(model: str, date: str, time: str):
    """GEFS / GEPS: every member's height (control + perturbed) at the three levels on 1 deg, daily 0-360 h, from the
    shared fetch (strat_ens.py, part "waves"); the analysis frame is the control at step 0. -> (full, source, ana)"""
    import strat_ens as SE

    d = SE.load(model, date, f"{int(time):02d}", ("waves",))
    keep = SE.complete_members(d, "zwave")
    if keep[0] != 0:
        raise SystemExit(f"{MODEL[model]} {date} {time}Z: the control is incomplete, so there is no analysis frame")
    coords = {"latitude": SE.LAT[::2], "longitude": SE.LON[::2]}
    steps = pd.to_timedelta(list(SE.LEADS_DAILY), unit="h")
    full, ana = {}, {}
    for lev in LEVELS:
        z = d["zwave"][:, :, SE.LEV_WAVE.index(lev)]
        full[lev] = xr.DataArray(
            z[keep], dims=("number", "step", "latitude", "longitude"), coords={"step": steps, **coords}
        )
        ana[lev] = xr.DataArray(z[0, 0], dims=("latitude", "longitude"), coords=coords)
        for da in (full[lev], ana[lev]):
            da.attrs["gpm_per_unit"] = 1.0  # heights already in metres
    return full, f"ensemble mean ({len(keep)} members)", ana


def fetch_analysis(date: str, time: str):
    """Step 0 from the CONTROL, for the analysis frame.

    The rest of the loop is the ensemble mean, but a mean is the wrong thing at
    step 0: the perturbed members differ from the analysis only BY their
    perturbations, so averaging them smooths the very state the analysis is. The
    control at step 0 IS the analysis. One extra field per level, ~1 MB.
    """
    cyc = ecmwf.Cycle(date, time)
    path = ecmwf.ensure(cyc, ecmwf.Spec("aifs-ens", "cf", "z", "pl", LEVELS, (0,)))
    return {lev: open_level(path, lev) for lev in LEVELS}


def wave(field2d: np.ndarray, k: int) -> np.ndarray:
    """Zonal wavenumber-k component, per latitude row.

    rfft along longitude, keep only k, transform back. Dropping k=0 removes the
    zonal mean, which is what makes the result an anomaly without needing a
    climatology; dropping every other k removes the waves that would otherwise
    clutter the phase we are trying to read.
    """
    spec = np.fft.rfft(field2d, axis=-1)
    keep = np.zeros_like(spec)
    keep[..., k] = spec[..., k]
    return np.fft.irfft(keep, n=field2d.shape[-1], axis=-1)


CLIM = Path(__file__).resolve().parent / "reference" / "wave_clim.nc"
_CLIM_CACHE = {}


def clim_coeff(lev: int, hemi: str, valid: pd.Timestamp, k: int):
    """(the normal standing wave-k: the mean complex coefficient, its annual maximum, the normal AMPLITUDE: the mean
    amplitude of the days) for this level/hemisphere/day. The ridges are compared with the standing wave; an
    amplitude is "times normal" against the mean amplitude, because a day's wave is the standing wave plus that
    day's travelling part and is on average 1.2 to 2 times the standing wave alone.

    None when the climatology file is absent, so the maps still render, without
    the comparison with the normal, rather than the product failing.
    """
    if not CLIM.exists():
        return None, None, None
    if not _CLIM_CACHE:
        _CLIM_CACHE["ds"] = xr.open_dataset(CLIM)
    d = _CLIM_CACHE["ds"]
    key = f"{hemi.lower()}{lev}_k{k}"
    if f"{key}_re" not in d:
        return None, None, None
    i = int(doy366([valid])[0])  # 366-slot calendar of wave_clim.nc: 29 Feb = 59, 1 March = 60 in every year
    c = complex(float(d[f"{key}_re"][i]), float(d[f"{key}_im"][i]))
    # Annual maximum for this level/hemisphere, used to decide whether a
    # standing wave exists at all on this date.
    amax = float(np.max(np.hypot(d[f"{key}_re"].values, d[f"{key}_im"].values)))
    return c, amax, float(d[f"{key}_amp"][i])


def clim_fifths(lev: int, hemi: str, valid: pd.Timestamp, k: int) -> tuple[float, float] | None:
    """(20th, 80th percentile) of the days' wave-k amplitude for this level/hemisphere/date, gpm; None when the
    climatology file is absent or carries no percentiles."""
    clim_coeff(lev, hemi, valid, k)  # opens the file
    d = _CLIM_CACHE.get("ds")
    key = f"{hemi.lower()}{lev}_k{k}"
    if d is None or f"{key}_p20" not in d:
        return None
    i = int(doy366([valid])[0])
    return float(d[f"{key}_p20"][i]), float(d[f"{key}_p80"][i])


def band_coeff(Z, la, north: bool, lon0: float = 0.0, k: int = 1) -> complex:
    """Forecast complex wave-k coefficient over the same 55-65 deg band as the clim, on the CLIMATOLOGY'S longitude
    origin.

    The climatology's longitudes start at 0 E; ECMWF open data starts at -180. For a profile sampled from lon0, the
    wave-k coefficient carries a factor exp(i*k*lon0), so without the correction every forecast wave-1 phase would be
    180 deg off the climatology's. The amplitude ratio (|Z|/|Zc|) does not depend on it; the ridge longitudes do."""
    lo, hi = (55.0, 65.0) if north else (-65.0, -55.0)
    m = (la >= lo) & (la <= hi)
    if not m.any():
        return complex(0.0, 0.0)
    w = np.cos(np.deg2rad(la[m]))
    prof = (Z[..., m, :] * w[:, None]).sum(axis=-2) / w.sum()
    c = np.fft.rfft(prof, axis=-1)[..., k] * 2.0 / prof.shape[-1]
    return c * np.exp(-1j * k * np.deg2rad(lon0))


def ridge_lon(c, k: int) -> float:
    """Longitude (deg E) of the wave-k ridge nearest 0 E for a 0-E-origin coefficient, profile = |c| cos(k lon + arg c):
    in -180..180 for wave-1, -90..90 for wave-2 (the other ridge is 180 deg away)."""
    half = 180.0 / k
    return float((-np.degrees(np.angle(c)) / k + half) % (2 * half) - half)


def ridges(lon: float, k: int) -> list[float]:
    """All k ridge longitudes (-180..180) of a wave whose first ridge is at `lon`."""
    return [(lon + j * 360.0 / k + 180.0) % 360.0 - 180.0 for j in range(k)]


def lon_label(x: float) -> str:
    x = (x + 180.0) % 360.0 - 180.0
    return f"{abs(x):.0f}°{'E' if x > 0 else 'W'}" if abs(x) > 0.5 and abs(abs(x) - 180) > 0.5 else f"{abs(x):.0f}°"


def circular_boundary(ax):
    theta = np.linspace(0, 2 * np.pi, 200)
    verts = np.vstack([np.sin(theta), np.cos(theta)]).T
    ax.set_boundary(mpath.Path(verts * 0.5 + 0.5), transform=ax.transAxes)


def split(z):
    """(ensemble-mean field, member fields or None) in gpm. The analysis frame is the control: no members."""
    k = z.attrs.get("gpm_per_unit", 1.0 / G)
    if "number" in z.dims:
        m = z.transpose("number", "latitude", "longitude").values * k
        return m.mean(0), m
    return z.values * k, None


def panel(ax, z, lev, hemi, k, valid=None):
    """One level: wave-k shaded, full heights contoured, ridge markers (this forecast vs normal) on the 60 deg circle,
    stippling where the members disagree on the sign. Returns (contour set, info) for the tilt line."""
    lat = z.latitude.values
    lon = z.longitude.values
    north = hemi == "NH"
    sel = (lat >= LAT_EDGE) if north else (lat <= -LAT_EDGE)
    la = lat[sel]
    Zall, M = split(z)
    Z = Zall[sel, :]
    Wk = wave(Z, k)

    ax.set_extent([-180, 180, LAT_EDGE if north else -90, 90 if north else -LAT_EDGE], crs=PC)
    circular_boundary(ax)

    pos = POS[lev]
    lv = np.array([-v for v in reversed(pos)] + pos, float)
    cmap = plt.get_cmap(CMAP)
    cols = [cmap(x) for x in np.linspace(0.02, 0.40, 5)] + ["#ffffff"] + [cmap(x) for x in np.linspace(0.60, 0.98, 5)]
    Wc, lonc = add_cyclic_point(Wk, coord=lon)  # closes the circle: no seam where the longitudes start
    cf = ax.contourf(lonc, la, Wc, levels=lv, colors=cols, extend="both", transform=PC, zorder=1)

    info = {"lev": lev, "coherence": None}
    amp_members, readable = None, True
    if M is not None:
        # Where the members disagree on the sign of the wave-k component, the ensemble mean there is a compromise
        # between opposite phases: stipple it (only inside the shaded range - the white band is already "weak").
        Wm = wave(M[:, sel, :], k)
        agree = (np.sign(Wm) == np.sign(Wk)[None]).mean(0)
        mask = (agree < 0.8) & (np.abs(Wk) >= pos[0])
        yy, xx = np.meshgrid(la, lon, indexing="ij")
        st = (slice(None, None, 3), slice(None, None, 3))
        ax.scatter(xx[st][mask[st]], yy[st][mask[st]], s=0.9, c="#222", alpha=0.6, linewidths=0, transform=PC, zorder=2)
        # Phase agreement of the members' band wave-k: |mean coefficient| / mean |coefficient| (1 = all in phase).
        cm = band_coeff(M[:, sel, :], la, north, lon[0], k)
        amp_members = float(np.mean(np.abs(cm)))
        info["coherence"] = float(np.abs(cm.mean()) / amp_members)
        # Rayleigh test of the members' phases: without a preferred phase (p >= 0.05) the mean map has no ridge to read
        readable = np.exp(-cm.size * np.abs(np.mean(cm / np.abs(cm))) ** 2) < RAYLEIGH_P

    # levels strictly inside the field's range: one exactly at its min or max (whole-metre GEPS control heights, 10 hPa
    # NH 27 Oct 12Z min 29600 = 185 x 160) contours to a single point that cartopy cannot project (empty Point, getX)
    ci = FULL_CI[lev]
    lo, hi = (np.floor(Z.min() / ci) + 1) * ci, (np.ceil(Z.max() / ci) - 1) * ci
    ax.contour(
        lonc,
        la,
        add_cyclic_point(Z),
        levels=np.arange(lo, hi + ci / 2, ci),
        colors="#6e6e6e",
        linewidths=0.45,
        transform=PC,
        zorder=3,
    )
    ax.add_feature(cfeature.COASTLINE.with_scale("110m"), edgecolor="#0d0d0d", linewidth=0.9, zorder=4)
    gl = ax.gridlines(linewidth=0.3, color="#8a8a8a", alpha=0.45, zorder=5)
    gl.ylocator = plt.FixedLocator([20, 40, 60, 80] if north else [-80, -60, -40, -20])
    lat60 = 60.0 if north else -60.0
    ax.plot(
        np.linspace(-180, 180, 361),
        np.full(361, lat60),
        transform=PC,
        color="#444",
        linewidth=0.85,
        linestyle=(0, (5, 3)),
        zorder=5,
    )

    # The ridge is the mean map's; the amplitude is the members' mean, which the spread of their phases does not shrink.
    c = band_coeff(Z, la, north, lon[0], k)
    amp = float(abs(c)) if amp_members is None else amp_members
    info.update(amp=amp, ridge=ridge_lon(c, k) if readable else None)
    for r in ridges(info["ridge"], k) if readable else ():
        ax.plot(r, lat60, marker="^", ms=11, mfc="#111111", mec="white", mew=1.2, transform=PC, zorder=7)
    cc, amax, anorm = clim_coeff(lev, hemi, valid, k) if valid is not None else (None, None, None)
    head = f"{lev} hPa · {ROLE[lev]}"
    line2 = f"wave-{k} {amp:.0f} gpm at 55–65°" + ("" if amp_members is None else " (members' mean)")
    word = None
    if anorm:
        info.update(ratio=amp / anorm)
        line2 += f" = {info['ratio']:.1f}× normal"
        fifths = clim_fifths(lev, hemi, valid, k)
        if fifths:
            word = (
                ("amplified: top fifth for the date", "#b3122b")
                if amp >= fifths[1]
                else ("weak: bottom fifth for the date", "#1f4e9c")
                if amp <= fifths[0]
                else ("near normal", "#555555")
            )
    if cc is not None and amax is not None and abs(cc) >= 0.25 * amax:
        info.update(clim_ridge=ridge_lon(cc, k))
        for r in ridges(info["clim_ridge"], k):
            ax.plot(r, lat60, marker="^", ms=11, mfc="white", mec="#111111", mew=1.4, transform=PC, zorder=6)
        if readable:
            d = _shift(info["clim_ridge"], info["ridge"], k)
            line3 = f"ridge{'s' if k > 1 else ''} {abs(d):.0f}° {'west' if d < 0 else 'east'} of normal"
    elif readable:
        line3 = "no standing wave in the normal"
    if not readable:
        line3 = f"no ridge to read: the members' phases disagree (agreement {info['coherence']:.2f})"
    elif info["coherence"] is not None:
        line3 += f" · members' phase agreement {info['coherence']:.2f} (1 = all in phase)"
    ax.set_title("\n".join((head, line2, line3)), fontsize=9.6, pad=5, linespacing=1.3)
    if word:
        ax.text(
            0.02,
            0.99,
            word[0],
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=10,
            fontweight="bold",
            color=word[1],
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.5},
            zorder=8,
        )
    return cf, info


def _shift(a: float, b: float, k: int) -> float:
    """The ridge's move from longitude a to b, degrees east, within half a wavelength either way."""
    half = 180.0 / k
    return (b - a + half) % (2 * half) - half


def _kind(d: float, k: int) -> str:
    """The class of a shift with height, in PHASE (shift x k): stacked under 20 deg, a tilt from 20 to 150 deg, and
    beyond 150 deg (near half a wavelength) no telling which way it went."""
    ph = d * k
    return "stacked" if abs(ph) < 20 else "west" if -150 < ph <= -20 else "east" if 20 <= ph < 150 else "none"


def tilt_sentence(infos, k: int) -> str:
    """How the ridge moves with height, 500 -> 100 -> 10 hPa, as two lines: where it is, and what that means.
    Westward with height = wave activity going up (positive heat flux); stacked = little vertical propagation;
    eastward = not propagating up. Each shift is quoted beside the normal ridges' shift for the date, and the reading
    says when it is the normal one: the winter wave-1 leans west all the way up in the normal on every day."""
    lost = [f"{i['lev']} hPa" for i in infos if i["ridge"] is None]
    if lost:
        where = " → ".join(
            f"{i['lev']} hPa "
            + ("not read" if i["ridge"] is None else " & ".join(lon_label(r) for r in ridges(i["ridge"], k)))
            for i in infos
        )
        return (
            f"Ridge longitude{'s' if k > 1 else ''} at 55–65°: {where}\nShift with height: not read — the members "
            f"disagree on where the wave-{k} ridge is at {', '.join(lost)}"
        )
    shifts, kinds, usual = [], [], []
    for a, b in itertools.pairwise(infos):
        d = _shift(a["ridge"], b["ridge"], k)
        text = f"{abs(d):.0f}° {'west' if d < 0 else 'east'} ({a['lev']}→{b['lev']}"
        if "clim_ridge" in a and "clim_ridge" in b:
            dn = _shift(a["clim_ridge"], b["clim_ridge"], k)
            text += f"; normal {abs(dn):.0f}° {'west' if dn < 0 else 'east'}"
            usual.append(_kind(dn, k))
        shifts.append(text + ")")
        kinds.append(_kind(d, k))
    where = " → ".join(f"{i['lev']} hPa {' & '.join(lon_label(r) for r in ridges(i['ridge'], k))}" for i in infos)
    if all(x == "west" for x in kinds):
        verdict = "leans WEST all the way up: wave activity is going up into the vortex"
    elif kinds[0] == "west" and kinds[1] != "west":
        verdict = (
            "leans west into the lower stratosphere, then "
            + {
                "stacked": "stacks: the activity is not reaching 10 hPa",
                "east": "leans east: not reaching 10 hPa",
                "none": "loses coherence above 100 hPa",
            }[kinds[1]]
        )
    elif kinds[0] != "west" and kinds[1] == "west":
        verdict = "no westward tilt out of the troposphere; the tilt is confined to the stratosphere"
    else:
        verdict = "no westward tilt: little wave activity propagating up"
    if usual == kinds:
        verdict += " (as in the normal for the date)"
    return (
        f"Ridge longitude{'s' if k > 1 else ''} at 55–65°: {where}\nShift with height: {'; '.join(shifts)} — {verdict}"
    )


def render(levels_at_step, hemi, date, time, step_h, out_path: Path, k: int, source="ensemble mean", model="aifs"):
    """ONE hemisphere, three levels bottom-up, left to right: 500 hPa (the tropospheric source), 100 hPa (where wave
    driving reaches the vortex) and 10 hPa (the vortex itself). The comparison that carries the physics is between
    levels - a ridge that moves WEST with height is carrying wave activity up - so the ridge longitudes and the shift
    between levels are written out under the maps rather than left to the eye."""
    fig = plt.figure(figsize=(15.6, 6.9), dpi=110)
    init = pd.Timestamp(f"{date}T{time}:00")
    valid = init + pd.Timedelta(hours=step_h)
    proj = ccrs.NorthPolarStereo(central_longitude=0) if hemi == "NH" else ccrs.SouthPolarStereo(central_longitude=0)
    infos = []
    w, gap, left = 0.305, 0.022, 0.018
    for c, lev in enumerate(LEVELS):
        x0 = left + c * (w + gap)
        ax = fig.add_axes([x0, 0.215, w, 0.60], projection=proj)
        cf, info = panel(ax, levels_at_step[lev], lev, hemi, k, valid)
        infos.append(info)
        cax = fig.add_axes([x0 + 0.03, 0.175, w - 0.06, 0.018])
        cb = fig.colorbar(cf, cax=cax, orientation="horizontal", extend="both", ticks=cf.levels)
        cb.ax.tick_params(labelsize=7.2, pad=1)
        cb.set_label(f"{lev} hPa wave-{k}: height above (+) / below (−) the zonal mean, gpm", fontsize=8, labelpad=1)
    full = "Northern Hemisphere" if hemi == "NH" else "Southern Hemisphere"
    tag = f"F{step_h:03d}" if step_h else "analysis"
    fig.text(
        left,
        0.975,
        f"{CENTRE[model]} {MODEL[model]} · planetary wave-{k} from the troposphere to the vortex — {full}",
        fontsize=15,
        fontweight="bold",
        ha="left",
        va="top",
    )
    fig.text(
        left,
        0.925,
        f"{source} · {date[:4]}-{date[4:6]}-{date[6:]} {time}Z {tag} · valid {valid:%a %d %b %HZ} · "
        f"shaded: zonal wavenumber-{k} of geopotential height · grey contours: full height field",
        fontsize=9.2,
        color="#6f6b64",
        ha="left",
        va="top",
    )
    fig.text(
        left,
        0.118,
        tilt_sentence(infos, k),
        fontsize=9.6,
        ha="left",
        va="top",
        color="#1a1a1a",
        fontweight="bold",
        linespacing=1.4,
    )
    fig.text(
        left,
        0.062,
        f"Black ▲: this map's wave-{k} ridge{'s' if k > 1 else ''}; white △: where the 1991–2020 normal puts "
        f"{'them' if k > 1 else 'it'} on this date. × normal = the wave-{k} amplitude over the mean amplitude of the "
        "days of 1991–2020 for the date (ERA5, 55–65°).\n"
        + (
            "One run: past the first week its wave phases are one realisation of many."
            if model in SINGLE
            else "Dots: under 80 % of the members agree on the sign. No ridge is marked where the members' phases "
            "show no preferred longitude (Rayleigh test, 5 %)."
        )
        + "\nA ridge that shifts WEST going up (500 → 100 → 10 hPa) means wave activity going up into the vortex "
        "(positive eddy heat flux); one stacked over the same longitude does not. How much goes up is the heat flux item.",
        fontsize=8.3,
        color="#6f6b64",
        ha="left",
        va="top",
        linespacing=1.35,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        out_path, dpi=110, facecolor="white", pil_kwargs={"quality": 65, "method": 6}
    )  # loop frames: WebP q65 m6
    plt.close(fig)
    return out_path


def winter_hemisphere(date: str) -> str:
    """The hemisphere whose vortex is in season on this date (the loops' default): northern from October to March."""
    return "NH" if int(date[4:6]) in (10, 11, 12, 1, 2, 3) else "SH"


def _frame(job):
    hemi, step_h, out, date, time, k, src, model = job
    src_fields = FP.DATA["ana"] if step_h == 0 else FP.DATA["full"]
    fields = {lev: at_step(src_fields[lev], step_h) for lev in LEVELS}
    render(fields, hemi, date, time, step_h, out, k, src, model)
    print(f"    wave-{k} {hemi}  {'analysis' if step_h == 0 else f'F{step_h:03d}'}", flush=True)


def build_loop(full, ana, date, time, anim_root: Path, k: int, source="ensemble mean", default_hemi="NH", model="aifs"):
    """One wave-k frame per step PER HEMISPHERE, and a manifest the animator switches on.

    anim_root is the animation ROOT (assets/sst/anim); this writes wave{k}[_ifs]_nh/ and _sh/ under it, one region
    each, and wave{k}_maps[_ifs]_manifest.json beside them.
    """
    import json

    init = pd.Timestamp(f"{date}T{time}:00")
    # Analysis first, then the forecast. The analysis frame comes from the
    # CONTROL (see fetch_analysis) while every forecast frame is the ensemble
    # mean, so the loop starts from the state the forecast was launched from
    # rather than from a smoothed version of it.
    steps = [0] + [h for h in ecmwf.STEPS if h > 0]
    ana_label = (
        "IFS control analysis, the state IFS-ENS starts from"
        if model == "ifs"
        else "analysis"
        if model in SINGLE
        else "control (analysis)"
    )
    regions, jobs = {}, []
    for hemi in ("NH", "SH"):
        key = f"{prefix(model, k)}_{hemi.lower()}"
        d = anim_root / key
        d.mkdir(parents=True, exist_ok=True)
        for old in d.glob("F*.webp"):
            old.unlink()
        frames = []
        for i, step_h in enumerate(steps):
            jobs.append(
                (hemi, step_h, d / f"F{i:02d}.webp", date, time, k, ana_label if step_h == 0 else source, model)
            )
            valid = init + pd.Timedelta(hours=step_h)
            lab = f"analysis · {valid:%a %d %b %HZ}" if step_h == 0 else f"F{step_h:03d} · valid {valid:%a %d %b %HZ}"
            frames.append({"idx": i, "file": f"F{i:02d}.webp", "date": f"{valid:%Y-%m-%d}", "label": lab})
        regions[key] = {
            "label": ("Northern" if hemi == "NH" else "Southern")
            + f" Hemisphere — wave-{k} at 500, 100 and 10 hPa"
            + ("" if model == "aifs" else f", {MODEL[model]}"),
            "n_frames": len(frames),
            "frames": frames,
        }
    FP.share(full=full, ana=ana)
    FP.draw(_frame, jobs)  # every frame of both hemispheres at once (scripts/lib/frame_pool.py)
    for key, r in regions.items():
        print(f"  wave-{k} {key[-2:].upper()}: {r['n_frames']} frames -> {anim_root / key}")
    man = {
        "ver": f"{date}{time}",
        "days": len(steps),
        "selectorLabel": "Hemisphere",
        "default": f"{prefix(model, k)}_{default_hemi.lower()}",
        "regions": regions,
    }
    manifest = anim_root / manifest_name(model, k)
    manifest.write_text(json.dumps(man))
    print(f"  wrote {manifest.name}, default {default_hemi}")
    return 0


def record_run(full, date: str, time: str, model: str) -> None:
    """The run into its record (run_record.py, waves_<model>.json): every member's wave-1 and wave-2 amplitude over the
    55-65N band at 100 and 10 hPa, daily, as a multiple of the day's normal amplitude (the mean amplitude of the
    days in ERA5 1991-2020, wave_clim.nc ..._amp)."""
    import run_record as RR

    init = pd.Timestamp(f"{date}T{time}:00")
    sh = (full[100].step.values / np.timedelta64(1, "h")).astype(int) if "step" in full[100].dims else np.array([0])
    frames = {}
    for lev in (100, 10):
        for k in WAVES:
            rows = {}
            for h in [int(x) for x in sh if x % 24 == 0]:
                z = at_step(full[lev], h)
                Zall, M = split(z)
                lat, lon = z.latitude.values, z.longitude.values
                valid = init + pd.Timedelta(hours=h)
                anorm = clim_coeff(lev, "NH", valid, k)[2]
                cm = band_coeff(Zall[None] if M is None else M, lat, True, lon[0], k)
                rows[valid] = np.abs(np.atleast_1d(cm)) / anorm if anorm else np.full(np.size(cm), np.nan)
            frames[f"w{k}_{lev}"] = pd.DataFrame.from_dict(rows, orient="index").sort_index()
    RR.record("waves", model, init, RR.entry("waves", frames))
    RR.render("waves", model)


def compass(full, date: str, time: str, model: str) -> None:
    """The run into the wave compass (wave_compass.py -> data/wave_compass_<model>.json): every member's 500 and 100 hPa
    wave-1 and wave-2 over the 55-65N band, daily to day 15."""
    import wave_compass as WC

    if any("number" not in full[lev].dims for lev in (500, 100)):
        print("  wave compass: no members (the control fallback), left as it was", flush=True)
        return
    init = pd.Timestamp(f"{date}T{time}:00")
    hours = [int(h) for h in full[500].step.values / np.timedelta64(1, "h") if h % 24 == 0]
    c500, c100 = {k: [] for k in WAVES}, {k: [] for k in WAVES}
    for h in hours:
        for lev, out in ((500, c500), (100, c100)):
            z = at_step(full[lev], h)
            members = split(z)[1]
            lat, lon0 = z.latitude.values, z.longitude.values[0]
            for k in WAVES:
                out[k].append(band_coeff(members, lat, True, lon0, k))
    c500, c100 = ({k: np.array(v) for k, v in c.items()} for c in (c500, c100))
    WC.write(init, [init + pd.Timedelta(hours=h) for h in hours], c500, c100, model, MODEL[model])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", required=True)
    ap.add_argument("--time", required=True)
    ap.add_argument(
        "--hemi",
        choices=["NH", "SH", "auto"],
        default="auto",
        help="hemisphere the loops open on (default: the one in its winter half-year)",
    )
    ap.add_argument("--model", choices=tuple(MODEL), default="aifs")
    ap.add_argument("--anim-dir", help="frames ROOT: the loops' directories and manifests go under it")
    ap.add_argument("--record-only", action="store_true", help="the run into its record, no loops (a backfill)")
    a = ap.parse_args(argv)
    if not (a.anim_dir or a.record_only):
        ap.error("--anim-dir is required (or --record-only)")
    loops = not a.record_only
    if a.model in ("gefs", "geps"):
        full, source, ana = fetch_shared(a.model, a.date, a.time)
    elif a.model == "ifs":
        full, source = fetch_ifs(a.date, a.time)
        ana = fetch_hres(a.date, a.time) if loops else None
    elif a.model in SINGLE:
        full = {"hres": fetch_hres, "aifsc": fetch_aifsc, "aifs1": fetch_aifs1}[a.model](a.date, a.time)
        source, ana = f"{MODEL[a.model]}, one run", full
    else:
        full, source = fetch(a.date, a.time)
        ana = fetch_analysis(a.date, a.time) if loops else None
    if loops:
        hemi = winter_hemisphere(a.date) if a.hemi == "auto" else a.hemi
        print(f"  leading hemisphere: {hemi}", flush=True)
        # No still. It duplicated the loop's first frame, and on the page it was the
        # analysis - the one view that cannot answer whether the wave is building.
        for k in WAVES:
            build_loop(full, ana, a.date, a.time, Path(a.anim_dir), k, source, hemi, a.model)
    record_run(full, a.date, a.time, a.model)
    if loops and a.model not in SINGLE:
        compass(full, a.date, a.time, a.model)
    return 0


if __name__ == "__main__":
    sys.exit(main())
