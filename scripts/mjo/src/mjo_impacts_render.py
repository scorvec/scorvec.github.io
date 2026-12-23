#!/usr/bin/env python3
"""Draw the MJO impact composites (mjo.html, "MJO impacts by phase and season") from the committed reference
scripts/mjo/data/reference/mjo_impacts_site.npz (built by mjo_impacts.py in mjo-impacts-ref.yml). Runs in Actions
(.github/workflows/mjo-impacts.yml), in shards on parallel runners; frames go to the frames branch, the manifest to main.

Per (field, data, period, lag): an animator region of 8 frames = RMM phases 1-8 (not for the ENSO-split seasons), a
one-frame strip of all eight phases, and a strip of the phases three at a time (8-1-2, 1-2-3, ...). Per (field, data,
season, base longitude): a strip of the composite around a Kelvin wave's passage, two days a panel. Periods = the
seasons DJF/MAM/JJA/SON, the extended winter NDJFM, single months and the ENSO-split seasons (the reference's
"periods"; Kelvin waves: the seasons and NDJFM); lags are windows (days -2..+2, +8..+12; snowfall a week, -3..+3 and
+7..+13). Only significant cells are shaded (the reference carries NaN elsewhere).

    python scripts/mjo/src/mjo_impacts_render.py [--procs 4] [--only tas_na] [--shard 0/4]
    python scripts/mjo/src/mjo_impacts_render.py --merge mjo_impacts_regions_*.json   # -> the manifest
"""

from __future__ import annotations
import sys

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "lib"))

ROOT = Path(os.environ.get("SITE_ROOT", Path(__file__).resolve().parents[3]))
REF = ROOT / "scripts" / "mjo" / "data" / "reference"
ANIM = ROOT / "assets" / "mjo" / "impacts" / "anim"  # one directory for publish_frames_ci.sh; base must end in /anim
PHASE_WHERE = {
    1: "W. Hemisphere & Africa",
    2: "Indian Ocean",
    3: "Indian Ocean",
    4: "Maritime Continent",
    5: "Maritime Continent",
    6: "Western Pacific",
    7: "Western Pacific",
    8: "W. Hemisphere & Africa",
}
FIELD = {
    "tas_na": dict(
        var="2 m temperature",
        unit="K",
        grid="na",
        cmap="RdBu_r",
        lv=[-3, -2, -1.5, -1, -0.5, -0.25, -0.1, 0.1, 0.25, 0.5, 1, 1.5, 2, 3],
        ext=[-170, -50, 15, 75],
    ),
    "tas_sa": dict(
        var="2 m temperature",
        unit="K",
        grid="sa",
        cmap="RdBu_r",
        lv=[-2, -1.5, -1, -0.5, -0.25, -0.1, -0.05, 0.05, 0.1, 0.25, 0.5, 1, 1.5, 2],
        ext=[-90, -30, -57, 15],
    ),
    "pr_na": dict(
        var="precipitation",
        unit="mm/day",
        grid="na",
        cmap="BrBG",
        lv=[-4, -3, -2, -1, -0.5, -0.25, -0.1, 0.1, 0.25, 0.5, 1, 2, 3, 4],
        ext=[-170, -50, 15, 75],
    ),
    "pr_sa": dict(
        var="precipitation",
        unit="mm/day",
        grid="sa",
        cmap="BrBG",
        lv=[-6, -4, -3, -2, -1, -0.5, -0.25, 0.25, 0.5, 1, 2, 3, 4, 6],
        ext=[-90, -30, -57, 15],
    ),
    "prpct_na": dict(
        var="precipitation, % of normal",
        unit="%",
        grid="na",
        cmap="BrBG",
        lv=[-60, -40, -30, -20, -10, -5, -2, 2, 5, 10, 20, 30, 40, 60],
        ext=[-170, -50, 15, 75],
    ),
    "prpct_sa": dict(
        var="precipitation, % of normal",
        unit="%",
        grid="sa",
        cmap="BrBG",
        lv=[-60, -40, -30, -20, -10, -5, -2, 2, 5, 10, 20, 30, 40, 60],
        ext=[-90, -30, -57, 15],
    ),
    "prsn_na": dict(
        var="snowfall",
        unit="mm of water a week",
        grid="na",
        cmap="PuOr",
        lv=[-6, -4, -3, -2, -1, -0.5, -0.2, 0.2, 0.5, 1, 2, 3, 4, 6],
        ext=[-170, -50, 15, 75],
        kw_unit="mm of water a day",  # by Kelvin wave: two-day windows, drawn per day
        kw_lv=[-1, -0.6, -0.4, -0.2, -0.1, -0.05, -0.02, 0.02, 0.05, 0.1, 0.2, 0.4, 0.6, 1],
    ),
    "prsnpct_na": dict(
        var="snowfall, % of normal",
        unit="%",
        grid="na",
        cmap="PuOr",
        lv=[-60, -40, -30, -20, -10, -5, -2, 2, 5, 10, 20, 30, 40, 60],
        ext=[-170, -50, 15, 75],
    ),
    "pr_band": dict(
        var="precipitation",
        unit="mm/day",
        grid="band",
        cmap="BrBG",
        lv=[-6, -4, -3, -2, -1, -0.5, -0.25, 0.25, 0.5, 1, 2, 3, 4, 6],
        ext=[-180, 180, -15, 15],
    ),
    "prpct_band": dict(
        var="precipitation, % of normal",
        unit="%",
        grid="band",
        cmap="BrBG",
        lv=[-60, -40, -30, -20, -10, -5, -2, 2, 5, 10, 20, 30, 40, 60],
        ext=[-180, 180, -15, 15],
    ),
    "u250_nh": dict(
        var="250 hPa zonal wind",
        unit="m/s",
        grid="nh",
        cmap="PuOr",
        lv=[-8, -6, -4, -3, -2, -1, -0.5, 0.5, 1, 2, 3, 4, 6, 8],
        ext=None,
    ),
    "psl_nh": dict(
        var="sea-level pressure",
        unit="hPa",
        grid="nh",
        cmap="RdBu_r",
        lv=[-8, -6, -4, -3, -2, -1, -0.5, 0.5, 1, 2, 3, 4, 6, 8],
        ext=None,
    ),
    "u850_band": dict(
        var="850 hPa zonal wind",
        unit="m/s",
        grid="band",
        cmap="PuOr",
        lv=[-6, -4, -3, -2, -1, -0.5, -0.25, 0.25, 0.5, 1, 2, 3, 4, 6],
        ext=[-180, 180, -15, 15],
    ),
    "chi_trop": dict(
        var="upper-level velocity potential",
        unit="10⁶ m²/s",
        grid="trop",
        cmap="BrBG_r",  # green: divergence aloft (convection), brown: convergence aloft
        lv=[-6, -4, -3, -2, -1.5, -1, -0.5, 0.5, 1, 1.5, 2, 3, 4, 6],
        ext=[-180, 180, -45, 45],
    ),
    "z500_nh": dict(
        var="500 hPa height",
        unit="gpm",
        grid="nh",
        cmap="RdBu_r",
        lv=[-60, -40, -30, -20, -10, -5, -2, 2, 5, 10, 20, 30, 40, 60],
        ext=None,
    ),
}
DATA = {"obs": "Observed", "cmip6": "CMIP6"}
REGION = {
    "na": "North America",
    "sa": "South America",
    "band": "tropics",
    "trop": "45°S–45°N",
    "nh": "Northern Hemisphere",
}
MUTED = "#6f6b64"


FINE = 6  # drawn cells to a grid cell each way


def _ref():
    z = np.load(REF / "mjo_impacts_site.npz")
    meta = json.loads((REF / "mjo_impacts_site.json").read_text())
    return z, meta


KW = {0: "90w", 1: "60w"}  # Kelvin-wave base longitudes (the reference's kelvin.bases), as in the region ids
KW_NAME = {0: "90°W", 1: "60°W"}


def rid(name, data, per, lag, strip=False, mode="phase", base=0):
    """Region id: by MJO phase (8 frames, or the strip), by three phases at a time (strip), or by Kelvin-wave passage
    at a base longitude (strip; the windows are its panels)."""
    if mode == "kw":
        return f"mi_{name}_{data}_{per}_kw{KW[base]}_s"
    return f"mi_{name}_{data}_{per}_l{lag:02d}" + ("_t" if mode == "three" else "") + ("_s" if strip else "")


def period_label(meta, m):
    return meta["periods"][m][1].replace("NDJFM", "Nov–Mar")


def _days(a, b):
    def f(v):
        return f"+{v}" if v > 0 else ("−" + str(-v) if v < 0 else "0")

    return f"days {f(a)} to {f(b)}" if a != b else f"day {f(a)}"


def lag_label(meta, lag, name=""):
    win = meta.get("field_windows", {}).get(name.split("_")[0].replace("pct", ""), meta.get("lag_windows", {}))
    return _days(*win.get(str(lag), (lag, lag)))


def spec_for(spec, mode):
    """The field's settings, with its Kelvin-wave units and levels where it has them."""
    if mode != "kw":
        return spec
    return {**spec, "unit": spec.get("kw_unit", spec["unit"]), "lv": spec.get("kw_lv", spec["lv"])}


def cbar_label(spec):
    """Colour-bar label: the quantity and its units. The % fields are anomalies as a share of the months' normal
    (−20 % = a fifth below normal), not a percentage of normal."""
    if spec["unit"] == "%":
        return f"{spec['var'].split(',')[0]} anomaly (% of the months' normal)"
    return f"{spec['var']} anomaly ({spec['unit']})"


def _agree_text(meta):
    a = meta.get("tests", {}).get("agree", 0.8)
    return "2/3" if abs(a - 2 / 3) < 0.01 else f"{100 * a:.0f} %"


def _note(z, meta, name, data, li, p, m, mode="phase"):
    """(tested, note) for one panel: p = phase (0-7), three-phase group (0-7) or Kelvin window; li = lag or base."""
    kind = "Kelvin-wave passages (ERA5 OLR, 15°S–15°N)" if mode == "kw" else "MJO events (ERA5 RMM, amplitude ≥ 1)"
    if data == "obs":
        if mode == "kw":
            ev = int(z[f"obskw_{name}_events"][li, m])
        else:
            ev = int(z[f"obs_{name}_events"][p + (8 if mode == "three" else 0), m])
        base = name.replace("pct_", "_")
        per = meta.get("obs_periods", {}).get(base)
        gpcp = base.split("_")[0] == "pr"
        yrs = f"{per[:4]}–{per[12:16]}" if per else ("1997–2024" if gpcp else "1979–2024")
        src = ("GPCP 1DD" if gpcp else "ERA5" + (" 200 hPa" if name == "chi_trop" else "")) + ", " + yrs
        return ev >= 8, (
            f"{src} · {ev} {kind} · shaded only where significant: "
            f"event-block bootstrap, false-discovery rate 10 % over the map"
        )
    if mode == "kw":
        nm = int(z[f"cmip6kw_{name}_nmod"][li, p, m])
    else:
        nm = int(z[f"cmip6_{name}_nmod"][li, p + (8 if mode == "three" else 0), m])
    return nm >= 5, (
        f"mean of {nm} CMIP6 models{' (250 hPa)' if name == 'chi_trop' else ''}, 1979–2014 · shaded only where robust: "
        "across-model t-test, "
        f"false-discovery rate 10 % over the map, and ≥ {_agree_text(meta)} of the models agree on the sign"
    )


def panel_title(meta, mode, p, short):
    """A strip panel's title, and its label in the margin of one-column strips."""
    if mode == "kw":
        a, b = meta["kelvin"]["windows"][p]
        t = _days(a, b)
        return t[0].upper() + t[1:], t.split(" ", 1)[1].replace(" to ", ", ")
    if mode == "three":
        a, b, c = meta["triples"][p]
        return (f"Phases {a}–{b}–{c}" + ("" if short else f" · {PHASE_WHERE[b]}")), f"{a}–{b}–{c}"
    return (f"Phase {p + 1}" if short else f"Phase {p + 1} · {PHASE_WHERE[p + 1]}"), f"{p + 1}"


def _fine(lat, lon, F, lon_0):
    """F on a grid FINE times finer, with its edges in the frame of a plate carrée centred on lon_0: straight between
    neighbours, each weighted by whether it is drawn, so a value is never pulled towards a blank cell; blank where less
    than half the weight is drawn."""
    from scipy.ndimage import map_coordinates

    d = lon[1] - lon[0]
    globe = len(lon) * d > 359
    F = np.pad(F, ((0, 0), (1, 1)), mode="wrap" if globe else "edge")
    i = (np.arange(len(lat) * FINE) + 0.5) / FINE - 0.5
    j = (np.arange(len(lon) * FINE) + 0.5) / FINE - 0.5
    on = np.isfinite(F)
    where = np.meshgrid(i, j + 1, indexing="ij")
    w = map_coordinates(on.astype("float32"), where, order=1, mode="nearest")
    v = map_coordinates(np.where(on, F, 0.0).astype("float32"), where, order=1, mode="nearest")
    v = np.ma.masked_where(w < 0.5, v / np.maximum(w, 0.5))
    x = lon[0] + j * d - lon_0
    if globe:  # from the frame's left edge: an image that runs past the date line is reprojected, slowly
        x = (x + 180) % 360 - 180
        v, x = v[:, np.argsort(x)], np.sort(x)
    dy = lat[1] - lat[0]
    y = lat[0] + i * dy
    v, y = v[np.abs(y) < 90], y[np.abs(y) < 90]  # the half cell past a pole
    hx, hy = d / FINE / 2, dy / FINE / 2
    return v, (max(x[0] - hx, -180), min(x[-1] + hx, 180), max(y[0] - hy, -90), min(y[-1] + hy, 90))


def _draw(ax, fig, lat, lon, F, spec, crs, lw=1.0):
    """One map; lw scales the coast, border and state lines (the small maps of the strip take thinner ones)."""
    import matplotlib.pyplot as plt
    import house

    house.apply()
    from matplotlib.colors import BoundaryNorm
    import cartopy.feature as cf
    from matplotlib.colors import ListedColormap

    lv = spec["lv"]
    base = plt.get_cmap(spec["cmap"], len(lv) + 1)
    cols = [base(i) for i in range(len(lv) + 1)]
    cols[len(lv) // 2] = (1.0, 1.0, 1.0, 1.0)  # the bin around zero is white, not a tint
    cmap = ListedColormap(cols)
    norm = BoundaryNorm([-1000000000.0, *lv, 1000000000.0], cmap.N)
    # the regional maps in -180..180, the rest 0..360 (Pacific-centred)
    lo = np.where(lon > 180, lon - 360, lon) if spec["grid"] in ("na", "sa") else lon
    order = np.argsort(lo)
    lo = lo[order]
    F = F[:, order]
    fine, edges = _fine(lat, lo, F, ax.projection.proj4_params["lon_0"])
    m = ax.imshow(
        fine,
        extent=edges,
        origin="lower",
        cmap=cmap,
        norm=norm,
        transform=ax.projection,
        interpolation="nearest",
        aspect="auto",
    )
    ax.add_feature(cf.COASTLINE.with_scale("110m"), lw=0.6 * lw, edgecolor="#333")
    if spec["grid"] in ("na", "sa"):
        ax.add_feature(cf.BORDERS.with_scale("110m"), lw=0.35 * lw, edgecolor="#555")
    if spec["grid"] == "na":
        ax.add_feature(cf.STATES.with_scale("110m"), lw=0.2 * lw, edgecolor="#777")
    return m


def render_one(job):
    """One selection: by MJO phase the 8 phase frames + the strip; by three phases or Kelvin wave the strip only."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import cartopy.crs as ccrs
    import house

    house.apply()  # before the first axes: a title takes the font its axes was made with
    name, data, m, li, lag, mode = job
    z, meta = _ref()
    spec = spec_for(FIELD[name], mode)
    g = spec["grid"]
    lat, lon = z[f"lat_{g}"], z[f"lon_{g}"]
    A = z[f"{data}{'kw' if mode == 'kw' else ''}_{name}"][li].astype(np.float32)  # (panel, period, cells)
    if mode == "three":
        A = A[8:]
    proj = ccrs.PlateCarree(central_longitude=0 if g in ("na", "sa") else 180)
    crs = ccrs.PlateCarree()
    per = meta["periods"][m][0]
    plab = period_label(meta, m)
    llab = f"Kelvin waves crossing {KW_NAME[li]}" if mode == "kw" else lag_label(meta, lag, name)
    loop = mode == "phase" and "_" not in per  # an ENSO-split season, three phases, Kelvin waves: the strip only
    frames = []
    asp = {"na": 2.0, "sa": 60 / 72, "nh": 4.0, "trop": 4.0, "band": 12.0}[g]  # map width / height (plate carree)
    if loop:
        out = ANIM / rid(name, data, per, lag)
        out.mkdir(parents=True, exist_ok=True)
        for f in out.glob("F*.webp"):
            f.unlink()
        W = {"na": 9.0, "sa": 6.4, "nh": 11.0, "trop": 11.0, "band": 11.0}[g]
        mw = W - 0.3
        mh = mw / asp
        top, bot = 0.95, 0.72  # inches: header, colour bar
        H = mh + top + bot
    for p in range(8 if loop else 0):
        F = A[p, m].reshape(len(lat), len(lon))
        tested, note = _note(z, meta, name, data, li, p, m)
        fig = plt.figure(figsize=(W, H), dpi=100)
        ax = fig.add_axes([0.15 / W, bot / H, mw / W, mh / H], projection=proj)
        ax.set_extent(spec["ext"] or [-180, 180, 0, 90], crs=crs)
        mesh = _draw(ax, fig, lat, lon, F, spec, crs)
        if not tested:
            ax.text(
                0.5,
                0.5,
                "Not tested (too few events)" if data == "obs" else "Not tested (fewer than 5 models)",
                transform=ax.transAxes,
                ha="center",
                va="center",
                fontsize=12,
                color=MUTED,
                bbox=dict(fc="white", ec="none", alpha=0.85),
            )
        elif not np.isfinite(F).any():
            ax.text(
                0.5,
                0.5,
                "No significant signal",
                transform=ax.transAxes,
                ha="center",
                va="center",
                fontsize=12,
                color=MUTED,
                bbox=dict(fc="white", ec="none", alpha=0.85),
            )
        fig.text(
            0.15 / W,
            1 - 0.1 / H,
            f"{DATA[data]} · MJO phase {p + 1} ({PHASE_WHERE[p + 1]}) · {plab} · {llab}",
            fontsize=12.5,
            fontweight="bold",
            va="top",
        )
        fig.text(
            0.15 / W,
            1 - 0.38 / H,
            f"{spec['var'].capitalize()} anomaly · " + note,
            fontsize=9.5,
            color=MUTED,
            va="top",
            wrap=True,
        )
        cw = min(5.6, 0.85 * W) / W  # colour bar: 14 ticks need ~5.5 in, whatever the figure's width
        cax = fig.add_axes([(1 - cw) / 2, 0.3 / H, cw, 0.14 / H])
        cb = fig.colorbar(mesh, cax=cax, orientation="horizontal", ticks=spec["lv"])
        cb.set_label(cbar_label(spec), fontsize=8.5, labelpad=1)
        cb.ax.tick_params(labelsize=7.5, pad=1)
        fp = out / f"F{p + 1:02d}.webp"
        # loop frames: WebP q65 method 6 (2026-10-05 encode study: ~30-35 % fewer bytes than q82, text/contours/colour bars unchanged at 1x)
        fig.savefig(fp, dpi=100, facecolor="white", pil_kwargs={"quality": 65, "method": 6})
        plt.close(fig)
        frames.append(
            {"idx": p, "file": fp.name, "date": f"p{p + 1}", "label": f"Phase {p + 1} · {PHASE_WHERE[p + 1]}"}
        )
    _, note = _note(z, meta, name, data, li, 0, m, mode)
    if data == "obs" and mode != "kw":  # the events differ by phase: the note names the kind, not one phase's count
        note = note.split(" · ", 1)[0] + " · MJO events (ERA5 RMM, amplitude ≥ 1) · " + note.split(" · ")[-1]
    head_txt = f"{DATA[data]} · {plab} · {llab}"
    var_txt = (
        f"{spec['var']} anomaly "
        + {
            "phase": "by MJO phase",
            "three": "by MJO phase, three at a time",
            "kw": "from the wave's passage",
        }[mode]
    )
    var_txt += ", 15°S–15°N" if g == "band" else ""
    # strip: all eight panels, grid shaped by the map aspect, drawn at the size the page shows it and at 180 dpi for
    # sharp screens, so its type reads at the page's own sizes (drawn at 15 in and scaled down, its labels came out
    # about 7 px tall). Desktop: about 9 in across the ~860 px figure. Phone (_sp): about 3.9 in across ~360 px,
    # the maps in fewer columns and the type larger; the wide maps (hemisphere, tropics) one to a row.
    for phone in (False, True):
        if phone:
            cols, rows = {"na": (2, 4)}.get(g, (4, 2) if g == "sa" else (1, 8))
            fs = {"title": 11.5, "note": 7.5, "phase": 7.8 if g == "na" else 9, "num": 12, "cb": 8, "cbl": 8, "flag": 8}
        else:
            cols, rows = {"nh": (2, 4), "trop": (2, 4), "band": (1, 8)}.get(g, (4, 2))
            if g == "na":  # the colour bar in the ninth place
                cols, rows = 3, 3
            fs = {"title": 11.5, "note": 7.6, "phase": 9, "num": 11, "cb": 7.6, "cbl": 8, "flag": 8.5}
        num = cols == 1  # one column: each panel's label in the margin on its left (no title row)
        # narrow maps (4 a row on a phone; the regional maps' "Phases a-b-c"): no region in the title
        short = (phone and g == "sa") or (mode == "three" and g in ("na", "sa"))
        left = (0.36 if mode == "phase" else 0.3) if num else 0.08  # inches: the left margin
        gx = 0.07  # inches: between maps
        if phone:
            pw = (3.9 - left - 0.08 - (cols - 1) * gx) / cols
        else:
            pw = {"na": 2.9, "sa": 1.95, "nh": 3.5, "trop": 3.5, "band": 8.6}[g]
        ph_ = pw / asp
        tit = 0.0 if num else 0.24  # inches: a map's title row
        head = 0.9 if phone else 0.62  # inches: the header (two title lines and the note on a phone)
        foot = 0.74 if phone else 0.1 if g == "na" else 0.76  # inches: the colour bar
        SW = cols * pw + (cols - 1) * gx + left + 0.08
        SH = head + rows * (ph_ + tit) + (rows - 1) * 0.06 + foot
        so = ANIM / (rid(name, data, per, lag, strip=True, mode=mode, base=li) + ("p" if phone else ""))
        so.mkdir(parents=True, exist_ok=True)
        fig = plt.figure(figsize=(SW, SH), dpi=180)
        for p in range(8):
            r, c = divmod(p, cols)
            x0 = left + c * (pw + gx)
            y0 = SH - head - (r + 1) * (ph_ + tit) - r * 0.06
            ax = fig.add_axes([x0 / SW, y0 / SH, pw / SW, ph_ / SH], projection=proj)
            ax.set_extent(spec["ext"] or [-180, 180, 0, 90], crs=crs)
            ax.spines["geo"].set_edgecolor("#bdb9b0")
            ax.spines["geo"].set_linewidth(0.5)
            F = A[p, m].reshape(len(lat), len(lon))
            mesh = _draw(ax, fig, lat, lon, F, spec, crs, lw=0.5 if phone else 0.6)
            tested, _ = _note(z, meta, name, data, li, p, m, mode)
            if not tested or not np.isfinite(F).any():
                ax.text(
                    0.5,
                    0.5,
                    "not tested" if not tested else "no significant signal",
                    transform=ax.transAxes,
                    ha="center",
                    va="center",
                    fontsize=fs["flag"],
                    color=MUTED,
                    bbox=dict(fc="white", ec="none", alpha=0.85),
                )
            title, margin = panel_title(meta, mode, p, short)
            if phone or g == "sa":  # narrow maps
                title = title.replace("W. Hemisphere", "W. Hem.")
            if num and mode == "phase":
                ax.text(
                    -0.012,
                    0.5,
                    margin,
                    transform=ax.transAxes,
                    ha="right",
                    va="center",
                    fontsize=fs["num"],
                    fontweight="bold",
                )
            elif num:  # "8–1–2" or "+2, +3" read sideways in the margin
                ax.text(
                    -0.012,
                    0.5,
                    margin,
                    transform=ax.transAxes,
                    ha="right",
                    va="center",
                    rotation=90,
                    fontsize=fs["num"] - 3,
                    fontweight="bold",
                )
            else:
                ax.set_title(title, fontsize=fs["phase"], fontweight="bold", loc="left", pad=2.5)
        if phone:  # two title lines, then the note wrapped to the strip's width
            fig.text(0.08 / SW, 1 - 0.06 / SH, head_txt, fontsize=fs["title"], fontweight="bold", va="top")
            fig.text(0.08 / SW, 1 - 0.3 / SH, var_txt, fontsize=fs["title"] - 1.5, va="top")
            fig.text(0.08 / SW, 1 - 0.52 / SH, note, fontsize=fs["note"], color=MUTED, va="top", wrap=True)
        else:
            fig.text(
                0.08 / SW, 1 - 0.07 / SH, f"{head_txt}: {var_txt}", fontsize=fs["title"], fontweight="bold", va="top"
            )
            fig.text(0.08 / SW, 1 - 0.34 / SH, note, fontsize=fs["note"], color=MUTED, va="top", wrap=True)
        cw = min(5.4, 0.92 * SW) / SW  # 14 ticks need ~5.4 in; a phone labels every other one
        box = [(1 - cw) / 2, 0.44 / SH, cw, 0.1 / SH]
        beside = g == "na" and not phone
        if beside:
            box = [(left + 2 * (pw + gx) + 0.12) / SW, (foot + 0.55 * ph_) / SH, (pw - 0.24) / SW, 0.13 / SH]
        cax = fig.add_axes(box)
        cb = fig.colorbar(mesh, cax=cax, orientation="horizontal", ticks=spec["lv"])
        cb.set_label(cbar_label(spec), fontsize=fs["cbl"], labelpad=1)
        lab = [f"{v:g}".replace("-", "−") for v in spec["lv"]]
        if phone or beside:  # every other label, outward from the second step (the two inner ones touch)
            mid = len(lab) // 2
            lab = [t if (i - mid if i >= mid else mid - 1 - i) % 2 else "" for i, t in enumerate(lab)]
        cb.ax.set_xticklabels(lab)
        cb.ax.tick_params(labelsize=fs["cb"], pad=1, length=2)
        cb.outline.set_linewidth(0.5)
        for f in so.glob("F*.webp"):
            f.unlink()
        fig.savefig(so / "F01.webp", dpi=180, facecolor="white", pil_kwargs={"quality": 65, "method": 6})
        plt.close(fig)
    return job, frames


def jobs_for(z, meta, only=()):
    """Every selection: (field, data, period, lag or base index, lag, mode)."""
    names = [n for n in FIELD if f"obs_{n}" in z.files or f"cmip6_{n}" in z.files]
    if only:
        names = [n for n in names if n in only]
    out = []
    for n in names:
        for d in DATA:
            if f"{d}_{n}" not in z.files:
                continue
            for m in range(len(meta["periods"])):
                for li, lag in enumerate(meta["lags"]):
                    out += [(n, d, m, li, lag, "phase"), (n, d, m, li, lag, "three")]
            if f"{d}kw_{n}" in z.files:
                out += [(n, d, m, b, 0, "kw") for m in range(z[f"{d}kw_{n}"].shape[2]) for b in KW]
    return out


def region_entries(meta, job, frames):
    name, data, m, li, lag, mode = job
    per = meta["periods"][m][0]
    reg = REGION[FIELD[name]["grid"]]
    when = f"Kelvin waves crossing {KW_NAME[li]}" if mode == "kw" else lag_label(meta, lag, name)
    lab = f"{DATA[data]} · {FIELD[name]['var']} ({reg}) · {period_label(meta, m)} · {when}"
    out = {}
    if frames:  # by MJO phase, outside the ENSO-split seasons: the one-phase loop
        out[rid(name, data, per, lag)] = {"label": lab, "n_frames": 8, "frames": frames}
    what = {"phase": "all phases", "three": "three phases at a time", "kw": "days from the passage"}[mode]
    for sfx in ("", "p"):  # the strip, and its phone layout
        out[rid(name, data, per, lag, True, mode, li) + sfx] = {
            "label": f"{lab} · {what}",
            "n_frames": 1,
            "frames": [{"idx": 0, "file": "F01.webp", "date": "strip", "label": what.capitalize()}],
        }
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--only", default="")
    ap.add_argument("--shard", default="0/1", help="i/n: draw every n-th selection from the i-th (parallel jobs)")
    ap.add_argument("--merge", nargs="*", help="join the shards' manifests into the page's manifest and stop")
    a = ap.parse_args()
    ANIM.mkdir(parents=True, exist_ok=True)
    z, meta = _ref()
    if a.merge is not None:
        regions = {}
        for f in a.merge:
            regions.update(json.loads(Path(f).read_text()))
        man = {
            "ver": int(time.time()),
            "selectorLabel": "Selection",
            "regions": regions,
            "default": rid("tas_na", "cmip6", "djf", meta["lags"][-1], True),
        }
        (ANIM / "mjo_impacts_manifest.json").write_text(json.dumps(man))
        print(f"{len(regions)} regions from {len(a.merge)} shard(s)")
        return 0
    i, n = (int(x) for x in a.shard.split("/"))
    jobs = jobs_for(z, meta, [x for x in a.only.split(",") if x])[i::n]
    t0 = time.time()
    # Natural Earth is downloaded on first use: fetch it HERE, once, before the pool, or the workers race to write
    # the same shapefiles and read each other's half-written copies (struct.error on the first Actions run).
    import cartopy.feature as cf

    for feat in (cf.COASTLINE, cf.BORDERS, cf.STATES):
        list(feat.with_scale("110m").geometries())
    regions = {}
    with ProcessPoolExecutor(a.procs) as ex:
        for job, frames in ex.map(render_one, jobs, chunksize=4):
            regions.update(region_entries(meta, job, frames))
    Path(f"mjo_impacts_regions_{i}.json").write_text(json.dumps(regions))  # beside the frames, not among them
    print(f"shard {i}/{n}: {len(jobs)} selections, {len(regions)} regions in {time.time() - t0:.0f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
