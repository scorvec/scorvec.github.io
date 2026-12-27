#!/usr/bin/env python3
"""ENSO impacts on the Americas for the El Nino monitor (enso.html, "Impacts on the Americas").

Draws the committed reference scripts/sst/reference/enso_impacts_site.{npz,json} (written offline by
cmip6_enso_site.py from the CMIP6 study cmip6_enso_impacts.py), and the other enso_*_site and enso_flavour_impacts_*
references beside it, into one map per view, so the stage viewer switches variable / season / class instead of
shrinking a poster. Runs in .github/workflows/enso-impacts.yml on a push of a reference or this file - never on a
schedule. A figure of a view it no longer draws is deleted.

Significance: a map is coloured everywhere and dotted where its test passes, so that a blank is not read as no response;
the test is printed on the figure. CMIP6: across-model one-sample t-test, Benjamini-Hochberg FDR 10 % over the map, AND
>= 80 % of the models agreeing on the sign; a single model's map (east-based vs central): its own test across its
events, FDR 10 %. Observed composites: Welch t-test against neutral seasons, FDR 10 %, drawn only for classes with >= 8
observed events. Observed regressions: OLS t-test, FDR 10 %.

    python scripts/sst/enso_impacts_render.py            # -> assets/sst/enso_imp_*.webp + assets/sst/data/enso_impacts.json
"""

from __future__ import annotations
import sys

import json
import os
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))

HERE = Path(__file__).resolve().parent
REF = HERE / "reference"
SITE = Path(os.environ.get("SST_SITE_ROOT", HERE.parents[1]))
OUT = SITE / "assets" / "sst"

MUTED = "#6f6b64"
# The PDO views (same-season regressions on the ENSO-free / raw PDO, the phase split and its interaction, the "how much
# is ENSO" table) are not drawn by default: a same-season regression mostly shows the atmosphere driving the SST (the
# forced response is the separate causality view, cmip6_pdo_causality.py). The code and reference stay;
# ENSO_IMPACTS_PDO=1 draws them again.
PDO_VIEWS = os.environ.get("ENSO_IMPACTS_PDO") == "1"
SEASONS = ("DJF", "MAM", "JJA", "SON")
VNAME = {"tas": "temperature", "pr": "precipitation"}
OBSNAME = {"tas": "ERA5", "pr": "GPCP v2.3"}
CLASS = {"en": "El Niño", "sen": "Strong El Niño", "super": "Super El Niño", "ln": "La Niña", "sln": "Strong La Niña"}
THR = {"en": "≥ +0.5 K", "sen": "≥ +1.5 K", "super": "≥ +2.0 K", "ln": "≤ −0.5 K", "sln": "≤ −1.5 K"}
PHASE = {"JJA0": "JJA before the peak", "SON0": "SON before the peak", "DJF": "DJF peak", "MAM1": "MAM after the peak"}
PHSEA = {"JJA0": "JJA", "SON0": "SON", "DJF": "DJF", "MAM1": "MAM"}
EXT = [-170, -30, -57.5, 75]
LEV = {
    "comp_tas": [-3, -2, -1.5, -1, -0.6, -0.3, -0.1, 0.1, 0.3, 0.6, 1, 1.5, 2, 3],
    "comp_pr": [-60, -45, -30, -20, -10, -5, 5, 10, 20, 30, 45, 60],
    "reg_tas": [-1.5, -1.0, -0.75, -0.5, -0.3, -0.15, -0.05, 0.05, 0.15, 0.3, 0.5, 0.75, 1.0, 1.5],
    "reg_pr": [-40, -30, -20, -15, -10, -5, -2, 2, 5, 10, 15, 20, 30, 40],
}
UNIT = {
    "comp_tas": "2 m temperature anomaly (K)",
    "comp_pr": "precipitation (% of normal)",
    "reg_tas": "K per K of Niño-3.4",
    "reg_pr": "% of normal per K of Niño-3.4",
}
CMIP_DOTS = (
    "Dots: robust, the across-model t-test passes Benjamini–Hochberg FDR 10 % over the map and ≥ 80 % of the models agree "
    "on the sign. Undotted colours are within the noise."
)
WELCH_DOTS = (
    "Dots: significant, Welch t-test of the class against neutral seasons per grid point, Benjamini–Hochberg FDR 10 % over "
    "the map. Undotted colours are within the noise."
)
OBS_DOTS = (
    "Dots: the regression slope is significant, t-test per grid point, Benjamini–Hochberg FDR 10 % over the map. Undotted "
    "colours are within the noise."
)
MODELS_TXT = "CMIP6 historical 1950–2014"


def load():
    z = np.load(REF / "enso_impacts_site.npz")
    meta = json.loads((REF / "enso_impacts_site.json").read_text())
    return z, meta


def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import house

    house.apply()
    return plt


def _colours(cmap, levels):
    """The site's map colours: the colormap without its two darkest ends, binned on `levels`."""
    from matplotlib.colors import BoundaryNorm, ListedColormap

    cm = ListedColormap(_plt().get_cmap(cmap)(np.linspace(0.06, 0.94, 256)))
    return cm, BoundaryNorm(levels, cm.N, extend="both")


def _upsampled(field, lat, lon, factor):
    """The field bilinearly upsampled `factor` times together with the mask of its scored cells, so the edge of a dry
    region follows the grid-cell boundaries smoothly instead of as a staircase; a point is kept where the interpolated
    mask is >= 0.5, i.e. nearer to scored cells than to dry ones. -> (lon, lat, field)."""
    from scipy.ndimage import zoom

    fz = zoom(np.where(np.isfinite(field), field, 0.0), factor, order=1)
    mz = zoom(np.isfinite(field).astype(float), factor, order=1)
    show = np.where(mz >= 0.5, fz, np.nan)
    return np.linspace(lon[0], lon[-1], fz.shape[1]), np.linspace(lat[0], lat[-1], fz.shape[0]), show


def _dots(ax, field, sig, lat, lon, size=1.6, untested="Not tested"):
    """A dot at every scored grid point where `sig` (None: a single case, no test); a map without one says so, in a corner, and a map without a scored
    point says why in its middle (`untested`)."""
    import cartopy.crs as ccrs

    if sig is None:
        return
    ok = np.isfinite(field)
    a, b = np.nonzero(sig & ok)
    ax.scatter(lon[b], lat[a], s=size, c="#1c1c1a", linewidths=0, alpha=0.75, transform=ccrs.PlateCarree(), zorder=2.5)
    if len(a):
        return
    x, y, ha, va, fs, text = (
        (0.012, 0.975, "left", "top", 8.5, "Nothing significant")
        if ok.any()
        else (0.5, 0.5, "center", "center", 11, untested)
    )
    ax.text(
        x,
        y,
        text,
        transform=ax.transAxes,
        ha=ha,
        va=va,
        fontsize=fs if size > 1 else 8,
        color="#333",
        zorder=6,
        bbox=dict(boxstyle="round,pad=0.4", fc="white", ec="#bbb", lw=0.6),
    )


def _panel(ax, field, sig, lat, lon, levels, cmap, ext, dry=None, untested="Not tested"):
    """The field, dotted where `sig`, on a plate carree axes, dry cells hatched, with
    coasts, borders and degrees."""
    import house
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature
    from scipy.ndimage import zoom

    pc = ccrs.PlateCarree()
    ax.set_extent(ext, crs=pc)
    ax.add_feature(cfeature.LAND, facecolor="#f1f0eb", zorder=0)
    cm, norm = _colours(cmap, levels)
    lz, la, show = _upsampled(field, lat, np.where(lon > 180, lon - 360, lon), 4)
    mappable = ax.contourf(lz, la, show, levels=levels, cmap=cm, norm=norm, extend="both", transform=pc, zorder=1)
    _dots(ax, field, sig, lat, lon, untested=untested)
    if dry is not None:
        dry = ~np.isfinite(field)
    if dry is not None and dry.any():
        dz = zoom(dry.astype(float), 4, order=1)
        ax.contourf(lz, la, dz, levels=[0.5, 1.5], colors="none", hatches=["////"], transform=pc, zorder=2)
    house.coasts(ax, lw=0.5, zorder=3, scale="50m")
    ax.add_feature(cfeature.BORDERS.with_scale("50m"), linewidth=0.25, edgecolor="#666", zorder=3)
    ax.add_feature(cfeature.STATES.with_scale("50m"), linewidth=0.12, edgecolor=MUTED, zorder=3)
    gl = ax.gridlines(
        draw_labels=True,
        linewidth=0.3,
        color=MUTED,
        alpha=0.45,
        xlocs=range(-180, 1, 30),
        ylocs=range(-60, 91, 30),
        zorder=4,
    )
    gl.top_labels = gl.right_labels = False
    gl.xlabel_style = gl.ylabel_style = {"size": 7, "color": "#555"}
    return mappable


def draw_map(
    path, field, sig, lat, lon, levels, cmap, unit, title, sub, foot, dry=None, extent=None, untested="Not tested"
):
    """One map: the field, dotted where `sig`; dry cells (no % of normal) hatched."""
    plt = _plt()
    import cartopy.crs as ccrs
    import textwrap

    ext = extent or EXT
    pc = ccrs.PlateCarree()
    W = 7.6
    AX0, AXW = 0.075, 0.905
    mh = W * AXW * (ext[3] - ext[2]) / (ext[1] - ext[0])
    titl = textwrap.wrap(title.replace("2 m ", "2\u00a0m\u00a0"), 68)
    subl = textwrap.wrap(sub, 92)
    footl = textwrap.wrap(foot, 118)
    top = 0.42 + 0.24 * (len(titl) - 1) + 0.19 * len(subl) + 0.1
    fh = 0.14 * len(footl) + 0.1  # footnote block, then tick labels + unit label, then the bar
    bar_y = fh + 0.46
    bot = bar_y + 0.12 + 0.3
    H = mh + top + bot
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([AX0, bot / H, AXW, mh / H], projection=pc)
    mappable = _panel(ax, field, sig, lat, lon, levels, cmap, ext, dry, untested)
    fig.text(0.03, 1 - 0.12 / H, "\n".join(titl), fontsize=12.5, fontweight="bold", va="top", linespacing=1.15)
    fig.text(
        0.03,
        1 - (0.44 + 0.24 * (len(titl) - 1)) / H,
        "\n".join(subl),
        fontsize=8.6,
        color="#3d3a36",
        va="top",
        linespacing=1.3,
    )
    cax = fig.add_axes([0.2, bar_y / H, 0.6, 0.12 / H])
    cb = fig.colorbar(mappable, cax=cax, orientation="horizontal", extend="both", spacing="uniform", ticks=levels)
    cb.set_label(unit, fontsize=8.4, labelpad=2)
    cb.ax.tick_params(labelsize=6.8, pad=1.5)
    cb.ax.set_xticklabels([f"{t:g}" for t in levels])
    fig.text(0.03, fh / H, "\n".join(footl), fontsize=7.2, color=MUTED, va="top", linespacing=1.35)
    fig.savefig(path, dpi=140, facecolor="white", pil_kwargs={"quality": 84, "method": 6})
    plt.close(fig)


def dry_mask(z, s, lat, lon):
    """A flag that this is a precipitation map: draw_map hatches the cells the map itself left unscored."""
    return np.zeros((len(lat), len(lon)), bool)


def main() -> int:
    z, meta = load()
    lat, lon = z["lat"], z["lon"]
    M = meta["maps"]
    nmod, nmem = meta["models"], meta["members"]
    OUT.mkdir(parents=True, exist_ok=True)
    made, index = [], {"made": None, "maps": {}}

    def get(key):
        return (z[key + "|f"], z[key + "|s"]) if key + "|f" in z else (None, None)

    def rec(name, key, extra=None):
        e = dict(M.get(key, {}))
        e.update(extra or {})
        index["maps"][name] = e
        made.append(name)

    for v in ("tas", "pr"):
        cmap = "RdBu_r" if v == "tas" else "BrBG"
        for s in SEASONS:
            dry = dry_mask(z, s, lat, lon) if v == "pr" else None
            dry_txt = " Hatched: normal under 0.3 mm/day, not scored." if v == "pr" else ""
            # regression, CMIP6 and observed
            for src in ("cmip6", "obs"):
                key = f"reg|{v}|{s}|{src}"
                f, sg = get(key)
                e = M.get(key, {})
                if f is None:
                    continue
                if src == "cmip6":
                    title = f"CMIP6 · {s} {VNAME[v]} regressed on Niño-3.4"
                    sub = (
                        f"Change per 1 K of the same season's Niño-3.4 index · {e['models']} models, {e['members']} members, "
                        f"{MODELS_TXT} · {100 * e['land_robust']:.0f} % of land robust"
                    )
                    foot = (
                        CMIP_DOTS
                        + " Each member: seasonal anomalies and the index with the member's own quadratic trend "
                        "removed, OLS slope per grid point"
                        + (", precipitation over the member's own normal" if v == "pr" else "")
                        + "; members averaged within a model, models weighted equally."
                        + dry_txt
                    )
                else:
                    title = f"{OBSNAME[v]} · {s} {VNAME[v]} regressed on Niño-3.4"
                    sub = (
                        f"Change per 1 K of CPC's ONI ({s}) · {e['n']} seasons, {e['span'][0]}–{e['span'][1]} · "
                        f"{100 * e['land_sig']:.0f} % of land significant"
                    )
                    foot = (
                        f"{OBS_DOTS} Quadratic trend removed from the field and the index; "
                        f"{'ERA5 2 m temperature (Copernicus C3S)' if v == 'tas' else 'GPCP v2.3 monthly precipitation (NOAA NCEI)'}."
                        + dry_txt
                    )
                name = f"enso_imp_reg_{v}_{s}_{src}"
                draw_map(
                    OUT / f"{name}.webp",
                    f,
                    sg,
                    lat,
                    lon,
                    LEV[f"reg_{v}"],
                    cmap,
                    UNIT[f"reg_{v}"],
                    title,
                    sub,
                    foot,
                    dry=dry,
                )
                rec(name, key)
            # CMIP6 class composites
            for c in CLASS:
                key = f"x|{v}|{s}|{c}"
                f, sg = get(key)
                e = M.get(key, {})
                name = f"enso_imp_comp_{v}_{s}_{c}"
                title = f"CMIP6 · {s} {VNAME[v]} in {CLASS[c]} seasons"
                if f is None:
                    continue
                sub = (
                    f"{CLASS[c]} ({THR[c]} same-season Niño-3.4) minus neutral seasons · {e['events']:,} events, "
                    f"{e['models']} models, {MODELS_TXT} · {100 * e['land_robust']:.0f} % of land robust"
                )
                foot = (
                    CMIP_DOTS
                    + " Member anomalies and index with the member's own quadratic trend removed; class minus "
                    "neutral (|index| < 0.5 K); members averaged within a model (event-weighted), models weighted equally."
                    + dry_txt
                )
                draw_map(
                    OUT / f"{name}.webp",
                    f,
                    sg,
                    lat,
                    lon,
                    LEV[f"comp_{v}"],
                    cmap,
                    UNIT[f"comp_{v}"],
                    title,
                    sub,
                    foot,
                    dry=dry,
                )
                rec(name, key)
            # observed class composites (tested classes only)
            for c in ("en", "ln"):
                key = f"obs|{v}|{s}|{c}"
                f, sg = get(key)
                e = M.get(key, {})
                name = f"enso_imp_obs_{v}_{s}_{c}"
                if f is None:  # too few observed seasons: a labelled blank, never an untested map
                    n = e.get("n", 0)
                    draw_map(
                        OUT / f"{name}.webp",
                        np.full((len(lat), len(lon)), np.nan),
                        np.zeros((len(lat), len(lon)), bool),
                        lat,
                        lon,
                        LEV[f"comp_{v}"],
                        cmap,
                        UNIT[f"comp_{v}"],
                        f"{OBSNAME[v]} · {s} {VNAME[v]} in {CLASS[c]} seasons",
                        f"{CLASS[c]} ({THR[c]} ONI) minus neutral seasons · {n} observed seasons",
                        "Classes with fewer than 8 observed seasons are not tested, so nothing is drawn.",
                        untested=f"Not tested: only {n} observed seasons",
                    )
                    rec(name, key, {"tested": False})
                    continue
                title = f"{OBSNAME[v]} · {s} {VNAME[v]} in {CLASS[c]} seasons"
                sub = (
                    f"{CLASS[c]} ({THR[c]} ONI) minus neutral seasons · {e['n']} observed seasons, "
                    f"{e['span'][0]}–{e['span'][1]}"
                )
                foot = (
                    f"{WELCH_DOTS} Quadratic trend removed. Strong "
                    "and super classes have fewer than 8 observed seasons and are not tested." + dry_txt
                )
                draw_map(
                    OUT / f"{name}.webp",
                    f,
                    sg,
                    lat,
                    lon,
                    LEV[f"comp_{v}"],
                    cmap,
                    UNIT[f"comp_{v}"],
                    title,
                    sub,
                    foot,
                    dry=dry,
                )
                rec(name, key)
            # asymmetry
            for c, lab in (("asym", "|index| ≥ 0.5 K"), ("asym_strong", "|index| ≥ 1.5 K")):
                key = f"x|{v}|{s}|{c}"
                f, sg = get(key)
                e = M.get(key, {})
                if f is None:
                    continue
                name = f"enso_imp_asym_{v}_{s}_{c}"
                title = f"CMIP6 · {s} {VNAME[v]}: El Niño and La Niña are not mirror images"
                sub = (
                    f"El Niño plus La Niña, each rescaled to the same index size ({lab}) · zero for a symmetric response · "
                    f"{e['models']} models, {MODELS_TXT}"
                )
                foot = (
                    CMIP_DOTS
                    + " Positive: El Niño's anomaly is larger than La Niña's opposite one (or both push the same way)."
                    + dry_txt
                )
                draw_map(
                    OUT / f"{name}.webp",
                    f,
                    sg,
                    lat,
                    lon,
                    LEV[f"comp_{v}"],
                    cmap,
                    UNIT[f"comp_{v}"],
                    title,
                    sub,
                    foot,
                    dry=dry,
                )
                rec(name, key)
        # super El Nino lifecycle + beyond linear, observed vs the models
        for ph in PHASE:
            s = PHSEA[ph]
            dry = dry_mask(z, s, lat, lon) if v == "pr" else None
            dry_txt = " Hatched: normal under 0.3 mm/day, not scored." if v == "pr" else ""
            for kind in ("super", "nonlin"):
                key = f"life|{v}|{ph}|{kind}"
                f, sg = get(key)
                e = M.get(key, {})
                if f is None:
                    continue
                name = f"enso_imp_life_{v}_{ph}_{kind}"
                if kind == "super":
                    title = f"CMIP6 · super El Niño, {VNAME[v]}, {PHASE[ph]}"
                    sub = (
                        f"Winters with DJF Niño-3.4 ≥ +2.0 K minus neutral winters, followed through the event · "
                        f"{e['events']:,} events, {e['models']} models, {MODELS_TXT}"
                    )
                else:
                    title = f"CMIP6 · super El Niño beyond a scaled-up El Niño, {PHASE[ph]}"
                    sub = (
                        f"Super composite minus the linear regression on the index × the mean super index: what the "
                        f"strongest events add · {VNAME[v]} · {e['events']:,} events, {e['models']} models"
                    )
                draw_map(
                    OUT / f"{name}.webp",
                    f,
                    sg,
                    lat,
                    lon,
                    LEV[f"comp_{v}"],
                    cmap,
                    UNIT[f"comp_{v}"],
                    title,
                    sub,
                    CMIP_DOTS + dry_txt,
                    dry=dry,
                )
                rec(name, key)
    # super El Nino over North America, month by month
    nlat, nlon = z["na_lat"], z["na_lon"]
    for mname, full in (
        ("Nov", "November"),
        ("Dec", "December"),
        ("Jan", "January"),
        ("Feb", "February"),
        ("Mar", "March"),
    ):
        key = f"namon|tas|{mname}|super"
        f, sg = get(key)
        e = M.get(key, {})
        if f is None:
            continue
        name = f"enso_imp_namon_{mname}"
        draw_map(
            OUT / f"{name}.webp",
            f,
            sg,
            nlat,
            nlon,
            LEV["comp_tas"],
            "RdBu_r",
            UNIT["comp_tas"],
            f"CMIP6 · North American temperature in super El Niño winters, {full}",
            f"DJF Niño-3.4 ≥ +2.0 K minus neutral winters · {e['events']:,} super winters, {e['models']} models, "
            f"{e['members']} members, {MODELS_TXT} · {100 * e['robust']:.0f} % of the map robust",
            CMIP_DOTS + " Each calendar month's anomaly from the member's own quadratic trend in that month.",
            extent=[-165, -52, 14, 72],
        )
        rec(name, key)
    table_figs(meta, made, index)
    if PDO_VIEWS and (REF / "enso_modes_site.npz").exists():
        render_modes(made, index)
    if (REF / "enso_z500_site.npz").exists():
        render_z500(made, index)
    render_compare(made, index)
    render_super_summer(made, index)
    render_nina_summer(made, index)
    if (REF / "enso_pdo_causal_site.npz").exists():
        render_pdo_causal(made, index)
    if (REF / "enso_flavour_impacts_cmip6.npz").exists() and (REF / "enso_flavour_impacts_obs.npz").exists():
        render_flavour(made, index)
    import datetime as dt

    index["made"] = dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%MZ")
    index["models"], index["members"] = nmod, nmem
    (OUT / "data").mkdir(parents=True, exist_ok=True)
    (OUT / "data" / "enso_impacts.json").write_text(json.dumps(index, separators=(",", ":")))
    # a view this run did not draw is retired: its old figure goes (the workflow commits the deletion)
    stale = [p for p in OUT.glob("enso_imp_*.webp") if p.stem not in set(made)]
    for p in stale:
        p.unlink()
    print(f"{len(made)} figures -> {OUT}/enso_imp_*.webp; {len(stale)} retired")
    return 0


ZLEV = {
    "reg": [-60, -40, -30, -20, -15, -10, -5, -2, 2, 5, 10, 15, 20, 30, 40, 60],
    "comp": [-150, -100, -75, -50, -35, -20, -10, -5, 5, 10, 20, 35, 50, 75, 100, 150],
}


def both_caps(e, key="sig_frac"):
    """The dotted or shaded share of a height map, each side of the tropics."""
    return f"{100 * e[key]:.0f} % of 20–90°N and {100 * e[key + '_s']:.0f} % of 20–90°S"


def lonlab(x):
    x = ((x + 180) % 360) - 180
    return f"{abs(x):.0f}°{'W' if x < 0 else 'E'}" if abs(x) not in (0, 180) else f"{abs(x):.0f}°"


def _panel_z(ax, field, sig, clim, lat, lon, levels, untested="Not tested"):
    """The field, dotted where `sig`, on a flat map from its southernmost row to the North Pole, over contours of the
    seasonal mean height."""
    import house
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature
    from cartopy.util import add_cyclic_point

    pc = ccrs.PlateCarree()
    ax.set_extent([-180, 180, lat[0], 90], crs=ax.projection)
    ax.add_feature(cfeature.LAND, facecolor="#f1f0eb", zorder=0)
    cm, norm = _colours("RdBu_r", levels)
    f_c, lon_c = add_cyclic_point(field, coord=lon)
    lz, la, show = _upsampled(f_c, lat, lon_c, 3)
    mappable = ax.contourf(
        lz,
        la,
        show,
        levels=levels,
        cmap=cm,
        norm=norm,
        extend="both",
        transform=pc,
        zorder=1,
    )
    _dots(ax, field, sig, lat, lon, untested=untested)
    if clim is not None:
        c_c, _ = add_cyclic_point(clim, coord=lon)
        cs = ax.contour(
            lon_c,
            lat,
            c_c,
            levels=np.arange(4800, 6000, 100),
            colors="#555",
            linewidths=0.45,
            alpha=0.75,
            transform=pc,
            zorder=2,
        )
        ax.clabel(cs, levels=[5200, 5500, 5800], fmt="%d", fontsize=6.5, inline=True)
    house.coasts(ax, lw=0.5, zorder=3)
    gl = ax.gridlines(
        crs=pc,
        draw_labels=True,
        linewidth=0.3,
        color=MUTED,
        alpha=0.45,
        xlocs=range(-180, 181, 60),
        ylocs=range(-90, 91, 30),
        zorder=4,
    )
    gl.top_labels = gl.right_labels = False
    gl.xlabel_style = gl.ylabel_style = {"size": 7, "color": "#555"}
    return mappable


def draw_z(path, field, sig, clim, lat, lon, levels, unit, title, sub, foot, untested="Not tested"):
    """Flat map (plate carree centred on 180): the field, dotted where `sig`, and the seasonal climatological 500 hPa
    height as thin contours for orientation."""
    plt = _plt()
    import cartopy.crs as ccrs
    import textwrap

    proj = ccrs.PlateCarree(central_longitude=180)
    W = 11.0
    AX0, AXW = 0.05, 0.93
    mh = W * AXW * (90 - lat[0]) / 360
    titl = textwrap.wrap(title.replace("2 m ", "2\u00a0m\u00a0"), 100)
    subl = textwrap.wrap(sub, 135)
    footl = textwrap.wrap(foot, 170)
    top = 0.42 + 0.24 * (len(titl) - 1) + 0.19 * len(subl) + 0.08
    fh = 0.14 * len(footl) + 0.1
    bar_y = fh + 0.46
    bot = bar_y + 0.12 + 0.3
    H = mh + top + bot
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([AX0, bot / H, AXW, mh / H], projection=proj)
    mappable = _panel_z(ax, field, sig, clim, lat, lon, levels, untested)
    fig.text(0.03, 1 - 0.12 / H, "\n".join(titl), fontsize=12.5, fontweight="bold", va="top", linespacing=1.15)
    fig.text(
        0.03,
        1 - (0.44 + 0.24 * (len(titl) - 1)) / H,
        "\n".join(subl),
        fontsize=8.6,
        color="#3d3a36",
        va="top",
        linespacing=1.3,
    )
    cax = fig.add_axes([0.25, bar_y / H, 0.5, 0.12 / H])
    cb = fig.colorbar(mappable, cax=cax, orientation="horizontal", extend="both", spacing="uniform", ticks=levels)
    cb.set_label(unit, fontsize=8.4, labelpad=2)
    cb.ax.tick_params(labelsize=6.8, pad=1.5)
    cb.ax.set_xticklabels([f"{t:g}" for t in levels])
    fig.text(0.03, fh / H, "\n".join(footl), fontsize=7.2, color=MUTED, va="top", linespacing=1.35)
    fig.savefig(path, dpi=140, facecolor="white", pil_kwargs={"quality": 84, "method": 6})
    plt.close(fig)


def draw_panels(path, panels, across, draw, projection, aspect, levels, unit, title, sub, foot):
    """Maps on one scale, side by side (`across`) or one over the other. `panels`: (name, field, sig) each;
    `draw(ax, field, sig)` fills a panel, `aspect` is its height over its width."""
    import textwrap

    plt = _plt()
    n = len(panels)
    W = 11.0 if n < 3 else 13.0
    pw = (W - 0.65 - 0.55 * (n - 1)) / n if across else W - 0.8
    mh = pw * aspect
    subl, footl = textwrap.wrap(sub, 135), textwrap.wrap(foot, 170)
    top, gap = 0.42 + 0.19 * len(subl) + 0.36, 0.55
    fh = 0.14 * len(footl) + 0.1
    bot = fh + 0.88
    H = top + bot + (mh if across else n * mh + (n - 1) * gap)
    fig = plt.figure(figsize=(W, H))
    for k, (name, field, sig) in enumerate(panels):
        x = 0.5 + (k * (pw + 0.55) if across else 0)
        y = bot + (0 if across else (n - 1 - k) * (mh + gap))
        ax = fig.add_axes([x / W, y / H, pw / W, mh / H], projection=projection)
        mappable = draw(ax, field, sig)
        ax.set_title(name, fontsize=10.5, fontweight="bold", loc="left", pad=5)
    fig.text(0.03, 1 - 0.12 / H, title, fontsize=12.5, fontweight="bold", va="top")
    fig.text(0.03, 1 - 0.44 / H, "\n".join(subl), fontsize=8.6, color="#3d3a36", va="top", linespacing=1.3)
    cax = fig.add_axes([0.25, (fh + 0.46) / H, 0.5, 0.12 / H])
    cb = fig.colorbar(mappable, cax=cax, orientation="horizontal", extend="both", spacing="uniform", ticks=levels)
    cb.set_label(unit, fontsize=8.4, labelpad=2)
    cb.ax.tick_params(labelsize=6.8, pad=1.5)
    cb.ax.set_xticklabels([f"{t:g}" for t in levels])
    fig.text(0.03, fh / H, "\n".join(footl), fontsize=7.2, color=MUTED, va="top", linespacing=1.35)
    fig.savefig(path, dpi=150, facecolor="white", pil_kwargs={"quality": 86, "method": 6})
    plt.close(fig)


# the summers split by phase: the map's season, how the title names it, the winter whose index it is per 1 K of, the other
SUMMER = {
    "JJAdev": ("JJA", "summer before the peak", "the coming winter's", "the past winter's"),
    "JJAdec": ("JJA", "summer after the peak", "the past winter's", "the coming winter's"),
}


def render_compare(made, index):
    """The observed and the CMIP6 regressions over the same years, side by side and as a difference, from
    reference/enso_compare_site.{npz,json} (cmip6_enso_compare.py); for the summers by ENSO phase each side alone too."""
    import cartopy.crs as ccrs

    z = np.load(REF / "enso_compare_site.npz")
    meta = json.loads((REF / "enso_compare_site.json").read_text())
    clim = np.load(REF / "enso_z500_site.npz")
    names = {**VNAME, "z500": "500 hPa height"}
    source = {**OBSNAME, "z500": "ERA5"}
    unit = {"tas": UNIT["reg_tas"], "pr": UNIT["reg_pr"], "z500": "gpm per K of Niño-3.4"}
    for key, e in meta.items():
        v, tag = key.split("|")
        s, phase, winter, other = SUMMER.get(tag, (tag, "", "", ""))
        what = f"{s} {names[v]}" + f", {phase}," * bool(phase)
        per = f"per 1 K of {winter} Niño-3.4".replace("  ", " ")
        hgt = v == "z500"
        lat, lon = (z["zlat"], z["zlon"]) if hgt else (z["lat"], z["lon"])
        lev = ZLEV["reg"] if hgt else LEV[f"reg_{v}"]
        cmap = "BrBG" if v == "pr" else "RdBu_r"
        f = {k: (z[f"{key}|{k}|f"], z[f"{key}|{k}|s"]) for k in ("obs", "cmip6", "diff")}
        years = f"{e['span'][0]}–{e['span'][1]}"

        def share(q, k, hgt=hgt):
            return f"{100 * q[k]:.0f} % of " + (f"20–90°N, {100 * q['south'][k]:.0f} % of 20–90°S" if hgt else "land")

        dry_txt = " Hatched: normal under 0.3 mm/day, not scored; each side in % of its own normal." * (v == "pr")
        trend = f"Same years on both sides ({years}), the quadratic trend removed from the field and from Niño-3.4."
        held = f" Fitted to the winters either side together, so {other} Niño-3.4 is held fixed." * bool(phase)
        pair = f"{source[v]}, {e['n']} seasons, and {e['models']} CMIP6 models ({e['members']} members)"

        def draw(ax, field, sig, hgt=hgt, lat=lat, lon=lon, lev=lev, cmap=cmap, s=s, v=v):
            if hgt:
                return _panel_z(ax, field, sig, clim[f"clim_obs|{s}"], lat, lon, lev)
            dry = dry_mask(None, s, lat, lon) if v == "pr" else None
            return _panel(ax, field, sig, lat, lon, lev, cmap, EXT, dry)

        name = f"enso_imp_reg_{v}_{tag}_both"
        draw_panels(
            OUT / f"{name}.webp",
            [(f"Observed ({source[v]})", *f["obs"]), (f"CMIP6, mean of {e['models']} models", *f["cmip6"])],
            not hgt,
            draw,
            ccrs.PlateCarree(central_longitude=180 if hgt else 0),
            0.5 if hgt else (EXT[3] - EXT[2]) / (EXT[1] - EXT[0]),
            lev,
            unit[v],
            f"{what} {per}" + ", observed and modelled" * (not phase),
            f"{pair} · pattern correlation "
            + (f"{e['r']:.2f} over 20–90°N, {e['south']['r']:.2f} over 20–90°S" if hgt else f"over land {e['r']:.2f}"),
            f"Dots: significant. Observed: t-test of the slope, FDR 10 % over the map. CMIP6: across-model t-test, FDR 10 %, "
            f"and ≥ 80 % of the models agreeing on the sign. Undotted colours are within the noise. {trend}{held}{dry_txt}",
        )
        index["maps"][name] = e
        made.append(name)
        name = f"enso_imp_reg_{v}_{tag}_diff"
        title = f"{what} {per}: observed minus CMIP6"
        sub = f"{pair}, {years} · differs significantly over {share(e, 'diff_sig')}"
        foot = (
            f"Dots: the observed slope differs from the models' mean by more than chance: t-test with the observed slope's "
            f"standard error and the spread among models, FDR 10 % over the map. Undotted: a difference that {e['n']} seasons "
            f"cannot tell from chance. {trend}{held}{dry_txt}"
        )
        alone = [(name, title, sub, foot, f["diff"])]
        if phase:
            a = e["whole"]
            for src in ("obs", "cmip6"):
                obs = src == "obs"
                span = f"{a['span'][0]}–{a['span'][1]}" if obs else "1950–2013"
                n = f"{a['n']} summers" if obs else f"{e['models']} models, {a['members']} members"
                alone.append(
                    (
                        f"enso_imp_reg_{v}_{tag}_{src}",
                        f"{source[v] if obs else 'CMIP6'} · {what} {per}",
                        f"{n}, {span} · significant over {share(a, src + '_sig')}",
                        f"{OBS_DOTS if obs else CMIP_DOTS} Quadratic trend removed from the field and from Niño-3.4.{held}{dry_txt}",
                        (z[f"{key}|{src}all|f"], z[f"{key}|{src}all|s"]),
                    )
                )
        for name, title, sub, foot, (a, sg) in alone:
            out = OUT / f"{name}.webp"
            if hgt:
                draw_z(out, a, sg, clim[f"clim_obs|{s}"], lat, lon, lev, unit[v], title, sub, foot)
            else:
                dry = dry_mask(None, s, lat, lon) if v == "pr" else None
                draw_map(out, a, sg, lat, lon, lev, cmap, unit[v], title, sub, foot, dry=dry)
            index["maps"][name] = e
            made.append(name)


def render_nina_summer(made, index):
    """The summer between an El Niño winter and a La Niña one, observed and modelled, from
    reference/enso_nina_summer_site.{npz,json} (cmip6_nina_summer.py)."""
    import cartopy.crs as ccrs

    z = np.load(REF / "enso_nina_summer_site.npz")
    meta = json.loads((REF / "enso_nina_summer_site.json").read_text())
    lat, lon = z["lat"], z["lon"]
    for v in ("tas", "pr"):
        lev, cmap = LEV[f"comp_{v}"], "BrBG" if v == "pr" else "RdBu_r"

        def draw(ax, field, sig, v=v, lev=lev, cmap=cmap):
            dry = dry_mask(None, "JJA", lat, lon) if v == "pr" else None
            return _panel(ax, field, sig, lat, lon, lev, cmap, EXT, dry)

        years = meta[f"summers_{v}"]
        name = f"enso_imp_ninasummer_{v}"
        draw_panels(
            OUT / f"{name}.webp",
            [
                (f"Observed, {len(years)} summers ({OBSNAME[v]})", z[f"{v}|obs|f"], z[f"{v}|obs|s"]),
                (f"CMIP6, mean of {len(meta['models'])} models", z[f"{v}|cmip6|f"], z[f"{v}|cmip6|s"]),
            ],
            True,
            draw,
            ccrs.PlateCarree(),
            (EXT[3] - EXT[2]) / (EXT[1] - EXT[0]),
            lev,
            UNIT[f"comp_{v}"],
            f"JJA {VNAME[v]} when El Niño turns to La Niña",
            f"Summers between a DJF at or above +0.5 K and one at or below −0.5 K, minus summers after neutral winters · "
            f"observed {', '.join(map(str, years))} · {meta['events']:,} events in {meta['members']} model runs",
            "Dots: significant. Observed: Welch t-test, FDR 10 % over the map. CMIP6: across-model t-test, FDR 10 %, and "
            "≥ 80 % of the models agreeing on the sign. Undotted colours are within the noise. Quadratic trend removed."
            + " Hatched: normal under 0.3 mm/day, not scored."
            * (v == "pr"),
        )
        index["maps"][name] = {k: meta[k] for k in ("models", "events", "members")} | {"summers": years}
        made.append(name)


CLEV = [-1, -0.7, -0.5, -0.35, -0.2, -0.1, -0.05, 0.05, 0.1, 0.2, 0.35, 0.5, 0.7, 1]
CUNIT = "standard deviations of normal winter variability, per sd of the {}"


def _sds(x):
    """A signed number of standard deviations, with a true minus."""
    return f"{x:+.2f}".replace("-", "\u2212")


def _box(r):
    """The Aleutian box of one estimate: in standard deviations of its winters, and in metres."""
    ci = f" (95 % CI {_sds(r['ci95_sds'][0])} to {_sds(r['ci95_sds'][1])})" if "ci95_sds" in r else ""
    return f"Aleutian box {_sds(r['AL_box_sds'])} sd{ci}, {r['AL_box']:+.1f} m".replace("-", "\u2212")


CAUSAL = [
    (
        "enso_cmip6",
        "CMIP6: ENSO's own effect, for scale",
        "DJF 500 hPa height on the same winter's Niño-3.4 · 147 members, 16 models",
    ),
    (
        "enso_era5",
        "ERA5: ENSO's own effect, for scale",
        "DJF 500 hPa height on the same winter's Niño-3.4 · 1960–2026",
    ),
    (
        "covar_cmip6",
        "CMIP6: same-winter co-variability (not a PDO effect)",
        "DJF 500 hPa height on the same winter's ENSO-free PDO, Niño-3.4 alongside · 147 members, 16 models",
    ),
    (
        "covar_era5",
        "ERA5: same-winter co-variability (not a PDO effect)",
        "DJF 500 hPa height on the same winter's ENSO-free PDO, Niño-3.4 alongside · 1960–2026",
    ),
    (
        "lag",
        "CMIP6: forced response, lagged",
        "DJF on the preceding SON's ENSO-free PDO, with SON Aleutian low and SON/DJF Niño-3.4 held fixed",
    ),
    (
        "frank2",
        "CMIP6: forced response, Frankignoul lagged covariance",
        "cov(Z in DJF, PDO two months earlier) / cov(PDO, PDO two months earlier), same-month Niño-3.4 removed",
    ),
    (
        "amip",
        "AMIP: forced response with observed SST prescribed",
        "DJF on the observed ENSO-free PDO, Niño-3.4, Indian Ocean and warm-pool indices alongside · 1980–2014",
    ),
    (
        "dcpp_ipsl",
        "IPSL-CM6A-LR pacemaker: forced response",
        "DCPP-C NexTrop: the Pacific pattern imposed north of the tropics only, (pos − neg) / 2 per sd of the imposed PDO",
    ),
    (
        "dcpp_hadgem",
        "HadGEM3-GC31-MM pacemaker: forced response",
        "DCPP-C NexTrop: the Pacific pattern imposed north of the tropics only, (pos − neg) / 2 per sd of the imposed PDO",
    ),
]
CSPREAD = {
    "enso_era5": "ERA5, 1960–2026",
    "covar_era5": "ERA5, 1960–2026",
    "dcpp_ipsl": "that model",
    "dcpp_hadgem": "that model",
}
CAUSAL_SHEET = [
    "enso_cmip6",
    "covar_cmip6",
    "lag",
    "enso_era5",
    "covar_era5",
    "amip",
    "frank2",
    "dcpp_ipsl",
    "dcpp_hadgem",
]
CAUSAL_TEST = {
    "enso_cmip6": "robust: across-model t-test FDR 10 % and ≥ 80 % sign agreement",
    "enso_era5": "OLS t-test per grid point, FDR 10 %",
    "covar_cmip6": "robust: across-model t-test FDR 10 % and ≥ 80 % sign agreement",
    "covar_era5": "OLS t-test per grid point, FDR 10 %",
    "lag": "robust: across-model t-test FDR 10 % and ≥ 80 % sign agreement",
    "frank2": "robust: across-model t-test FDR 10 % and ≥ 80 % sign agreement",
    "amip": "robust: across-model t-test FDR 10 % and ≥ 80 % sign agreement",
    "dcpp_ipsl": "Welch t-test of pos vs neg winters per grid point, FDR 10 %",
    "dcpp_hadgem": "Welch t-test of pos vs neg winters per grid point, FDR 10 %",
}


def render_super_summer(made, index):
    """The summer after a super, east-based El Niño: the two observed cases and the models' mean, from
    reference/enso_super_summer_site.{npz,json} (cmip6_super_summer.py)."""
    import cartopy.crs as ccrs

    z = np.load(REF / "enso_super_summer_site.npz")
    meta = json.loads((REF / "enso_super_summer_site.json").read_text())
    lat, lon = z["lat"], z["lon"]
    for v in ("tas", "pr"):
        lev, cmap = LEV[f"comp_{v}"], "BrBG" if v == "pr" else "RdBu_r"

        def draw(ax, field, sig, v=v, lev=lev, cmap=cmap):
            dry = dry_mask(None, "JJA", lat, lon) if v == "pr" else None
            return _panel(ax, field, sig, lat, lon, lev, cmap, EXT, dry)

        name = f"enso_imp_summer_{v}"
        draw_panels(
            OUT / f"{name}.webp",
            [(f"Observed, {y} ({OBSNAME[v]})", z[f"{v}|{y}|f"], None) for y in meta["cases"]]
            + [(f"CMIP6, mean of {len(meta['models'])} models", z[f"{v}|cmip6|f"], z[f"{v}|cmip6|s"])],
            True,
            draw,
            ccrs.PlateCarree(),
            (EXT[3] - EXT[2]) / (EXT[1] - EXT[0]),
            lev,
            UNIT[f"comp_{v}"],
            f"JJA {VNAME[v]} in the summer after a super, east-based El Niño",
            f"Winters with DJF Niño-3.4 ≥ +2.0 K and E − C ≥ 1, minus neutral winters · the two observed cases and "
            f"{meta['events']} in {len(meta['models'])} CMIP6 models",
            f"{CMIP_DOTS} Each observed summer is a single case and is not tested. Quadratic trend removed."
            + " Hatched: normal under 0.3 mm/day, not scored." * (v == "pr"),
        )
        index["maps"][name] = {k: meta[k] for k in ("models", "events", "cases")}
        made.append(name)


def render_pdo_causal(made, index):
    """The PDO's forced effect: same-winter co-variability against four causal estimates (lagged, Frankignoul, AMIP,
    DCPP-C pacemakers), each over the normal winter-to-winter standard deviation at the point, from reference/enso_pdo_causal_site.{npz,json} (cmip6_pdo_causality.py site)."""
    z = np.load(REF / "enso_pdo_causal_site.npz")
    meta = json.loads((REF / "enso_pdo_causal_site.json").read_text())
    lat, lon = z["lat"], z["lon"]
    R = meta["rows"]
    zc = np.load(REF / "enso_z500_site.npz") if (REF / "enso_z500_site.npz").exists() else None
    clim = zc["clim_obs|DJF"][np.isin(zc["lat"], lat)] if zc is not None and "clim_obs|DJF" in zc.files else None
    for k, title, sub in CAUSAL:
        r = R[k]
        draw_z(
            OUT / f"enso_imp_pdocause_{k}.webp",
            z[f"{k}|f"] / z[f"{k}|sd"],
            z[f"{k}|s"],
            clim,
            lat,
            lon,
            CLEV,
            CUNIT.format("Niño-3.4 index" if k.startswith("enso") else "PDO"),
            f"{title} · DJF 500 hPa height",
            f"{sub} · {_box(r)}",
            f"Dots: significant ({CAUSAL_TEST[k]}). Undotted colours are within the noise. Normal variability is the "
            f"standard deviation of winter-mean height at each point in {CSPREAD.get(k, 'the same models')}. Contours: ERA5 DJF mean height every 100 m.",
        )
        made.append(f"enso_imp_pdocause_{k}")
        index["maps"][f"enso_imp_pdocause_{k}"] = r
    causal_panels(z, meta, clim, made, index)
    causal_table(meta, made, index)


def causal_panels(z, meta, clim, made, index):
    import house

    plt = _plt()
    import cartopy.crs as ccrs
    import textwrap
    from cartopy.util import add_cyclic_point
    from matplotlib.colors import BoundaryNorm, ListedColormap

    lat, lon = z["lat"], z["lon"]
    R = meta["rows"]
    pc = ccrs.PlateCarree()
    proj = ccrs.PlateCarree(central_longitude=180)
    cm = ListedColormap(plt.get_cmap("RdBu_r")(np.linspace(0.06, 0.94, 256)))
    norm = BoundaryNorm(CLEV, cm.N, extend="both")
    W, pw = 15.0, 4.7
    ph = pw * 180 / 360
    gap = 0.72
    top = 0.85
    bot = 1.1
    H = top + 3 * (ph + gap) + bot
    SHORT = {
        "enso_cmip6": "ENSO itself, CMIP6",
        "enso_era5": "ENSO itself, ERA5",
        "covar_cmip6": "PDO, same winter, CMIP6 · not an effect",
        "covar_era5": "PDO, same winter, ERA5 · not an effect",
        "lag": "PDO forced · CMIP6, lagged",
        "frank2": "PDO forced · CMIP6, Frankignoul",
        "amip": "PDO forced · AMIP",
        "dcpp_ipsl": "PDO forced · IPSL pacemaker",
        "dcpp_hadgem": "PDO forced · HadGEM3 pacemaker",
    }
    fig = plt.figure(figsize=(W, H))
    for i, k in enumerate(CAUSAL_SHEET):
        r_, c_ = divmod(i, 3)
        x0 = 0.25 + c_ * (pw + 0.2)
        y0 = H - top - (r_ + 1) * (ph + gap) + 0.08
        ax = fig.add_axes([x0 / W, y0 / H, pw / W, ph / H], projection=proj)
        ax.set_extent([-180, 180, -90, 90], crs=proj)
        f, s_ = z[f"{k}|f"] / z[f"{k}|sd"], z[f"{k}|s"]
        fc, lc = add_cyclic_point(f, coord=lon)
        mappable = ax.contourf(lc, lat, fc, levels=CLEV, cmap=cm, norm=norm, extend="both", transform=pc)
        _dots(ax, f, s_, lat, lon, size=0.9)
        if clim is not None:
            cc, _ = add_cyclic_point(clim, coord=lon)
            ax.contour(
                lc, lat, cc, levels=np.arange(5000, 6000, 100), colors="#666", linewidths=0.35, alpha=0.7, transform=pc
            )
        house.coasts(ax, lw=0.5)
        r = R[k]
        ax.text(0, 1.11, SHORT[k], transform=ax.transAxes, fontsize=9.6, fontweight="bold", va="bottom")
        ax.text(
            0,
            1.02,
            _box(r),
            transform=ax.transAxes,
            fontsize=8.2,
            color="#3d3a36",
            va="bottom",
        )
    fig.text(
        0.25 / W,
        1 - 0.12 / H,
        "How much does the PDO drive the winter atmosphere, next to ENSO?",
        fontsize=14,
        fontweight="bold",
        va="top",
    )
    fig.text(
        0.25 / W,
        1 - 0.44 / H,
        "\n".join(
            textwrap.wrap(
                "DJF 500 hPa height per standard deviation of each index, in standard deviations of normal winter "
                "variability · dots: significant · Aleutian box: ENSO "
                f"{_sds(R['enso_cmip6']['AL_box_sds'])} in the models, the PDO's own effect {_sds(R['lag']['AL_box_sds'])} "
                f"lagged and {_sds(R['amip']['AL_box_sds'])} in AMIP",
                165,
            )
        ),
        fontsize=9,
        color="#3d3a36",
        va="top",
    )
    cax = fig.add_axes([0.3, 0.62 / H, 0.4, 0.12 / H])
    cb = fig.colorbar(mappable, cax=cax, orientation="horizontal", extend="both", spacing="uniform", ticks=CLEV)
    cb.set_label(CUNIT.format("index"), fontsize=8.5, labelpad=1)
    cb.ax.set_xticklabels([f"{t:g}" for t in CLEV])
    cb.ax.tick_params(labelsize=7, pad=1)
    fig.text(
        0.25 / W,
        0.1 / H,
        "Tests: CMIP6 across-model t-test FDR 10 % and ≥ 80 % sign agreement; ERA5 OLS t-test FDR 10 %; pacemakers "
        "Welch t-test of pos vs neg winters FDR 10 %. Normal variability: each source's own winters. Contours: ERA5 DJF mean height every 100 m.",
        fontsize=7.4,
        color=MUTED,
        va="bottom",
    )
    fig.savefig(OUT / "enso_imp_pdocause_all.webp", dpi=95, facecolor="white", pil_kwargs={"quality": 84, "method": 6})
    plt.close(fig)
    made.append("enso_imp_pdocause_all")
    index["maps"]["enso_imp_pdocause_all"] = {"panels": [k for k, *_ in CAUSAL]}


def causal_table(meta, made, index):
    plt = _plt()
    import textwrap

    R = meta["rows"]
    G = meta["granger"]

    def pf(p):
        return "p < 0.001" if p < 0.001 else f"p = {p:.2f}" if p >= 0.01 else f"p = {p:.3f}"

    def reading(p):
        return "significant" if p < 0.05 else "not significant"

    rows = [
        (
            f"ENSO itself, {name}",
            _sds(R[k]["AL_box_sds"]),
            f"{R[k]['AL_box']:+.1f}",
            f"{R[k]['agree']} models, {pf(R[k]['p'])}" if "agree" in R[k] else f"{pf(R[k]['p'])}, 1960–2026",
            "for scale",
        )
        for k, name in (("enso_cmip6", "CMIP6"), ("enso_era5", "ERA5"))
    ] + [
        (
            "Same-winter co-variability, CMIP6",
            _sds(R["covar_cmip6"]["AL_box_sds"]),
            f"{R['covar_cmip6']['AL_box']:+.1f}",
            f"{R['covar_cmip6']['agree']} models, {pf(R['covar_cmip6']['p'])}",
            "for contrast",
        ),
        (
            "Same-winter co-variability, ERA5",
            _sds(R["covar_era5"]["AL_box_sds"]),
            f"{R['covar_era5']['AL_box']:+.1f}",
            f"{pf(R['covar_era5']['p'])}, 1960–2026",
            "for contrast",
        ),
        (
            "Lagged: SON PDO → DJF, atmosphere held fixed",
            _sds(R["lag"]["AL_box_sds"]),
            f"{R['lag']['AL_box']:+.1f}",
            f"{R['lag']['agree']} models, {pf(R['lag']['p'])}",
            reading(R["lag"]["p"]),
        ),
        (
            "Frankignoul lagged covariance, 2 months",
            _sds(R["frank2"]["AL_box_sds"]),
            f"{R['frank2']['AL_box']:+.1f}",
            f"{R['frank2']['agree']} models, {pf(R['frank2']['p'])}",
            reading(R["frank2"]["p"]),
        ),
        (
            "Frankignoul lagged covariance, 3 months",
            _sds(R["frank2"]["tau3"] / R["frank2"]["AL_sd"]),
            f"{R['frank2']['tau3']:+.1f}",
            f"{pf(R['frank2']['tau3_p'])}",
            reading(R["frank2"]["tau3_p"]),
        ),
        (
            "AMIP, observed SST prescribed",
            _sds(R["amip"]["AL_box_sds"]),
            f"{R['amip']['AL_box']:+.1f}",
            f"{R['amip']['agree']} models, {pf(R['amip']['p'])}",
            reading(R["amip"]["p"]),
        ),
        (
            "Pacemaker IPSL-CM6A-LR",
            _sds(R["dcpp_ipsl"]["AL_box_sds"]),
            f"{R['dcpp_ipsl']['AL_box']:+.1f}",
            f"95 % CI {R['dcpp_ipsl']['ci95'][0]:+.1f} to {R['dcpp_ipsl']['ci95'][1]:+.1f}, {pf(R['dcpp_ipsl']['p'])}",
            f"{reading(R['dcpp_ipsl']['p'])}, box only",
        ),
        (
            "Pacemaker HadGEM3-GC31-MM",
            _sds(R["dcpp_hadgem"]["AL_box_sds"]),
            f"{R['dcpp_hadgem']['AL_box']:+.1f}",
            f"95 % CI {R['dcpp_hadgem']['ci95'][0]:+.1f} to {R['dcpp_hadgem']['ci95'][1]:+.1f}, {pf(R['dcpp_hadgem']['p'])}",
            reading(R["dcpp_hadgem"]["p"]),
        ),
    ]
    fig = plt.figure(figsize=(10.4, 6.8))
    H = 6.8
    fig.text(
        0.02,
        1 - 0.12 / H,
        "The PDO and the Aleutian low: co-variability against the forced response",
        fontsize=12.5,
        fontweight="bold",
        va="top",
    )
    fig.text(
        0.02,
        1 - 0.44 / H,
        "DJF 500 hPa height averaged over 30–65°N, 160°E–140°W, per standard deviation of the ENSO-free PDO (first two rows: of Niño-3.4)",
        fontsize=8.8,
        color="#3d3a36",
        va="top",
    )
    xs = [0.02, 0.44, 0.55, 0.62, 0.86]
    y = 1 - 0.85 / H
    for x, h in zip(xs, ["estimate", "in winter sd", "metres", "test", "reading"]):
        fig.text(x, y, h, fontsize=8.6, fontweight="bold", va="top")
    for i, row in enumerate(rows):
        yy = y - (0.34 + 0.3 * i) / H
        for j, (x, t) in enumerate(zip(xs, row)):
            fig.text(
                x,
                yy,
                t,
                fontsize=8.4,
                va="top",
                color="#1f3b57" if i < 2 else "#7a3b12" if i < 4 else "#111",
                fontweight="bold" if (j in (1, 2) and i < 4) else "normal",
            )
    yg = y - (0.34 + 0.3 * len(rows) + 0.25) / H
    fig.text(
        0.02,
        yg,
        "Which way does the influence run? (Granger tests, 16 CMIP6 models, nested regressions)",
        fontsize=10,
        fontweight="bold",
        va="top",
    )
    a, b = G["p_to_al"], G["al_to_p"]
    lines = [
        f"PDO → atmosphere: adding the autumn PDO does not improve the winter Aleutian low out of sample (median gain "
        f"{100 * a['cv_gain_median']:+.1f} %, negative in {a['cv_negative']} models); a median {100 * a['members_p05']:.0f} % of members pass "
        f"F-test p < 0.05, which is chance. ERA5: p = {a['era5']['p']:.2f}.",
        f"Atmosphere → PDO: a deeper autumn Aleutian low predicts a more positive winter PDO beyond the PDO's own persistence in "
        f"{b['agree']} models ({pf(b['p'])}); a median {100 * b['members_p05']:.0f} % of members pass p < 0.05 (up to "
        f"{100 * b['members_p05_range'][1]:.0f} %). ERA5, one 67-winter record: p = {b['era5']['p']:.2f}.",
    ]
    yy = yg - 0.34 / H
    for ln in lines:
        w = textwrap.wrap(ln, 150)
        fig.text(0.02, yy, "\n".join(w), fontsize=8.4, va="top", linespacing=1.3)
        yy -= (0.2 * len(w) + 0.12) / H
    fig.text(
        0.02,
        0.02,
        "\n".join(
            textwrap.wrap(
                f"Winter sd: the standard deviation of the box from winter to winter, about {R['covar_cmip6']['AL_sd']:.0f} m in the "
                f"models and {R['covar_era5']['AL_sd']:.0f} m in ERA5. Scale: one sd of the ENSO-free PDO is about {abs(meta['K_per_sd']):.2f} K of SST at the pattern's centre (35–45°N, 170°E–150°W) "
                "in the models, so a 20 gpm per sd bound is roughly 45 gpm per K there; atmospheric models have given 10–20 gpm per K for "
                "extratropical SST anomalies (Kushnir et al. 2002). Tests: CMIP6 across-model one-sample t-test; ERA5 OLS t-test; pacemakers "
                "Welch t-test of the Aleutian-box mean, pos against neg winters. Frankignoul lagged covariance at 1 month: "
                f"{R['frank2']['tau1']:+.1f} ({pf(R['frank2']['tau1_p'])}) but inside the atmosphere's own persistence and shaped like the "
                "co-variability, so not a clean estimate.",
                165,
            )
        ),
        fontsize=7.2,
        color=MUTED,
        va="bottom",
        linespacing=1.3,
    )
    fig.savefig(
        OUT / "enso_imp_pdocause_table.webp", dpi=110, facecolor="white", pil_kwargs={"quality": 86, "method": 6}
    )
    plt.close(fig)
    made.append("enso_imp_pdocause_table")
    index["maps"]["enso_imp_pdocause_table"] = {"granger": G}


def render_z500(made, index):
    """500 hPa height, the whole globe, for every view that has a temperature and precipitation map, from
    reference/enso_z500_site.{npz,json} (cmip6_z500_impacts.py)."""
    z = np.load(REF / "enso_z500_site.npz")
    meta = json.loads((REF / "enso_z500_site.json").read_text())
    M = meta["maps"]
    lat, lon = z["lat"], z["lon"]
    nm_, nmem = meta["models"], meta["members"]
    OBS_T = (
        " ERA5 500 hPa height, quadratic trend removed (regressions: from the index too); contours: ERA5 1959–2026 seasonal "
        "mean height every 100 m."
    )
    MOD_T = (
        f"{CMIP_DOTS} {nm_} CMIP6 models, {nmem} historical members (up to 10 per model), 1950–2014, each member's own "
        f"quadratic trend removed; contours: ERA5 seasonal mean height every 100 m."
    )

    def get(key):
        return (z[key + "|f"], z[key + "|s"]) if key + "|f" in z else (None, None)

    def out(name, key, field, sig, s, lev, unit, title, sub, foot, untested="Not tested"):
        draw_z(
            OUT / f"{name}.webp",
            field,
            sig,
            z.get(f"clim_obs|{s}"),
            lat,
            lon,
            ZLEV[lev],
            unit,
            title,
            sub,
            foot,
            untested=untested,
        )
        index["maps"][name] = dict(M.get(key, {}))
        made.append(name)

    def blank(name, key, s, lev, title, sub, foot, note):
        out(
            name,
            key,
            np.full((len(lat), len(lon)), np.nan),
            np.zeros((len(lat), len(lon)), bool),
            s,
            lev,
            "gpm",
            title,
            sub,
            foot,
            note,
        )

    pos = meta["position"]
    for s in SEASONS:
        ps = pos[s]
        for src in ("cmip6", "obs"):
            key = f"cmip6|reg|{s}" if src == "cmip6" else f"obs|reg|{s}"
            f, sg = get(key)
            e = M.get(key, {})
            if src == "cmip6":
                sub = (
                    f"Height change per 1 K of the same season's Niño-3.4 · {e['models']} models · {both_caps(e)} robust"
                    f" · Aleutian low centre {lonlab(ps['aleutian_low']['cmip6_mean_map'])}, Canadian ridge "
                    f"{lonlab(ps['canadian_ridge']['cmip6_mean_map'])}; pattern r with ERA5 {ps['pattern_r']:+.2f}"
                )
                title = f"CMIP6 · {s} 500 hPa height regressed on Niño-3.4"
                foot = MOD_T
            else:
                sub = (
                    f"Height change per 1 K of CPC's ONI · {e['n']} seasons, {e['span'][0]}–{e['span'][1]} · {both_caps(e)} "
                    f"significant · Aleutian low centre {lonlab(ps['aleutian_low']['obs'])}, Canadian ridge "
                    f"{lonlab(ps['canadian_ridge']['obs'])}"
                )
                title = f"ERA5 · {s} 500 hPa height regressed on Niño-3.4"
                foot = OBS_DOTS + OBS_T
            out(
                f"enso_imp_reg_z500_{s}_{src}",
                key,
                f,
                sg,
                s,
                "reg",
                "gpm per K of Niño-3.4",
                title,
                sub,
                foot,
            )
        for c in CLASS:
            key = f"cmip6|x|{s}|{c}"
            f, sg = get(key)
            e = M.get(key, {})
            if f is None:
                continue
            out(
                f"enso_imp_comp_z500_{s}_{c}",
                key,
                f,
                sg,
                s,
                "comp",
                "500 hPa height anomaly (gpm)",
                f"CMIP6 · {s} 500 hPa height in {CLASS[c]} seasons",
                f"{CLASS[c]} ({THR[c]} same-season Niño-3.4) minus neutral seasons · {e['events']:,} events, {e['models']} models · "
                f"{both_caps(e)} robust",
                MOD_T + " Members event-weighted within a model.",
            )
        for c in ("en", "ln"):
            key = f"obs|x|{s}|{c}"
            f, sg = get(key)
            e = M.get(key, {})
            name = f"enso_imp_obs_z500_{s}_{c}"
            if f is None:
                blank(
                    name,
                    key,
                    s,
                    "comp",
                    f"ERA5 · {s} 500 hPa height in {CLASS[c]} seasons",
                    f"{e.get('n', 0)} observed seasons",
                    "Classes with fewer than 8 observed seasons are not tested, so nothing is drawn.",
                    f"Not tested: only {e.get('n', 0)} observed seasons",
                )
                continue
            out(
                name,
                key,
                f,
                sg,
                s,
                "comp",
                "500 hPa height anomaly (gpm)",
                f"ERA5 · {s} 500 hPa height in {CLASS[c]} seasons",
                f"{CLASS[c]} ({THR[c]} ONI) minus neutral seasons · {e['n']} seasons, {e['span'][0]}–{e['span'][1]} · "
                f"{both_caps(e)} significant",
                f"{WELCH_DOTS} Contours: ERA5 seasonal mean height every 100 m.",
            )
        for c, lab in (("asym", "|index| ≥ 0.5 K"), ("asym_strong", "|index| ≥ 1.5 K")):
            key = f"cmip6|x|{s}|{c}"
            f, sg = get(key)
            e = M.get(key, {})
            if f is None:
                continue
            out(
                f"enso_imp_asym_z500_{s}_{c}",
                key,
                f,
                sg,
                s,
                "comp",
                "500 hPa height (gpm)",
                f"CMIP6 · {s} 500 hPa height: El Niño and La Niña are not mirror images",
                f"El Niño plus La Niña, each rescaled to the same index size ({lab}) · zero for a symmetric response · {e['models']} models",
                MOD_T,
            )
        for nm in ("free", "raw") if PDO_VIEWS else ():
            for src in ("cmip6", "obs"):
                key = f"cmip6|{nm}|{s}" if src == "cmip6" else f"obs|{nm}|{s}"
                f, sg = get(key)
                e = M.get(key, {})
                who = "CMIP6" if src == "cmip6" else "ERA5"
                ttl = (
                    f"{who} · {s} 500 hPa height co-varying with the same-season "
                    + ("ENSO-free PDO" if nm == "free" else "PDO index")
                    + " (mostly the atmosphere driving the SST, not the PDO's effect)"
                )
                sub = (
                    (
                        "Partial regression on the ENSO-free PDO, Niño-3.4 alongside, per 1 sd"
                        if nm == "free"
                        else "Simple regression on the PDO index, ENSO left in, per 1 sd"
                    )
                    + " · "
                    + (
                        f"{e['models']} models"
                        if src == "cmip6"
                        else f"{e['n']} seasons, {e['span'][0]}–{e['span'][1]}"
                    )
                    + f" · {both_caps(e)} "
                    + ("robust" if src == "cmip6" else "significant")
                )
                out(
                    f"enso_imp_pdo_z500_{s}_{nm}_{src}",
                    key,
                    f,
                    sg,
                    s,
                    "reg",
                    "gpm per standard deviation",
                    ttl,
                    sub,
                    MOD_T if src == "cmip6" else OBS_DOTS + OBS_T,
                )
        for nm, lab in (("en", "El Niño"), ("ln", "La Niña"), ("int", "El Niño")) if PDO_VIEWS else ():
            key = f"cmip6|cmp|{s}|{'en_pdo' if nm == 'en' else 'ln_pdo' if nm == 'ln' else 'int'}"
            f, sg = get(key)
            e = M.get(key, {})
            ttl = (
                f"CMIP6 · {s} 500 hPa height: {lab} with a same-winter +PDO minus −PDO (co-variability)"
                if nm != "int"
                else f"CMIP6 · {s} 500 hPa height: El Niño × same-winter PDO interaction"
            )
            sub = (
                f"{lab} seasons with the same season's ENSO-free PDO ≥ +0.5 sd minus ≤ −0.5 sd, Niño-3.4 matched ({e['x_a']:+.2f} vs "
                f"{e['x_b']:+.2f} K) · {e['n_a']:,} vs {e['n_b']:,} events"
                if nm != "int"
                else "(El Niño, +PDO − −PDO) − (neutral, +PDO − −PDO), per model"
            ) + f" · {e['models']} models · {both_caps(e)} robust"
            out(
                f"enso_imp_pdoph_z500_{s}_{nm}",
                key,
                f,
                sg,
                s,
                "comp",
                "500 hPa height (gpm)",
                ttl,
                sub,
                MOD_T,
            )
    for ph in PHASE:
        s = PHSEA[ph]
        for kind in ("super", "nonlin"):
            key = f"cmip6|life|{ph}|{kind}"
            f, sg = get(key)
            e = M.get(key, {})
            if f is None:
                continue
            ttl = (
                f"CMIP6 · super El Niño, 500 hPa height, {PHASE[ph]}"
                if kind == "super"
                else f"CMIP6 · super El Niño beyond a scaled-up El Niño, 500 hPa height, {PHASE[ph]}"
            )
            out(
                f"enso_imp_life_z500_{ph}_{kind}",
                key,
                f,
                sg,
                s,
                "comp",
                "500 hPa height (gpm)",
                ttl,
                (
                    "Winters with DJF Niño-3.4 ≥ +2.0 K minus neutral winters · "
                    if kind == "super"
                    else "Super composite minus the linear regression on the index × the mean super index · "
                )
                + f"{e['events']:,} events, {e['models']} models · {both_caps(e)} robust",
                MOD_T,
            )


FLAV = {"east": "east-based", "basin": "basin-wide", "central": "central"}
FLAV_RULE = {"east": "E − C ≥ 1", "basin": "E − C between −1 and 1", "central": "E − C ≤ −1"}
FLAV_COL = {"east": "#c0561a", "basin": "#8f8a81", "central": "#1f4e79"}
FLAV_VAR = {"tas": "temperature", "pr": "precipitation", "z500": "500 hPa height"}
FLAV_OBS = {"tas": "ERA5", "pr": "GPCP v2.3", "z500": "ERA5"}
FLAV_UNIT = {
    "comp": {"tas": UNIT["comp_tas"], "pr": UNIT["comp_pr"], "z500": "500 hPa height anomaly (gpm)"},
    "reg": {
        "tas": "K per standard deviation",
        "pr": "% of normal per standard deviation",
        "z500": "gpm per standard deviation",
    },
}
FLAV_HOW = (
    "Classes as on the ENSO forecasts page: Takahashi et al. (2011) E and C on the observed ERSSTv6 patterns; an El Niño "
    "winter (DJF Niño-3.4 ≥ +0.5 K) is east-based when E − C ≥ 1, central when E − C ≤ −1 and basin-wide between. Every "
    "run's anomalies are from its own mean of the other winters within ±10 years."
)
FLAV_TEST = CMIP_DOTS + " A model with fewer than 8 events of a class has no map and does not count."
FLAV_FIT = (
    "OLS on an east-based dummy with Niño-3.4 bin effects (0.5–1, 1–1.5, 1.5–2, ≥ 2 K) and a linear Niño-3.4 term"
)
FLAV_DIFF = f" Per model: {FLAV_FIT}, so the difference is the kind of event, not its size."


def draw_models(path, v, k, z, meta, title, sub, foot):
    """Every model's own map of one class (or east minus central): each dotted where that model's own test across its
    events passes, a model with too few events left empty."""
    import house

    plt = _plt()
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature
    import textwrap
    from cartopy.util import add_cyclic_point

    hgt = v == "z500"
    lat, lon = (z["zlat"], z["zlon"]) if hgt else (z["lat"], z["lon"])
    levels = ZLEV["comp"] if hgt else LEV[f"comp_{v}"]
    cm, norm = _colours("RdBu_r" if v != "pr" else "BrBG", levels)
    pc = ccrs.PlateCarree()
    proj = ccrs.PlateCarree(central_longitude=180) if hgt else pc
    ext = [-180, 180, lat[0], 90] if hgt else EXT
    names, per = meta["models"], meta["per_model"][f"{v}|{k}"]
    ncol = 2 if hgt else 4
    nrow = -(-len(names) // ncol)
    W, ml, gx = (11.0, 0.25, 0.2) if hgt else (10.0, 0.2, 0.12)
    pw = (W - 2 * ml - (ncol - 1) * gx) / ncol
    ph = pw * (ext[3] - ext[2]) / (ext[1] - ext[0])
    rh = ph + 0.24
    titl = textwrap.wrap(title, 95)
    subl = textwrap.wrap(sub, 135)
    footl = textwrap.wrap(foot, 160)
    top = 0.42 + 0.24 * (len(titl) - 1) + 0.19 * len(subl) + 0.1
    fh = 0.14 * len(footl) + 0.1
    bar_y = fh + 0.46
    bot = bar_y + 0.12 + 0.3
    H = top + nrow * rh + bot
    fig = plt.figure(figsize=(W, H))
    mappable = None
    for i, n in enumerate(names):
        r, c = divmod(i, ncol)
        ax = fig.add_axes([(ml + c * (pw + gx)) / W, (bot + (nrow - 1 - r) * rh) / H, pw / W, ph / H], projection=proj)
        ax.set_extent(ext, crs=proj if hgt else pc)
        ax.add_feature(cfeature.LAND, facecolor="#f1f0eb", zorder=0)
        e = per.get(n, {})
        key = f"{v}|{k}|{n}"
        if key + "|f" in z:
            f, s = z[key + "|f"], z[key + "|s"]
            fc, lo = add_cyclic_point(f, coord=lon) if hgt else (f, np.where(lon > 180, lon - 360, lon))
            lz, la, show = _upsampled(fc, lat, lo, 3)
            mappable = ax.contourf(
                lz, la, show, levels=levels, cmap=cm, norm=norm, extend="both", transform=pc, zorder=1
            )
            _dots(ax, f, s, lat, lon, size=0.5)
        else:
            ax.text(
                0.5,
                0.5,
                "too few events, no map",
                transform=ax.transAxes,
                ha="center",
                va="center",
                fontsize=8,
                color="#3d3a36",
                bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#ccc", lw=0.5),
            )
        house.coasts(ax, lw=0.5, zorder=3)
        n_a = e.get("n", 0)
        cnt = (
            f"{n_a:,} east / {e.get('n_b', 0):,} central" if k == "diff" else f"{n_a:,} event{'' if n_a == 1 else 's'}"
        )
        ax.set_title(f"{n} · {cnt}", fontsize=7.6, loc="left", pad=2.5)
    fig.text(0.02, 1 - 0.12 / H, "\n".join(titl), fontsize=12.5, fontweight="bold", va="top", linespacing=1.15)
    fig.text(0.02, 1 - (0.44 + 0.24 * (len(titl) - 1)) / H, "\n".join(subl), fontsize=8.6, color="#3d3a36", va="top")
    if mappable is not None:
        cax = fig.add_axes([0.25, bar_y / H, 0.5, 0.12 / H])
        cb = fig.colorbar(mappable, cax=cax, orientation="horizontal", extend="both", spacing="uniform", ticks=levels)
        cb.set_label(FLAV_UNIT["comp"][v], fontsize=8.4, labelpad=2)
        cb.ax.tick_params(labelsize=6.8, pad=1.5)
        cb.ax.set_xticklabels([f"{t:g}" for t in levels])
    fig.text(0.02, fh / H, "\n".join(footl), fontsize=7.2, color=MUTED, va="top", linespacing=1.35)
    fig.savefig(path, dpi=100, facecolor="white", pil_kwargs={"quality": 84, "method": 6})
    plt.close(fig)


def render_flavour(made, index):
    """East-based, basin-wide and central El Niño on the site's one rule, December–February: CMIP6 composites by class,
    east minus central at the same strength, every model's own map, the CMIP6 and observed regressions on E and C, and
    where the winters fall, from reference/enso_flavour_impacts_{cmip6,obs}.{npz,json} (cmip6_enso_flavour.py,
    build_enso_flavour_impacts_obs.py)."""
    z = np.load(REF / "enso_flavour_impacts_cmip6.npz")
    meta = json.loads((REF / "enso_flavour_impacts_cmip6.json").read_text())
    zo = np.load(REF / "enso_flavour_impacts_obs.npz")
    mo = json.loads((REF / "enso_flavour_impacts_obs.json").read_text())
    M, cnt = meta["maps"], meta["counts"]
    nmod = len(meta["models"])
    few_models = "Not tested: fewer than 5 models"

    def runs(v, models):
        """The members behind `models` (z500: the zg subset, up to 10 per model)."""
        key = "zg_members" if v == "z500" else "members"
        return f"{sum(cnt[n][key] for n in models)} members" + (", up to 10 per model" if v == "z500" else "")

    def draw(name, v, src, key, lev, title, sub, foot, info):
        lat, lon = (src["zlat"], src["zlon"]) if v == "z500" else (src["lat"], src["lon"])
        if key + "|f" in src:
            f, s = src[key + "|f"], src[key + "|s"]
        else:
            f, s = np.full((len(lat), len(lon)), np.nan), np.zeros((len(lat), len(lon)), bool)
        if v == "z500":
            foot += " Contours: ERA5 DJF mean height every 100 m."
            draw_z(
                OUT / f"{name}.webp",
                f,
                s,
                zo["zclim"],
                lat,
                lon,
                ZLEV[lev],
                FLAV_UNIT[lev][v],
                title,
                sub,
                foot,
                few_models,
            )
        else:
            cmap = "RdBu_r" if v == "tas" else "BrBG"
            dry = np.zeros(f.shape, bool) if v == "pr" else None
            foot += " Hatched: normal under 0.3 mm/day, not scored." if v == "pr" else ""
            unit = FLAV_UNIT[lev][v]
            draw_map(
                OUT / f"{name}.webp",
                f,
                s,
                lat,
                lon,
                LEV[f"{lev}_{v}"],
                cmap,
                unit,
                title,
                sub,
                foot,
                dry,
                None,
                few_models,
            )
        index["maps"][name] = info
        made.append(name)

    for v in ("tas", "pr", "z500"):

        def share(q, v=v):
            return both_caps(q) if v == "z500" else f"{100 * q['sig_frac']:.0f} % of land"

        for k in (*FLAV, "diff"):
            e = M[f"{v}|{k}"]
            if k == "diff":
                title = f"CMIP6 · DJF {FLAV_VAR[v]}: east-based minus central El Niño at the same strength"
                what = (
                    f"{e['events']:,} east-based (Niño-3.4 {e['x']:+.2f} K) against {e['events_b']:,} central "
                    f"({e['x_b']:+.2f} K) winters, Niño-3.4 held fixed"
                    if e["n_models"]
                    else "No model has 8 of each"
                )
                extra, few = FLAV_DIFF, "8 east-based and 8 central winters"
            else:
                title = f"CMIP6 · DJF {FLAV_VAR[v]} in {FLAV[k]} El Niño winters"
                what = f"{FLAV_RULE[k]}, minus neutral winters · {e['events']:,} events" + (
                    f", mean Niño-3.4 {e['x']:+.2f} K" if e["n_models"] else ""
                )
                extra, few = "", f"8 {FLAV[k]} winters"
            if e["tested"]:
                sub = (
                    f"{what} · the {e['n_models']} of {nmod} models with 8 or more ({runs(v, e['models'])}) · "
                    f"{share(e)} robust"
                )
            else:
                sub = f"{what} · only {e['n_models']} of {nmod} models have {few}; a map needs 5"
            foot = FLAV_TEST + extra + " " + FLAV_HOW
            draw(f"enso_imp_ec_{v}_DJF_{k}", v, z, f"{v}|{k}", "comp", title, sub, foot, dict(e))
            name = f"enso_imp_ec_{v}_DJF_{k}_models"
            draw_models(
                OUT / f"{name}.webp",
                v,
                k,
                z,
                meta,
                f"Every model on its own · DJF {FLAV_VAR[v]}"
                + (": east-based minus central El Niño" if k == "diff" else f" in {FLAV[k]} El Niño winters"),
                f"{FLAV_RULE[k] + ' minus neutral winters' if k != 'diff' else 'Niño-3.4 held fixed'} · each model's "
                f"members pooled ({runs(v, meta['models'])}); a model with fewer than 8 events has no map",
                "Dots: the model's own test passes, "
                + (
                    f"the t-test of the east-based coefficient ({FLAV_FIT})"
                    if k == "diff"
                    else "Welch t-test of the class against neutral winters per grid point, across the model's events"
                )
                + ", Benjamini–Hochberg FDR 10 % over the map. "
                + ("Blank: normal under 0.3 mm/day, not scored. " if v == "pr" else "")
                + FLAV_HOW,
            )
            index["maps"][name] = {"per_model": meta["per_model"][f"{v}|{k}"]}
            made.append(name)
        for k, other in (("E", "C"), ("C", "E")):
            e = M[f"{v}|{k}"]
            draw(
                f"enso_imp_ec_{v}_DJF_{k}_cmip6",
                v,
                z,
                f"{v}|{k}",
                "reg",
                f"CMIP6 · DJF {FLAV_VAR[v]} per standard deviation of {k}",
                f"{k} and {other} fitted together, the other held fixed · {e['n_models']} models ({runs(v, e['models'])}), 1950–2014 · "
                f"{share(e)} robust",
                CMIP_DOTS + " Per model, OLS of every winter on its E and C. " + FLAV_HOW,
                dict(e),
            )
            o = mo["maps"][f"{v}|{k}"]
            draw(
                f"enso_imp_ec_{v}_DJF_{k}_obs",
                v,
                zo,
                f"{v}|{k}",
                "reg",
                f"{FLAV_OBS[v]} · DJF {FLAV_VAR[v]} per standard deviation of {k}",
                f"{k} and {other} fitted together, the other held fixed · {o['n']} winters, {o['span'][0]}–{o['span'][1]} · "
                f"{share(o)} significant",
                f"{OBS_DOTS} E and C from ERSSTv6 on the observed patterns of the ENSO forecasts "
                "page; indices and fields as anomalies from the mean of the other winters within ±10 years.",
                dict(o),
            )
    flavour_place_fig(z, meta, mo, made, index)


def flavour_place_fig(z, meta, mo, made, index):
    """Where El Niño winters fall on the site's rule: the CMIP6 winters (density) and the observed ones on E and C, and
    each model's share of east-based, basin-wide and central winters against the observed share. Descriptive."""
    plt = _plt()
    import house
    from matplotlib.colors import ListedColormap

    ev, names, cnt = z["events"], meta["models"], meta["counts"]
    obs = mo["events"]
    fig = plt.figure(figsize=(12.4, 6.6))
    ax = fig.add_axes([0.055, 0.17, 0.38, 0.64])
    light = ListedColormap(plt.get_cmap("Greys")(np.linspace(0.08, 0.45, 256)))
    ax.hexbin(
        ev[:, 1], ev[:, 0], gridsize=45, extent=(-2, 4.5, -2, 5.5), cmap=light, mincnt=3, bins="log", linewidths=0
    )
    xx = np.array([-2.0, 4.5])
    for d, ls in ((1.0, "--"), (-1.0, "--"), (0.0, ":")):
        ax.plot(xx, xx + d, color=MUTED, lw=0.9, ls=ls)
    ax.text(-1.85, 5.3, "east-based\nE − C ≥ 1", color=FLAV_COL["east"], fontsize=9, va="top", fontweight="bold")
    ax.text(4.35, -1.85, "central\nE − C ≤ −1", color=FLAV_COL["central"], fontsize=9, ha="right", fontweight="bold")
    ax.set_xlim(-2, 4.5)
    ax.set_ylim(-2, 5.5)
    ang = ax.transData.transform_angles(np.array([45.0]), np.array([[3.4, 3.4]]))[0]  # E = C as drawn
    house.halo(
        ax.text(
            3.4,
            3.4,
            "basin-wide",
            color="#5c5851",
            fontsize=9,
            rotation=ang,
            ha="center",
            va="center",
            fontweight="bold",
        )
    )  # (written along the dotted E = C line)
    named = {"1982–83", "1997–98", "2009–10", "2015–16", "2023–24", "1972–73", "2002–03"}
    for o in obs:
        ax.scatter(
            o["C"],
            o["E"],
            s=40 if o["label"] in named else 18,
            c=FLAV_COL[o["klass"]],
            edgecolors="white",
            linewidths=0.6,
            zorder=5,
        )
    fig.canvas.draw()  # the named winters' labels: clear of every dot, the class names and one another
    avoid = [
        *(t.get_window_extent(fig.canvas.get_renderer()) for t in ax.texts),
        *house.boxes(ax, [o["C"] for o in obs], [o["E"] for o in obs], 3.5),
    ]
    for o in obs:
        if o["label"] in named:
            house.place(
                ax,
                o["label"],
                (o["C"], o["E"]),
                house.ring(0, reach=(4, 9, 15), half=(19, 6)),
                avoid,
                fontsize=8.4,
                color=FLAV_COL[o["klass"]],
                zorder=6,
                bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.8),
            )
    ax.set_xlabel("C, central-Pacific index (sd)", fontsize=9)
    ax.set_ylabel("E, eastern-Pacific index (sd)", fontsize=9)
    ax.set_title("December–February El Niño winters on E and C", fontsize=10.5, fontweight="bold", loc="left")
    ax.tick_params(labelsize=8)
    ax.grid(lw=0.3, color="#ddd")
    # class shares: observed, the models counted once each, then every model by its east-based share
    oc = mo["counts"]
    rows = [(f"Observed, {len(obs)} winters", oc), ("CMIP6, each model once", None)]
    order = sorted(names, key=lambda n: (cnt[n]["east"] / cnt[n]["el_nino"], -cnt[n]["central"] / cnt[n]["el_nino"]))
    rows += [(f"{n} ({cnt[n]['el_nino']:,})", cnt[n]) for n in reversed(order)]
    share = {}
    for lab, c in rows:
        if c is None:
            share[lab] = {k: float(np.mean([cnt[n][k] / cnt[n]["el_nino"] for n in names])) for k in FLAV}
        else:
            share[lab] = {k: c[k] / sum(c[q] for q in FLAV) for k in FLAV}
    bx = fig.add_axes([0.62, 0.17, 0.35, 0.64])
    y = np.arange(len(rows))[::-1].astype(float)
    y[:2] += 0.6  # a gap under the two summary bars
    for yi, (lab, _) in zip(y, rows):
        left = 0.0
        for k in FLAV:
            w = 100 * share[lab][k]
            bx.barh(yi, w, left=left, color=FLAV_COL[k], height=0.78, edgecolor="white", linewidth=0.4)
            if w >= 9:
                bx.text(left + w / 2, yi, f"{w:.0f}", ha="center", va="center", fontsize=7, color="white")
            left += w
    bx.set_yticks(y)
    bx.set_yticklabels([r[0] for r in rows], fontsize=7.8)
    for t in bx.get_yticklabels()[:2]:
        t.set_fontweight("bold")
    bx.set_xlim(0, 100)
    bx.set_xlabel("% of El Niño winters", fontsize=9)
    bx.tick_params(axis="x", labelsize=8)
    bx.set_title("East-based, basin-wide, central", fontsize=10.5, fontweight="bold", loc="left")
    for spine in ("top", "right"):
        bx.spines[spine].set_visible(False)
    fig.text(
        0.02,
        0.975,
        "Where El Niño winters fall: east-based, basin-wide or central",
        fontsize=13,
        fontweight="bold",
        va="top",
    )
    fig.text(
        0.02,
        0.925,
        f"Grey: {len(ev):,} CMIP6 El Niño winters (DJF Niño-3.4 ≥ +0.5 K, {len(names)} models, log density); dots: the "
        f"observed El Niño winters since 1951, coloured by class. Dashed: E − C = ±1, the class boundaries.",
        fontsize=8.8,
        color="#3d3a36",
        va="top",
    )
    fig.text(
        0.02,
        0.025,
        "Takahashi et al. (2011) E and C on the observed ERSSTv6 patterns of the ENSO forecasts page, in standard "
        "deviations of the observed indices. Models: anomalies from each run's own mean of the winters within ±10 years; "
        "observed: the monitor's fixed 1991–2020 base and CPC's ONI for the events. Descriptive: no test is implied by "
        "the positions or the shares.",
        fontsize=7.2,
        color=MUTED,
        va="bottom",
        wrap=True,
    )
    name = "enso_imp_ec_place"
    fig.savefig(OUT / f"{name}.webp", dpi=110, facecolor="white", pil_kwargs={"quality": 86, "method": 6})
    plt.close(fig)
    made.append(name)
    index["maps"][name] = {"counts": cnt, "observed": mo["counts"], "observed_events": obs}


def render_modes(made, index):
    """The PDO without ENSO and El Nino / La Nina by PDO phase (drawn only with ENSO_IMPACTS_PDO=1), from
    reference/enso_modes_site.{npz,json} (cmip6_enso_modes.py --site)."""
    z = np.load(REF / "enso_modes_site.npz")
    meta = json.loads((REF / "enso_modes_site.json").read_text())
    M = meta["maps"]
    lat, lon = z["lat"], z["lon"]

    def get(key):
        return (z[key + "|f"], z[key + "|s"]) if key + "|f" in z else (None, None)

    def rec(name, key, extra=None):
        e = dict(M.get(key, {}))
        e.update(extra or {})
        index["maps"][name] = e
        made.append(name)

    per = {"tas": "K per standard deviation", "pr": "% of normal per standard deviation"}
    for v in ("tas", "pr"):
        cmap = "RdBu_r" if v == "tas" else "BrBG"
        dry = np.zeros((len(lat), len(lon)), bool) if v == "pr" else None
        dry_txt = " Hatched: normal under 0.3 mm/day, not scored." if v == "pr" else ""
        for s in SEASONS:
            # PDO: without ENSO (partial on N34 + ENSO-free PDO) and raw
            for nm in ("free", "raw"):
                for src in ("cmip6", "obs"):
                    key = f"pdo|{v}|{s}|{nm}|{src}"
                    f, sg = get(key)
                    e = M.get(key, {})
                    if f is None:
                        continue
                    name = f"enso_imp_pdo_{v}_{s}_{nm}_{src}"
                    who = "CMIP6" if src == "cmip6" else OBSNAME[v]
                    if nm == "free":
                        title = f"{who} · {s} {VNAME[v]} co-varying with the same-season ENSO-free PDO"
                        sub = (
                            "Co-variability: mostly the atmosphere driving the sst, not the pdo's effect · partial regression on the ENSO-free PDO, Niño-3.4 alongside, per 1 sd · "
                            + (
                                f"{e['models']} models, {e['members']} members, 1950–2014"
                                if src == "cmip6"
                                else f"{e['n']} seasons, {e['span'][0]}–{e['span'][1]}"
                            )
                            + f" · {100 * e['land_sig']:.0f} % of land "
                            + ("robust" if src == "cmip6" else "significant")
                        )
                    else:
                        title = f"{who} · {s} {VNAME[v]} co-varying with the same-season PDO index"
                        sub = (
                            "Co-variability: mostly the atmosphere driving the sst, not the pdo's effect · simple regression on the PDO index, ENSO left in, per 1 sd · "
                            + (
                                f"{e['models']} models, {e['members']} members, 1950–2014"
                                if src == "cmip6"
                                else f"NCEI PDO, {e['n']} seasons, {e['span'][0]}–{e['span'][1]}"
                            )
                            + f" · {100 * e['land_sig']:.0f} % of land "
                            + ("robust" if src == "cmip6" else "significant")
                        )
                    foot = (
                        (CMIP_DOTS if src == "cmip6" else OBS_DOTS)
                        + (
                            " ENSO-free PDO = the PDO minus its reddened-ENSO part (Newman et al. 2003, 2016): PDO(t) = a·PDO(t−1) + "
                            "b·N34(t), fitted, then driven by Niño-3.4 alone and subtracted."
                            if nm == "free"
                            else ""
                        )
                        + dry_txt
                    )
                    draw_map(
                        OUT / f"{name}.webp",
                        f,
                        sg,
                        lat,
                        lon,
                        LEV[f"reg_{v}"],
                        cmap,
                        per[v],
                        title,
                        sub,
                        foot,
                        dry=dry,
                    )
                    rec(name, key)
            # El Nino / La Nina by ENSO-free PDO phase, matched strength; and the interaction
            for nm, lab, sub0 in (
                (
                    "en",
                    "El Niño",
                    "Co-variability, not a PDO effect: El Niño seasons with the same season's ENSO-free PDO ≥ +0.5 sd minus ≤ −0.5 sd",
                ),
                (
                    "ln",
                    "La Niña",
                    "Co-variability, not a PDO effect: La Niña seasons with the same season's ENSO-free PDO ≥ +0.5 sd minus ≤ −0.5 sd",
                ),
                (
                    "int",
                    "El Niño",
                    "El Niño's same-winter PDO difference minus the neutral-winter one (co-variability)",
                ),
            ):
                key = f"cmp|{v}|{s}|{nm}"
                f, sg = get(key)
                e = M.get(key, {})
                name = f"enso_imp_pdoph_{v}_{s}_{nm}"
                ttl = (
                    f"CMIP6 · {s} {VNAME[v]}: {lab} with a same-winter +PDO minus −PDO"
                    if nm != "int"
                    else f"CMIP6 · {s} {VNAME[v]}: El Niño × same-winter PDO interaction"
                )
                if f is None:
                    draw_map(
                        OUT / f"{name}.webp",
                        np.full((len(lat), len(lon)), np.nan),
                        np.zeros((len(lat), len(lon)), bool),
                        lat,
                        lon,
                        LEV[f"comp_{v}"],
                        cmap,
                        UNIT[f"comp_{v}"],
                        ttl,
                        sub0,
                        "Fewer than 5 models qualify.",
                        untested="Not tested",
                    )
                    rec(name, key)
                    continue
                sub = sub0 + (
                    f" · Niño-3.4 matched ({e['x_a']:+.2f} vs {e['x_b']:+.2f} K) · {e['n_a']:,} vs {e['n_b']:,} events, "
                    f"{e['models']} models"
                    if "n_a" in e
                    else f" · {e['models']} models"
                )
                foot = (
                    CMIP_DOTS
                    + " PDO phase from the SAME season's ENSO-free PDO, which that season's atmosphere largely "
                    "builds, so this is co-variability, not the PDO's effect; events matched in |Niño-3.4| bins."
                    + (
                        " Interaction = (El Niño, +PDO − −PDO) − (neutral, +PDO − −PDO), per model."
                        if nm == "int"
                        else ""
                    )
                    + dry_txt
                )
                draw_map(
                    OUT / f"{name}.webp",
                    f,
                    sg,
                    lat,
                    lon,
                    LEV[f"comp_{v}"],
                    cmap,
                    UNIT[f"comp_{v}"],
                    ttl,
                    sub,
                    foot,
                    dry=dry,
                )
                rec(name, key)
    share_fig(meta, made, index)


def share_fig(meta, made, index):
    """How much of the raw PDO's impact is ENSO: per season and variable, robust land share raw vs ENSO-free, their
    pattern correlation and the variance ratio over land."""
    plt = _plt()
    sh = meta["pdo_share"]
    q = meta["quality"]
    o = meta["obs_ref"]
    rows = [(v, s) for v in ("tas", "pr") for s in SEASONS]
    fig = plt.figure(figsize=(9.6, 1.6 + 0.3 * len(rows) + 0.62))
    H = fig.get_size_inches()[1]
    fig.text(
        0.02,
        1 - 0.14 / H,
        "How much of what co-varies with the PDO over the Americas is ENSO?",
        fontsize=12.5,
        fontweight="bold",
        va="top",
    )
    fig.text(
        0.02,
        1 - 0.46 / H,
        "CMIP6 same-season regressions on the raw PDO against the same on the ENSO-free PDO, over land, 16 models "
        "(co-variability: mostly the atmosphere driving the SST, not the PDO's effect)",
        fontsize=8.6,
        color="#3d3a36",
        va="top",
    )
    hdr = [
        "",
        "robust land,\nraw PDO",
        "robust land,\nENSO-free",
        "robust land,\nwith N34 fitted",
        "pattern r,\nraw vs free",
        "variance kept\nwithout ENSO",
        "model range\nof that share",
    ]
    xs = [0.02, 0.2, 0.33, 0.46, 0.6, 0.73, 0.87]
    y0 = 1 - 0.85 / H
    for x, h in zip(xs, hdr):
        fig.text(x, y0, h, fontsize=8, fontweight="bold", va="top", linespacing=1.1)
    for i, (v, s) in enumerate(rows):
        d = sh[f"{v}|{s}"]
        y = y0 - (0.55 + 0.3 * i) / H
        vals = [
            f"{s} {VNAME[v]}",
            f"{100 * d['raw_land_robust']:.0f} %",
            f"{100 * d['free_land_robust']:.0f} %",
            f"{100 * d['partial_land_robust']:.0f} %",
            f"{d['pattern_r']:+.2f}",
            f"{100 * d['var_share']:.0f} %",
            f"{100 * d['model_var_share'][1]:.0f}–{100 * d['model_var_share'][2]:.0f} %",
        ]
        for x, t in zip(xs, vals):
            fig.text(x, y, t, fontsize=8.6, va="top")
    fig.text(
        0.02,
        0.02,
        (
            f"ENSO-free PDO = PDO minus its reddened-ENSO part, PDO(t) = a·PDO(t−1) + b·N34(t) (Newman et al. 2003, 2016); across the "
            f"429 members a = {q['a'][1]:.2f} ({q['a'][0]:.2f}–{q['a'][2]:.2f}, 10–90 %), and the reddened ENSO explains "
            f"{100 * q['r2'][1]:.0f} % of the monthly PDO variance ({100 * q['r2'][0]:.0f}–{100 * q['r2'][2]:.0f} %); observed "
            f"(NCEI PDO, ERSST v6 Niño-3.4, 1950–2026) a = {o['a']:.2f}, {100 * o['r2']:.0f} %. The lag 0–12 month regression "
            f"of the PDO on Niño-3.4 gives an ENSO-free index correlated {q['r_free_lag'][1]:.2f} with this one. 'Robust' = "
            "across-model t-test FDR 10 % and ≥ 80 % sign agreement. 'Variance kept' = the ENSO-free map's land variance as a "
            "share of the raw map's (per 1 sd of each index): the rest was ENSO."
        ),
        fontsize=7.1,
        color=MUTED,
        va="bottom",
        wrap=True,
    )
    name = "enso_imp_pdo_share"
    fig.savefig(OUT / f"{name}.webp", dpi=110, facecolor="white", pil_kwargs={"quality": 86, "method": 6})
    plt.close(fig)
    made.append(name)
    index["maps"][name] = {"share": sh}


def table_figs(meta, made, index):
    """Per variable and season: CMIP6 regional composites (value only where robust) and the observed El Nino / La Nina
    composites (value only where their own test passes)."""
    plt = _plt()
    from matplotlib.colors import BoundaryNorm, ListedColormap

    R = meta["regions"]
    RC, RO = meta["regions_cmip6"], meta["regions_obs"]
    unit = {"tas": "K", "pr": "%"}
    for v in ("tas", "pr"):
        lv = LEV[f"comp_{v}"]
        cm = ListedColormap(plt.get_cmap("RdBu_r" if v == "tas" else "BrBG")(np.linspace(0.06, 0.94, 256)))
        norm = BoundaryNorm(lv, cm.N, extend="both")
        for s in SEASONS:
            cols = [
                (
                    "CMIP6\n" + CLASS[c].replace("Strong ", "strong\n").replace("Super ", "super\n"),
                    RC.get(f"{v}|{s}|{c}"),
                    "c",
                )
                for c in CLASS
            ] + [(f"{OBSNAME[v]}\n{CLASS[c]}", RO.get(f"{v}|{s}|{c}"), "o") for c in ("en", "ln")]
            fig = plt.figure(figsize=(9.6, 8.4))
            ax = fig.add_axes([0.0, 0.1, 1.0, 0.78])
            ax.axis("off")
            nr, nc = len(R), len(cols)
            x0, cw, rh = 0.22, (1 - 0.23) / nc, 1.0 / (nr + 1.6)
            for j, (lab, _d, kind) in enumerate(cols):
                ax.text(
                    x0 + (j + 0.5) * cw,
                    1 - 0.8 * rh,
                    lab,
                    ha="center",
                    va="center",
                    fontsize=7.8,
                    fontweight="bold",
                    color="#222" if kind == "c" else "#2c4a72",
                    transform=ax.transAxes,
                )
            for i, r in enumerate(R):
                y = 1 - (i + 1.9) * rh
                ax.text(0.01, y, r, ha="left", va="center", fontsize=8.4, transform=ax.transAxes)
                for j, (_lab, d, kind) in enumerate(cols):
                    xc = x0 + (j + 0.5) * cw
                    if d is None:
                        txt, ok, val = "–", False, None
                    elif kind == "c":
                        val = d["value"][i]
                        ok = d["robust"][i]
                        txt = f"{val:+.1f}" if ok else "n.s."
                    elif not d.get("tested"):
                        txt, ok, val = f"n={d['n']}", False, None
                    else:
                        val = d["value"][i]
                        ok = d["sig"][i]
                        txt = f"{val:+.1f}" if ok else "n.s."
                    if ok and val is not None:
                        colr = cm(norm(val))
                        ax.add_patch(
                            plt.Rectangle(
                                (xc - cw / 2 + 0.003, y - rh / 2 + 0.002),
                                cw - 0.006,
                                rh - 0.004,
                                color=colr,
                                transform=ax.transAxes,
                                lw=0,
                            )
                        )
                        lum = 0.299 * colr[0] + 0.587 * colr[1] + 0.114 * colr[2]
                        ax.text(
                            xc,
                            y,
                            txt,
                            ha="center",
                            va="center",
                            fontsize=8.2,
                            transform=ax.transAxes,
                            color="white" if lum < 0.45 else "#111",
                            fontweight="bold",
                        )
                    else:
                        ax.text(xc, y, txt, ha="center", va="center", fontsize=7.6, transform=ax.transAxes, color=MUTED)
            fig.text(
                0.02,
                0.975,
                f"{s} {VNAME[v]} by region — CMIP6 and observed ({unit[v]}"
                f"{' of normal' if v == 'pr' else ''}, event class minus neutral)",
                fontsize=12.2,
                fontweight="bold",
                va="top",
            )
            fig.text(
                0.02,
                0.935,
                f"Land-weighted regional means · {meta['models']} CMIP6 models, {meta['members']} members, "
                f"1950–2014; observed {OBSNAME[v]} on CPC's ONI",
                fontsize=8.6,
                color="#3d3a36",
                va="top",
            )
            fig.text(
                0.02,
                0.085,
                "CMIP6 value shown only where robust: across-model t-test, Benjamini–Hochberg FDR 10 % within the row of 20 "
                "regions, and ≥ 80 % of models agree on the sign. Observed value shown only where a Welch t-test against "
                "neutral seasons passes FDR 10 % within its column; classes with fewer than 8 observed seasons are not "
                "tested (n = number of seasons). n.s. = not significant.",
                fontsize=7.2,
                color=MUTED,
                va="top",
                wrap=True,
            )
            name = f"enso_imp_regions_{v}_{s}"
            fig.savefig(OUT / f"{name}.webp", dpi=110, facecolor="white", pil_kwargs={"quality": 86, "method": 6})
            plt.close(fig)
            made.append(name)
            index["maps"][name] = {"table": True}


if __name__ == "__main__":
    raise SystemExit(main())
