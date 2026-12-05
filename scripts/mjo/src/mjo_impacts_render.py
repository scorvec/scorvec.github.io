#!/usr/bin/env python3
"""Draw the MJO impact composites (mjo.html, "MJO impacts by phase and season") from the committed reference
scripts/mjo/data/reference/mjo_impacts_site.npz (built by mjo_impacts.py in mjo-impacts-ref.yml). Runs in Actions
(.github/workflows/mjo-impacts.yml); frames go to the frames branch, the manifest to main.

One animator region per (field, data, period, lag): 8 frames = RMM phases 1-8; plus a one-frame "all eight phases"
strip for the same selection. Periods = the seasons DJF/MAM/JJA/SON, the extended winter NDJFM and single months (the
reference's "periods"); lags are windows (days -2..+2, +8..+12). Only significant cells are shaded (the reference
carries NaN elsewhere).

    python scripts/mjo/src/mjo_impacts_render.py [--procs 4] [--only tas_na]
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


def _ref():
    z = np.load(REF / "mjo_impacts_site.npz")
    meta = json.loads((REF / "mjo_impacts_site.json").read_text())
    return z, meta


def rid(name, data, per, lag, strip=False):
    return f"mi_{name}_{data}_{per}_l{lag:02d}" + ("_s" if strip else "")


def period_label(meta, m):
    return meta["periods"][m][1].replace("NDJFM", "Nov–Mar")


def lag_label(meta, lag):
    a, b = meta.get("lag_windows", {}).get(str(lag), (lag, lag))

    def f(v):
        return f"+{v}" if v > 0 else ("−" + str(-v) if v < 0 else "0")

    return f"days {f(a)} to {f(b)}" if a != b else f"day {f(a)}"


def cbar_label(spec):
    """Colour-bar label: the quantity and its units. The % fields are anomalies as a share of the months' normal
    (−20 % = a fifth below normal), not a percentage of normal."""
    if spec["unit"] == "%":
        return f"{spec['var'].split(',')[0]} anomaly (% of the months' normal)"
    return f"{spec['var']} anomaly ({spec['unit']})"


def _agree_text(meta):
    a = meta.get("tests", {}).get("agree", 0.8)
    return "2/3" if abs(a - 2 / 3) < 0.01 else f"{100 * a:.0f} %"


def _note(z, meta, name, data, li, p, m):
    if data == "obs":
        ev = int(z[f"obs_{name}_events"][p, m])
        per = meta.get("obs_periods", {}).get(name.replace("prpct_", "pr_"))
        yrs = f"{per[:4]}–{per[12:16]}" if per else ("1997–2024" if name.startswith("pr") else "1979–2024")
        src = (
            ("GPCP 1DD" if name.startswith("pr") else "ERA5" + (" 200 hPa" if name == "chi_trop" else "")) + ", " + yrs
        )
        tested = ev >= 8
        return tested, (
            f"{src} · {ev} MJO events (ERA5 RMM, amplitude ≥ 1) · shaded only where significant: "
            f"event-block bootstrap, false-discovery rate 10 % over the map"
        )
    nm = int(z[f"cmip6_{name}_nmod"][li, p, m])
    tested = nm >= 5
    return tested, (
        f"mean of {nm} CMIP6 models{' (250 hPa)' if name == 'chi_trop' else ''}, 1979–2014 · shaded only where robust: "
        "across-model t-test, "
        f"false-discovery rate 10 % over the map, and ≥ {_agree_text(meta)} of the models agree on the sign"
    )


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
    m = ax.pcolormesh(lo, lat, np.ma.masked_invalid(F), cmap=cmap, norm=norm, transform=crs, shading="nearest")
    ax.add_feature(cf.COASTLINE.with_scale("110m"), lw=0.6 * lw, edgecolor="#333")
    if spec["grid"] in ("na", "sa"):
        ax.add_feature(cf.BORDERS.with_scale("110m"), lw=0.35 * lw, edgecolor="#555")
    if spec["grid"] == "na":
        ax.add_feature(cf.STATES.with_scale("110m"), lw=0.2 * lw, edgecolor="#777")
    return m


def render_one(job):
    """One selection: 8 phase frames + the strip."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import cartopy.crs as ccrs

    name, data, m, li, lag = job
    z, meta = _ref()
    spec = FIELD[name]
    g = spec["grid"]
    lat, lon = z[f"lat_{g}"], z[f"lon_{g}"]
    A = z[f"{data}_{name}"][li].astype(np.float32)  # (phase, month, cells)
    proj = ccrs.PlateCarree(central_longitude=0 if g in ("na", "sa") else 180)
    crs = ccrs.PlateCarree()
    per = meta["periods"][m][0]
    plab = period_label(meta, m)
    llab = lag_label(meta, lag)
    split = "_" in per  # a season in one ENSO state: the strip only, no one-phase loop
    out = ANIM / rid(name, data, per, lag)
    if not split:
        out.mkdir(parents=True, exist_ok=True)
        for f in out.glob("F*.webp"):
            f.unlink()
    frames = []
    asp = {"na": 2.0, "sa": 60 / 72, "nh": 4.0, "trop": 4.0, "band": 12.0}[g]  # map width / height (plate carree)
    W = {"na": 9.0, "sa": 6.4, "nh": 11.0, "trop": 11.0, "band": 11.0}[g]
    mw = W - 0.3
    mh = mw / asp
    top, bot = 0.95, 0.72  # inches: header, colour bar
    H = mh + top + bot
    for p in range(0 if split else 8):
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
            fontsize=8.2,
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
    _, note = _note(z, meta, name, data, li, 0, m)
    if data == "obs":
        note = note.split(" · ", 1)[0] + " · MJO events (ERA5 RMM, amplitude ≥ 1) · " + note.split(" · ")[-1]
    head_txt = f"{DATA[data]} · {plab} · {llab}"
    var_txt = f"{spec['var']} anomaly by MJO phase" + (", 15°S–15°N" if g == "band" else "")
    # strip: all eight phases, grid shaped by the map aspect, drawn at the size the page shows it and at 180 dpi for
    # sharp screens, so its type reads at the page's own sizes (drawn at 15 in and scaled down, its labels came out
    # about 7 px tall). Desktop: about 9 in across the ~860 px figure. Phone (_sp): about 3.9 in across ~360 px,
    # the maps in fewer columns and the type larger; the wide maps (hemisphere, tropics) one to a row.
    for phone in (False, True):
        if phone:
            cols, rows = {"na": (2, 4)}.get(g, (4, 2) if g == "sa" else (1, 8))
            fs = {"title": 11.5, "note": 7.5, "phase": 9, "num": 12, "cb": 8, "cbl": 8, "flag": 8}
        else:
            cols, rows = {"nh": (2, 4), "trop": (2, 4), "band": (1, 8)}.get(g, (4, 2))
            fs = {"title": 10.5, "note": 6.5, "phase": 8, "num": 11, "cb": 6.5, "cbl": 7, "flag": 7.5}
        num = cols == 1  # one column: each phase's number in the margin on its left (no title row)
        short = phone and g == "sa"  # 4 narrow maps a row: "Phase n" only
        left = 0.36 if num else 0.08  # inches: the left margin
        gx = 0.07  # inches: between maps
        if phone:
            pw = (3.9 - left - 0.08 - (cols - 1) * gx) / cols
        else:
            pw = {"na": 2.25, "sa": 1.62, "nh": 3.5, "trop": 3.5, "band": 8.6}[g]
        ph_ = pw / asp
        tit = 0.0 if num else (0.24 if phone else 0.2)  # inches: a map's title row
        head = 0.9 if phone else 0.5  # inches: the header (two title lines and the note on a phone)
        foot = 0.66 if phone else 0.6  # inches: the colour bar
        SW = cols * pw + (cols - 1) * gx + left + 0.08
        SH = head + rows * (ph_ + tit) + (rows - 1) * 0.06 + foot
        so = ANIM / (rid(name, data, per, lag, strip=True) + ("p" if phone else ""))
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
            tested, _ = _note(z, meta, name, data, li, p, m)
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
            if num:
                ax.text(
                    -0.012,
                    0.5,
                    f"{p + 1}",
                    transform=ax.transAxes,
                    ha="right",
                    va="center",
                    fontsize=fs["num"],
                    fontweight="bold",
                )
            else:
                t = f"Phase {p + 1}" if short else f"Phase {p + 1} · {PHASE_WHERE[p + 1]}"
                ax.set_title(t, fontsize=fs["phase"], fontweight="bold", loc="left", pad=2.5)
        if phone:  # two title lines, then the note wrapped to the strip's width
            fig.text(0.08 / SW, 1 - 0.06 / SH, head_txt, fontsize=fs["title"], fontweight="bold", va="top")
            fig.text(0.08 / SW, 1 - 0.3 / SH, var_txt, fontsize=fs["title"] - 1.5, va="top")
            fig.text(0.08 / SW, 1 - 0.52 / SH, note, fontsize=fs["note"], color=MUTED, va="top", wrap=True)
        else:
            fig.text(
                0.08 / SW, 1 - 0.07 / SH, f"{head_txt}: {var_txt}", fontsize=fs["title"], fontweight="bold", va="top"
            )
            fig.text(0.08 / SW, 1 - 0.3 / SH, note, fontsize=fs["note"], color=MUTED, va="top", wrap=True)
        cw = min(5.4, 0.92 * SW) / SW  # 14 ticks need ~5.4 in; a phone labels every other one
        cax = fig.add_axes([(1 - cw) / 2, 0.36 / SH, cw, 0.1 / SH])
        cb = fig.colorbar(mesh, cax=cax, orientation="horizontal", ticks=spec["lv"])
        cb.set_label(cbar_label(spec), fontsize=fs["cbl"], labelpad=1)
        lab = [f"{v:g}".replace("-", "−") for v in spec["lv"]]
        if phone:  # every other label, outward from the first colour step either side of zero
            mid = len(lab) // 2
            lab = [t if (i - mid if i >= mid else mid - 1 - i) % 2 == 0 else "" for i, t in enumerate(lab)]
        cb.ax.set_xticklabels(lab)
        cb.ax.tick_params(labelsize=fs["cb"], pad=1, length=2)
        cb.outline.set_linewidth(0.5)
        for f in so.glob("F*.webp"):
            f.unlink()
        fig.savefig(so / "F01.webp", dpi=180, facecolor="white", pil_kwargs={"quality": 65, "method": 6})
        plt.close(fig)
    return name, data, m, lag, frames


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    z, meta = _ref()
    lags = meta["lags"]
    names = [n for n in FIELD if f"obs_{n}" in z.files or f"cmip6_{n}" in z.files]
    if a.only:
        names = [n for n in names if n in a.only.split(",")]
    jobs = [
        (n, d, m, li, lag)
        for n in names
        for d in DATA
        if f"{d}_{n}" in z.files
        for m in range(len(meta["periods"]))
        for li, lag in enumerate(lags)
    ]
    t0 = time.time()
    # Natural Earth is downloaded on first use: fetch it HERE, once, before the pool, or the workers race to write
    # the same shapefiles and read each other's half-written copies (struct.error on the first Actions run).
    import cartopy.feature as cf

    for feat in (cf.COASTLINE, cf.BORDERS, cf.STATES):
        list(feat.with_scale("110m").geometries())
    regions = {}
    with ProcessPoolExecutor(a.procs) as ex:
        for name, data, m, lag, frames in ex.map(render_one, jobs, chunksize=4):
            lab = (
                f"{DATA[data]} · {FIELD[name]['var']} ({REGION[FIELD[name]['grid']]}) · {period_label(meta, m)} · "
                f"{lag_label(meta, lag)}"
            )
            per = meta["periods"][m][0]
            if frames:  # the ENSO-split seasons have the strip only
                regions[rid(name, data, per, lag)] = {"label": lab, "n_frames": 8, "frames": frames}
            for sfx in ("", "p"):  # the strip, and its phone layout
                regions[rid(name, data, per, lag, True) + sfx] = {
                    "label": lab + " · all phases",
                    "n_frames": 1,
                    "frames": [{"idx": 0, "file": "F01.webp", "date": "strip", "label": "All eight phases"}],
                }
    ANIM.mkdir(parents=True, exist_ok=True)
    man = {
        "ver": int(time.time()),
        "selectorLabel": "Selection",
        "regions": regions,
        "default": rid("tas_na", "cmip6", "djf", lags[-1], True),
    }
    (ANIM / "mjo_impacts_manifest.json").write_text(json.dumps(man))
    print(f"{len(jobs)} selections, {len(regions)} regions in {time.time() - t0:.0f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
