#!/usr/bin/env python3
"""The frames of the Hadley and Walker loops: a week's overturning against ERA5's normal for the date.

A frame is a cross-section over a strip. The cross-section shades the mass streamfunction less its normal and draws
the week's own cells as lines, with arrowheads the way the air goes round them and the normal cells' outline in grey.
The strip gives the rising and sinking those cells take through the middle troposphere, the week's against the
normal. The Walker frame ends on a map of the equatorial belt, so that a longitude reads as a place.

overturn_hist.py draws the analysed weeks with these, overturn_fc.py the forecasts.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy.interpolate import RegularGridInterpolator

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "lib"))
import house

A, G = 6.371e6, 9.80665
UNIT = 1e10  # kg/s in one unit of the streamfunctions
MID = (300.0, 700.0)  # hPa: the layer of the strips, as of the cells' edges and the Walker indices
P_TICKS = [1000, 850, 700, 500, 300, 200, 100]
MORE, LESS = "#2f7d6f", "#a8763a"  # the strip: more rising than normal, more sinking
NORMAL = house.ROLE["normal"]
W = 13.4  # inches: both loops' frames
SMOOTH = 13  # points (27 degrees of longitude) of the window the Walker strip is smoothed with


def upward(psi, p_hpa, x, per_radian: float | np.ndarray, around: int = 0):
    """The upward motion (hPa/day) a streamfunction takes through MID: -omega = ``per_radian`` x dPsi/dx, with x the
    section's latitudes or longitudes in degrees. ``around``: the points of the Hann window it is smoothed with, on
    longitudes that close on themselves (first = last)."""
    mid = psi[(p_hpa >= MID[0]) & (p_hpa <= MID[1])].mean(axis=0) * UNIT
    up = per_radian * np.gradient(mid, np.deg2rad(x)) * 864.0
    if around:
        w = np.hanning(around + 2)[1:-1]
        ring = np.convolve(np.r_[up[-around - 1 : -1], up[:-1], up[1 : around + 1]], w / w.sum(), "same")
        up = np.r_[ring[around:-around], ring[around]]
    return up


def arrowheads(ax, cs, x, p_hpa, field, every: float = 2.6, least: float = 0.9) -> None:
    """Arrowheads along a streamfunction's contour lines, the way the air moves on them: with the higher values on
    its right, in a section with north or east to the right and pressure falling upwards. One for every ``every``
    inches of a line, none on a line shorter than ``least``."""
    dpi = ax.figure.dpi
    o = np.argsort(x)
    value = RegularGridInterpolator((p_hpa, x[o]), field[:, o], bounds_error=False)
    to_px, to_data = ax.transData.transform, ax.transData.inverted().transform
    box = ax.bbox
    for path in cs.get_paths():
        for part in path._iter_connected_components():
            px = to_px(part.vertices)
            seen = (px[:, 0] >= box.x0) & (px[:, 0] <= box.x1) & (px[:, 1] >= box.y0) & (px[:, 1] <= box.y1)
            for run in np.split(px, np.flatnonzero(np.diff(seen.astype(int))) + 1):
                if len(run) < 3 or not box.contains(*run[1]):
                    continue
                along = np.r_[0.0, np.cumsum(np.hypot(*np.diff(run, axis=0).T))]
                if along[-1] < least * dpi:
                    continue
                n = max(1, round(along[-1] / (every * dpi)))
                for i in range(n):
                    k = int(np.clip(np.searchsorted(along, along[-1] * (i + 0.5) / n), 1, len(run) - 2))
                    way = run[k + 1] - run[k - 1]
                    way = way / (np.hypot(*way) or 1.0)
                    right = np.array([way[1], -way[0]]) * 0.07 * dpi
                    (xr, pr), (xl, pl) = to_data(run[k] + right), to_data(run[k] - right)
                    hi, lo = float(value((pr, xr))), float(value((pl, xl)))
                    if not np.isfinite([hi, lo]).all() or hi == lo:
                        continue
                    way = way if hi > lo else -way
                    ax.annotate(
                        "",
                        xy=to_data(run[k] + way * 0.06 * dpi),
                        xytext=to_data(run[k] - way * 0.06 * dpi),
                        arrowprops=dict(
                            arrowstyle="-|>", color=house.INK, lw=0, shrinkA=0, shrinkB=0, mutation_scale=13
                        ),
                        zorder=6,
                    )


def section(ax, x, p_hpa, shade, cells, normal, lim: float, step: float, agree=None):
    """The cross-section on ``ax``: ``shade`` (the streamfunction less its normal) in colour to +-``lim``, dotted where
    ``agree``; ``cells`` (the streamfunction itself) as lines every ``step`` with arrowheads; the ``normal`` cells'
    outline, at +-``step``, in grey. Returns the shading."""
    levs = np.linspace(-lim, lim, 21)
    cf = ax.contourf(x, p_hpa, shade, levels=levs, cmap="RdBu_r", extend="both", zorder=1)
    if agree is not None:
        house.stipple(ax, x, p_hpa, agree, zorder=1.5)
    ax.contour(x, p_hpa, normal, levels=[-step, step], colors=NORMAL, linewidths=2.2, alpha=0.75, zorder=3)
    top = step * np.ceil(np.nanmax(np.abs(cells)) / step)
    rungs = np.arange(step, top + step / 2, step)
    cs = ax.contour(x, p_hpa, cells, levels=np.r_[-rungs[::-1], rungs], colors=house.INK, linewidths=1.0, zorder=4)
    ax.contour(x, p_hpa, cells, levels=[0], colors=house.INK2, linewidths=1.3, zorder=4)
    ax.set_ylim(1000, 100)
    ax.set_yscale("log")
    ax.set_yticks(P_TICKS)
    ax.set_yticklabels(P_TICKS)
    ax.minorticks_off()
    ax.set_ylabel("pressure (hPa)")
    arrowheads(ax, cs, np.asarray(x, float), np.asarray(p_hpa, float), cells)
    return cf


def strip(ax, x, now, normal, colour: str, floor: tuple):
    """The strip under a section: the upward motion ``now`` against ``normal``, the gap between them tinted by its
    sign; ``floor`` is the least range of its axis, so that a loop's frames keep one scale."""
    ax.axhline(0, color=house.ROLE["zero"], lw=0.9, zorder=1)
    ax.fill_between(x, normal, now, where=now >= normal, color=MORE, alpha=0.3, lw=0, interpolate=True, zorder=2)
    ax.fill_between(x, normal, now, where=now < normal, color=LESS, alpha=0.3, lw=0, interpolate=True, zorder=2)
    ax.plot(x, normal, color=NORMAL, lw=1.6, ls=(0, (4, 2.5)), zorder=3)
    ax.plot(x, now, color=colour, lw=2.4, zorder=4)
    lo, hi = np.nanmin(np.r_[now, normal]), np.nanmax(np.r_[now, normal])
    ax.set_ylim(min(floor[0], 1.08 * lo), max(floor[1], 1.08 * hi))
    ax.set_ylabel("hPa/day")
    ax.grid(axis="y", color=house.GRID, lw=0.6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def keys(fig, x: float, y_section: float, y_strip: float, whose: str, colour: str, step: float, members: str) -> None:
    """The frame's two keys, in its right margin at ``x`` (a share of its width): the section's lines beside the
    section's foot, the strip's beside the strip."""
    lines = [
        Line2D([], [], color=house.INK, lw=1.0, marker=">", ms=5, markevery=[1], label=f"the cells, every {step:g}"),
        Line2D([], [], color=NORMAL, lw=2.2, alpha=0.75, label=f"normal cells at ±{step:g}"),
    ]
    if members:
        lines.append(Patch(fc="none", ec=house.INK2, lw=0, hatch="...", label=members))
    kw = dict(loc="lower left", frameon=False, fontsize=8.6, handlelength=1.9, borderaxespad=0, labelspacing=0.5)
    fig.legend(handles=lines, bbox_to_anchor=(x, y_section), **kw)
    fig.legend(
        handles=[
            Line2D([], [], color=colour, lw=2.4, label=whose),
            Line2D([], [], color=NORMAL, lw=1.6, ls=(0, (4, 2.5)), label="normal"),
            Patch(fc=MORE, alpha=0.3, label="more rising"),
            Patch(fc=LESS, alpha=0.3, label="more sinking"),
        ],
        bbox_to_anchor=(x, y_strip),
        **kw,
    )


def colourbar(fig, cf, rect: list, lim: float) -> None:
    """The shading's key at ``rect``, with the sense of each end named."""
    cax = fig.add_axes(rect)
    parts = next(k for k in (6, 4, 2) if round(20 * lim / k, 6) % 1 == 0)  # round numbers at the ticks
    cb = fig.colorbar(cf, cax=cax, ticks=np.linspace(-lim, lim, parts + 1))
    cb.ax.tick_params(labelsize=8.5)
    kw = dict(transform=cax.transAxes, ha="left", fontsize=8.6)
    cax.text(0, 1.3, "less normal (10¹⁰ kg/s)", va="bottom", color=house.INK, fontweight="semibold", **kw)
    cax.text(0, 1.13, "more clockwise", va="bottom", color=house.MUTED, **kw)
    cax.text(0, -0.13, "more anticlockwise", va="top", color=house.MUTED, **kw)


def degrees(v: float, sides: str) -> str:
    """A tick's name: 30°S, 0°, 150°W."""
    v = (v + 180) % 360 - 180 if sides == "EW" else v
    return f"{abs(v):g}°" + ("" if v in (0, 180, -180) else sides[int(v < 0)])


def _frame(height: float, title: str, sub: str, credit: str):
    """A frame W inches wide with ``height`` inches of panels: the figure, with its title, subtitle and credit set, and
    the inches under and over the panels."""
    sub, credit, top, bot, under, _ = house.frame_lines(W, credit, sub)
    if "\n" in sub + credit:
        raise ValueError("a loop's frames keep one size: the subtitle and the credit are one line each")
    h = top + height + bot
    fig = plt.figure(figsize=(W, h))
    fig.text(0.72 / W, 1 - 0.14 / h, title, fontsize=13.5, fontweight="bold", va="top", color=house.INK)
    fig.text(0.72 / W, 1 - under / h, sub, fontsize=9.4, va="top", color=house.MUTED)
    fig.text(0.72 / W, 0.06 / h, credit, fontsize=8.2, va="bottom", color=house.MUTED)
    return fig, bot, h


LEFT, RIGHT = 0.72, 2.6  # inches beside the panels: the pressure axis, the keys


def hadley(
    out,
    psi,
    clim,
    p_hpa,
    lat,
    lim,
    title,
    sub,
    credit,
    result,
    whose="this week",
    colour=None,
    agree=None,
    members="",
):
    """A frame of the Hadley loop: ``psi`` (level x latitude, 10^10 kg/s) against ``clim``, with the ``result`` line
    over it. A forecast's frame names its lines (``whose``), takes its model's ``colour`` and dots the shading where
    ``agree``, under the key's label ``members``."""
    sec, gap, low, foot = 3.7, 0.5, 1.3, 0.1
    fig, bot, h = _frame(sec + gap + low + foot, title, sub, credit)
    wide = W - LEFT - RIGHT
    y_low = bot + foot
    ax = fig.add_axes([LEFT / W, (y_low + low + gap) / h, wide / W, sec / h])
    seen = np.abs(lat) <= 45
    x = lat[seen]
    cf = section(
        ax,
        x,
        p_hpa,
        (psi - clim)[:, seen],
        psi[:, seen],
        clim[:, seen],
        lim,
        5.0,
        None if agree is None else agree[:, seen],
    )
    ax.set_title(result, loc="left", fontsize=10.2, fontweight="semibold", color=house.INK, pad=7)
    ax.axvline(0, color=house.ROLE["zero"], lw=0.7, zorder=2)
    ax.set_xlim(-45, 45)
    ax.set_xticks(range(-45, 46, 15))
    ax.tick_params(labelbottom=False)
    per = 1.0 / (2 * np.pi * A**2 * np.cos(np.deg2rad(x))) * G
    bx = fig.add_axes([LEFT / W, y_low / h, wide / W, low / h], sharex=ax)
    strip(
        bx, x, upward(psi[:, seen], p_hpa, x, per), upward(clim[:, seen], p_hpa, x, per), colour or house.INK, (-30, 60)
    )
    bx.set_title(
        f"Upward motion through {MID[0]:g}–{MID[1]:g} hPa", loc="left", fontsize=9.6, fontweight="semibold", pad=4
    )
    bx.set_xticks(range(-45, 46, 15))
    bx.set_xticklabels([degrees(v, "NS") for v in range(-45, 46, 15)])
    key_x = (LEFT + wide + 0.2) / W
    _margin(fig, cf, key_x, (y_low + low + gap) / h, sec / h, y_low / h, lim, 5.0, whose, colour, members)
    _save(fig, out)


def _margin(fig, cf, x, y_sec, h_sec, y_low, lim, step, whose, colour, members: str) -> None:
    """The right margin of a frame: the shading's key beside the section's top, the lines' beside its foot, the
    strip's beside the strip."""
    inch = 1 / fig.get_figheight()
    colourbar(fig, cf, [x, y_sec + 1.0 * inch, 0.17 / W, h_sec - 1.75 * inch], lim)
    keys(fig, x, y_sec, y_low, whose, colour or house.INK, step, members)


def _save(fig, out) -> None:
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=110, facecolor="white", pil_kwargs={"quality": 88, "method": 6})
    plt.close(fig)


def walker(
    out,
    psi,
    clim,
    p_hpa,
    lon,
    belt,
    lim,
    title,
    sub,
    credit,
    result,
    whose="this week",
    colour=None,
    agree=None,
    members="",
):
    """A frame of the Walker loop, as ``hadley``'s: ``psi`` (level x longitude round the equator, 10^10 kg/s) of the
    belt ``belt`` degrees either side of it, against ``clim``; the map under it shows the belt."""
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature

    wide = W - LEFT - RIGHT
    span = 20.0  # degrees of latitude either side of the equator on the map
    chart = wide * 2 * span / 360.0
    sec, gap, low, foot = 3.3, 0.5, 1.3, -0.2  # (the map names its own longitudes: nothing under it)
    fig, bot, h = _frame(sec + gap + low + 0.16 + chart + foot, title, sub, credit)
    y_map = bot + foot
    y_low = y_map + chart + 0.16
    ax = fig.add_axes([LEFT / W, (y_low + low + gap) / h, wide / W, sec / h])
    cf = section(ax, lon, p_hpa, psi - clim, psi, clim, lim, 0.25, agree)
    ax.set_title(result, loc="left", fontsize=10.2, fontweight="semibold", color=house.INK, pad=7)
    ax.set_xlim(0, 360)
    ax.set_xticks(range(0, 361, 30))
    ax.tick_params(labelbottom=False)
    per = G / (A * A * np.deg2rad(2 * belt))
    bx = fig.add_axes([LEFT / W, y_low / h, wide / W, low / h], sharex=ax)
    now, usual = (upward(f, p_hpa, lon, per, SMOOTH) for f in (psi, clim))
    strip(bx, lon, now, usual, colour or house.INK, (-25, 35))
    bx.set_title(
        f"Upward motion through {MID[0]:g}–{MID[1]:g} hPa in the east–west overturning",
        loc="left",
        fontsize=9.6,
        fontweight="semibold",
        pad=4,
    )
    bx.tick_params(labelbottom=False)
    mx = fig.add_axes([LEFT / W, y_map / h, wide / W, chart / h], projection=ccrs.PlateCarree(central_longitude=180))
    mx.set_xlim(-180, 180)  # the projection's own limits: 0 to 360 east (set_extent collapses them in cartopy 0.26)
    mx.set_ylim(-span, span)
    mx.set_facecolor(house.SEA)
    mx.add_feature(cfeature.LAND.with_scale("110m"), fc=house.LAND, ec="none", zorder=1)
    house.coasts(mx, lw=0.6)
    mx.fill_between(
        [0, 359.99], -belt, belt, color=house.ACCENT, alpha=0.22, lw=0, transform=ccrs.PlateCarree(), zorder=2
    )
    key_x = (LEFT + wide + 0.2) / W
    _margin(fig, cf, key_x, (y_low + low + gap) / h, sec / h, y_low / h, lim, 0.25, whose, colour, members)
    fig.legend(
        handles=[Patch(fc=house.ACCENT, alpha=0.22, label=f"the belt, {belt:g}°S–{belt:g}°N")],
        loc="lower left",
        bbox_to_anchor=(key_x, (y_map + chart / 2 - 0.1) / h),
        frameon=False,
        fontsize=8.6,
        handlelength=1.9,
        borderaxespad=0,
    )
    _save(fig, out)
