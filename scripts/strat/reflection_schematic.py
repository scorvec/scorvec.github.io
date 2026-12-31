#!/usr/bin/env python3
"""A drawing in three dimensions of what a planetary wave does in the winter stratosphere, for reflection.html.

    python reflection_schematic.py [--out-dir assets/sst]

reflection_schematic_{reflected,absorbed}.webp  the same view, from the North Pacific towards the pole: the wave goes up over
Siberia and is turned back down over Canada, or goes on up and breaks. A drawing, not data: heights are stretched.
"""

from __future__ import annotations

import argparse
import itertools
import sys
from pathlib import Path

import pyproj  # noqa: F401  before cartopy loads its own libproj

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "lib")]

FRONT = 208.0  # the longitude nearest the reader, degrees east
EDGE = 24.0  # the map's southern edge, degrees north
TILT = np.deg2rad(27)  # how far above the horizon the scene is seen from
TOP = 50.0  # km
RISE = 1.62  # the height of TOP in map radii
LEVELS = ((500, 5.5), (100, 16.0), (10, 31.0), (1, 48.0))  # hPa, km
UP, DOWN = "#c8641b", "#2f6fa8"


def flat(lon, lat):
    """Longitude and latitude -> the map plane: right, and towards the reader."""
    r = (90 - np.asarray(lat, float)) / (90 - EDGE)
    a = np.deg2rad(np.asarray(lon, float) - FRONT)
    return r * np.sin(a), r * np.cos(a)


def seen(x, y, km):
    """A point of the scene -> the page."""
    return np.asarray(x), -np.asarray(y) * np.sin(TILT) + np.asarray(km, float) / TOP * RISE * np.cos(TILT)


def at(lon, lat, km):
    return seen(*flat(lon, lat), km)


def ground(ax) -> None:
    import cartopy.feature as cfeature
    import house
    from matplotlib.patches import Polygon

    lon = np.linspace(0, 360, 361)
    ax.add_patch(
        Polygon(np.column_stack(at(lon, np.full(361, EDGE), 0)), fc="#e6eef3", ec=house.EDGE, lw=1.2, zorder=1)
    )
    for land in cfeature.LAND.with_scale("110m").geometries():
        for p in getattr(land, "geoms", [land]):
            c = np.array(p.exterior.coords)
            if c[:, 1].max() < EDGE:
                continue
            step = np.concatenate([np.linspace(a, b, 8, endpoint=False) for a, b in itertools.pairwise(c)])
            ax.add_patch(Polygon(np.column_stack(at(step[:, 0], step[:, 1].clip(EDGE), 0)), fc="#d9d6cb", ec="#a5a196", lw=0.7, zorder=2))  # fmt: skip
    for lat in (40, 60, 80):
        ax.plot(*at(lon, np.full(361, lat), 0), color="white", lw=0.8, alpha=0.8, zorder=2.5)


def vortex(ax, rings) -> None:
    """The vortex as a stack of rings: (km, half length, half width, axis (deg from right), centre right, centre near)."""
    from matplotlib.patches import Polygon

    t = np.linspace(0, 2 * np.pi, 241)
    km = np.linspace(rings[0][0], rings[-1][0], 34)
    par = [np.interp(km, [r[0] for r in rings], [r[i] for r in rings]) for i in range(1, 6)]
    for n, z in enumerate(km):
        a, b, w, cx, cy = (p[n] for p in par)
        w = np.deg2rad(w)
        x = cx + a * np.cos(t) * np.cos(w) - b * np.sin(t) * np.sin(w)
        y = cy + a * np.cos(t) * np.sin(w) + b * np.sin(t) * np.cos(w)
        p = np.column_stack(seen(x, y, z))
        z0 = 4 + z / 100
        ax.add_patch(Polygon(p, fc="#5b7fb5", ec="none", alpha=0.045, zorder=z0))
        if n % 11 == 0:
            far = y < cy
            for part, lw, alpha in ((far, 1.3, 0.45), (~far, 2.4, 0.95)):
                q = np.where(part[:, None], p, np.nan)
                ax.plot(q[:, 0], q[:, 1], color="#274b7a", lw=lw, alpha=alpha, zorder=z0 + (0 if part is far else 2.5))


def ribbon(ax, pts, colours, wide=0.05, zorder=8) -> None:
    """A path through (lon, lat, km) points as a smooth band with an arrow head, in one colour or two halves."""
    from matplotlib.patches import Polygon
    from scipy.interpolate import make_interp_spline

    p = np.array([seen(*flat(a, b), c) for a, b, c in pts])
    k = np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]
    n = 300
    c = make_interp_spline(k, p, k=min(3, len(p) - 1))(np.linspace(0, k[-1], n))
    d = np.gradient(c, axis=0)
    u = d / np.hypot(*d.T)[:, None]
    v = np.column_stack([-u[:, 1], u[:, 0]])
    w = wide * np.linspace(0.65, 1, n)[:, None] / 2
    stop = n - int(np.ceil(wide * 1.5 / k[-1] * n))
    cut = np.linspace(0, stop, len(colours) + 1).astype(int)
    if len(colours) == 2:
        cut[1] = c[:, 1].argmax()
    for colour, a, b in zip(colours, cut[:-1], cut[1:], strict=True):
        side = slice(a, min(b + 1, stop))
        body = np.vstack([(c + v * w)[side], (c - v * w)[side][::-1]])
        ax.add_patch(Polygon(body, fc=colour, ec="white", lw=1.2, zorder=zorder))
    b, side = c[stop - 1], v[-1] * wide * 1.15
    ax.add_patch(Polygon([b + side, c[-1] + u[-1] * wide * 0.4, b - side], fc=colours[-1], ec="white", lw=1.2, zorder=zorder + 0.1))  # fmt: skip


def note(ax, text, xy, to=None, colour=None, size=13, ha="center", weight="semibold"):
    import house

    kw = (
        dict(arrowprops=dict(arrowstyle="-", color=house.MUTED, lw=1.0, shrinkA=2, shrinkB=2)) if to is not None else {}
    )
    t = ax.annotate(text, xy=to if to is not None else xy, xytext=xy, ha=ha, va="center", fontsize=size, fontweight=weight, color=colour or house.INK, linespacing=1.15, zorder=20, **kw)  # fmt: skip
    house.halo(t, width=3.5)


def pressure(ax, lon, lat, letter, colour, size) -> None:
    """A high or a low of the flow at 500 hPa."""
    import house
    from matplotlib.patches import Ellipse

    x, y = at(lon, lat, 2)
    for k in (1.0, 0.68):
        ax.add_patch(Ellipse((x, y), size * k, size * k * np.sin(TILT) * 1.15, fc=colour, alpha=0.28, ec=colour, lw=1.5, zorder=6.5))  # fmt: skip
    house.halo(ax.text(x, y, letter, ha="center", va="center", fontsize=21, fontweight="bold", color=colour, zorder=12))


def profile(ax, wind, turn) -> None:
    """The westerlies against height beside the scene, on the scene's own height scale."""
    import house

    km = np.linspace(0, TOP, 200)
    u = np.interp(km, *zip(*wind, strict=True))
    u = np.convolve(np.pad(u, 20, mode="edge"), np.ones(41) / 41, "valid")
    y = km / TOP * RISE * np.cos(TILT)
    ax.fill_betweenx(y, 0, u, color="#5b7fb5", alpha=0.18, lw=0)
    ax.plot(u, y, color="#274b7a", lw=2.8)
    for f in np.linspace(0.12, 0.95, 7):
        n = int(f * 199)
        ax.annotate("", (u[n], y[n]), (0, y[n]), arrowprops=dict(arrowstyle="-|>", color="#274b7a", lw=1.2, shrinkA=0, shrinkB=0))  # fmt: skip
    if turn is not None:
        ax.axhspan(turn / TOP * RISE * np.cos(TILT), RISE * np.cos(TILT), color="#b3282d", alpha=0.10, lw=0)
    ax.axvline(0, color=house.INK2, lw=1)
    ax.set_xlim(0, 1.12)
    ax.set_xticks([])
    ax.set_yticks([z / TOP * RISE * np.cos(TILT) for _, z in LEVELS], [f"{p} hPa\n{z:.0f} km" for p, z in LEVELS])
    ax.tick_params(axis="y", length=0, labelsize=11.5)
    ax.grid(False)
    ax.set_facecolor("white")
    ax.set_title("West wind near 60°N", fontsize=13, fontweight="bold", loc="left")


def draw(kind: str, out: Path) -> None:
    import house
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon

    back = kind == "reflected"
    fig = plt.figure(figsize=(14.0, 10.4), dpi=112)
    ax = fig.add_axes([0.005, 0.03, 0.755, 0.83])
    ax.set_xlim(-1.12, 1.12)
    ax.set_ylim(-0.56, 1.62)
    ax.set_aspect("equal")
    ax.axis("off")
    ground(ax)
    if back:
        # a strong vortex, drawn out from Siberia to Canada, with a lid the wave cannot pass
        vortex(ax, [(14, 0.52, 0.36, 12, 0.05, 0.02), (31, 0.60, 0.34, 12, 0.03, 0.02), (48, 0.62, 0.42, 12, 0.0, 0.0)])
        t = np.linspace(0, 2 * np.pi, 121)
        x, y = seen(0.80 * np.cos(t), 0.80 * np.sin(t), 41)
        ax.add_patch(Polygon(np.column_stack([x, y]), fc="#b3282d", ec="#b3282d", lw=1.4, alpha=0.20, zorder=7))
        ribbon(ax, [(150, 50, 3), (158, 55, 14), (172, 60, 28), (208, 63, 39.6), (240, 60, 28), (256, 57, 16), (264, 56, 8.5)], (UP, DOWN))  # fmt: skip
        pressure(ax, 206, 58, "H", "#b3282d", 0.36)
        pressure(ax, 276, 58, "L", "#274b7a", 0.36)
        ribbon(ax, [(243, 66, 1), (253, 55, 1), (262, 44, 1), (268, 35, 1)], ("#5aa3d6",), wide=0.075, zorder=7.5)
    else:
        # nothing stops the wave: it breaks aloft and the vortex above is small, slow and pushed off the pole
        vortex(ax, [(14, 0.50, 0.42, 0, 0.0, 0.0), (31, 0.36, 0.27, 20, -0.16, -0.14), (48, 0.20, 0.14, 25, -0.32, -0.26)])  # fmt: skip
        ribbon(ax, [(150, 50, 3), (158, 55, 14), (172, 60, 27), (196, 64, 38), (222, 66, 45)], (UP,))
        for dx, dy, r in ((0.17, 1.33, 0.10), (0.31, 1.25, 0.08), (0.30, 1.42, 0.07)):
            q = np.linspace(0.4, 2 * np.pi * 1.6, 90)
            k = r * (1 - q / q[-1] * 0.8)
            ax.plot(dx + k * np.cos(q), dy + 0.8 * k * np.sin(q), color=UP, lw=2.6, zorder=9, solid_capstyle="round")
    note(ax, "Siberia", at(120, 57, 0), size=12, weight="normal", colour=house.INK2)
    note(ax, "Alaska", (at(208, 60, 0)[0], at(208, 60, 0)[1] - 0.10), size=12, weight="normal", colour=house.INK2)
    note(ax, "North Pole", at(0, 90, 0), size=12, weight="normal", colour=house.INK2)
    note(ax, "1  Wave goes up\nover Siberia", (-0.93, 0.36), at(157, 54, 12), UP)
    if back:
        note(ax, "2  Turned back where the\nwest wind weakens with height", (-0.74, 1.49), (-0.50, 1.24), "#b3282d")
        note(ax, "3  Comes back down\nover Canada", (0.93, 0.62), at(252, 57, 17), DOWN)
        note(ax, "4  Ridge over Alaska,\ntrough over Hudson Bay", (-0.55, -0.49), at(199, 53, 2))
        note(ax, "5  Cold air moves south", (0.72, -0.50), at(263, 42, 1), "#2b77ab")
        note(ax, "Vortex stays strong,\nstretched towards Canada", (0.86, 1.16), (0.60, 0.98), "#274b7a")
        head, sub = "Reflected: the wave is turned back down", "The vortex stays strong. The weather over North America can change within one to two weeks."  # fmt: skip
    else:
        note(ax, "2  No layer stops it:\nit goes on up", (0.72, 0.86), at(203, 64, 40), UP)
        note(ax, "3  Breaks, and slows\nthe west wind", (0.76, 1.34), (0.44, 1.34), UP)
        note(ax, "4  Vortex weakens\nfrom the top and\nmoves off the pole", (-0.88, 1.22), (-0.44, 1.02), "#274b7a")  # fmt: skip
        head, sub = "Absorbed: the wave goes on up and breaks", "The vortex weakens, sometimes to a sudden warming. The surface may feel it weeks later, through the Arctic Oscillation."  # fmt: skip
    side = fig.add_axes([0.845, 0.0, 0.14, 0.1])
    lo, hi = (fig.transFigure.inverted().transform(ax.transData.transform((0, v)))[1] for v in (0, RISE * np.cos(TILT)))
    side.set_position([0.845, lo, 0.14, hi - lo])
    side.set_ylim(0, RISE * np.cos(TILT))
    if back:
        profile(side, [(0, 0.12), (10, 0.35), (16, 0.45), (31, 0.98), (37, 0.95), (50, 0.35)], 35)
        side.set_xlabel("weaker with height\nin the red layer", fontsize=11.5)
    else:
        profile(side, [(0, 0.12), (10, 0.33), (16, 0.40), (31, 0.70), (50, 1.02)], None)
        side.set_xlabel("stronger with height\nall the way up", fontsize=11.5)
    fig.text(0.03, 0.972, head, fontsize=18, fontweight="bold", va="top")
    fig.text(0.03, 0.925, sub, fontsize=12.5, color=house.INK2, va="top")
    fig.text(0.97, 0.012, "Schematic, seen from the North Pacific; heights are stretched.", fontsize=11, color=house.MUTED, ha="right")  # fmt: skip
    path = out / f"reflection_schematic_{kind}.webp"
    fig.savefig(path, dpi=112, pil_kwargs={"quality": 88, "method": 6})
    plt.close(fig)
    print("wrote", path)


def main() -> int:
    import matplotlib

    matplotlib.use("Agg")
    import house

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", type=Path, default=HERE.parents[1] / "assets" / "sst")
    a = ap.parse_args()
    a.out_dir.mkdir(parents=True, exist_ok=True)
    house.apply()
    for kind in ("reflected", "absorbed"):
        draw(kind, a.out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
