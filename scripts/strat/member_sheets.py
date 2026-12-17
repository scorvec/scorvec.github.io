#!/usr/bin/env python3
"""Every member's 10 hPa height on one sheet a day: a polar stamp per member, the members' mean first.

Shaded, each member's height anomaly from the ERA5 1991-2020 normal of the day, less its own mean over the sheet's
latitudes (strat_maps.demean_height: the whole surface rises and falls with the QBO, the trend and a model's drift, and
that is not the vortex). Black, the height itself every STEP m. A stamp's ring and name take the colour of the member's
vortex shape that day where the caller has one (vortex_shape.py: split, displaced).

One Axes holds the sheet: the stamps are drawn in a polar stereographic plane of their own making, each offset to its
place, so a sheet of fifty maps costs fifty filled contours and no map projection.

    frames = sheets("z10m_aifs", "AIFS-ENS", init, hours, z, anomaly, lat, lon, credit, out_dir, names, states)
"""

from __future__ import annotations

from functools import cache
from pathlib import Path

import numpy as np
import pandas as pd

LEVELS = np.arange(-1000, 1001, 100)  # m
STEP = 480.0  # m: the height contours
PITCH_X, PITCH_Y = 2.14, 2.42  # a stamp has radius 1; its name sits in the gap above
WIDTH = 13.0  # inches
INK, MUTED = "#1f1f1f", "#6f6b64"
TAG = {"displaced": "displaced", "split": "split", "none": "no vortex"}  # the vortex shapes a stamp is marked for


def columns(n: int) -> int:
    """How many stamps across for n of them: a sheet wider than it is tall, to fit a screen."""
    return 11 if n > 40 else min(max(n, 1), 8)


def plane(lat: np.ndarray, lon: np.ndarray, south: float) -> tuple[np.ndarray, np.ndarray]:
    """Polar stereographic x, y of (lat, lon) in degrees, the circle of latitude `south` at radius 1, 0 E downwards."""
    r = np.tan(np.deg2rad(90.0 - lat) / 2.0) / np.tan(np.deg2rad(90.0 - south) / 2.0)
    a = np.deg2rad(lon)
    return r * np.sin(a), -r * np.cos(a)


@cache
def coast(south: float) -> tuple:
    """The 110 m coastline north of `south` as line segments in the stamp's plane."""
    import cartopy.feature as cfeature

    segs = []
    for g in cfeature.COASTLINE.with_scale("110m").geometries():
        for line in getattr(g, "geoms", [g]):
            xy = np.asarray(line.coords)
            keep = xy[:, 1] >= south
            runs = np.split(np.arange(len(xy)), np.flatnonzero(np.diff(keep.astype(int))) + 1)
            segs.extend(np.column_stack(plane(xy[r, 1], xy[r, 0], south)) for r in runs if keep[r[0]] and len(r) > 1)
    return tuple(segs)


def demean(a: np.ndarray, lat: np.ndarray) -> np.ndarray:
    """a (..., lat, lon) less its own area mean."""
    w = np.cos(np.deg2rad(lat))[:, None] * np.ones(a.shape[-1])
    return a - ((a * w).sum((-2, -1)) / w.sum())[..., None, None]


def _sheet(title, sub, credit, stamps, lat, lon, out: Path) -> None:
    """One sheet: stamps = [(name, height, anomaly, colour or None), ...] on (lat, lon), lat rising to the pole."""
    import matplotlib

    matplotlib.use("Agg")
    import house
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    from matplotlib.patches import Circle

    house.apply()
    cols = columns(len(stamps))
    rows = -(-len(stamps) // cols)
    w, h = cols * PITCH_X, rows * PITCH_Y
    head, foot = 0.82, 0.74  # inches: the title lines; the colour bar and the credit
    scale = WIDTH * 0.97 / w  # inches per unit of the plane
    H = head + foot + h * scale
    with house.scaled(house.FRAME_TYPE):
        fig = plt.figure(figsize=(WIDTH, H), dpi=130)
    ax = fig.add_axes([0.015, foot / H, 0.97, h * scale / H])
    ax.set_xlim(0, w)
    ax.set_ylim(-h, 0)
    ax.set_aspect("equal")
    ax.axis("off")
    south = float(lat[0])
    lonc = np.append(lon, lon[0] + 360.0)
    X, Y = plane(*np.meshgrid(lat, lonc, indexing="ij"), south)
    shore = coast(south)
    cf = None
    for i, (name, z, a, colour) in enumerate(stamps):
        cx, cy = (i % cols + 0.5) * PITCH_X, -(i // cols) * PITCH_Y - PITCH_Y + 1.06
        ring = Circle((cx, cy), 1.0, transform=ax.transData, fc="none", ec=colour or "#8a8a8a",
                      lw=2.0 if colour else 0.7, zorder=6)  # fmt: skip
        ax.add_patch(ring)
        for field, draw in ((a, "fill"), (z, "line")):
            f = field.astype(np.float64)
            f[-1] = f[-1].mean()  # the pole is one point
            f = np.concatenate([f, f[:, :1]], axis=1)
            if draw == "fill":
                cs = cf = ax.contourf(X + cx, Y + cy, f, levels=LEVELS, cmap="RdBu_r", extend="both", zorder=1)
            else:
                lv = np.arange(np.floor(np.nanmin(f) / STEP) * STEP, np.nanmax(f) + STEP, STEP)
                cs = ax.contour(X + cx, Y + cy, f, levels=lv, colors=INK, linewidths=0.45, zorder=3)
            cs.set_clip_path(ring)
        lc = LineCollection([np.add(s, (cx, cy)) for s in shore], colors="#3a3a3a", linewidths=0.3, zorder=4)
        lc.set_clip_path(ring)
        ax.add_collection(lc)
        ax.text(cx, cy + 1.07, name, ha="center", va="bottom", fontsize=8.5, color=colour or INK,
                fontweight="bold" if colour or i == 0 else "normal")  # fmt: skip
    fig.text(0.015, 1 - 0.14 / H, title, fontsize=14, fontweight="bold", va="top")
    fig.text(0.015, 1 - 0.50 / H, sub, fontsize=9.5, color="#333", va="top")
    cax = fig.add_axes([0.30, 0.40 / H, 0.40, 0.13 / H])
    cb = fig.colorbar(cf, cax=cax, orientation="horizontal", ticks=LEVELS[::4])
    cb.ax.tick_params(labelsize=8)
    cax.text(1.07, 0.5, "m", transform=cax.transAxes, va="center", fontsize=8.5)
    fig.text(0.015, 0.06 / H, credit, fontsize=8, color=MUTED)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=130, facecolor="white", pil_kwargs={"quality": 78, "method": 6})
    plt.close(fig)


def sheets(
    rid: str,
    label: str,
    init: pd.Timestamp,
    hours,
    z: np.ndarray,
    anomaly: np.ndarray,
    lat: np.ndarray,
    lon: np.ndarray,
    credit: str,
    out_dir: Path,
    names: list[str],
    states: np.ndarray | None = None,
    note: str = "",
) -> list:
    """A sheet per lead of z and anomaly (member, lead, lat, lon; m; lat rising to the pole) into out_dir/rid/, the
    members named `names`; states (member, lead) are vortex_shape's. -> the loop's frames, for its manifest."""
    import vortex_shape as VS

    d = out_dir / rid
    d.mkdir(parents=True, exist_ok=True)
    for old in d.glob("*.webp"):
        old.unlink()
    a = demean(anomaly, lat)
    n = z.shape[0]
    tag = {i: (VS.STATE_COLOUR[k], TAG[k]) for i, k in enumerate(VS.STATES) if k in TAG}
    sub = f"Run {init:%Y-%m-%d %HZ} · {n} members and their mean · shaded: anomaly, m · black every {STEP / 10:.0f} dam"
    if states is not None:
        sub += " · ringed: " + ", ".join(lab for _, lab in tag.values())
    frames = []
    for k, hr in enumerate(hours):
        valid = init + pd.Timedelta(hours=int(hr))
        stamps = [("Mean", z[:, k].mean(0), a[:, k].mean(0), None)]
        for i in range(n):
            colour, what = tag.get(int(states[i, k]), (None, "")) if states is not None else (None, "")
            stamps.append((f"{names[i]} · {what}" if what else names[i], z[i, k], a[i, k], colour))
        day = int(hr) // 24
        _sheet(f"{label} · every member's 10 hPa height: {valid:%a %-d %b %HZ} (day {day})", sub + note, credit,
               stamps, lat, lon, d / f"D{day:02d}.webp")  # fmt: skip
        frames.append(
            {"file": f"D{day:02d}.webp", "date": f"{valid:%Y-%m-%d}", "label": f"Day {day} · {valid:%a %-d %b %HZ}"}
        )
    print(f"  {len(frames)} member sheets -> {d}", flush=True)
    return frames
