#!/usr/bin/env python3
"""The torque maps of the angular-momentum page: one frame a forecast day, in three loops:
mountain torque, friction, and close-ups of the mountain torque over three ranges.

    python src/torque_maps.py --fields /tmp/torque_fields.npz --page ../../assets/sst/data/aam_page.json \
        --anim-dir ../../assets/sst/anim/torque --manifest ../../assets/sst/anim/torque_manifest.json

The maps are torque_forecast.py's anomalies, less the model's standing distance from ERA5 (torque_map_offset.nc,
build_torque_map_offset.py): the mountain torque as the pressure gradient through the depth of the terrain
(build_torque_map_clim.column_torque) on 0.5-degree cells, friction on 1.25-degree ones, each under a light Gaussian. The
numbers beside the ranges and the line under the map are the page's own (aam_page.py), on ERA5's scale the same way.
Nothing is downloaded.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pyproj  # noqa: F401  its libproj before eccodes' (torque_forecast reads GRIB)
import cartopy.crs as ccrs
import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.ndimage as ndi
import xarray as xr
from matplotlib.colors import BoundaryNorm, ListedColormap

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "lib"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import house
from build_torque_map_clim import harmonics
from torque_forecast import OROG, RANGES, A

OFFSET = Path(__file__).resolve().parent.parent / "data" / "reference" / "torque_map_offset.nc"
INK, MUTED = house.INK, house.MUTED
IFS = house.MODEL["ifs"]
SMOOTH = {"mountain": 0.8, "friction": 0.8, "msl": 1.0}  # cells of the field's own grid
WEST = -8.0  # the map's left edge: no range is cut
SOUTH, NORTH = -84.0, 86.0
PLATE = ccrs.PlateCarree()
HIGH = 1500.0  # m: sea-level pressure is an extrapolation above, and its contours stop
PAST = 15  # ERA5 days before the forecast in the line under the map
# the terms: name, levels of the shading (10^6 N m per m2, either sign; the same on every day and every run)
TERMS = {
    "mountain": ("Mountain torque", "mtn", (0.5, 1, 2, 4, 7, 12, 20)),
    "friction": ("Friction torque", "fric", (0.2, 0.4, 0.8, 1.2, 1.8, 2.6, 3.6)),
}
# each range's label: its short name, where it stands (lon, lat of the anchor) and how it is anchored
LABELS = {
    "Himalaya/Tibet": ("Himalaya", 88, 22, "center", "top"),
    "Rockies/W. N.America": ("Rockies", 229, 46, "right", "center"),
    "Andes": ("Andes", 279, -24, "right", "center"),
    "Greenland": ("Greenland", 298, 78, "right", "center"),
    "Antarctica": ("Antarctica", 172, -76, "center", "center"),
    "Alps/Europe": ("Alps", 22, 34, "center", "top"),
}


# the close-ups: range, the map's (west, east, south, north)
CLOSE = (
    ("Rockies/W. N.America", (218, 272, 22, 68)),
    ("Himalaya/Tibet", (60, 116, 14, 56)),
    ("Andes", (270, 310, -58, 16)),
)
TERRAIN = (1500.0, 3000.0)  # m, the ground's contours in the close-ups


def shading(levels):
    """(edges, colour map, norm): blue removes westerly momentum, red adds it, white below the first level."""
    edges = np.array([-v for v in levels[::-1]] + list(levels), float)
    n = len(levels)
    shade = matplotlib.colormaps["RdBu_r"]
    cols = [shade(0.5 - 0.5 * k / n) for k in range(n, 0, -1)] + [(1, 1, 1, 1)]
    cols += [shade(0.5 + 0.5 * k / n) for k in range(1, n + 1)]
    cmap = ListedColormap(cols[1:-1]).with_extremes(under=cols[0], over=cols[-1])
    return edges, cmap, BoundaryNorm(edges, len(cols) - 2)


def smooth(x: np.ndarray, field: str) -> np.ndarray:
    return ndi.gaussian_filter(x, SMOOTH[field], mode=("nearest", "wrap"))


def wrapped(x: np.ndarray, lon: np.ndarray):
    """The field in the map's own coordinates, from a column before its left edge to one past its right, so no contour
    has a seam to cross."""
    i = int(np.argmin((lon - WEST) % 360))
    n = len(lon)
    return -180 + (lon[i] - WEST) % 360 + (lon[1] - lon[0]) * np.arange(-1, n + 1), x[
        :, np.arange(i - 1, i + n + 1) % n
    ]


def signed(v: float, d: int = 0) -> str:
    return f"{round(v, d) + 0.0:+.{d}f}".replace("-", "−")


def label_ranges(ax, R: dict, k: int) -> None:
    """Each range's box, with its torque on day k in Hadley and in its own standard deviations: in colour from one."""
    code = {nm: c for c, nm in R["names"].items()}
    for nm, (short, x, y, ha, va) in LABELS.items():
        v, sd = R["series"][code[nm]][k], R["sd"][code[nm]]
        z = v / sd
        col = MUTED if abs(z) < 1 else "#a3201f" if z > 0 else "#1f5a96"
        lo0, lo1, la0, la1 = RANGES[nm]
        if nm != "Antarctica":  # a whole zonal band
            ax.plot(
                [lo0, lo1, lo1, lo0, lo0], [la0, la0, la1, la1, la0], color=MUTED, lw=0.9, transform=PLATE, zorder=6
            )
        t = ax.text(x, y, f"{short} {signed(z, 1)}σ\n{signed(v)} Hadley", color=col, fontsize=9.5, fontweight="semibold",
                    ha=ha, va=va, linespacing=1.15, transform=PLATE, zorder=8)  # fmt: skip
        house.halo(t, width=3.0)


def contours(ax, X, lat, p) -> None:
    """The sea-level pressure anomaly every 4 hPa: solid above normal, dashed below."""
    for lev, style in ((np.arange(4, 60, 4), "solid"), (np.arange(-60, 0, 4), (0, (4, 2.5)))):
        ax.contour(X, lat, p, levels=lev, colors="#4c4a45", linewidths=0.75, linestyles=[style], alpha=0.75)


def heading(fig, title: str, init: pd.Timestamp, k: int) -> None:
    """The frame's title with the day's 24 hours, and what is drawn."""
    d0 = init + pd.Timedelta(days=k)
    span = f"{d0:%-d %b %H} UTC to {d0 + pd.Timedelta(days=1):%-d %b %H} UTC"
    fig.text(0.012, 0.962, f"{title} · day {k + 1}, {span}", fontsize=14, fontweight="semibold", color=INK)
    fig.text(0.012, 0.922, f"IFS-ENS mean, run of {init:%-d %b %Y %H} UTC · red adds westerly momentum, blue removes it · "
             f"contours: sea-level pressure against normal, every 4 hPa", fontsize=9.5, color=MUTED)  # fmt: skip


def scale(fig, im, edges, box) -> None:
    cb = fig.colorbar(im, cax=fig.add_axes(box), orientation="horizontal", ticks=edges)
    cb.ax.set_xticklabels([f"{v:g}".replace("-", "−") for v in edges])
    cb.ax.tick_params(labelsize=8.5, length=0)
    cb.outline.set_linewidth(0.4)
    cb.set_label("torque density, 10⁶ N m per m²", fontsize=9.5)


def save(fig, out: Path) -> None:
    fig.savefig(out, dpi=110, facecolor="white", pil_kwargs={"quality": 84, "method": 6})
    plt.close(fig)


def series(ax, past, was, mids, y, k: int, every: int) -> None:
    """A torque in ERA5's last days and in the forecast, with the map's day marked."""
    ax.axhline(0, color=house.EDGE, lw=1.0)
    ax.plot(past, was, color=INK, lw=1.8, label="ERA5")
    ax.plot(mids, y, color=IFS, lw=2.2, label="IFS-ENS mean")
    ax.plot(mids[k], y[k], "o", color=IFS, ms=9, mec="white", mew=1.4, zorder=5)
    ax.axvline(mids[k], color=IFS, lw=0.9, alpha=0.5)
    ax.set_xlim(past[0], mids[-1] + pd.Timedelta(hours=12))
    ax.xaxis.set_major_locator(mdates.DayLocator(interval=every))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%-d %b"))
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(color=house.GRID, lw=0.7)
    ax.tick_params(labelsize=9.5)


def line(ax, B: dict, key: str, k: int) -> None:
    """The torque over the globe: ERA5's last days, the forecast, and the map's day."""
    obs, fc = B["obs"], B["fc"]
    past = pd.to_datetime(obs["dates"][-PAST:]) + pd.Timedelta(hours=12)
    mids, y = pd.to_datetime(fc["torque_mid"]), np.array(fc["G"][key], float)
    series(ax, past, obs["G"][key][-PAST:], mids, y, k, 5)
    ax.set_ylabel("Hadley")
    ax.legend(loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=2, frameon=False, fontsize=9.5, borderaxespad=0.1)


def frame(term: str, x: np.ndarray, msl: np.ndarray, grid: tuple, P: dict, init: pd.Timestamp, k: int, out: Path):
    name, key, levels = TERMS[term]
    lat, lon, high, at = grid
    ylat, ylon = at[term]
    edges, cmap, norm = shading(levels)
    with house.scaled(house.FRAME_TYPE):
        fig = plt.figure(figsize=(12.6, 8.5), dpi=110)
    ax = fig.add_axes([0.012, 0.29, 0.976, 0.605], projection=ccrs.PlateCarree(central_longitude=WEST + 180))
    ax.set_extent([-179.99, 179.99, SOUTH, NORTH], crs=ax.projection)
    ax.set_aspect("auto")
    X, field = wrapped(x, ylon)
    im = ax.contourf(X, ylat, field, levels=edges, cmap=cmap, norm=norm, extend="both")
    X, p = wrapped(np.where(high, np.nan, msl), lon)
    contours(ax, X, lat, p)
    ax.coastlines(resolution="110m", lw=0.7, color="#8b877e")
    ax.spines["geo"].set_edgecolor(house.EDGE)
    if term == "mountain":
        label_ranges(ax, P["ranges_fc"], k)

    heading(fig, f"{name} against normal", init, k)
    scale(fig, im, edges, [0.625, 0.205, 0.35, 0.022])
    low = fig.add_axes([0.066, 0.06, 0.5, 0.165])
    line(low, P, key, k)
    low.set_title(f"Over the globe: {signed(P['fc']['G'][key][k])} Hadley", loc="left", fontsize=10.5,
                  fontweight="semibold", color=INK, pad=5)  # fmt: skip
    save(fig, out)


def close_ups(x: np.ndarray, msl: np.ndarray, grid: tuple, P: dict, init: pd.Timestamp, k: int, out: Path) -> None:
    """The mountain torque over three ranges, the ground's height drawn in, and each range's torque through time against
    the spread of its single days."""
    lat, lon, high, at, (tlat, tlon, ground) = grid
    ylat, ylon = at["mountain"]
    edges, cmap, norm = shading(TERMS["mountain"][2])
    R, obs = P["ranges_fc"], P["obs"]
    code = {nm: c for c, nm in R["names"].items()}
    past = pd.to_datetime(obs["dates"][-PAST:]) + pd.Timedelta(hours=12)
    mids = pd.to_datetime(R["valid"])
    with house.scaled(house.FRAME_TYPE):
        fig = plt.figure(figsize=(12.6, 9.4), dpi=110)
    p = np.where(high, np.nan, msl)
    for i, (nm, (west, east, south, north)) in enumerate(CLOSE):
        x0 = 0.052 + i * 0.322
        mid = 0.5 * (west + east)
        ax = fig.add_axes([x0, 0.40, 0.293, 0.46], projection=ccrs.PlateCarree(central_longitude=mid))
        ax.set_extent([west - mid, east - mid, south, north], crs=ax.projection)
        ax.set_aspect("auto")
        X = lon - mid
        im = ax.contourf(ylon - mid, ylat, x, levels=edges, cmap=cmap, norm=norm, extend="both")
        contours(ax, X, lat, p)
        ax.contour(tlon - mid, tlat, ground, levels=TERRAIN, colors="#7a5a3a", linewidths=[0.9, 1.5])
        ax.coastlines(resolution="50m", lw=0.7, color="#8b877e")
        lo0, lo1, la0, la1 = RANGES[nm]
        ax.plot(
            np.array([lo0, lo1, lo1, lo0, lo0]) - mid, [la0, la0, la1, la1, la0], color=MUTED, lw=1.0, ls=(0, (2, 1.5))
        )
        ax.spines["geo"].set_edgecolor(house.EDGE)
        y, sd = np.array(R["series"][code[nm]], float), R["sd"][code[nm]]
        ax.set_title(f"{LABELS[nm][0]} {signed(y[k] / sd, 1)}σ, {signed(y[k])} Hadley", loc="left", fontsize=11.5,
                     fontweight="semibold", color=INK, pad=6)  # fmt: skip
        low = fig.add_axes([x0, 0.185, 0.293, 0.165])
        low.axhspan(-2 * sd, 2 * sd, color="#efece6", lw=0)
        low.axhspan(-sd, sd, color="#e3dfd6", lw=0)
        series(low, past, obs["ranges"][code[nm]][-PAST:], mids, y, k, 10)
        if i == 0:
            low.set_ylabel("Hadley")
            low.legend(
                loc="upper left", bbox_to_anchor=(0.0, -0.2), ncol=2, frameon=False, fontsize=9.5, borderaxespad=0
            )
    heading(fig, "Mountain torque close up", init, k)
    fig.text(0.052, 0.068, "Brown: ground at 1500 and 3000 m\nGrey bands: ±1σ and ±2σ of a single day", fontsize=9.5,
             color=MUTED, va="bottom", linespacing=1.4)  # fmt: skip
    scale(fig, im, edges, [0.5, 0.082, 0.475, 0.02])
    save(fig, out)


def section(F, init, out: Path) -> None:
    """The first day's mountain torque along one latitude, ocean to ocean: the ground and the sea-level pressure, the
    torque density in its two forms, each on its own scale, and their running sums from the west, which meet at the far
    coast."""
    lon, h, msl = (np.asarray(F[f"section_{k}"], float) for k in ("lon", "h", "msl"))
    at = float(F["section_lat"])
    x, step = lon - 360, np.deg2rad(lon[1] - lon[0])
    forms = (
        ("usual", "Torque density: height × slope of the surface pressure", INK, 1.8),
        ("column", "Torque density: pressure slope through the depth of the terrain, as mapped", house.WARM, 2.6),
    )
    fig, ax = plt.subplots(4, 1, figsize=(9.6, 10.4), sharex=True)
    fig.subplots_adjust(left=0.11, right=0.89, top=0.91, bottom=0.05, hspace=0.36)
    ax[0].fill_between(x, 0, h / 1000, color="#cbbfa8", lw=0)
    ax[0].set(ylabel="ground, km", ylim=(0, 1.35 * h.max() / 1000))
    p = ax[0].twinx()
    p.plot(x, msl / 100, color=IFS, lw=2.6)
    p.set_ylabel("hPa", color=IFS)
    p.spines["top"].set_visible(False)
    ax[0].set_title("The ground (brown) and the sea-level pressure (blue)", loc="left", fontsize=11.5)
    for k, (key, name, colour, lw) in enumerate(forms, 1):
        y = np.asarray(F[f"section_{key}"], float)
        ax[k].plot(x, y / 1e6, color=colour, lw=lw)
        ax[k].set(ylabel="10⁶ N m per m²")
        ax[k].set_title(name, loc="left", fontsize=11.5)
        total = np.cumsum(y) * step * np.deg2rad(1) * A**2 * np.cos(np.deg2rad(at)) / 1e18
        ax[3].plot(x, total, color=colour, lw=lw)
    ax[3].set(ylabel="Hadley per 1° lat.", xlim=(x[0], x[-1]))
    end = f"Both added up from the west: {total[-1]:+.1f} at the Atlantic coast"
    ax[3].set_title(end.replace("-", "−"), loc="left", fontsize=11.5)
    for a in ax:
        a.grid(color=house.GRID, lw=0.8)
        a.spines["top"].set_visible(False)
    for a in ax[1:]:
        a.axhline(0, color=house.ROLE["zero"], lw=1.2)
        a.spines["right"].set_visible(False)
    ax[3].xaxis.set_major_formatter(lambda v, _: f"{-v:.0f}°W")
    title = f"Mountain torque along {at:.0f}°N · IFS-ENS, day 1 of the {init:%-d %b %Y %H} UTC run"
    fig.suptitle(title, x=0.11, ha="left", fontsize=13.5, fontweight="semibold", color=INK)
    fig.savefig(out, dpi=110, facecolor="white", pil_kwargs={"quality": 84, "method": 6})
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fields", required=True, help="torque_forecast.py --fields-out")
    ap.add_argument("--page", required=True, help="aam_page.json of the same run")
    ap.add_argument("--anim-dir", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--section", help="the worked example of the mountain-torque explainer (webp)")
    a = ap.parse_args()
    house.apply()
    F = np.load(a.fields)
    init = pd.Timestamp(str(F["init"]).rstrip("Z"))
    P = json.loads(Path(a.page).read_text())["budget"]
    if pd.Timestamp(P["ranges_fc"]["init"].rstrip("Z")) != init:
        raise SystemExit(f"the page's data is of {P['ranges_fc']['init']}, the maps of {F['init']}")
    lat, lon, n = F["lat"], F["lon"], len(F["msl"])
    mids = [init + pd.Timedelta(hours=24 * k + 12) for k in range(n)]
    with xr.open_dataarray(OROG) as o:
        high = o.interp(latitude=lat, longitude=lon).values > HIGH
        ground = (o.latitude.values[::2], o.longitude.values[::2], ndi.gaussian_filter(o.values, 1.5)[::2, ::2])
    high = ndi.binary_dilation(high)
    anim = Path(a.anim_dir)
    anim.mkdir(parents=True, exist_ok=True)
    for old in anim.glob("*.webp"):
        old.unlink()
    regions = {}
    at = {"mountain": (F["map_lat"], F["map_lon"]), "friction": (lat, lon)}
    msl = [smooth(p, "msl") for p in F["msl"]]
    with xr.open_dataset(OFFSET) as off:
        for term, (name, _key, _levels) in TERMS.items():
            c = off["mountain_map" if term == "mountain" else term].values
            x = F[term] - np.tensordot(harmonics(mids)[:, : len(c)], c, axes=(1, 0))
            x = [smooth(v, term) / 1e6 for v in x]
            frames = []
            for k in range(n):
                fp = anim / f"{term}_{k + 1:02d}.webp"
                frame(term, x[k], msl[k], (lat, lon, high, at), P, init, k, fp)
                day = f"{init + pd.Timedelta(days=k + 1):%Y-%m-%d}"
                frames.append({"idx": k, "file": fp.name, "date": day, "label": f"day {k + 1} · {mids[k]:%-d %b}"})
            regions[term] = {"label": name, "frames": frames}
            if term == "mountain":
                close = []
                for k, f in enumerate(frames):
                    fp = anim / f"close_{k + 1:02d}.webp"
                    close_ups(x[k], msl[k], (lat, lon, high, at, ground), P, init, k, fp)
                    close.append(f | {"file": fp.name})
                regions["close"] = {"label": "Close-ups", "frames": close}
    if a.section:
        section(F, init, Path(a.section))
    Path(a.manifest).write_text(
        json.dumps({"ver": int(pd.Timestamp.now().timestamp()), "dir": Path(a.anim_dir).name, "regions": regions})
    )
    print(f"{sum(len(r['frames']) for r in regions.values())} frames in {anim}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
