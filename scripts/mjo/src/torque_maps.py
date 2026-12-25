#!/usr/bin/env python3
"""The torque maps of the angular-momentum page: one frame a forecast day, mountain torque and friction each a loop.

    python src/torque_maps.py --fields /tmp/torque_fields.npz --page ../../assets/sst/data/aam_page.json \
        --anim-dir ../../assets/sst/anim/torque --manifest ../../assets/sst/anim/torque_manifest.json

The maps are torque_forecast.py's anomalies on 1.25-degree cells, less the model's standing distance from ERA5
(torque_map_offset.nc, build_torque_map_offset.py). A mountain torque density is h dp_s/dlambda, and a warm or cold column
makes a pair of opposite signs along every steep slope that cancels over the range; a Gaussian of SMOOTH cells
(2 degrees) takes the pairs out and leaves the ranges their shapes. The numbers beside the ranges and the line under the
map are the page's own (aam_page.py), on ERA5's scale the same way. Nothing is downloaded.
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
from torque_forecast import OROG, RANGES

OFFSET = Path(__file__).resolve().parent.parent / "data" / "reference" / "torque_map_offset.nc"
INK, MUTED = house.INK, house.MUTED
IFS = house.MODEL["ifs"]
SMOOTH = 1.6  # map cells
WEST = -8.0  # the map's left edge: no range is cut
SOUTH, NORTH = -84.0, 86.0
PLATE = ccrs.PlateCarree()
HIGH = 1500.0  # m: sea-level pressure is an extrapolation above, and its contours stop
PAST = 15  # ERA5 days before the forecast in the line under the map
# the terms: name, levels of the shading (10^6 N m per m2, either sign; the same on every day and every run)
TERMS = {
    "mountain": ("Mountain torque", "mtn", (0.5, 1, 2, 3, 5, 8, 12)),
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


def shading(levels):
    """(edges, colour map, norm): blue removes westerly momentum, red adds it, white below the first level."""
    edges = np.array([-v for v in levels[::-1]] + list(levels), float)
    n = len(levels)
    shade = matplotlib.colormaps["RdBu_r"]
    cols = [shade(0.5 - 0.5 * k / n) for k in range(n, 0, -1)] + [(1, 1, 1, 1)]
    cols += [shade(0.5 + 0.5 * k / n) for k in range(1, n + 1)]
    cmap = ListedColormap(cols[1:-1]).with_extremes(under=cols[0], over=cols[-1])
    return edges, cmap, BoundaryNorm(edges, len(cols) - 2)


def smooth(x: np.ndarray) -> np.ndarray:
    return ndi.gaussian_filter(x, SMOOTH, mode=("nearest", "wrap"))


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


def line(ax, B: dict, key: str, k: int) -> None:
    """The torque over the globe: ERA5's last days, the forecast, and the map's day."""
    obs, fc = B["obs"], B["fc"]
    past = pd.to_datetime(obs["dates"][-PAST:]) + pd.Timedelta(hours=12)
    mids, y = pd.to_datetime(fc["torque_mid"]), np.array(fc["G"][key], float)
    ax.axhline(0, color=house.EDGE, lw=1.0)
    ax.plot(past, obs["G"][key][-PAST:], color=INK, lw=1.8, label="ERA5")
    ax.plot(mids, y, color=IFS, lw=2.2, label="IFS-ENS mean")
    ax.plot(mids[k], y[k], "o", color=IFS, ms=9, mec="white", mew=1.4, zorder=5)
    ax.axvline(mids[k], color=IFS, lw=0.9, alpha=0.5)
    ax.set_xlim(past[0], mids[-1] + pd.Timedelta(hours=12))
    ax.xaxis.set_major_locator(mdates.DayLocator(interval=5))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%-d %b"))
    ax.set_ylabel("Hadley")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(color=house.GRID, lw=0.7)
    ax.tick_params(labelsize=9.5)
    ax.legend(loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=2, frameon=False, fontsize=9.5, borderaxespad=0.1)


def frame(term: str, x: np.ndarray, msl: np.ndarray, grid: tuple, P: dict, init: pd.Timestamp, k: int, out: Path):
    name, key, levels = TERMS[term]
    lat, lon, high = grid
    edges, cmap, norm = shading(levels)
    with house.scaled(house.FRAME_TYPE):
        fig = plt.figure(figsize=(12.6, 8.5), dpi=110)
    ax = fig.add_axes([0.012, 0.29, 0.976, 0.605], projection=ccrs.PlateCarree(central_longitude=WEST + 180))
    ax.set_extent([-179.99, 179.99, SOUTH, NORTH], crs=ax.projection)
    ax.set_aspect("auto")
    X, field = wrapped(x, lon)
    im = ax.contourf(X, lat, field, levels=edges, cmap=cmap, norm=norm, extend="both")
    _, p = wrapped(np.where(high, np.nan, msl), lon)
    for lev, style in ((np.arange(4, 60, 4), "solid"), (np.arange(-60, 0, 4), (0, (4, 2.5)))):
        ax.contour(X, lat, p, levels=lev, colors="#4c4a45", linewidths=0.75, linestyles=[style], alpha=0.75)
    ax.coastlines(resolution="110m", lw=0.7, color="#8b877e")
    ax.spines["geo"].set_edgecolor(house.EDGE)
    if term == "mountain":
        label_ranges(ax, P["ranges_fc"], k)

    d0 = init + pd.Timedelta(days=k)
    span = f"{d0:%-d %b %H} UTC to {d0 + pd.Timedelta(days=1):%-d %b %H} UTC"
    fig.text(
        0.012, 0.962, f"{name} against normal · day {k + 1}, {span}", fontsize=14, fontweight="semibold", color=INK
    )
    fig.text(0.012, 0.922, f"IFS-ENS mean, run of {init:%-d %b %Y %H} UTC · red adds westerly momentum, blue removes it · "
             "contours: sea-level pressure against normal, every 4 hPa", fontsize=9.5, color=MUTED)  # fmt: skip
    cax = fig.add_axes([0.625, 0.205, 0.35, 0.022])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal", ticks=edges)
    cb.ax.set_xticklabels([f"{v:g}".replace("-", "−") for v in edges])
    cb.ax.tick_params(labelsize=8.5, length=0)
    cb.outline.set_linewidth(0.4)
    cb.set_label("torque density, 10⁶ N m per m²", fontsize=9.5)
    low = fig.add_axes([0.066, 0.06, 0.5, 0.165])
    line(low, P, key, k)
    low.set_title(f"Over the globe: {signed(P['fc']['G'][key][k])} Hadley", loc="left", fontsize=10.5,
                  fontweight="semibold", color=INK, pad=5)  # fmt: skip
    fig.savefig(out, dpi=110, facecolor="white", pil_kwargs={"quality": 84, "method": 6})
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fields", required=True, help="torque_forecast.py --fields-out")
    ap.add_argument("--page", required=True, help="aam_page.json of the same run")
    ap.add_argument("--anim-dir", required=True)
    ap.add_argument("--manifest", required=True)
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
    high = ndi.binary_dilation(high)
    anim = Path(a.anim_dir)
    anim.mkdir(parents=True, exist_ok=True)
    for old in anim.glob("*.webp"):
        old.unlink()
    regions = {}
    with xr.open_dataset(OFFSET) as off:
        for term, (name, _key, _levels) in TERMS.items():
            c = off[term].values
            x = F[term] - np.tensordot(harmonics(mids)[:, : len(c)], c, axes=(1, 0))
            frames = []
            for k in range(n):
                fp = anim / f"{term}_{k + 1:02d}.webp"
                frame(term, smooth(x[k]) / 1e6, smooth(F["msl"][k]), (lat, lon, high), P, init, k, fp)
                day = f"{init + pd.Timedelta(days=k + 1):%Y-%m-%d}"
                frames.append({"idx": k, "file": fp.name, "date": day, "label": f"day {k + 1} · {mids[k]:%-d %b}"})
            regions[term] = {"label": name, "frames": frames}
    Path(a.manifest).write_text(json.dumps({"ver": int(pd.Timestamp.now().timestamp()), "regions": regions}))
    print(f"{sum(len(r['frames']) for r in regions.values())} frames in {anim}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
