#!/usr/bin/env python3
"""The past regional reflection events, for reflection.html: what followed them, and when they came.

    python reflection_past.py [--out-dir assets/sst]

reflection_after_<field>.webp     ERA5 around the events' onsets less random dates (reference/reflection_after.nc, from
                                  build_reflection_after.py), dotted where significant; only the fields that are somewhere
reflection_waves_{z500,slp,t2m}.webp  what the waves above 30 hPa do in the model after the events, on matched dates, and the
                                  difference (reference/reflection_twins.nc, from build_reflection_twins.py)
reflection_events.webp            every event since 1959, a row a winter, the spells of a high index left out because the
                                  vortex was weak or broke down, and this winter's index so far (reflection_index.
                                  analysis: ERA5, then the AIFS control's analyses)
assets/site/cards/reflection.webp the homepage card's picture, when it is missing
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pyproj  # noqa: F401  before eccodes loads its own libproj

import numpy as np
import pandas as pd
import xarray as xr

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "lib")]
import reflection as RI

REPO = HERE.parents[1]
FIELDS = {  # name -> title, colour levels, units, colour map
    "z500": ("500 hPa height", np.arange(-90, 91, 15), "m", "RdBu_r"),
    "slp": ("Sea-level pressure", np.arange(-7, 7.1, 1), "hPa", "RdBu_r"),
    "t2m": ("2 m temperature", np.arange(-3.5, 3.6, 0.5), "K", "RdBu_r"),
}


def sector(fig, at, lat, lon, x, sig, levels, cmap, extent=(192, 300, 22, 76)):
    """One map of the North Pacific and North America: the field in colour, the significant cells dotted -> the fill."""
    import cartopy.crs as ccrs
    import house

    plate = ccrs.PlateCarree()
    ax = fig.add_subplot(at, projection=ccrs.LambertConformal(central_longitude=-112, standard_parallels=(35, 60)))
    ax.set_extent(extent, plate)
    fill = ax.contourf(lon, lat, x, levels=levels, cmap=cmap, extend="both", transform=plate)
    house.outlines(ax)
    house.stipple(ax, lon, lat, sig, transform=plate)
    return ax, fill


def after(out: Path) -> None:
    import house
    import matplotlib.pyplot as plt

    with xr.open_dataset(RI.REF / "reflection_after.nc") as f:
        d = f.load()
    for k, (name, levels, unit, cmap) in FIELDS.items():
        if not d[f"{k}_sig"].any():
            continue
        fig = plt.figure(figsize=(14.0, 11.2), dpi=112, facecolor=house.PAPER)
        gs = fig.add_gridspec(2, 2, left=0.03, right=0.97, top=0.852, bottom=0.115, hspace=0.12, wspace=0.04)
        for n, (a0, a1) in enumerate(json.loads(d.attrs["windows"])):
            ax, fill = sector(
                fig, gs[n], d.latitude, d.longitude, d[f"{k}_mean"][n], d[f"{k}_sig"][n].values == 1, levels, cmap
            )
            ax.set_title(f"Days {a0} to {a1}" if a0 > 0 else f"The {a1 - a0 + 1} days to onset", loc="left", fontsize=13, fontweight="bold")  # fmt: skip
        bar = fig.colorbar(fill, cax=fig.add_axes([0.25, 0.075, 0.5, 0.018]), orientation="horizontal")
        bar.set_label(f"{name}, difference from random winter dates ({unit})")
        house.masthead(
            fig,
            f"ERA5, {d.attrs['events']} EVENTS, {d.attrs['first']}–{d.attrs['last']}",
            f"{name} around a reflection event, observed",
            "Mean of all events less random dates in the same months; dots where the difference is significant.",
        )
        save(fig, out / f"reflection_after_{k}.webp", house.PAPER)


WAVE_LEVELS = {"z500": np.arange(-70, 71, 10), "slp": np.arange(-3.5, 3.6, 0.5), "t2m": np.arange(-2.5, 2.6, 0.5)}


def waves(out: Path) -> None:
    """What the planetary waves above 30 hPa do to days 7-13 in AIFS-SUBS, the run as it is less the run with them
    absorbed: after the events, on their matched dates, and the first less the second."""
    import house
    import matplotlib.pyplot as plt

    with xr.open_dataset(RI.REF / "reflection_twins.nc") as f:
        d = f.load()
    meta = json.loads((RI.REF / "reflection_twins.json").read_text())
    a, b = meta["days"]
    for k, (name, _, unit, cmap) in FIELDS.items():
        fig = plt.figure(figsize=(14.0, 9.4), dpi=112, facecolor=house.PAPER)
        gs = fig.add_gridspec(2, 3, left=0.03, right=0.97, top=0.81, bottom=0.135, hspace=0.16, wspace=0.05)
        for at, m, title, size in (
            (gs[:, :2], "waves_events", "After a reflection event", 15),
            (gs[0, 2], "waves_matched", "On matched ordinary dates", 12.5),
            (gs[1, 2], "waves", "Event less ordinary", 12.5),
        ):
            x = d.sel(map=m)
            sig = x[f"{k}_sig"].values == 1
            ax, fill = sector(fig, at, d.latitude, d.longitude, x[f"{k}_mean"], sig, WAVE_LEVELS[k], cmap)
            ax.set_title(title, loc="left", fontsize=size, fontweight="bold")
        bar = fig.colorbar(fill, cax=fig.add_axes([0.25, 0.09, 0.5, 0.02]), orientation="horizontal")
        bar.set_label(f"{name}, run with the waves less run without ({unit}{', estimated' if k == 'slp' else ''})")
        house.masthead(
            fig,
            f"AIFS-SUBS, {meta['pairs']} EVENTS SINCE 1959, EACH RUN TWICE",
            f"{name}: the effect of the stratosphere's waves, days {a} to {b}",
            "The model as it is less the same run with planetary waves absorbed above 30 hPa. Dots where the difference is significant.",
        )
        save(fig, out / f"reflection_waves_{k}.webp", house.PAPER)


def season_day(t: pd.Timestamp) -> int:
    """Days from 1 December, on a leap year's calendar."""
    return (pd.Timestamp(1999 if t.month >= 8 else 2000, t.month, t.day) - pd.Timestamp(1999, 12, 1)).days


def events(out: Path) -> None:
    import build_reflection_index as BR
    import house
    import matplotlib.pyplot as plt
    import reflection_index as RX
    from matplotlib.colors import BoundaryNorm, ListedColormap

    era5 = RI.era5_boxes()
    ri = RX.standardised(RX.analysis(era5), RI.norm(era5)).ri
    last = ri.index[-1]
    now = last.year + (last.month >= 8)
    norm = BoundaryNorm([1, 1.5, 2, 2.5, 3, 5], 5)
    cmap = ListedColormap(["#f3c9a5", "#e79a62", "#cc6a35", "#99401f", "#5a1f12"])
    winters = np.arange(1959, now + 1)
    half = int(np.ceil(len(winters) / 2))
    fig = plt.figure(figsize=(14.0, 11.6), dpi=112)
    gs = fig.add_gridspec(1, 2, left=0.075, right=0.985, top=0.885, bottom=0.12, wspace=0.17)
    ticks = [pd.Timestamp(1999 if m > 8 else 2000, m, 1) for m in (12, 1, 2, 3)]
    axes = {}
    for n, part in enumerate((winters[:half], winters[half:])):
        ax = fig.add_subplot(gs[n])
        ax.set_xlim(0, 121)
        ax.set_ylim(part[0] + half - 0.4, part[0] - 0.6)
        ax.set_yticks(part, [f"{y - 1}/{y % 100:02d}" for y in part], fontsize=10.5)
        ax.set_xticks([season_day(t) for t in ticks], [f"{t:%-d %b}" for t in ticks])
        ax.xaxis.set_tick_params(top=True, labeltop=True)
        ax.grid(axis="y", visible=False)
        for y in part:
            ax.axhline(y, color=house.RULE, lw=0.7, zorder=0)
            axes[y] = ax
    kept = BR.events(ri, RI.vortex())
    count, weak = len(kept), BR.left_out(ri, kept)
    for t0, n in weak:
        y = t0.year + (t0.month >= 8)
        axes[y].barh(y, n, left=season_day(t0), height=0.5, fc="none", ec=house.MUTED, lw=1.1, zorder=2)
    for t0, n in kept:
        y = t0.year + (t0.month >= 8)
        colour = cmap(norm(ri[t0 : t0 + pd.Timedelta(days=n - 1)].mean()))
        axes[y].barh(y, n, left=season_day(t0), height=0.72, color=colour, zorder=3)
    if last.month in RI.DJFM:
        x = season_day(last)
        axes[now].plot([x, x], [now - 0.45, now + 0.45], color=house.INK, lw=1.6, zorder=4)
        axes[now].text(x + 1.5, now, f"analysed to {last:%-d %b}", fontsize=10, color=house.INK2, va="center")
    bar = fig.colorbar(plt.cm.ScalarMappable(norm, cmap), cax=fig.add_axes([0.3, 0.07, 0.4, 0.016]), orientation="horizontal")  # fmt: skip
    bar.set_ticks([1, 1.5, 2, 2.5, 3])
    bar.set_label("Mean reflection index over the event (sd)")
    fig.text(0.075, 0.975, f"Reflection events with a strong vortex since 1959: {count} in December–March", fontsize=17, fontweight="bold", va="top")  # fmt: skip
    fig.text(0.075, 0.942, f"Outlined: {len(weak)} spells of a high index not counted, because the vortex was weak, broke down or nearly did.", fontsize=12, color=house.INK2, va="top")  # fmt: skip
    save(fig, out / "reflection_events.webp")


def save(fig, path: Path, ground: str = "white", dpi: int = 112) -> None:
    import matplotlib.pyplot as plt

    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, facecolor=ground, pil_kwargs={"quality": 88, "method": 6})
    plt.close(fig)
    print(f"wrote {path}")


def card(path: Path) -> None:
    """The homepage card's picture, the ridge over Alaska on days 6-12 without words; drawn once."""
    import matplotlib.pyplot as plt

    if path.exists():
        return
    with xr.open_dataset(RI.REF / "reflection_after.nc") as f:
        d = f.sel(window=6).load()
    _, levels, _, cmap = FIELDS["z500"]
    fig = plt.figure(figsize=(4.8, 4.8), dpi=100)
    at = fig.add_gridspec(1, 1, left=0, right=1, top=1, bottom=0)[0]
    ax, _ = sector(
        fig, at, d.latitude, d.longitude, d.z500_mean, d.z500_sig.values < 0, levels, cmap, (205, 285, 28, 74)
    )
    ax.set_aspect("auto")
    fig.savefig(path, dpi=100, pil_kwargs={"quality": 85, "method": 6})
    plt.close(fig)


def main() -> int:
    import matplotlib

    matplotlib.use("Agg")
    import house

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out-dir", type=Path, default=REPO / "assets" / "sst")
    ap.add_argument("--card", type=Path, default=REPO / "assets" / "site" / "cards" / "reflection.webp")
    a = ap.parse_args()
    house.apply()
    after(a.out_dir)
    waves(a.out_dir)
    events(a.out_dir)
    card(a.card)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
