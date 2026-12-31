"""The figures of the newest forecasts' drag (aam.html#drag), from drag_live.py's file: a loop of maps for each term, the IFS
over the GDPS with each day's totals by latitude beside them, and the terms by latitude in the two halves of the
forecast. Nothing is downloaded.

    python drag_figs.py --data drag.npz --anim-dir ../../assets/sst/anim/drag \
        --manifest ../../assets/sst/anim/drag_manifest.json --charts ../../assets/sst/charts/drag \
        --json ../../assets/sst/data/drag_page.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pyproj  # noqa: F401  its libproj before eccodes' (torque_maps reads GRIB modules)
import cartopy.crs as ccrs
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from drag_live import CELL, DAYS, around, torque
from matplotlib.ticker import MultipleLocator
from tofd import WEAKEST

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "lib"), str(ROOT / "mjo" / "src")]
import house
from torque_maps import NORTH, SOUTH, WEST, shading, signed, wrapped

NAMES = {"ifs": "IFS, 9 km grid", "gdps": "GDPS, 15 km grid"}
SHORT = {"ifs": "IFS", "gdps": "GDPS"}
COLOUR = {m: house.MODEL[m] for m in NAMES}
# term: title, levels of the shading (N per m2, either sign; the same on every day and run), who has it
TERMS = {
    "mountain": ("Mountain torque", (0.2, 0.5, 1, 2, 4, 8), ("ifs", "gdps")),
    "waves": ("Resolved orographic gravity waves", (0.01, 0.02, 0.05, 0.1, 0.2, 0.4), ("ifs", "gdps")),
    "friction": ("Friction", (0.05, 0.1, 0.2, 0.4, 0.8, 1.6), ("ifs",)),
}
NOTES = {"friction": ", IFS only"}  # on the chart by latitude
HALVES = {"1-5": slice(0, 5), "6-10": slice(5, 10)}
BANDS = {"30–60°N": (30, 60), "30–60°S": (-60, -30)}
PLATE = ccrs.PlateCarree()


def smoothed(y: np.ndarray, cells: int = 4) -> np.ndarray:
    """A running mean over two degrees of latitude, for the lines."""
    return np.convolve(np.pad(y, cells // 2, mode="edge"), np.ones(cells) / cells, mode="same")[
        cells // 2 : -(cells // 2)
    ]


def over(line: np.ndarray, lat: np.ndarray, band: tuple) -> float:
    """The torque of a band of latitude, Hadley."""
    return float(line[(lat > band[0]) & (lat < band[1])].sum() * CELL)


def frame(term: str, F: dict, lines: dict, k: int, init: pd.Timestamp, out: Path) -> None:
    title, levels, models = TERMS[term]
    edges, cmap, norm = shading(levels)
    rows, high = len(models), 4.1 if len(models) == 2 else 6.0
    head, foot = 0.95, 0.95
    tall = head + foot + rows * high + (rows - 1) * 0.5
    with house.scaled(house.FRAME_TYPE):
        fig = plt.figure(figsize=(12.6, tall), dpi=110)
    reach = 1.08 * max(np.abs(lines[term, m]).max() for m in models)
    for i, m in enumerate(models):
        bottom = (tall - head - (i + 1) * high - i * 0.5) / tall
        ax = fig.add_axes([0.012, bottom, 0.70, high / tall - 0.03], projection=ccrs.PlateCarree(WEST + 180))
        ax.set_extent([-179.99, 179.99, SOUTH, NORTH], crs=ax.projection)
        ax.set_aspect("auto")
        X, field = wrapped(F[f"{m}_{term}"][k][::-1], F["lon"])
        im = ax.contourf(X, F["lat"][::-1], field, levels=edges, cmap=cmap, norm=norm, extend="both")
        house.coasts(ax)
        ax.set_title(NAMES[m], loc="left", fontsize=12, fontweight="semibold", color=COLOUR[m], pad=5)
        side = fig.add_axes([0.765, bottom, 0.215, high / tall - 0.03])
        side.axvline(0, color=house.ROLE["zero"], lw=1.0)
        for other in models:
            y = smoothed(lines[term, other][k])
            if other == m:
                side.fill_betweenx(F["lat"], 0, y, color=COLOUR[m], alpha=0.18, lw=0)
            side.plot(y, F["lat"], color=COLOUR[other], lw=2.4 if other == m else 1.2, label=SHORT[other])
        side.set(xlim=(-reach, reach), ylim=(SOUTH, NORTH))
        side.yaxis.set_major_locator(MultipleLocator(30))
        side.yaxis.set_major_formatter(lambda v, _: "EQ" if v == 0 else f"{abs(v):.0f}°{'N' if v > 0 else 'S'}")
        side.xaxis.set_major_formatter(lambda v, _: f"{v:g}".replace("-", "−"))
        side.grid(color=house.GRID, lw=0.7)
        side.tick_params(labelsize=9.5)
        total = signed(over(lines[term, m][k], F["lat"], BANDS["30–60°N"]), 1)
        side.set_title(f"30–60°N: {total} Hadley", loc="left", fontsize=10.5, fontweight="semibold", pad=5)
        if rows > 1:
            side.legend(loc="lower right", fontsize=9, frameon=False, handlelength=1.3, borderaxespad=0.1)
        if i == rows - 1:
            side.set_xlabel("Hadley per degree", fontsize=9.5)
    day = init + pd.Timedelta(days=k)
    span = f"{day:%-d %b %H} UTC to {day + pd.Timedelta(days=1):%-d %b %H} UTC"
    fig.text(
        0.012, 1 - 0.34 / tall, f"{title} · day {k + 1}, {span}", fontsize=14, fontweight="semibold", color=house.INK
    )
    fig.text(0.012, 1 - 0.62 / tall, f"Run of {init:%-d %b %Y %H} UTC · absolute values, not anomalies · red adds westerly momentum to the air, blue removes it",
             fontsize=9.5, color=house.MUTED)  # fmt: skip
    cb = fig.colorbar(
        im, cax=fig.add_axes([0.16, 0.56 / tall, 0.40, 0.16 / tall]), orientation="horizontal", ticks=edges
    )
    cb.ax.set_xticklabels([f"{v:g}".replace("-", "−") for v in edges])
    cb.ax.tick_params(labelsize=8.5, length=0)
    cb.outline.set_linewidth(0.4)
    cb.set_label("force on the air, N per m²", fontsize=9.5)
    fig.savefig(out, dpi=110, facecolor="white", pil_kwargs={"quality": 84, "method": 6})
    plt.close(fig)


def parted(lines: dict, days: slice) -> list:
    """The turbulent orographic form drag at its weakest and strongest, and what each leaves of the friction."""
    friction, form = (lines[term, "ifs"][days].mean(0) for term in ("friction", "form"))
    drag = (WEAKEST * form, form)
    return [
        ("Surface roughness", COLOUR["ifs"], [friction - x for x in drag]),
        ("Turbulent orographic form drag", house.WARM, drag),
    ]


def between(a: float, b: float) -> str:
    low, high = sorted((signed(a, 1), signed(b, 1)), key=lambda s: abs(float(s.replace("−", "-"))))
    return low if low == high else f"{low} to {high}"


def by_latitude(half: str, F: dict, lines: dict, init: pd.Timestamp, out: Path) -> None:
    """The three terms by latitude, means of half the forecast; friction with its parts, each a band as wide as the
    tuning of the form drag leaves it."""
    fig, axes = plt.subplots(3, 1, figsize=(13.0, 11.4), sharex=True)
    fig.subplots_adjust(left=0.08, right=0.98, top=0.89, bottom=0.06, hspace=0.34)
    for ax, (term, (title, _levels, models)) in zip(axes, TERMS.items()):
        ax.axhline(0, color=house.ROLE["zero"], lw=1.2)
        for m in models:
            y = lines[term, m][HALVES[half]].mean(0)
            say = ", ".join(f"{name} {signed(over(y, F['lat'], b), 1)}" for name, b in BANDS.items())
            name = "All" if term == "friction" else SHORT[m]
            ax.plot(F["lat"], smoothed(y), color=COLOUR[m], lw=2.6, label=f"{name}: {say}", zorder=3)
        if term == "friction":
            for name, colour, ends in parted(lines, HALVES[half]):
                say = ", ".join(f"{k[-1]} {between(*(over(y, F['lat'], b) for y in ends))}" for k, b in BANDS.items())
                ax.fill_between(
                    F["lat"], *map(smoothed, ends), color=colour, alpha=0.45, lw=0.8, label=f"{name}: {say}"
                )
        ax.set_title(title + NOTES.get(term, ""), loc="left", fontsize=12.5)
        ax.grid(color=house.GRID, lw=0.8)
        ax.legend(loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=2, frameon=False, fontsize=10, borderaxespad=0.1)
        ax.set_ylabel("Hadley per degree")
        ax.yaxis.set_major_formatter(lambda v, _: f"{v:g}".replace("-", "−"))
    axes[-1].set_xlim(-85, 85)
    axes[-1].xaxis.set_major_locator(MultipleLocator(15))
    axes[-1].xaxis.set_major_formatter(lambda v, _: "EQ" if v == 0 else f"{abs(v):.0f}°{'N' if v > 0 else 'S'}")
    fig.suptitle(f"Drag on the air by latitude, days {half.replace('-', '–')} · runs of {init:%-d %b %Y %H} UTC",
                 x=0.08, ha="left", fontsize=14.5, fontweight="semibold")  # fmt: skip
    fig.text(
        0.08,
        0.932,
        "Absolute values, not anomalies · below zero the surface takes westerly momentum from the air",
        fontsize=10,
        color=house.MUTED,
    )
    fig.savefig(out, dpi=130, pil_kwargs={"quality": 88, "method": 6})
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    for name in ("data", "anim-dir", "manifest", "charts", "json"):
        ap.add_argument(f"--{name}", type=Path, required=True)
    a = ap.parse_args()
    house.apply()
    with np.load(a.data) as f:
        F = {k: f[k] for k in f.files}
    init = pd.Timestamp(str(F["init"]))
    for m in TERMS["waves"][
        2
    ]:  # away from mountains they are the waves of storms and fronts, and the fronts themselves
        F[f"{m}_waves"] = F[f"{m}_waves"] * F["near"]
    lines = {(t, m): torque(F[f"{m}_{t}"]) for t, (*_, models) in TERMS.items() for m in models}
    lines["form", "ifs"] = torque(F["ifs_form"])
    for term in ("mountain", "waves"):  # both swing from slope to slope and crest to crest
        for m in TERMS[term][2]:
            F[f"{m}_{term}"] = np.stack([around(x) for x in F[f"{m}_{term}"]])
    for folder in (a.anim_dir, a.charts):
        folder.mkdir(parents=True, exist_ok=True)
        for old in folder.glob("*.webp"):
            old.unlink()
    regions = {}
    for term, (title, *_) in TERMS.items():
        frames = []
        for k in range(len(DAYS)):
            path = a.anim_dir / f"{term}_{k + 1:02d}.webp"
            frame(term, F, lines, k, init, path)
            day = init + pd.Timedelta(hours=24 * k + 12)
            frames.append(
                {"idx": k, "file": path.name, "date": f"{day:%Y-%m-%d}", "label": f"day {k + 1} · {day:%-d %b}"}
            )
        regions[term] = {"label": title, "frames": frames}
    for half in HALVES:
        by_latitude(half, F, lines, init, a.charts / f"latitude_{half}.webp")
    now = pd.Timestamp.now("UTC")
    a.manifest.write_text(json.dumps({"ver": int(now.timestamp()), "dir": a.anim_dir.name, "regions": regions}))
    bands = {
        half: {t: {m: {b: round(over(lines[t, m][days].mean(0), F["lat"], span), 1) for b, span in BANDS.items()}
                   for m in models} for t, (*_, models) in TERMS.items()}
        for half, days in HALVES.items()
    }  # fmt: skip
    for half, days in HALVES.items():
        form = lines["form", "ifs"][days].mean(0)
        bands[half]["form"] = {
            "ifs": {b: [round(k * over(form, F["lat"], span), 1) for k in (WEAKEST, 1)] for b, span in BANDS.items()}
        }
    a.json.write_text(json.dumps({"init": f"{init:%Y-%m-%dT%HZ}", "made": f"{now:%Y-%m-%d %H:%M} UTC", "bands": bands}))


if __name__ == "__main__":
    main()
