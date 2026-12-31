"""The two animations of the momentum budget study (momentum-budget.html), each with equal and with 0.6 / 0.4 weights on
the two ends of a time step: the slice model over a ridge that launches waves, and the global model over the Earth.

    python scripts/aambudget/momentum_anim.py [--globe DIR]     # DIR: the runs of globe_runs.py; without it, the ridge film
                                                                # -> studies/momentum-budget/{wave_lost,globe}.mp4 + .webp
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timedelta
from pathlib import Path

import cartopy.crs as ccrs
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from momentum_terms import OUT
from numerics import N0, U0
from numerics_runs import bell
from PIL import Image
from slice_model import Slice

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
import house

matplotlib.use("Agg")

COLOURS, NAMES = {0.0: house.COOL, 0.2: house.WARM}, {0.0: "Equal weights", 0.2: "0.6 / 0.4 weights"}
FINE = 16  # points drawn for each grid length, by Fourier interpolation
DPI, SIZE = 120, (10.4, 9.6)
SETTLE, START = 6, datetime(2026, 11, 25, 12)  # hours before the global runs part, and their start
STRIP = 96  # pixels left empty at the foot, for the player's controls


def finer(a: np.ndarray) -> np.ndarray:
    """A periodic field on FINE times as many columns."""
    n = len(a)
    f = np.fft.rfft(a, axis=0)
    f[-1] /= 2
    return np.fft.irfft(f, n * FINE, axis=0) * FINE


def picture(fig) -> np.ndarray:
    """The figure as drawn now, with the empty strip under it; even sides, for the encoder."""
    fig.canvas.draw()
    a = np.asarray(fig.canvas.buffer_rgba())
    a = a[: len(a) // 2 * 2, : a.shape[1] // 2 * 2]
    return np.vstack([a, np.broadcast_to(a[-1:, :1], (STRIP, *a.shape[1:]))])


def ridge_waves(eps: float) -> dict:
    """The momentum flux of the waves growing over a 100 m ridge, and the share of the true drag that reaches 10 km."""
    dx, dt, a, h0, top = 2e3, 260.0, 4e3, 100.0, 25e3
    s = Slice(bell(h0, a, dx), dx, dt, eps, "grid", top=top)
    near = slice(128 - 10, 128 + 21)
    level = int(np.argmin(abs(s.zh - 10e3)))
    true = 0.947 * np.pi / 4 * N0 * U0 * h0**2
    out = {"wind": [], "line": []}
    for _ in range(63):
        w = s.u * s.zxf + s.to_full(s.W)
        flux = -(s.u - (s.Gf * s.u).mean(0) / s.Gf.mean(0)) * w
        out["wind"].append(finer(flux)[near.start * FINE : near.stop * FINE] * 1.2 * 1e3)
        out["line"].append(float(-s.budget()[3][level] / true * 100))
        s.step()
    xf = (np.arange(256 * FINE) / FINE - 128)[near.start * FINE : near.stop * FINE] * dx
    ground = h0 / (1 + (xf / a) ** 2)
    out |= {"xf": xf, "ground": ground, "zf": s.zf + (1 - s.zf / top) * ground[:, None], "dt": dt}
    return out


def film(name: str, fig, draw, n: int, rate: int, quality: int) -> None:
    """The figure as a video of n frames, draw(i) setting each, and its last frame as a picture."""
    fig.savefig(OUT / f"{name}.webp", dpi=DPI)  # the house style is put on here, once
    fig.set_layout_engine("none")
    fig.set_dpi(DPI * house.type_scale())
    last = picture(fig)
    high, wide = last.shape[:2]
    Image.fromarray(last).convert("RGB").save(OUT / f"{name}.webp", quality=88, method=6)
    source = f"-f rawvideo -pix_fmt rgba -s {wide}x{high} -r {rate} -i -"
    coded = f"-c:v libx264 -pix_fmt yuv420p -crf {quality} -preset slow -movflags +faststart"
    encode = ["ffmpeg", "-y", "-loglevel", "error", *source.split(), *coded.split(), str(OUT / f"{name}.mp4")]
    with subprocess.Popen(encode, stdin=subprocess.PIPE) as pipe:
        for i in range(n):
            draw(i)
            frame = picture(fig).tobytes()
            pipe.stdin.write(frame)
        for _ in range(2 * rate):  # the end is held for two seconds
            pipe.stdin.write(frame)
        pipe.stdin.close()
    if pipe.returncode:
        raise SystemExit(f"ffmpeg failed on {name}")
    plt.close(fig)


def ridge_film(runs: dict) -> None:
    """The two sections, one over the other, and the share that reaches 10 km under them."""
    colours = LinearSegmentedColormap.from_list("carried", [house.PAPER, "#e2c08f", house.WARM, "#4a1d08"])
    fig, axes = plt.subplots(3, 1, figsize=SIZE, gridspec_kw={"height_ratios": [1, 1, 0.95]}, layout="constrained")
    meshes, curves = [], []
    for ax, (eps, r) in zip(axes, runs.items()):
        km = r["xf"] / 1e3
        zs = np.hstack([r["ground"][:, None], r["zf"]])  # down to the ground
        last = np.hstack([r["wind"][-1][:, :1], r["wind"][-1]])
        across = np.broadcast_to(km[:, None], zs.shape)
        meshes.append(ax.pcolormesh(across, zs / 1e3, last, cmap=colours, vmin=0, vmax=80, shading="gouraud"))
        ax.fill_between(km, r["ground"] / 1e3, -1, color=house.LAND, edgecolor=house.COAST, zorder=4)
        ax.set(ylabel="Height (km)", xlim=(km[0], km[-1]), ylim=(-0.25, 14))
        ax.set_title(NAMES[eps], color=COLOURS[eps])
    axes[1].set_xlabel("Distance along the wind (km)")
    fig.colorbar(meshes[0], ax=axes[:2], label="Momentum carried (mPa)", shrink=0.85, pad=0.015, extend="max")
    n = len(runs[0.0]["line"])
    hours = np.arange(n) * runs[0.0]["dt"] / 3600
    for eps, r in runs.items():
        axes[2].plot(hours, r["line"], color=COLOURS[eps], lw=1, alpha=0.25)
        curves.append(axes[2].plot(hours, r["line"], color=COLOURS[eps], lw=3.2)[0])
    axes[2].set(xlabel="Hours", xlim=(0, hours[-1]), ylabel="Reaches 10 km\n(% of true drag)", ylim=(-8, 105))
    axes[2].grid(axis="y")

    def draw(i):
        for mesh, curve, r in zip(meshes, curves, runs.values()):
            mesh.set_array(np.hstack([r["wind"][i][:, :1], r["wind"][i]]))
            curve.set_data(hours[: i + 1], r["line"][: i + 1])

    film("wave_lost", fig, draw, n, rate=10, quality=24)


def globe_film(runs: Path) -> None:
    """The simulated wind, what the weights changed in it, and the westerly momentum lost since they were switched."""
    behind = json.loads((OUT / "globe.json").read_text())["behind"]
    n, lats = len(behind["offset"]), np.arange(80, -70.1, -0.5)

    def on_map(a, mu):  # the Gaussian rows to even ones, the dateline at the edges
        rows = np.degrees(np.arcsin(mu))[::-1]
        a = np.array([np.interp(lats, rows, column[::-1]) for column in a.astype(float).T]).T
        return np.roll(a, a.shape[1] // 2, 1)

    winds, changes = [], []
    for i in range(n):
        with (
            np.load(runs / "equal" / f"h{SETTLE + i:03d}.npz") as a,
            np.load(runs / "offset" / f"h{SETTLE + i:03d}.npz") as b,
        ):
            winds.append(on_map(np.hypot(b["u"][1].astype(float), b["v"][1]), b["mu"]))
            changes.append(on_map(b["u"][1].astype(float) - a["u"][1], a["mu"]))
            ground = on_map(b["hs"], b["mu"])
    lons = np.linspace(-180, 180, ground.shape[1], endpoint=False)
    flat = ccrs.PlateCarree()
    fig = plt.figure(figsize=(10.4, 12), layout="constrained")
    grid = fig.add_gridspec(3, 1, height_ratios=[1, 1, 0.55])
    loss = LinearSegmentedColormap.from_list("loss", ["#4a1d08", house.WARM, house.PAPER, house.COOL, "#14303f"])
    images = []
    for i, (field, colours, low, high, name, extend) in enumerate(
        ((winds, "YlGnBu", 0, 40, "Wind (m/s)", "max"), (changes, loss, -2, 2, "Change (m/s)", "both"))
    ):
        ax = fig.add_subplot(grid[i], projection=flat)
        images.append(
            ax.imshow(
                field[-1], extent=(-180, 180, -70, 80), cmap=colours, vmin=low, vmax=high, interpolation="bilinear"
            )
        )
        ax.coastlines("110m", lw=0.8, color=house.INK2)
        ax.contour(lons, lats, ground, [1500], colors=house.INK, linewidths=1.1, transform=flat)
        fig.colorbar(images[-1], ax=ax, label=name, shrink=0.9, pad=0.012, extend=extend)
    fig.axes[2].set_title("What the 0.6 / 0.4 weights changed: wind from the west")
    ax, days = fig.add_subplot(grid[2]), np.arange(n) / 24
    curves = []
    for run, colour, name in (("offset", house.WARM, "0.6 / 0.4"), ("nudged", house.COOL, "Equal, nudged")):
        ax.plot(days, behind[run], color=colour, lw=1, alpha=0.25)
        curves.append(ax.plot(days, behind[run], color=colour, lw=3.2, label=name)[0])
    ax.set(
        xlabel="Days since the weights were switched",
        ylabel="Momentum change\n(Hadley-days)",
        xlim=(0, days[-1]),
        ylim=(-2.8, 0.5),
    )
    ax.grid(axis="y")
    ax.legend(loc="lower left", ncols=2)

    def draw(i):
        for image, field in zip(images, (winds, changes)):
            image.set_data(field[i])
        when = START + timedelta(hours=SETTLE + i)
        fig.axes[0].set_title(f"Simulated wind 1.2 km above the ground, {when.day} {when:%B %Y, %H} UTC")
        for curve, run in zip(curves, ("offset", "nudged")):
            curve.set_data(days[: i + 1], behind[run][: i + 1])

    draw(n - 1)
    film("globe", fig, draw, n, rate=12, quality=27)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--globe", type=Path)
    a = p.parse_args()
    house.apply(1.4)
    if a.globe:
        globe_film(a.globe)
        return
    with ProcessPoolExecutor(2) as pool:
        ridge_film(dict(zip(NAMES, pool.map(ridge_waves, NAMES))))


if __name__ == "__main__":
    main()
