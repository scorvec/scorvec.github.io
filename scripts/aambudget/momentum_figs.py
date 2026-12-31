"""Figures of the momentum budget study (momentum-budget.html), from its result files (numerics_runs.py,
momentum_terms.py, resolved_drag.py, drag_parts_stats.py).

    python scripts/aambudget/momentum_figs.py            # -> studies/momentum-budget/*.webp
"""

from __future__ import annotations

import json
import sys
from itertools import pairwise
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
from momentum_terms import BELTS, OUT, TORQUES
from numerics import N0, U0, wave
from numerics_runs import CROSSED, SHORT

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
import house

NAMES = {"mtn": "Mountain", "fric": "Friction", "gwd": "Parameterized drag"}
COLOURS = {"mtn": house.INK, "fric": house.ACCENT, "gwd": house.COOL}
FORM = house.WARM  # turbulent orographic form drag
EVEN, OFF = house.COOL, house.WARM  # equal weights; 0.6 / 0.4
WEIGHTS = {0.0: ("Equal weights", EVEN), 0.2: ("0.6 / 0.4", OFF)}
SMOOTHERS = {  # (weights, order of the explicit diffusion); every run interpolates
    (0.2, 0): ("0.6 / 0.4 weights", OFF, "-"),
    (0.0, 2): ("Equal weights, ∇² diffusion", house.ACCENT, "--"),
    (0.0, 4): ("Equal weights, ∇⁴ diffusion", house.INK, "--"),
    (0.0, 0): ("Equal weights, interpolation alone", EVEN, "-"),
}
RHO = 1.2  # kg/m3, for pressures in hPa


def save(fig, name: str) -> None:
    fig.savefig(OUT / f"{name}.webp", dpi=130)
    plt.close(fig)


def bars(ax, y: float, row: dict, key: str, colour: str) -> None:
    lo, hi = row["interval"]
    ax.barh(y, row[key], height=0.24, color=colour)
    ax.plot([lo, hi], [y, y], color=house.INK2 if colour != house.INK else house.MUTED, lw=1.6)


def drag_or_not(terms: dict) -> None:
    """Is it a drag? Each torque against its own belt's wind, and how often it pushes the air eastward."""
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 5.4), sharey=True, gridspec_kw={"wspace": 0.08}, layout="constrained")
    for i, belt in enumerate(BELTS):
        for j, t in enumerate(TORQUES):
            row, y = terms["belts"][belt][t], i + 0.27 * (j - 1)
            bars(axes[0], y, row, "r", COLOURS[t])
            axes[1].barh(y, row["westerly_days"], height=0.24, color=COLOURS[t], label=NAMES[t] if not i else None)
    axes[0].axvline(0, color=house.EDGE, lw=1)
    axes[0].set(yticks=range(len(BELTS)), yticklabels=BELTS.values(), xlim=(-0.8, 0.1))
    axes[0].invert_yaxis()
    axes[0].set(xlabel="Correlation with the belt's wind, same day", title="Does it oppose the wind?")
    axes[1].set(xlabel="Days adding westerly momentum (%)", xlim=(0, 100), title="Can it push either way?")
    fig.legend(*axes[1].get_legend_handles_labels(), loc="outside lower center", ncols=3, frameon=False)
    save(fig, "drag_or_not")


def split(terms: dict) -> None:
    """What one Hadley of each torque does to the wind and to the mass."""
    fig, ax = plt.subplots(figsize=(10.4, 3.9), layout="constrained")
    for i, t in enumerate(TORQUES):
        left = 0.0
        for part, colour in (("wind", house.COOL), ("mass", house.ACCENT)):
            b = terms["split"][part]["coefficients"][t]
            ax.barh(i, b, left=left, height=0.56, color=colour, label=f"{part.capitalize()} term" if not i else None)
            ax.text(left + b / 2, i, f"{b:.2f}", ha="center", va="center", color="white", weight="semibold")
            left += b
        ax.plot(terms["split"]["total"]["interval"][t], [i, i], color=house.INK, lw=2)
    ax.axvline(1, color=house.MUTED, ls="--", lw=1.2)
    ax.set(yticks=range(3), yticklabels=[NAMES[t] for t in TORQUES], xlabel="Momentum change per unit of torque")
    ax.invert_yaxis()
    ax.legend(loc="lower right", bbox_to_anchor=(1, 1), ncols=2, frameon=False)
    save(fig, "wind_and_mass")


def hill_pressure(runs: list) -> None:
    """Surface pressure over a short hill, scaled to 300 m of relief, with each weighting: trough to trough."""
    fig, (ax, low) = plt.subplots(
        2, 1, figsize=(10.4, 6.6), sharex=True, gridspec_kw={"height_ratios": [2.4, 1]}, layout="constrained"
    )
    fine = np.linspace(-np.pi, np.pi, 241)
    km = fine / SHORT / 1e3
    for r in (r for r in runs if r["set"] == "picture"):
        n = round(2 * np.pi / SHORT / r["dx"])
        ps = (np.array(r["ps"]) - np.mean(r["ps"])).reshape(-1, n).mean(0) * 150 / r["h0"] * RHO / 100
        name, colour = WEIGHTS[r["eps"]]
        wave1 = np.fft.rfft(ps)[1] * 2 / n
        ax.plot(km, (wave1 * np.exp(1j * fine)).real, color=colour, lw=2.8, label=name)
        points = np.arange(-n // 2, n // 2 + 1)
        ax.plot(points * r["dx"] / 1e3, ps[points % n], "o", color=colour, ms=5)
    ax.axhline(0, color=house.EDGE, lw=1)
    ax.axvline(0, color=house.EDGE, lw=1)
    ax.text(-0.8, -0.27, "Upwind slope:\nhigher", ha="center", color=OFF, weight="semibold")
    ax.text(0.8, -0.27, "Lee slope:\nlower", ha="center", color=OFF, weight="semibold")
    ax.set(ylabel="Surface pressure (hPa)")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1), ncols=2, frameon=False)
    low.fill_between(km, 150 * (1 + np.cos(fine)), color=house.LAND, edgecolor=house.COAST)
    low.annotate("", (-0.95, 330), (-1.45, 330), arrowprops={"arrowstyle": "-|>", "color": house.INK, "lw": 1.8})
    low.text(-0.9, 330, "10 m/s", va="center")
    low.set(ylim=(0, 420), ylabel="Height (m)", xlabel="Distance from the crest (km)", xlim=(km[0], km[-1]))
    save(fig, "hill_pressure")


def false_drag(runs: list) -> None:
    """The drag of a hill that should have none, against the angle the wind turns through in a step."""
    fig, ax = plt.subplots(figsize=(10.4, 5.6), layout="constrained")
    angles, unit = np.linspace(0.02, 2.2, 90), 0.5 * N0 * U0 * SHORT
    for terrain, style, marker, name in (
        ("path", "-", "o", "along the path"),
        ("grid", "--", "s", "averaged on the grid"),
    ):
        for eps, (weights, colour) in WEIGHTS.items():
            curve = [wave(SHORT, 1.0, dt=a / SHORT / U0, eps=eps, terrain=terrain, top=20e3)[0] / unit for a in angles]
            if eps or terrain == "path":
                label = f"{weights}, terrain {name}" if eps else f"{weights}, either way"
                ax.plot(angles, np.array(curve) * 100, color=colour, ls=style, lw=2.6, label=label)
            seen = [r for r in runs if r["set"] == "short" and r["eps"] == eps and r["terrain"] == terrain]
            ax.plot(
                [r["angle"] for r in seen], [r["drag"] * 100 for r in seen], marker, color=colour, ms=8, mec="white"
            )
    ax.set(xlabel="Phase turned per time step, kUΔt (radians)", ylabel="False drag (% of a true wave drag)")
    ax.set(xlim=(0, 2.2), ylim=(-4, 104))
    ax.grid(axis="y")
    ax.legend(loc="upper left")
    save(fig, "false_drag")


def smoothing(runs: list) -> None:
    """The same false drag against the grid points a hill has, for each thing that smooths the flow."""
    fig, ax = plt.subplots(figsize=(10.4, 5.6), layout="constrained")
    unit, points = 0.5 * N0 * U0 * SHORT, np.linspace(4, 24, 81)
    for (eps, order), (name, colour, style) in SMOOTHERS.items():
        curve = []
        for n in points:
            dx = 2 * np.pi / SHORT / n
            dt = CROSSED * dx / U0
            damp = (2 / n) ** order / (6 * dt) if order else 0.0
            curve.append(wave(SHORT, 1.0, dt=dt, eps=eps, top=20e3, mesh=dx, damp=damp)[0] / unit * 100)
        ax.plot(points, curve, color=colour, ls=style, lw=2.6, label=name)
        seen = [r for r in runs if r["set"] == "smoothing" and (r["eps"], r["order"]) == (eps, order)]
        ax.plot([r["points"] for r in seen], [r["drag"] * 100 for r in seen], "o", color=colour, ms=8, mec="white")
    ax.set(xlabel="Grid points per hill", ylabel="False drag (% of a true wave drag)", xlim=(3.7, 24.3), ylim=(-2, 62))
    ax.set_xticks([4, 6, 8, 12, 16, 20, 24])
    ax.grid(axis="y")
    ax.legend(loc="upper right")
    save(fig, "smoothing")


def fading(runs: list) -> None:
    """The momentum flux of a mountain wave with height: constant in nature, fading in the scheme."""
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 6), sharey=True, layout="constrained")
    for ax, courant in zip(axes, (0.65, 1.3)):
        for r in (r for r in runs if r["set"] == "waves" and r["courant"] == courant and r["terrain"] == "grid"):
            name, colour = WEIGHTS[r["eps"]]
            z = np.array(r["z"]) / 1e3
            ax.plot(np.array(r["flux"]) / r["exact"] * 100, z, color=colour, lw=2.8, label=name)
        ax.axvline(100, color=house.MUTED, ls="--", lw=1.4, label="Exact")
        ax.set(xlabel="Momentum flux (% of the true drag)", xlim=(0, 108), ylim=(0, 14))
        ax.set_title(f"Time step {r['dt']:.0f} s")
        ax.grid(axis="x")
    axes[0].set_ylabel("Height (km)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=3, frameon=False)
    save(fig, "wave_fading")


def winter(terms: dict) -> None:
    """The global budget day by day: what the angular momentum did, and what the torques say it should have done."""
    w = terms["winter"]
    days = np.datetime64(w["first"]) + np.arange(len(w["change"]))
    fig, ax = plt.subplots(figsize=(12.4, 5.2), layout="constrained")
    ax.axhline(0, color=house.EDGE, lw=1)
    ax.plot(days, w["change"], color=house.INK, lw=2.8, label="Observed change")
    ax.plot(days, w["torques"], color=house.WARM, lw=2.4, label="Three torques together")
    ax.plot(days, w["mtn"], color=house.COOL, lw=1.6, ls="--", label="Mountain torque alone")
    ax.xaxis.set_major_locator(mdates.MonthLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax.set(ylabel="Hadley", xlim=(days[0], days[-1]))
    ax.grid(axis="y")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1), ncols=3, frameon=False)
    save(fig, "winter")


def hand_over(terms: dict) -> None:
    """The share of all the wave drag a grid resolves, and what of it still reaches 10 km."""
    fig, ax = plt.subplots(figsize=(10.4, 5.4), layout="constrained")
    grids = {eps: [g for g in terms["grids"] if g["eps"] == eps] for eps in WEIGHTS}
    dx = [f"{g['dx'] / 1e3:g} km" for g in grids[0.0]]
    x = np.arange(len(dx))
    shown = np.array([g["resolved"] for g in grids[0.0]]) * 100
    ax.bar(x, shown, 0.62, color=house.COOL, label="Resolved by the grid")
    ax.bar(x, 100 - shown, 0.62, bottom=shown, color=house.LAND, label="Left to the drag scheme")
    for eps, marker in ((0.0, "o"), (0.2, "D")):
        ax.plot(
            x,
            [g["aloft"] * 100 for g in grids[eps]],
            marker,
            ms=10,
            color=EVEN if not eps else OFF,
            mec="white",
            mew=1.5,
            label=f"Reaches 10 km, {WEIGHTS[eps][0].lower()}",
        )
    for i, v in enumerate(shown):
        ax.text(i, v / 2 - 8, f"{v:.0f} %", ha="center", va="center", color="white", weight="semibold")
    ax.set(xticks=x, xticklabels=dx, xlabel="Grid spacing", ylabel="Share of the total wave drag (%)", ylim=(0, 100))
    fig.legend(*ax.get_legend_handles_labels(), loc="outside lower center", ncols=2, frameon=False)
    save(fig, "hand_over")


def resolved_drag(short: dict) -> None:
    """The mountain torque's likeness to the drag scheme, and to a drag, by the wavelength of the terrain."""
    fig, ax = plt.subplots(figsize=(10.4, 5.6), layout="constrained")
    north, edges = short["b3060n"], [f"{e:,}" for e in short["edges"]]
    names = [f"Under {edges[0]}", *(f"{a}–{b}" for a, b in pairwise(edges)), f"Over {edges[-1]}"]
    for key, label, colour, off in (
        ("with_scheme", "With the parameterized drag", COLOURS["gwd"], -0.08),
        ("with_wind", "With the belt's wind", house.WARM, 0.08),
    ):
        r, lo, hi = np.array(north[key]).T
        x = np.arange(len(r)) + off
        ax.errorbar(x, r, (r - lo, hi - r), color=colour, fmt="o-", ms=8, lw=2.6, elinewidth=1.8, label=label)
    ax.axhline(0, color=house.MUTED, lw=1.2)
    ax.set(
        xlabel="East–west wavelength of the terrain (km)", ylabel="Correlation of the mountain torque", ylim=(-0.6, 1)
    )
    ax.set_xticks(range(len(names)), names)
    ax.grid(axis="y")
    ax.legend(loc="upper right")
    save(fig, "resolved_drag")


def zonal_torque(z: dict) -> None:
    """The mountain torque by latitude with each weighting, and the momentum that the uneven weights cost there."""
    belt = z["belt"]
    lat = np.arange(-90 + belt / 2, 90, belt)
    fig, (ax, low) = plt.subplots(2, 1, figsize=(11.4, 8.4), sharex=True, layout="constrained")
    for (eps, run), width, style in zip(((0.0, "equal"), (0.2, "offset")), (6, 2.4), ("-", "--")):
        name, colour = WEIGHTS[eps]
        ax.plot(lat, np.mean(z["torque"][run], 0) / belt, color=colour, lw=width, ls=style, label=name)
    ax.set(ylabel="Hadley per degree", title="Mountain torque: nearly the same")
    ax.legend(loc="lower right", frameon=False)
    gap = np.array(z["gap"]) / belt
    for i, case in enumerate(gap):
        low.plot(lat, case, color=house.MUTED, lw=1.1, alpha=0.6, label=None if i else "Each start date")
    mean, clear = gap.mean(0), fdr(z["gap_test"]["p"])
    low.plot(lat, mean, color=OFF, lw=3, label="Mean")
    low.plot(lat[clear], mean[clear], "o", color=OFF, ms=8, mec="white", label="Significant (5 % FDR)")
    low.set(ylabel="Hadley-days per degree", title="Momentum after five days: 0.6 / 0.4 minus equal weights")
    low.legend(loc="lower right", frameon=False)
    for a in (ax, low):
        a.axhline(0, color=house.MUTED, lw=1)
        a.grid(axis="y")
    ticks = np.arange(-60, 61, 30)
    low.set(xlim=(-88, 88), xticks=ticks, xticklabels=[f"{abs(t)}°{'S' if t < 0 else 'N' if t else ''}" for t in ticks])
    save(fig, "zonal_torque")


def fdr(p: list, q: float = 0.05) -> np.ndarray:
    """Benjamini-Hochberg: which of the p values stand at rate q."""
    p = np.array(p)
    good = np.flatnonzero(np.sort(p) <= q * np.arange(1, len(p) + 1) / len(p))
    return p <= np.sort(p)[good[-1]] if len(good) else np.zeros(len(p), bool)


def missing(z: dict) -> None:
    """How far the uneven weights fall behind, and what each torque adds to it."""
    parts = {k: p["runs"] for k, p in z["parts"].items()}
    fig, axes = plt.subplots(2, 2, figsize=(11.4, 8.4), sharex=True, sharey=True, layout="constrained")
    for ax, (title, runs, colour) in zip(
        axes.flat,
        (
            ("Momentum: the whole gap", z["behind"], OFF),
            ("Lost in the arithmetic", parts["core"], house.INK),
            ("From the mountain torque", parts["mountain"], house.INK),
            ("From friction", parts["friction"], house.INK),
        ),
    ):
        x = np.hstack([np.zeros((len(z["dates"]), 1)), runs])
        days = np.arange(x.shape[1]) / 24
        for case in x:
            ax.plot(days, case, color=colour, lw=1.1, alpha=0.4)
        ax.plot(days, x.mean(0), color=colour, lw=3.2)
        ax.axhline(0, color=house.MUTED, lw=1)
        ax.set(title=title, xlim=(0, days[-1]))
        ax.grid(axis="y")
    for ax in axes[:, 0]:
        ax.set_ylabel("Hadley-days")
    for ax in axes[1]:
        ax.set_xlabel("Days after the two runs part")
    save(fig, "missing_momentum")


def drag_parts(parts: dict) -> None:
    """ERA5's drag on the westerlies, one bar for each thing that slows the air."""
    kinds = (
        ("roughness", "Surface roughness", COLOURS["fric"]),
        ("form", "Turbulent orographic form drag", FORM),
        ("blocking", "Blocked air, 5 km to the grid", COLOURS["gwd"]),
        ("waves_under", "Waves, 5 km to the grid", COLOURS["gwd"]),
        ("waves_high", "Waves the grid resolves", COLOURS["mtn"]),
    )
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 5.2), sharex=True, sharey=True, layout="constrained")
    for ax, area, title in zip(axes, ("b3060n", "b6030s"), ("30–60°N", "30–60°S"), strict=True):
        for y, (key, _, colour) in enumerate(kinds):
            row = parts["areas"][area][key]
            ax.barh(y, row["mean"], 0.62, color=colour)
            ax.plot(row["interval"], [y, y], color=house.INK2 if colour != house.INK else house.MUTED, lw=1.6)
            shown = f"{row['mean']:.1f}"
            if key == "waves_high":
                shown = f"{parts['areas'][area]['waves_low']['mean']:.1f} to {shown}"
            at = (min(row["mean"], row["interval"][0]), y)
            shown = shown.replace("-", "−")
            ax.annotate(shown, at, (-6, 0), textcoords="offset points", ha="right", va="center")
        ax.axvline(0, color=house.EDGE, lw=1)
        ax.set(title=title, xlabel="Mean torque on the air (Hadley)")
        ax.grid(axis="x")
        ax.set_axisbelow(True)
    axes[0].set_yticks(range(len(kinds)), [k[1] for k in kinds])
    axes[0].invert_yaxis()
    axes[0].margins(x=0.2)
    save(fig, "drag_parts")


def drag_by_latitude(parts: dict) -> None:
    """The same parts by latitude."""
    fig, ax = plt.subplots(figsize=(10.4, 5.8), layout="constrained")
    d = parts["by_latitude"]
    for key, label, colour, style in (
        ("roughness", "Surface roughness", COLOURS["fric"], "-"),
        ("form", "Turbulent orographic form drag", FORM, "-"),
        ("scheme", "Parameterized drag", COLOURS["gwd"], "-"),
        ("waves", "Waves the grid resolves", COLOURS["mtn"], "--"),
    ):
        ax.plot(d["lat"], d[key], color=colour, ls=style, lw=2.6, label=label)
    ax.axhline(0, color=house.EDGE, lw=1)
    ax.set(xlim=(-75, 75), ylabel="Torque on the air (Hadley per degree)", xlabel="Latitude")
    ax.set_xticks(range(-60, 61, 30), ["60°S", "30°S", "0°", "30°N", "60°N"])
    ax.grid(axis="y")
    ax.legend(loc="lower center")
    save(fig, "drag_by_latitude")


def main() -> None:
    house.apply(1.4)
    terms = json.loads((OUT / "terms.json").read_text())
    runs = json.loads((OUT / "numerics.json").read_text())
    drag_or_not(terms)
    split(terms)
    hill_pressure(runs)
    false_drag(runs)
    fading(runs)
    smoothing(runs)
    winter(terms)
    hand_over(terms)
    by_latitude = json.loads((OUT / "zonal.json").read_text())
    zonal_torque(by_latitude)
    missing(by_latitude)
    resolved_drag(json.loads((OUT / "resolved.json").read_text()))
    parts = json.loads((OUT / "drag_parts.json").read_text())
    drag_parts(parts)
    drag_by_latitude(parts)


if __name__ == "__main__":
    main()
