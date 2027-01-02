#!/usr/bin/env python3
"""How strong a member's stratospheric warming is, against how its Arctic Oscillation changes afterwards: a scatterplot of
one AIFS-SUBS run's members.

    python aifs_vortex_ao.py --date 20261223 --npz aifssubs2_20261223.npz --telecon aifssubs_telecon_20261223.npz \
        --out assets/aifssubs

  strength  two measures over days STRENGTH: the lowest 7-day mean of the zonal wind at 10 hPa, 60 N, and the highest 7-day
            mean of the 65-90 N height at 100 hPa, against the members' mean (the warming has reached the lower stratosphere)
  change    the mean AO of days AFTER less that of days BEFORE
  test      the correlation of strength and change over the members against the changes dealt at random (PERMS deals), two-sided; the line is
            drawn only where p < ALPHA
  past      the same correlation in the model's hindcast (PAST, scripts/aifssubs/vortex_ao_test.py), whose two members of
            each start differ as this run's members do. The windows were settled there and not on any run shown
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "lib")]

STRENGTH, BEFORE, AFTER = (15, 35), (8, 14), (36, 45)  # days of the run
PERMS, ALPHA = 10000, 0.05
PAST = HERE.parent / "aifssubs" / "vortex_ao_hindcast.json"
WARM, OTHER = "#b5552b", "#2b6ca3"
PANELS = {  # measure: (title, axis, the axis runs backwards, so that a stronger warming is to the right in both)
    "wind": ("By the wind at 10 hPa", "lowest weekly zonal-mean zonal wind,\n60°N 10 hPa (m/s)", True),
    "height": ("By how much of it reaches 100 hPa", "highest weekly polar-cap height at 100 hPa,\nagainst the members' mean (m)", False),
}  # fmt: skip


def mean(x: np.ndarray, days: tuple) -> np.ndarray:
    """The mean of (..., day) over days, first and last included."""
    return x[..., days[0] - 1 : days[1]].mean(-1)


def highest_week(x: np.ndarray) -> np.ndarray:
    """The highest 7-day mean of (..., day) within STRENGTH."""
    a, b = STRENGTH
    return np.max([mean(x, (d, d + 6)) for d in range(a, b - 5)], axis=0)


def measures(wind: np.ndarray, height: np.ndarray, ao: np.ndarray) -> tuple[dict, np.ndarray]:
    """({measure: strength}, AO change) of each member from its (..., day) series; height is an anomaly. Both measures
    rise with the warming's strength, the wind's being the lowest week with its sign turned."""
    return {"wind": highest_week(-wind), "height": highest_week(height)}, mean(ao, AFTER) - mean(ao, BEFORE)


def test(x: np.ndarray, y: np.ndarray, rng) -> tuple[float, float]:
    """(correlation, its two-sided p)."""
    a, b = (x - x.mean()) / x.std(), (y - y.mean()) / y.std()
    r = float((a * b).mean())
    null = np.array([(a * rng.permutation(b)).mean() for _ in range(PERMS)])
    return r, float((np.sum(np.abs(null) >= abs(r)) + 1) / (PERMS + 1))


def line(x: np.ndarray, y: np.ndarray, at: np.ndarray, rng) -> tuple:
    """The fitted line at `at`, and its 95 % range from members drawn again."""
    draws = []
    for _ in range(2000):
        i = rng.integers(0, len(x), len(x))
        draws.append(np.polyval(np.polyfit(x[i], y[i], 1), at))
    return np.polyval(np.polyfit(x, y, 1), at), *np.percentile(draws, (2.5, 97.5), axis=0)


def signed(v: float, digits: int = 1) -> str:
    return f"{v:+.{digits}f}".replace("-", "−")


def figure(S: dict, change: np.ndarray, warm: np.ndarray, res: dict, base: dt.date, out: Path, rng) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import house
    import matplotlib.pyplot as plt

    house.apply()

    def span(days):
        a, b = (base + dt.timedelta(days=d) for d in days)
        return f"{a:%-d}–{b:%-d %b}" if a.month == b.month else f"{a:%-d %b}–{b:%-d %b}"

    fig, axes = plt.subplots(1, 2, figsize=(12.6, 7.6), sharey=True)
    fig.subplots_adjust(left=0.075, right=0.985, top=0.76, bottom=0.135, wspace=0.07)
    for ax, (k, (title, xlabel, backwards)) in zip(axes, PANELS.items()):
        x, r = -S[k] if backwards else S[k], res[k]
        ax.axhline(0, color=house.MUTED, lw=1.2, zorder=1)
        if r["clear"]:
            at = np.linspace(x.min(), x.max(), 60)
            mid, lo, hi = line(x, change, at, rng)
            ax.fill_between(at, lo, hi, color=house.INK, alpha=0.1, lw=0, zorder=1)
            ax.plot(at, mid, color=house.INK, lw=2.4, zorder=2)
        for who, colour, name in ((warm, WARM, "wind turns easterly"), (~warm, OTHER, "wind stays westerly")):
            ax.scatter(
                x[who], change[who], s=52, color=colour, edgecolor="white", lw=0.8, alpha=0.9, zorder=3,
                label=f"{name} ({who.sum()} members)",
            )  # fmt: skip
        if backwards:
            ax.invert_xaxis()
        ax.set_xlabel(xlabel)
        ax.text(0, 1.125, title, transform=ax.transAxes, fontsize=13.5, fontweight="semibold", color=house.INK)
        ax.text(0, 1.025, r["answer"], transform=ax.transAxes, fontsize=11, color=house.INK2, linespacing=1.35)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel(f"AO change, {span(BEFORE)} to {span(AFTER)} (sd)")
    axes[1].legend(loc="upper right", frameon=False, fontsize=11)
    fig.text(0.02, 0.955, "Stratospheric warming and the Arctic Oscillation", fontsize=17, fontweight="semibold")
    fig.text(
        0.02, 0.915, f"AIFS-SUBS run of {base:%-d %b %Y}, a dot per member. Warmings of {span(STRENGTH)}, "
        "the stronger to the right.", fontsize=11.5, color=house.INK2,
    )  # fmt: skip
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "aifssubs_vortex_ao.webp", dpi=120, pil_kwargs={"quality": 88, "method": 6})
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", required=True)
    ap.add_argument("--npz", required=True, help="the run file: the members' scalars")
    ap.add_argument("--telecon", required=True, help="the members' indices, (day, member) each (aifs_telecon.py)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    base, out = dt.datetime.strptime(a.date, "%Y%m%d").date(), Path(a.out)
    with np.load(a.npz) as f, np.load(a.telecon) as t:
        names = [str(x) for x in f["scalars"]]
        wind, height = (f["s"][:, names.index(k)].astype(float) for k in ("u6010N", "capZ100N"))
        ao = t["ao"].astype(float).T
    S, change = measures(wind, height - height.mean(0), ao)
    warm = wind[:, STRENGTH[0] - 1 : STRENGTH[1]].min(1) < 0
    past = json.loads(PAST.read_text())
    rng = np.random.default_rng(int(a.date))
    third, res = len(change) // 3, {}
    for k in PANELS:
        r, p = test(S[k], change, rng)
        order = np.argsort(S[k])
        weak, strong = change[order[:third]].mean(), change[order[-third:]].mean()
        clear, h = p < ALPHA, past[k]
        res[k] = {"r": round(r, 2), "p": round(p, 4), "clear": clear, "strongest": round(strong, 2), "weakest": round(weak, 2)}  # fmt: skip
        res[k]["answer"] = (
            (
                f"AO change {signed(strong)} in the strongest third, {signed(weak)} in the weakest (r = {signed(r, 2)})."
                if clear
                else "No clear link in this run."
            )
            + f"\nPast winters (hindcast): r = {signed(h['r'], 2)}, 95% range {signed(h['low'], 2)} to {signed(h['high'], 2)}."
        )
        print(f"  {k}: {res[k]}", flush=True)
    figure(S, change, warm, res, base, out, rng)
    (out / "data").mkdir(parents=True, exist_ok=True)
    (out / "data" / "aifssubs_vortex_ao.json").write_text(
        json.dumps(
            {
                "init": base.isoformat(),
                "days": {"strength": STRENGTH, "before": BEFORE, "after": AFTER},
                "ao_change": np.round(change, 2).tolist(),
                **{k: np.round(v, 1).tolist() for k, v in S.items()},
                "easterly": warm.tolist(),
                "tests": res,
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
