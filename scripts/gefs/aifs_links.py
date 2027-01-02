#!/usr/bin/env python3
"""Greenland blocking and the polar vortex in one AIFS-SUBS run: does one say what the other does next?

    python aifs_links.py --date 20261221 --npz aifssubs2_20261221.npz --z500 aifssubs_z500_20261221.npz \
        --out assets/aifssubs

  series   per member and day: the zonal-mean wind at 10 hPa, 60 N (the vortex) and the 500 hPa height over Greenland,
           60-80 N, 80-20 W (the Greenland blocking index's box), as its departure from the members' mean
  groups   the third of the members with the most blocking on days SORT, and the third with the least; then the same by
           the wind. Each panel follows the other series in the two groups to the end of the run
  test     each later day's difference of the group means against the members dealt at random (PERMS deals), two-sided,
           Benjamini-Hochberg at Q over the days of both panels; the days kept are marked

One run is one start date: the figure says what this run's members do, not what the atmosphere does in general.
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

SORT, PERMS, Q = (8, 21), 5000, 0.1  # the days the members are sorted by
BOX = (60.0, 80.0, 280.0, 340.0)  # Greenland: lat, lat, lon, lon
MANY, FEW = "#b5552b", "#2b6ca3"
PANELS = (  # (sorted by, followed, question, groups, axis, what the followed series does when lower / higher, unit)
    (
        "block",
        "vortex",
        "Members with more Greenland blocking: what does their polar vortex do?",
        ("most blocking", "least blocking"),
        "zonal-mean zonal wind,\n60°N 10 hPa (m/s)",
        ("weaker", "stronger"),
        "m/s",
    ),
    (
        "vortex",
        "block",
        "Members with a weaker polar vortex: do they get more Greenland blocking?",
        ("weakest vortex", "strongest vortex"),
        "500 hPa height over Greenland,\nagainst the members' mean (m)",
        ("lower", "higher"),
        "m",
    ),
)


def series(run: Path, z500: Path) -> dict:
    """{name: (member, day)}: the wind as it is, the height as its departure from the members' mean."""
    f, z = np.load(run), np.load(z500)
    u = f["s"][:, [str(x) for x in f["scalars"]].index("u6010N")].astype(float)
    lat, lon = np.linspace(90.0, -90.0, 73), np.arange(0.0, 360.0, 2.5)
    la, lo = (lat >= BOX[0]) & (lat <= BOX[1]), (lon >= BOX[2]) & (lon <= BOX[3])
    w = np.cos(np.deg2rad(lat[la]))[:, None] * np.ones(lo.sum())
    g = (z["q"][:, :, la][:, :, :, lo].astype(float) / float(z["scale"]) * w).sum((2, 3)) / w.sum()
    n = min(u.shape[1], g.shape[1])
    return {"vortex": u[:, :n], "block": g[:, :n] - g[:, :n].mean(0)}


def groups(by: np.ndarray, high: bool) -> tuple:
    """The members (rows) of the third highest, or lowest, in the mean of days SORT, and of the opposite third."""
    order = np.argsort(by[:, SORT[0] - 1 : SORT[1]].mean(1))
    n = len(order) // 3
    low, top = order[:n], order[-n:]
    return (top, low) if high else (low, top)


def compare(x: np.ndarray, first: np.ndarray, second: np.ndarray, rng) -> tuple:
    """(difference of the group means by day, its p) on the days after SORT."""
    later = x[:, SORT[1] :]
    seen = later[first].mean(0) - later[second].mean(0)
    beyond = np.zeros_like(seen)
    for _ in range(PERMS):
        k = rng.permutation(len(x))
        null = later[k[: len(first)]].mean(0) - later[k[-len(second) :]].mean(0)
        beyond += np.abs(null) >= np.abs(seen)
    return seen, (beyond + 1) / (PERMS + 1)


def kept_at(p: np.ndarray, q: float) -> np.ndarray:
    """Benjamini-Hochberg over every value of p: true where it is kept."""
    flat = np.sort(p.ravel())
    passing = flat[flat <= q * np.arange(1, flat.size + 1) / flat.size]
    return p <= (passing.max() if passing.size else -1.0)


def answer(diff: np.ndarray, kept: np.ndarray, days: list, first: str, words: tuple, unit: str) -> str:
    """The panel's result in a sentence."""
    if not kept.any():
        return f"No clear difference between the two groups after {days[0] - dt.timedelta(days=1):%-d %b}."
    at = np.flatnonzero(kept)
    mean = diff[at].mean()
    a, b = days[at[0]], days[at[-1]]
    when = f"on {a:%-d %b}" if len(at) == 1 else f"{a:%-d %b} to {b:%-d %b}"
    some = (
        "" if at[-1] - at[0] + 1 == len(at) else ", on most days" if 2 * len(at) > at[-1] - at[0] else ", on some days"
    )
    return f"With the {first}: {words[int(mean > 0)]} by about {abs(mean):.0f} {unit}, {when}{some}."


def figure(S: dict, res: list, base: dt.date, out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt
    import house

    house.apply()
    n, ndays = S["vortex"].shape
    days = [base + dt.timedelta(days=d) for d in range(1, ndays + 1)]
    fig, axes = plt.subplots(2, 1, figsize=(9.6, 10.6), sharex=True)
    fig.subplots_adjust(left=0.115, right=0.975, top=0.845, bottom=0.075, hspace=0.42)
    for ax, (_, what, question, names, ylabel, _, _), r in zip(axes, PANELS, res):
        for members, colour, name in zip(r["groups"], (MANY, FEW), names):
            v = S[what][members]
            ax.fill_between(days, *np.percentile(v, (25, 75), axis=0), color=colour, alpha=0.16, lw=0)
            ax.plot(days, v.mean(0), color=colour, lw=2.8, label=f"the {len(members)} members with the {name}")
        a, b = days[SORT[0] - 1], days[SORT[1] - 1]
        ax.axvspan(a, b, color=house.INK, alpha=0.06, lw=0, zorder=0)
        lo, hi = ax.get_ylim()
        ax.set_ylim(lo - 0.08 * (hi - lo), hi + 0.3 * (hi - lo))
        ax.text(
            a + (b - a) / 2, 0.035, "members sorted\nby these days", transform=ax.get_xaxis_transform(), ha="center",
            va="bottom", fontsize=10.5, color=house.MUTED,
        )  # fmt: skip
        later = np.array(days[SORT[1] :])
        y = ax.get_ylim()[0] + 0.02 * np.diff(ax.get_ylim())[0]
        ax.plot(later[r["kept"]], np.full(r["kept"].sum(), y), "s", color=house.INK, ms=5, clip_on=False)
        ax.set_ylabel(ylabel)
        ax.legend(loc="upper left", frameon=False, fontsize=11.5)
        ax.text(0, 1.115, question, transform=ax.transAxes, fontsize=13, fontweight="semibold", color=house.INK)
        ax.text(0, 1.035, r["answer"], transform=ax.transAxes, fontsize=11.5, color=house.INK2)
        ax.spines[["top", "right"]].set_visible(False)
    axes[1].set_xlim(days[0], days[-1])
    axes[1].xaxis.set_major_locator(mdates.WeekdayLocator(byweekday=days[0].weekday()))
    axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%-d %b"))
    fig.text(0.02, 0.965, "Greenland blocking and the polar vortex", fontsize=17, fontweight="semibold")
    fig.text(
        0.02, 0.935, f"AIFS-SUBS run of {base:%-d %b %Y}, {n} members. Lines: group means; shading: the middle half.",
        fontsize=11.5, color=house.INK2,
    )  # fmt: skip
    fig.text(0.02, 0.015, "Black squares: days on which the groups clearly differ.", fontsize=11, color=house.INK2)
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "aifssubs_links.webp", dpi=120, pil_kwargs={"quality": 88, "method": 6})
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", required=True)
    ap.add_argument("--npz", required=True, help="the run file: the members' scalars")
    ap.add_argument("--z500", required=True, help="the members' packed 500 hPa heights")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    base, out = dt.datetime.strptime(a.date, "%Y%m%d").date(), Path(a.out)
    S = series(Path(a.npz), Path(a.z500))
    rng = np.random.default_rng(int(a.date))
    res = []
    for by, what, *_ in PANELS:
        g = groups(S[by], high=by == "block")
        diff, p = compare(S[what], *g, rng)
        res.append({"groups": g, "diff": diff, "p": p})
    flags = kept_at(np.stack([r["p"] for r in res]), Q)
    later = [base + dt.timedelta(days=SORT[1] + 1 + k) for k in range(len(res[0]["diff"]))]
    for r, k, (*_, names, _, words, unit) in zip(res, flags, PANELS):
        r["kept"], r["answer"] = k, answer(r["diff"], k, later, names[0], words, unit)
        print(f"  {r['answer']}", flush=True)
    figure(S, res, base, out)
    (out / "data").mkdir(parents=True, exist_ok=True)
    (out / "data" / "aifssubs_links.json").write_text(
        json.dumps(
            {
                "init": base.isoformat(),
                "members": len(S["vortex"]),
                "days": [d.isoformat() for d in later],
                "panels": [
                    {
                        "sorted_by": by,
                        "followed": what,
                        "difference": np.round(r["diff"], 1).tolist(),
                        "kept": r["kept"].tolist(),
                        "answer": r["answer"],
                    }
                    for (by, what, *_), r in zip(PANELS, res)
                ],
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
