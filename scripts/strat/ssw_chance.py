#!/usr/bin/env python3
"""The chance of a sudden warming by date: the figure ssw.html opens on (assets/sst/ssw_chance.webp).

    python ssw_chance.py [--out FILE]

For each ensemble, the share of its members whose u(60N, 10 hPa) has been easterly on some day from the day after the start
up to each date, from the newest runs already published: AIFS-SUBS to day 46, the extended GEFS and GEPS to day 35, IFS-ENS
and AIFS-ENS to day 15. Beside them the share of MERRA-2 winters since 1980 in which a sudden warming had begun by that date,
counted from the day after the AIFS-SUBS start (ssw_summary.base_rate). Raw member counts, not calibrated.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "lib")]
import ssw_summary as SS

OUT = SS.REPO / "assets" / "sst" / "ssw_chance.webp"
NAMES = SS.NAMES | {"aifssubs": "AIFS-SUBS"}
LONG = {"gefs": "gefs/data/gefs_vortex_members.json", "geps": "geps/data/geps_vortex_members.json"}
MAX_AGE = pd.Timedelta(days=5)  # the extended GEPS runs on Mondays and Thursdays


def newest(model: str) -> dict | None:
    """{init, valid, u: (members, times), name}: the model's longest recent run."""
    rs = [r for r in SS.RR.runs("vortex", model) if r.get("u10_members")]
    run = (
        {"init": rs[-1]["init"], "valid": rs[-1]["valid"], "u": rs[-1]["u10_members"], "name": NAMES[model]}
        if rs
        else None
    )
    if model in LONG and (d := SS._read(f"../../{LONG[model]}")):
        run = {"init": d["init"], "valid": d["valid"], "u": d["u6010"], "name": f"{NAMES[model]} extended"}
    return run and run | {"init": pd.Timestamp(run["init"]), "valid": pd.DatetimeIndex(run["valid"]).normalize()}


def chance(run: dict) -> pd.Series:
    """The share of members easterly on some November-March day up to each date, in per cent."""
    later = run["valid"] > run["init"].normalize()
    hit = ((np.array(run["u"], float)[:, later] < 0) & SS.RR.in_season(run["valid"][later])).cumsum(1) > 0
    return pd.Series(100 * hit.mean(0), run["valid"][later])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args()
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt

    import house
    from palette import MODEL, ROLE

    runs = {m: r for m in ("aifssubs", "gefs", "geps", "ifs", "aifs") if (r := newest(m))}
    last = max(r["init"] for r in runs.values())
    runs = {m: r for m, r in runs.items() if last - r["init"] <= MAX_AGE}
    house.apply()
    fig = plt.figure(figsize=(13, 7.6))
    h = fig.get_figheight()
    ax = fig.add_axes([0.055, 0.6 / h, 0.765, 1 - (0.6 + house.MAST + 0.12) / h])
    ends = {m: chance(r) for m, r in runs.items()}
    far = max(ends.values(), key=lambda y: y.index[-1])
    day0 = far.index[0] - pd.Timedelta(days=1)
    normal = pd.Series({t: 100 * SS.base_rate(day0, (t - day0).days)["share"] for t in far.index})
    ax.fill_between(normal.index, normal, color=ROLE["normal"], alpha=0.13, lw=0, zorder=1)
    ax.plot(normal.index, normal, color=ROLE["normal"], ls=(0, (4, 3)), lw=1.8, zorder=2)
    for m, y in ends.items():
        main = m == "aifssubs"
        if main:
            ax.fill_between(y.index, y, color=MODEL[m], alpha=0.10, lw=0, zorder=1)
        ax.plot(y.index, y, color=house.PAPER, lw=5.4 if main else 4.2, zorder=4)
        ax.plot(y.index, y, color=MODEL[m], lw=3.2 if main else 2.2, zorder=5, solid_capstyle="round")
    ax.set(ylim=(0, 100), xlim=(far.index[0], far.index[-1]))
    ax.set_yticks(range(0, 101, 20), [f"{v}%" for v in range(0, 101, 20)])
    ax.xaxis.set_major_locator(mdates.WeekdayLocator(byweekday=far.index[0].weekday()))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%-d %b"))
    ax.tick_params(length=0, labelsize=10.5)
    ax.spines["left"].set_visible(False)
    ax.grid(axis="y")
    # the medium-range ensembles end within days of each other, mostly near zero: one label where they agree, a line for each run
    short = {m: y for m, y in ends.items() if y.index[-1] - day0 < pd.Timedelta(days=20)}
    named = [(y.index[-1], y.iloc[-1], f"{runs[m]['name']}  {y.iloc[-1]:.0f}%\n{runs[m]['init']:%-d %b %HZ}, {len(runs[m]['u'])} members", MODEL[m])
             for m, y in ends.items() if m not in short or len(short) < 2 or np.ptp([v.iloc[-1] for v in short.values()]) >= 5]  # fmt: skip
    named.append(
        (normal.index[-1], normal.iloc[-1], f"Past winters  {normal.iloc[-1]:.0f}%\nsince 1980", ROLE["normal"])
    )
    if len(short) > 1 and np.ptp([v.iloc[-1] for v in short.values()]) < 5:
        m = max(short, key=lambda k: short[k].index[-1])
        x, y = short[m].index[-1], short[m].iloc[-1]
        ax.plot([x], [y], "o", ms=7, color=MODEL[m], mec=house.PAPER, mew=1.5, zorder=9, clip_on=False)
        t = ax.annotate(chr(10).join(f"{runs[k]['name']}  {v.iloc[-1]:.0f}%, {runs[k]['init']:%-d %b %HZ}" for k, v in short.items()),
                        (x, y), xytext=(0, 10), textcoords="offset points", ha="right", fontsize=10.5, fontweight="semibold", zorder=10)  # fmt: skip
        house.halo(t, colour=house.PAPER, width=3.2)
    house.ends(ax, named)
    newest_run = max(r["init"] for r in runs.values())
    house.masthead(
        fig,
        f"SUDDEN WARMING  ·  NEWEST RUNS TO {newest_run:%-d %b}".upper(),
        "Chance of a sudden warming, by date",
        "Share of members whose zonal-mean zonal wind at 60°N, 10 hPa has turned easterly by each date. Raw counts, not calibrated.",
        MODEL["aifssubs"],
    )
    a.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, dpi=115)
    print(a.out, {m: round(float(y.iloc[-1])) for m, y in ends.items()}, "past winters", round(float(normal.iloc[-1])))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
