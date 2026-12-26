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
    """The share of members easterly on some day up to each date, in per cent."""
    later = run["valid"] > run["init"].normalize()
    hit = (np.array(run["u"], float)[:, later] < 0).cumsum(1) > 0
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
    fig, ax = plt.subplots(figsize=(12, 6.6))
    fig.subplots_adjust(left=0.08, right=0.97, top=0.8, bottom=0.13)
    ends = {}
    for m, r in runs.items():
        y = chance(r)
        ends[m] = y
        ax.plot(y.index, y, color=MODEL[m], lw=3.4 if m == "aifssubs" else 2.2, zorder=5 if m == "aifssubs" else 4,
                label=f"{r['name']}, {r['init']:%-d %b} run, {len(r['u'])} members: {y.iloc[-1]:.0f}% by {y.index[-1]:%-d %b}")  # fmt: skip
    far = max(ends.values(), key=lambda y: y.index[-1])
    day0 = far.index[0] - pd.Timedelta(days=1)
    normal = pd.Series({t: 100 * SS.base_rate(day0, (t - day0).days)["share"] for t in far.index})
    ax.plot(normal.index, normal, color=ROLE["normal"], ls=(0, (4, 3)), lw=2.2,
            label=f"Past winters since 1980: {normal.iloc[-1]:.0f}% by {normal.index[-1]:%-d %b}")  # fmt: skip
    ax.set(ylim=(0, 100), xlim=(far.index[0], far.index[-1]), ylabel="Members with a reversal by this date (%)")
    ax.xaxis.set_major_locator(mdates.WeekdayLocator(byweekday=far.index[0].weekday()))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%-d %b"))
    ax.grid(alpha=0.25)
    ax.legend(loc="upper left", frameon=False, fontsize=10.5)
    fig.text(0.08, 0.93, "Chance of a sudden warming, by date", fontsize=17, fontweight="bold", color=house.INK)
    fig.text(0.08, 0.875, "Share of each ensemble's members whose 10 hPa wind at 60°N has turned easterly on or before each date",
             fontsize=11.5, color=house.INK2)  # fmt: skip
    house.source(
        fig, "Raw member counts, not calibrated. Past winters: MERRA-2, a sudden warming begun in the same dates."
    )
    a.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, dpi=115)
    print(a.out, {m: round(float(y.iloc[-1])) for m, y in ends.items()}, "past winters", round(float(normal.iloc[-1])))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
