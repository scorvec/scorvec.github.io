#!/usr/bin/env python3
"""How the recent stratosphere forecasts verified: each model's past runs against what happened.

From the run records (run_record.py) and analyses the site already publishes; nothing is downloaded:
  u10   zonal-mean u at 60N, 10 hPa (the vortex record, raw model output) against GEOS FP's daily-mean analysis
        (upperstrat_tail.json)
  flux  100 hPa [v'T'], 45-75N, all waves (the heat-flux record, each model's error removed as on its figure) against
        the analysed daily means on the heat-flux figure (heatflux100.json "observed": the AIFS-ENS analyses, their
        mean error against ERA5 removed)
  ao    the Arctic Oscillation (the telecon record) against the IFS control's analysis, step 0 of its runs
For each model, the 00Z runs from 3, 6, 9, 12 and 15 days before its newest are drawn over the analysis, a row on one
scale. Descriptive: single runs are not a sample to rank the models on.

    python strat_verify.py      # -> assets/sst/runs/verify_strat.webp (strat-combine.yml)
"""

from __future__ import annotations
import sys

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import run_record as RR

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))

MODELS = ("aifs", "ifs", "hres", "gefs", "geps")
BACK = (15, 12, 9, 6, 3)  # days before the newest run
OUT = RR.FIGS / "verify_strat.webp"
ROWS = (
    ("vortex", "u10", "Zonal-mean zonal wind\n60°N, 10 hPa", "m s⁻¹"),
    ("heatflux", "tot", "100 hPa eddy heat flux\n45–75°N", "K m s⁻¹"),
    ("telecon", "ao", "Arctic Oscillation", "sd"),
)


def truth(product: str) -> pd.Series:
    """The analysis each row is verified against, by valid time (empty when none is published)."""
    if product == "vortex":
        d = json.loads((RR.DATA / "upperstrat_tail.json").read_text())
        j = d["levels"].index(10.0)
        s = pd.Series({pd.Timestamp(day): v["nh"]["u60"][j] for day, v in d["days"].items()}, dtype=float)
    elif product == "heatflux":
        ob = json.loads((RR.DATA / "heatflux100.json").read_text())["hemispheres"]["nh"]["observed"]
        s = pd.Series(ob["tot"], index=pd.DatetimeIndex(ob["dates"]), dtype=float)
    else:  # the IFS control's analysis: step 0 of each of its runs
        s = pd.Series({pd.Timestamp(r["valid"][0]): r["ao"]["mean"][0] for r in RR.runs(product, "hres")}, dtype=float)
    s.index = pd.DatetimeIndex(s.index)
    return s.dropna().sort_index()


def daily(t: pd.Series) -> pd.Series:
    """The analysis as daily means (the forecasts are matched by valid date)."""
    return t.groupby(t.index.normalize()).mean()


def chosen(rs: list) -> list:
    """(index in BACK, start, run) of the 00Z runs BACK days before the newest one, oldest first (those recorded)."""
    if not rs:
        return []
    by = {pd.Timestamp(r["init"]): r for r in rs}
    t1 = max(by).normalize()
    return [(i, t, by[t]) for i, k in enumerate(BACK) if (t := t1 - pd.Timedelta(days=k)) in by]


def render(out: Path = OUT) -> Path | None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    import house

    house.apply()

    truths = {p: daily(truth(p)) for p, *_ in ROWS}
    cols = [m for m in MODELS if any(RR.runs(p, m) for p, *_ in ROWS)]
    if not cols or all(t.empty for t in truths.values()):
        return None
    shades = plt.cm.viridis(np.linspace(0.85, 0.1, len(BACK)))  # oldest light, newest dark
    fig, axes = plt.subplots(len(ROWS), len(cols), figsize=(2.3 * len(cols) + 1.0, 2.25 * len(ROWS) + 1.5),
                             sharex=True, sharey="row", squeeze=False)  # fmt: skip
    t0 = None
    for i, (product, key, name, unit) in enumerate(ROWS):
        tr = truths[product]
        for j, m in enumerate(cols):
            ax = axes[i, j]
            runs = chosen(RR.runs(product, m))
            for k, init, r in runs:
                f = RR.series(r, key)
                ax.plot(f.index.normalize(), f.values, color=shades[k], lw=1.7)
                t0 = init if t0 is None else min(t0, init)
            if not tr.empty:
                ax.plot(tr.index, tr.values, color="#111", lw=2.6, zorder=6)
            if key != "tot":
                ax.axhline(0, color="#8a8680", lw=0.9, zorder=2)
            if i == 0:
                ax.set_title(RR.MODEL_LABEL[m], fontsize=12, fontweight="bold")
            if j == 0:
                ax.set_ylabel(f"{name}\n{unit}", fontsize=10)
            ax.grid(alpha=0.22)
            ax.tick_params(labelsize=9.5)
            ax.xaxis.set_major_locator(mdates.AutoDateLocator(minticks=2, maxticks=4))
            ax.xaxis.set_major_formatter(mdates.DateFormatter("%-d %b"))
            if not runs:
                house.halo(  # (the analysis line runs behind it)
                    ax.text(0.5, 0.92, "no runs on record", transform=ax.transAxes, ha="center", va="top",
                            fontsize=10, color="#6f6b64", zorder=8)
                )  # fmt: skip
    if t0 is not None:
        axes[0, 0].set_xlim(left=t0)
    fig.suptitle("How the recent runs verified", fontsize=17, fontweight="bold", x=0.02, ha="left", y=0.995)
    keys = [Line2D([], [], color=shades[k], lw=2.4, label=f"{d} days") for k, d in enumerate(BACK)]
    keys.append(Line2D([], [], color="#111", lw=3, label="what happened"))
    fig.legend(handles=keys, title="00Z run started before the newest:", loc="upper left", bbox_to_anchor=(0.02, 0.945),
               ncols=len(keys) + 1, fontsize=10.5, title_fontsize=10.5, frameon=False, handlelength=1.6,
               columnspacing=1.4, alignment="left")  # fmt: skip
    fig.subplots_adjust(left=0.085, right=0.995, top=0.82, bottom=0.06, hspace=0.16, wspace=0.07)
    fig.canvas.draw()
    for ax in axes[-1]:  # a date at a panel's right edge would run into the next panel's first
        for tick, label in zip(ax.get_xticks(), ax.get_xticklabels(), strict=True):
            label.set_visible(ax.transLimits.transform((tick, 0))[0] < 0.88)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=140, facecolor="white", pil_kwargs={"quality": 86, "method": 6})
    plt.close(fig)
    print(f"wrote {out}", flush=True)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, default=OUT)
    render(ap.parse_args().out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
