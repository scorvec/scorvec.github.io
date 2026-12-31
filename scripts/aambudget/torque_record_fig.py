"""The mean mountain torque of the IFS, AIFS, GDPS and GFS by latitude, each less ERA5's on the same days, and how that has
grown since the first day, from torque_record.py's record (aam.html#drag, "Models against ERA5"). Most of the first day's
difference is the terrain, for finer mountains have more torque than ERA5's; the GFS has also lost some by then.

Only runs that every model has and whose days ERA5 has reached are used, so all the means are of the same days. The errors
of neighbouring runs are alike: the test is a t-test on the means of BLOCK runs in a row, and a line is drawn full where the
difference is significant once the false discoveries over all latitudes and models are held to 5%.

    python torque_record_fig.py --record record.npz --charts assets/sst/charts/drag --json assets/sst/data/drag_record.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from torque_record import BELTS, MODELS, load

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "lib")]
import house

NAMES = {"ifs": "IFS", "aifs": "AIFS", "gdps": "GDPS", "gfs": "GFS"}
COLOUR = {m: house.MODEL[m] for m in MODELS}
HALVES = {"1-5": range(1, 6), "6-10": range(6, 11)}  # forecast days
BLOCK = 7  # runs
LEAST = 4  # blocks before anything is tested
NEWEST = 90  # runs in the mean


def paired(forecasts: dict, era5: dict, days: range) -> tuple[list, np.ndarray, np.ndarray, np.ndarray]:
    """(runs, (run, model, belt), (run, belt), (run, model, belt)) of the runs that can be compared: the means over the
    forecast days, ERA5's over the same days, and what the models were off by on the first day."""
    names, model, truth, start = [], [], [], []
    for run in sorted(forecasts):
        valid = [f"{pd.Timestamp(run) + pd.Timedelta(days=d - 1):%Y%m%d}" for d in days]
        x = forecasts[run][:, [d - 1 for d in days]]
        if np.isfinite(forecasts[run]).all() and all(v in era5 for v in (run, *valid)):
            names.append(run)
            model.append(x.mean(1))
            truth.append(np.mean([era5[v] for v in valid], axis=0))
            start.append(forecasts[run][:, 0] - era5[run])
    return names[-NEWEST:], *(np.array(x[-NEWEST:]) for x in (model, truth, start))


def tested(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The mean over the first axis, half its 95% interval and its p-value, from the means of whole blocks of runs. Where
    every run has the same value (no land, no torque) nothing is significant."""
    n = len(x) // BLOCK
    blocks = x[len(x) - n * BLOCK :].reshape(n, BLOCK, *x.shape[1:]).mean(1)
    error = blocks.std(0, ddof=1) / np.sqrt(n)
    mean = x.mean(0)
    size = np.divide(np.abs(mean), error, out=np.zeros_like(mean), where=error > 1e-9)
    return mean, stats.t.ppf(0.975, n - 1) * error, 2 * stats.t.sf(size, n - 1)


def chart(names: list, model: np.ndarray, truth: np.ndarray, start: np.ndarray, half: str, out: Path) -> dict:
    fig, axes = plt.subplots(3, 1, figsize=(13, 12.4), sharex=True)
    fig.subplots_adjust(left=0.08, right=0.98, top=0.895, bottom=0.05, hspace=0.3)
    width = abs(BELTS[1] - BELTS[0])
    axes[0].plot(BELTS, truth.mean(0) / width, color=house.ROLE["observed"], lw=3.2, label="ERA5", zorder=2)
    for i, m in enumerate(MODELS):
        axes[0].plot(BELTS, model[:, i].mean(0) / width, color=COLOUR[m], lw=2, label=NAMES[m], zorder=3)
    axes[0].set_title("Mean mountain torque", loc="left", fontsize=12.5)
    page = {"runs": len(names), "first": names[0], "last": names[-1], "belts": BELTS.tolist()}
    off = model - truth[:, None]
    for ax, key, title, x in (
        (axes[1], "less", "Less ERA5", off),
        (axes[2], "growth", "The same, less day 1’s", off - start),
    ):
        mean, _, p = tested(x)
        sure = stats.false_discovery_control(p) < 0.05
        whole, margin, _ = tested(x.sum(-1))
        for i, m in enumerate(MODELS):
            y = mean[i] / width
            ax.plot(BELTS, y, color=COLOUR[m], lw=1.1, ls=(0, (2, 2)), zorder=2)
            ax.plot(BELTS, np.where(sure[i], y, np.nan), color=COLOUR[m], lw=3.2, marker="o", ms=3.4, zorder=3,
                    label=f"{NAMES[m]}: globe {whole[i]:+.1f} ± {margin[i]:.1f}".replace("-", "−"))  # fmt: skip
        ax.set_title(title, loc="left", fontsize=12.5)
        page[key] = {
            m: {
                "globe": [round(float(whole[i]), 1), round(float(margin[i]), 1)],
                "belts": mean[i].round(3).tolist(),
                "significant": sure[i].astype(int).tolist(),
            }
            for i, m in enumerate(MODELS)
        }
    for ax in axes:
        ax.axhline(0, color=house.ROLE["zero"], lw=1.4, zorder=1)
        ax.grid(color=house.GRID, lw=0.8)
        ax.set_xlim(-85, 85)
        ax.set_ylabel("Hadley per degree")
        ax.yaxis.set_major_formatter(lambda v, _: f"{v:g}".replace("-", "−"))
        ax.legend(ncol=5, loc="lower right", bbox_to_anchor=(1.0, 1.0), frameon=False, fontsize=10, borderaxespad=0.1,
                  handlelength=1.5, columnspacing=1.2)  # fmt: skip
    fig.align_ylabels(axes)
    ticks = [-75, -60, -45, -30, -15, 0, 15, 30, 45, 60, 75]
    axes[-1].set_xticks(ticks, [f"{abs(t)}°{'S' if t < 0 else 'N'}" if t else "EQ" for t in ticks])
    first, last = (pd.Timestamp(k) for k in (names[0], names[-1]))
    fig.suptitle(f"Mountain torque against ERA5, days {half.replace('-', '–')}", x=0.08, ha="left", fontsize=14.5,
                 fontweight="semibold")  # fmt: skip
    fig.text(0.08, 0.938, f"{len(names)} runs, {first:%-d %b} to {last:%-d %b %Y} · absolute values, not anomalies · "
             "heavy line: significant", fontsize=10, color=house.MUTED)  # fmt: skip
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=130, pil_kwargs={"quality": 88, "method": 6})
    plt.close(fig)
    return page


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--record", required=True)
    ap.add_argument("--charts", type=Path, required=True)
    ap.add_argument("--json", type=Path, required=True)
    a = ap.parse_args()
    house.apply()
    forecasts, era5 = load(Path(a.record))
    page = {"made": f"{pd.Timestamp.now('UTC'):%Y-%m-%d %H:%M} UTC", "halves": {}}
    for half, days in HALVES.items():
        names, *compared = paired(forecasts, era5, days)
        if len(names) >= LEAST * BLOCK:
            page["halves"][half] = chart(names, *compared, half, a.charts / f"record_{half}.webp")
        print(f"days {half}: {len(names)} runs compared", flush=True)
    a.json.write_text(json.dumps(page))


if __name__ == "__main__":
    main()
