#!/usr/bin/env python3
"""The South Atlantic Convergence Zone outlook: the chance of a SACZ day and its ingredients, from every member.

The members' ingredients (scripts/lib/sacz.py) come reduced from the jobs that read the runs: hadley_members.py for
IFS-ENS, AIFS-ENS and GEFS (days 0-15), the AIFS-SUBS run's own reduction (days 1-46). Each file holds model, init, the
first lead day and x (member, day, ingredient). Top: each model's chance, the mean over its members, against the share of
the same dates that were SACZ days in 1991-2020. Below, a strip per model: the members' mean departure of each
ingredient, green where it favours a SACZ, drawn only where the members agree on its sign (two-sided sign test, 5 %).
Raw members: no model's drift is removed.

    python src/sacz_fc.py runs/sacz_*.npz --out ../../assets/sst/sacz.webp
"""

from __future__ import annotations

import argparse
import json
import sys
import textwrap
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "lib"))
import sacz

LABEL = {"ifs": "IFS-ENS", "aifs": "AIFS-ENS", "gefs": "GEFS", "aifssubs": "AIFS-SUBS"}
CREDIT = {
    "ifs": "ECMWF open data (CC BY 4.0)",
    "aifs": "ECMWF open data (CC BY 4.0)",
    "gefs": "NOAA GEFS",
    "aifssubs": "ECMWF AIFS-SUBS v0.1 (CC BY 4.0), run for this site from ECMWF open data",
}
ROWS = {
    "convergence": "convergence in the band",
    "westerlies": "Amazon westerlies",
    "southerlies": "southerlies to its southwest",
    "jet": "upper jet, southeast coast",
}
LIMIT = 2.0  # sd: the strips' colour range


def save(path: Path, model: str, init: pd.Timestamp, first: int, x: np.ndarray) -> bool:
    """A run's ingredients, its complete members only; False when fewer than five are."""
    whole = np.isfinite(x).all((1, 2))
    if whole.sum() < 5:
        print(f"::warning::SACZ {model}: {int(whole.sum())} complete members, not kept", flush=True)
        return False
    np.savez_compressed(path, model=model, init=f"{init:%Y-%m-%dT%H}", first=first, x=x[whole].astype("float32"))
    return True


def load(path: Path, ref: dict) -> dict:
    with np.load(path) as f:
        init, x = pd.Timestamp(str(f["init"])), f["x"].astype(float)
        days = pd.DatetimeIndex([init.normalize() + pd.Timedelta(days=int(f["first"]) + k) for k in range(x.shape[1])])
        model = str(f["model"])
    z = sacz.standardised(x, days, ref)
    return {"model": model, "init": init, "days": days, "z": z, "p": sacz.chance(z, ref["weights"])}


def agreed(z: np.ndarray) -> np.ndarray:
    """The members' mean (day, ingredient), NaN where their signs split as an even chance would (5 %)."""
    from quantmet.stats import sign_test_k

    up, n = (z > 0).sum(0), z.shape[0]
    return np.where(np.maximum(up, n - up) >= sign_test_k(n), z.mean(0), np.nan)


def draw(runs: list, ref: dict, out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import house
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt

    house.apply()
    t0, t1 = min(r["days"][0] for r in runs), max(r["days"][-1] for r in runs)
    half = pd.Timedelta(hours=12)
    fig, axes = plt.subplots(
        1 + len(runs), 1, figsize=(11.5, 4.0 + 1.75 * len(runs)), sharex=True,
        gridspec_kw={"height_ratios": [2.3] + [1.0] * len(runs), "hspace": 0.42},
    )  # fmt: skip
    top = axes[0]
    dates = pd.date_range(t0, t1)
    top.plot(
        dates, 100 * sacz.normal_chance(dates, ref), color=house.ROLE["normal"], ls="--", lw=1.8, label="1991–2020"
    )
    for r in runs:
        c = house.MODEL["aifs" if r["model"] == "aifssubs" else r["model"]]
        top.plot(r["days"], 100 * r["p"].mean(0), color=c, lw=2.8, marker="o", ms=4,
                 label=f"{LABEL[r['model']]}, {len(r['p'])} members")  # fmt: skip
    top.set_ylim(0, max(60.0, 10 * np.ceil(max(100 * r["p"].mean(0).max() for r in runs) / 10 + 0.5)))
    top.set_ylabel("chance of a SACZ day, %")
    top.legend(loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=len(runs) + 1, frameon=False, fontsize=9)
    for ax, r in zip(axes[1:], runs):
        m = agreed(r["z"]).T
        im = ax.imshow(m, aspect="auto", cmap="BrBG", vmin=-LIMIT, vmax=LIMIT, interpolation="nearest",
                       extent=(mdates.date2num(r["days"][0] - half), mdates.date2num(r["days"][-1] + half), len(m) - 0.5, -0.5))  # fmt: skip
        ax.set_yticks(range(len(m)))
        ax.set_yticklabels([ROWS[n] for n in sacz.NAMES], fontsize=9)
        ax.tick_params(length=0)
        ax.grid(False)
        for k in range(len(m) - 1):
            ax.axhline(k + 0.5, color="white", lw=1.2)
        ax.set_title(f"{LABEL[r['model']]}: ingredients", loc="left", fontsize=11, fontweight="bold")
    axes[-1].set_xlim(t0 - half, t1 + half)
    axes[-1].xaxis.set_major_locator(mdates.DayLocator(interval=2 if len(dates) <= 20 else 5))
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%-d %b"))
    init = " · ".join(sorted({f"{r['init']:%Y-%m-%d %HZ}" for r in runs}))
    H = fig.get_size_inches()[1]
    fig.subplots_adjust(left=0.215, right=0.985, top=1 - 0.95 / H, bottom=1.25 / H)
    fig.suptitle(f"South Atlantic Convergence Zone outlook · run {init}", x=0.015, ha="left", y=1 - 0.12 / H, fontsize=14, fontweight="bold")  # fmt: skip
    cax = fig.add_axes([0.40, 0.62 / H, 0.36, 0.12 / H])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal", extend="both", ticks=np.arange(-2, 3))
    cb.ax.set_title("standard deviations; green favours a SACZ", fontsize=9)
    note = "Blank: the members disagree on the sign. Sources: " + "; ".join(
        dict.fromkeys(CREDIT[r["model"]] for r in runs)
    )
    fig.text(
        0.015, 0.06 / H, textwrap.fill(note + "; normals from ERA5 (Copernicus C3S).", 170), fontsize=8, color="#6f6b64"
    )
    house.clear(fig, 130)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=130, facecolor="white", pil_kwargs={"quality": 88, "method": 6})
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("runs", nargs="+", type=Path)
    ap.add_argument("--out", type=Path, required=True, help="the figure; its numbers go beside it in data/")
    a = ap.parse_args()
    ref = sacz.reference()
    runs = [load(p, ref) for p in a.runs]
    newest = max(r["init"] for r in runs)
    runs = sorted((r for r in runs if r["init"] == newest), key=lambda r: list(LABEL).index(r["model"]))
    if not any(d.month in sacz.MONTHS for r in runs for d in r["days"]):
        print("out of season (November to March): nothing drawn")
        return 0
    draw(runs, ref, a.out)
    doc = {"init": f"{newest:%Y-%m-%dT%H}", "models": {}}
    for r in runs:
        doc["models"][r["model"]] = {
            "members": len(r["p"]),
            "valid": [f"{d:%Y-%m-%d}" for d in r["days"]],
            "chance": np.round(r["p"].mean(0), 3).tolist(),
            "normal": np.round(sacz.normal_chance(r["days"], ref), 3).tolist(),
        }
        print(f"  {LABEL[r['model']]}: " + " ".join(f"{100 * v:.0f}" for v in r["p"].mean(0)), flush=True)
    data = a.out.parent / "data" / f"{a.out.stem}.json"
    data.parent.mkdir(parents=True, exist_ok=True)
    data.write_text(json.dumps(doc, separators=(",", ":")))
    print(f"wrote {a.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
