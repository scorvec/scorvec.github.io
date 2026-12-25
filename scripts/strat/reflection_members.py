#!/usr/bin/env python3
"""What the AIFS-SUBS members with the strongest wave reflection do over North America that the weakest do not, for
reflection.html.

    python reflection_members.py --date 20261225 --npz aifssubs_strat_20261225.npz --z500 aifssubs_z500_20261225.npz
                                 --low aifssubs_low_20261225.npz --out-dir assets/aifssubs

The members are ranked by their reflection index (reflection_ext.members) averaged over days 8-28, the days its test
passed; the weekly means of the third with the highest less those of the third with the lowest, weeks 2 to 5, 500 hPa height and 2 m
temperature. The model's drift is the same in both and drops out. A Welch test at each cell, false-discovery rate at 10 % over
each field's four maps. -> aifssubs_reflection_members.webp and data/aifssubs_reflection_members.json, whose "show" is
true when some of the maps pass: the page leaves the view out otherwise.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pyproj  # noqa: F401  before eccodes loads its own libproj

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "lib")]
import reflection as RI
import reflection_ext as RE

RANKED = (8, 28)
WEEKS = (2, 3, 4, 5)
SECTOR = (20.0, 80.0, 150.0, 310.0)  # south, north, west, east
SHOWN = 0.05  # the least share of a field's cells that has to pass for the view to be shown


def weekly(x: np.ndarray) -> np.ndarray:
    """(member, day 1.., lat, lon) -> (member, WEEKS, lat, lon)."""
    return np.stack([x[:, 7 * (w - 1) : 7 * w].astype("float32").mean(1) for w in WEEKS], 1)


def fields(z500: Path, low: Path) -> tuple[np.ndarray, np.ndarray, dict]:
    """(lat, lon, {field: the members' weekly means}) over SECTOR on the 2.5 degree grid."""
    lat, lon = np.arange(90.0, 19.9, -2.5), np.arange(0.0, 360.0, 2.5)
    rows, cols = (lat >= SECTOR[0]) & (lat <= SECTOR[1]), (lon >= SECTOR[2]) & (lon <= SECTOR[3])
    cut = lambda x: x[:, :, : len(lat)][:, :, rows][:, :, :, cols]  # noqa: E731
    with np.load(z500) as f:
        z = weekly(cut(f["q"])) / float(f["scale"])
    with np.load(low) as f:
        t = weekly(cut(f["qt2m"])) / 10.0
    return lat[rows][::-1], lon[cols], {"z500": z[:, :, ::-1], "t2m": t[:, :, ::-1]}


def compare(x: np.ndarray, high: np.ndarray, less: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    from quantmet.stats import benjamini_hochberg
    from scipy.stats import ttest_ind

    p = ttest_ind(x[high], x[less], equal_var=False).pvalue
    return x[high].mean(0) - x[less].mean(0), benjamini_hochberg(p.ravel(), 0.10).reshape(p.shape)


def main() -> int:
    import reflection_index as RX

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--date", required=True)
    for k in ("npz", "z500", "low", "out-dir"):
        ap.add_argument(f"--{k}", type=Path, required=True)
    a = ap.parse_args()
    init = pd.Timestamp(a.date)
    if not RE.in_season("aifssubs", init):
        print(f"{init:%Y-%m-%d} is outside the start dates tested: nothing drawn")
        return 0
    era5 = RI.era5_boxes()
    skill = json.loads(RE.skill_file("aifssubs").read_text())
    z, _ = RE.members(a.npz, init, RX.analysis(era5), RI.norm(era5), skill)
    ri = RI.index(z)[:, RI.BEFORE + RANKED[0] - 1 : RI.BEFORE + RANKED[1]].mean(1)
    order, third = np.argsort(ri), len(ri) // 3
    less, high = order[:third], order[-third:]
    lat, lon, x = fields(a.z500, a.low)
    got = {k: compare(v, high, less) for k, v in x.items()}
    share = {k: round(float(sig.mean()), 3) for k, (_, sig) in got.items()}
    doc = {"init": f"{init:%Y-%m-%d}", "members": len(ri), "third": third, "significant": share,
           "index": [round(float(ri[g].mean()), 2) for g in (less, high)], "show": max(share.values()) >= SHOWN}  # fmt: skip
    print(json.dumps(doc))
    figure(doc, init, lat, lon, got, a.out_dir / "aifssubs_reflection_members.webp")
    (a.out_dir / "data").mkdir(parents=True, exist_ok=True)
    (a.out_dir / "data" / "aifssubs_reflection_members.json").write_text(json.dumps(doc) + "\n")
    return 0


def figure(doc: dict, init: pd.Timestamp, lat, lon, got: dict, out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import house
    import matplotlib.pyplot as plt
    import reflection_past as RP

    house.apply()
    fig = plt.figure(figsize=(16.0, 8.9), dpi=112)
    for r, (k, (diff, sig)) in enumerate(got.items()):
        name, levels, unit, cmap = RP.FIELDS[k]
        levels = 2 * levels
        top = 0.845 - 0.415 * r
        gs = fig.add_gridspec(1, 4, left=0.02, right=0.92, top=top, bottom=top - 0.33, wspace=0.03)
        for n, w in enumerate(WEEKS):
            ax, fill = RP.sector(fig, gs[n], lat, lon, diff[n], sig[n], levels, cmap)
            d0, d1 = (init + pd.Timedelta(days=q) for q in (7 * w - 6, 7 * w))
            ax.set_title(f"{d0:%-d %b} – {d1:%-d %b}", loc="left", fontsize=11.5, fontweight="bold")
        bar = fig.colorbar(fill, cax=fig.add_axes([0.932, top - 0.31, 0.011, 0.29]))
        bar.set_label(f"{name} ({unit})")
    fig.text(0.02, 0.97, f"Strongest minus weakest reflection: AIFS-SUBS, {init:%-d %b %Y}", fontsize=17, fontweight="bold", va="top")  # fmt: skip
    fig.text(0.02, 0.925, f"The {doc['third']} members with the highest reflection index over {init + pd.Timedelta(days=RANKED[0]):%-d %b} – "
             f"{init + pd.Timedelta(days=RANKED[1]):%-d %b} less the {doc['third']} with the lowest; dots where significant.",
             fontsize=12, color=house.INK2, va="top")  # fmt: skip
    RP.save(fig, out)


if __name__ == "__main__":
    raise SystemExit(main())
