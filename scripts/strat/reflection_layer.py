#!/usr/bin/env python3
"""Does the cold after a high regional reflection index need the reflecting layer? The test on CMIP6.

    python reflection_layer.py --runs DIR --out layer.json      DIR: the daily series of release cmip6-coupling-v1

In ERA5 the week after the top tenth of December-March days by the index (100 hPa v*T*, Siberia minus Canada, 15-day means,
each box in its own standard deviations) was colder in North America when the wind at 60N was NOT weaker at 1 hPa than at
10 hPa. That was seen in the data first, so the same comparison is made here on models that had no part in it, with
nothing chosen again: the models' top level is 2 hPa, and the temperature is that of 30-60N, 240-290E.

For each model: the mean temperature anomaly over the next 7 days with and without the layer, their difference within
calendar months, and its 95 % range from resampling whole winters.
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

MONTHS = (12, 1, 2, 3)
KEEP = ("u2", "u10", "hf100_sib", "hf100_can", "tas_na")
DRAWS = 1000


def anomaly(t: np.ndarray, doy: np.ndarray, winter: np.ndarray) -> np.ndarray:
    """Less the smoothed normal of the calendar day and a cubic trend fitted to the winters."""
    n = pd.Series(t).groupby(doy).mean().reindex(np.arange(1, 373)).interpolate(limit_direction="both")
    n = pd.concat([n] * 3).rolling(31, center=True).mean().values[372:744]
    a = t - n[doy - 1]
    x = np.linspace(-1, 1, len(t))
    ok = winter & np.isfinite(a)
    return a - np.polyval(np.polyfit(x[ok], a[ok], 3), x)


def winters(path: Path) -> pd.DataFrame | None:
    """A run's December-March days: the index, the layer, and the temperature of the next and the past 7 days."""
    z = np.load(path)
    if any(k not in z.files or np.isfinite(z[k]).mean() < 0.9 for k in KEEP):
        return None
    f = pd.DataFrame({k: z[k].astype(float) for k in KEEP})
    y, m, d = (z[k].astype(int) for k in ("year", "month", "day"))
    w = np.isin(m, MONTHS)
    f["t"] = anomaly(f.tas_na.values, (m - 1) * 31 + d, w)
    s = f.rolling(15, min_periods=13).mean()
    s = (s - s[w].mean()) / s[w].std()
    shear = (f.u2 - f.u10).rolling(15, min_periods=13).mean()
    week = f.t.rolling(7).mean()
    o = pd.DataFrame({"index": s.hf100_sib - s.hf100_can, "layer": (shear < 0).astype(float), "after": week.shift(-7),
                      "before": week, "month": m, "winter": y + (m > 6)})[w].dropna()  # fmt: skip
    o["top"] = o["index"] >= o["index"].quantile(0.9)
    return o.assign(model=path.stem.split("_")[0], run=path.stem)


def matched(a: np.ndarray, layer: np.ndarray, month: np.ndarray) -> float:
    """With the layer minus without it, within each month, weighted by the month's days."""
    total = days = 0.0
    for q in MONTHS:
        x, y = a[(month == q) & (layer == 1)], a[(month == q) & (layer == 0)]
        if len(x) and len(y):
            total += (x.mean() - y.mean()) * (len(x) + len(y))
            days += len(x) + len(y)
    return total / days if days else np.nan


def compare(d: pd.DataFrame, rng) -> dict:
    e = d[d.top]
    e = e.assign(key=pd.factorize(e.run + " " + e.winter.astype(str))[0]).sort_values("key", kind="stable")
    a, layer, month = e.after.values, e.layer.values, e.month.values
    at = np.r_[np.flatnonzero(np.diff(e.key.values, prepend=-1)), len(e)]
    n = len(at) - 1
    draws = []
    for _ in range(DRAWS):
        i = np.concatenate([np.arange(at[q], at[q + 1]) for q in rng.integers(0, n, n)])
        draws.append(matched(a[i], layer[i], month[i]))
    lo, hi = np.nanpercentile(draws, [2.5, 97.5])
    return {
        "runs": int(d.run.nunique()), "winters": int(d.groupby("run").winter.nunique().sum()), "winters_top": n,
        "layer_share": [round(float(x), 3) for x in (d.layer.mean(), e.layer.mean())],
        "r_next_week": round(float(np.corrcoef(d["index"], d.after)[0, 1]), 3),
        "after_with": round(float(a[layer == 1].mean()), 2), "after_without": round(float(a[layer == 0].mean()), 2),
        "before_with": round(float(e.before[e.layer == 1].mean()), 2),
        "before_without": round(float(e.before[e.layer == 0].mean()), 2),
        "difference": round(matched(a, layer, month), 2), "ci95": [round(float(lo), 2), round(float(hi), 2)],
    }  # fmt: skip


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    with ProcessPoolExecutor() as pool:
        runs = [r for r in pool.map(winters, sorted(a.runs.glob("*.npz"))) if r is not None]
    if not runs:
        raise SystemExit("no run has the regional heat flux and the wind at 2 hPa")
    d = pd.concat(runs, ignore_index=True)
    rng = np.random.default_rng(4)
    doc = {k: compare(g, rng) for k, g in [*d.groupby("model"), ("all", d)]}
    for k, v in doc.items():
        print(k, json.dumps(v))
    a.out.write_text(json.dumps(doc, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
