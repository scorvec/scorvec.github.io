#!/usr/bin/env python3
"""Whether a stronger stratospheric warming is followed by a lower Arctic Oscillation in the AIFS-SUBS hindcast: the
reference of the page's scatterplot (scripts/gefs/aifs_vortex_ao.py, whose measures and windows are used here).

    python vortex_ao_test.py --patterns DIR --out vortex_ao_hindcast.json

The two members of a start share their first state, as the members of one run do, so what is correlated is the difference
between them: that leaves out what a start's year and season do to both. Over 200 pairs; the 95 % range is from resampling
the 20 years. DIR holds gefs_patterns_ref.npz (release gefs-ref-v3).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import drift_test as DT
import gefs_daily as GD
import gefs_patterns as GP
import numpy as np
import pandas as pd
from aifs_vortex_ao import AFTER, BEFORE, STRENGTH, measures

DRAWS = 5000


def anomaly(x: np.ndarray) -> np.ndarray:
    """(start, year, member, day, ...) less the other years' mean of the same start and lead."""
    others = x.sum((1, 2), keepdims=True) - x.sum(2, keepdims=True)
    return x - others / ((x.shape[1] - 1) * x.shape[2])


def oscillation(pressure: np.ndarray, patterns: Path) -> np.ndarray:
    """The AO (start, year, member, day) of sea-level pressure on the 2.5 deg grid, hPa."""
    ref = GP.Ref(patterns / GP.REF_NAME)
    out = np.empty(pressure.shape[:4])
    for i, md in enumerate(DT.STARTS):
        a = anomaly(pressure[i : i + 1])[0]
        for j, y in enumerate(DT.YEARS):
            days = pd.date_range(f"{y}-{md[:2]}-{md[2:]}", periods=DT.DAYS + 1)[1:]
            field = {"mslp": np.moveaxis(a[j], 0, 1)}
            out[i, j] = GP.indices_from(ref, field, [d.date() for d in days], quiet=True)["ao"].T
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--patterns", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()
    names = [s[0] for s in GD.SCALARS]
    got = DT.hindcast(("s", "m_mslp"), lambda z: {"s": z["s"], "p": GD.unpack("mslp", z["m_mslp"]) * GP.UNITS["mslp"]})
    s = got["s"].astype("float64")
    wind, height = s[:, :, :, names.index("u6010N")], anomaly(s[:, :, :, names.index("capZ100N")])
    S, change = measures(wind, height, oscillation(got["p"], a.patterns))
    pick = np.random.default_rng(0).integers(0, len(DT.YEARS), (DRAWS, len(DT.YEARS)))
    out = {"pairs": change[..., 0].size, "days": {"strength": STRENGTH, "before": BEFORE, "after": AFTER}}
    y = change[..., 0] - change[..., 1]
    for k, v in S.items():
        x = v[..., 0] - v[..., 1]
        xy, xx, yy = ((p * q).sum(0) for p, q in ((x, y), (x, x), (y, y)))  # by year
        low, high = np.percentile(xy[pick].sum(1) / np.sqrt(xx[pick].sum(1) * yy[pick].sum(1)), (2.5, 97.5))
        r = xy.sum() / np.sqrt(xx.sum() * yy.sum())
        out[k] = {"r": round(float(r), 2), "low": round(float(low), 2), "high": round(float(high), 2)}
        print(k, out[k], flush=True)
    a.out.write_text(json.dumps(out, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
