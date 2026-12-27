#!/usr/bin/env python3
"""The wind term of the atmosphere's angular momentum from AIFS-SUBS's zonal-mean winds, for the globe and each hemisphere.

    python momentum.py 2026-12-24 --npz aifssubs_strat_20261224.npz --out assets/aifssubs/data/aifssubs_aam.json

writes the run's mean and the 10th and 90th percentiles of its members by day, 1e25 kg m2/s, as the model has them: the
angular-momentum page (scripts/mjo/src/aam_page.py) takes the hindcast's drift off and cuts them where aam_test.py finds
no more skill. `momentum` is also what reduce.py runs on each member.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

REGIONS = ("G", "NH", "SH")
A, G0 = 6.371e6, 9.80665


def layers(lev) -> np.ndarray:
    """The thickness of each level's layer, Pa: halfway to its neighbours, the lowest down to 1013 hPa."""
    p = np.asarray(lev, dtype="float64")  # from the ground up
    return -np.diff(np.concatenate([[1013.25], (p[1:] + p[:-1]) / 2, [0.0]])) * 100.0


def momentum(u, bg, lev, lat) -> np.ndarray:
    """(..., region) from zonal means (..., level, latitude north to south) of the wind above ground and of the share of
    each circle below it."""
    phi = np.deg2rad(np.asarray(lat, dtype="float64"))
    edge = np.concatenate([[np.pi / 2], (phi[1:] + phi[:-1]) / 2, [-np.pi / 2]])
    column = (u * (1.0 - bg) * layers(lev)[:, None]).sum(-2)
    ring = 2 * np.pi * A**3 / G0 * np.cos(phi) ** 2 * -np.diff(edge) * column / 1e25
    north, south = ring[..., phi > 0].sum(-1), ring[..., phi < 0].sum(-1)
    return np.stack([north + south, north, south], -1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("date")
    ap.add_argument("--npz", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    x = np.load(a.npz)["aam"]  # member, day, region
    stats = {"mean": x.mean(0), "p10": np.percentile(x, 10, axis=0), "p90": np.percentile(x, 90, axis=0)}
    doc = {"init": f"{a.date}T00:00", "members": len(x)}
    doc |= {reg: {k: v[:, r].round(3).tolist() for k, v in stats.items()} for r, reg in enumerate(REGIONS)}
    Path(a.out).write_text(json.dumps(doc))
    print(f"angular momentum: {len(x)} members, {x.shape[1]} days")


if __name__ == "__main__":
    main()
