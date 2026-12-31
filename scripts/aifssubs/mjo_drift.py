#!/usr/bin/env python3
"""The drift of the MJO index in the AIFS-SUBS hindcast, and the model's skill for the index.

    python mjo_drift.py --series aifssubs_hcseries.npz --ref DIR --out aifssubs_rmm_drift.npz

  forecast   the RMM of each hindcast member (mjo_degdays.py's bands, the arithmetic of scripts/gefs/gefs_mjo.py), set in
             the frame of the live chart (scripts/gefs/aifs_mjo.py): the ensemble's first day tied to the observed one
  observed   the RMM of ERA5 (scripts/mjo/data/reference/rmm_era5.nc)
  drift      the mean over the years of forecast less observed, by start date and lead day. Twenty years of two members
             leave noise in it that a plain subtraction would add to the forecast, so it is a straight line in the start
             date, averaged over SMOOTH lead days, each value scaled by the share of its square that sampling does not
             explain
  test       every year forecast with the drift of the other nineteen: the change of the error by week, and the last day
             the bivariate correlation of the two-member mean holds CLEAR, both with 95 % ranges from resampling years.
             The skill is also given for HELD_OUT alone, the years the model was not trained on

The file holds drift (start, lead day, RMM1/RMM2), starts, and the numbers the chart quotes.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OBSERVED = HERE.parent / "mjo" / "data" / "reference" / "rmm_era5.nc"
SMOOTH = 11
CLEAR = 0.5
HELD_OUT = range(2007, 2012)
WEEKS = [(1, 7), (8, 14), (15, 21), (22, 28), (29, 46)]
DRAWS = 2000


def smooth(x):
    """A running mean over the lead days, the second-last axis, narrower at the ends."""
    h = SMOOTH // 2
    n = x.shape[-2]
    return np.stack([x[..., max(0, k - h) : k + h + 1, :].mean(-2) for k in range(n)], -2)


def line(m):
    """(start, ...) -> its straight line in the start date."""
    t = np.arange(len(m)) - (len(m) - 1) / 2
    return m.mean(0) + np.multiply.outer(t, np.tensordot(t, m, 1) / (t**2).sum())


def drift(err):
    """(start, year, lead, 2) forecast less observed -> (start, lead, 2)."""
    each = np.stack([smooth(line(err[:, y])) for y in range(err.shape[1])], 1)
    mean = each.mean(1)
    noise = each.var(1, ddof=1) / each.shape[1]
    return mean * np.clip(1 - noise / np.maximum(mean**2, 1e-12), 0, 1)


def index(z, ref_dir):
    """(starts, years, the two members' mean RMM, ERA5's), both (start, year, lead, 2)."""
    import gefs_mjo as M
    import xarray as xr

    ref = M.load_ref([ref_dir])
    with xr.open_dataset(OBSERVED) as d:
        obs = pd.DataFrame({"a": d.rmm1.values, "b": d.rmm2.values}, index=pd.DatetimeIndex(d.time.values))
    starts, years = list(dict.fromkeys(z["start"])), sorted(set(z["year"]))
    n = z["band"].shape[3]
    if len(z["start"]) != len(starts) * len(years):
        sys.exit(f"{len(z['start'])} hindcasts for {len(starts)} start dates of {len(years)} years: some are missing")

    def clim(days):
        return np.stack([M.obs_clim(ref, M.dkey(d.date())) for d in days], 1)  # (field, day, 144)

    fc, ob = (np.empty((len(starts), len(years), n, 2)) for _ in range(2))
    for k, (md, y) in enumerate(zip(z["start"], z["year"])):
        init = pd.Timestamp(f"{y}-{md[:2]}-{md[2:]}")
        days = pd.date_range(init, periods=n)  # lead day 1 is matched with the day of the start, as on the chart
        before = clim(pd.date_range(end=init - pd.Timedelta(days=1), periods=120)).mean(1)
        a = z["band"][k].mean(0) - clim(days) - (z["prior"][k] - before)[:, None]
        r = np.stack(M.channels_rmm(np.moveaxis(a / ref["std"][:, None, None], 1, 0), ref), -1)
        i, j = starts.index(md), years.index(y)
        ob[i, j] = obs.reindex(days).to_numpy()
        fc[i, j] = r - r[0] + ob[i, j, 0]
    if not np.isfinite(ob).all():
        sys.exit("the observed index does not cover every hindcast")
    return starts, np.array(years), fc, ob


def last_day(f, o):
    """The last day before the correlation, averaged over three days, falls under CLEAR."""
    c = (f * o).sum(-1).sum((0, 1)) / np.sqrt((f**2).sum(-1).sum((0, 1)) * (o**2).sum(-1).sum((0, 1)))
    c = np.convolve(np.pad(c, 1, "edge"), np.ones(3) / 3, "valid")
    under = np.flatnonzero(c < CLEAR)
    return int(under[0]) if len(under) else len(c)


def ranged(f, n, rng):
    """[f of all n years, and the 95 % range over resampled years]."""
    return [f(np.arange(n)), *np.percentile([f(rng.integers(0, n, n)) for _ in range(DRAWS)], [2.5, 97.5])]


def main(a):
    sys.path[:0] = [str(HERE.parent / "gefs"), str(HERE.parent / "lib")]
    starts, years, fc, ob = index(np.load(a.series), a.ref)
    ny = len(years)
    err = fc - ob
    fixed = np.stack([fc[:, y] - drift(np.delete(err, y, 1)) for y in range(ny)], 1)
    before, after = ((err**2).sum(-1), ((fixed - ob) ** 2).sum(-1))
    rng = np.random.default_rng(0)

    def change(p, q):
        def f(y):
            return 100 * ((after[:, y, p - 1 : q].mean() / before[:, y, p - 1 : q].mean()) ** 0.5 - 1)

        return ranged(f, ny, rng)

    held = np.flatnonzero(np.isin(years, HELD_OUT))
    out = {
        "weeks": np.array(WEEKS),
        "error_change": np.array([change(*w) for w in WEEKS]),
        "day_raw": np.array(ranged(lambda y: last_day(fc[:, y], ob[:, y]), ny, rng)),
        "day": np.array(ranged(lambda y: last_day(fixed[:, y], ob[:, y]), ny, rng)),
        "day_held_out": np.array(ranged(lambda y: last_day(fixed[:, held[y]], ob[:, held[y]]), len(held), rng)),
    }
    d = drift(err)
    np.savez_compressed(a.out, starts=np.array(starts), drift=d.astype("float32"), **out)
    for k, v in out.items():
        print(k, np.round(v, 1).tolist())
    for s, x in zip(starts, d):
        print(s, "drift of RMM1, RMM2 at days 10, 20, 30, 40:", np.round(x[[9, 19, 29, 39]], 2).tolist())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--series", required=True, help="the hindcast's bands (mjo_degdays.py)")
    p.add_argument("--ref", required=True, help="the directory of gefs_mjo_ref.npz (release gefs-ref-v1)")
    p.add_argument("--out", required=True)
    main(p.parse_args())
