#!/usr/bin/env python3
"""Whether the error of the AIFS-SUBS forecasts that have just verified says anything about the next one's: tested on
the hindcast.

    python trail_test.py GROUP --out OUT [--fit aifssubs_degdays_fit.npz]

GROUP is one of enso_test.MAPS. The forecast, the truth, the weeks and the drift are drift_test.py's: this one asks what
a correction that follows the last weeks adds once the hindcast's drift is off.

  left    a forecast's error by week less the shrunk drift of the other years
  recent  for a start and a week, what was left of that week in the earlier starts of the same winter whose week had
          verified in full by the start, its last day within the WINDOW days before: four weekly starts at most
  test    the forecast less sum(recent) / (number + kappa). kappa 0 is the plain mean of the last WINDOW days, a larger
          one trusts it less and an infinite one not at all; each year takes, by week and latitude, the kappa of KAPPAS
          that did best in the other years. The change of the root-mean-square error of the weekly means against the
          drift alone, in per cent, with the 95 % range from resampling years, over the starts that have an earlier one
          to go by; and the weight the mean of four recent starts is given, 4 / (4 + kappa)

The hindcast has two members and a start a week. A daily run of 51 members knows its own recent error better, but the
weather that error was measured against is the same few weeks.

OUT.json holds the test.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "gefs"), str(HERE.parent / "lib")]
import drift_test as DT
import enso_test as E
from hindcast import STARTS, YEARS

WINDOW = 28  # days: how far back the last day of an earlier forecast's week may lie
KAPPAS = (0, 1, 2, 4, 8, 16, 32, np.inf)
APART = 7  # days between two starts of a winter


def earlier():
    """{(start, year, week): [(start, year) of the earlier starts of the winter that the week can go by]}."""
    year = {y: j for j, y in enumerate(YEARS)}
    win = E.winters()
    out = {}
    for i, j, k in np.ndindex(len(STARTS), len(YEARS), len(DT.WEEKS)):
        back = [b for b in range(1, i + 1) if 0 <= APART * b - DT.WEEKS[k][1] < WINDOW]
        # a winter's first starts are in December of the year before
        held = [(i - b, year.get(win[i, j] - 1) if i - b < 2 <= i else j) for b in back]
        out[i, j, k] = [(a, y) for a, y in held if y is not None]
    return out


def recent(left, pairs):
    """(sum of what was left in the earlier starts, their number): (start, year, week, x) and (start, year, week)."""
    total, count = np.zeros_like(left), np.zeros(left.shape[:3])
    for (i, j, k), held in pairs.items():
        for a, y in held:
            total[i, j, k] += left[a, y, k]
        count[i, j, k] = len(held)
    return total, count


def follow(left, pairs, group):
    """What the recent starts take off what was left (start, year, week, x): (with kappa 0, with the kappa each year
    takes, the weight that kappa gives the mean of four starts (year, week, group), whether a start has an earlier one
    to go by (start, year, week)). group: the points that take one kappa together, a number for each x."""
    total, count = recent(left, pairs)
    has, n = count > 0, count[..., None]
    ids, index = np.unique(group, return_inverse=True)
    member = (index == np.arange(len(ids))[:, None]).astype("float64")
    cost = np.stack(
        [np.where(has[..., None], (left - total / np.maximum(n + k, 1)) ** 2, 0.0).sum(0) @ member.T for k in KAPPAS]
    )
    pick = np.argmin(cost.sum(1, keepdims=True) - cost, 0)
    kappa = np.array(KAPPAS)[pick]
    return total / np.maximum(n, 1), total / np.maximum(n + kappa[..., index], 1), 4 / (4 + kappa), has


def fields(tag, fc, ob, at, demean):
    """The test of one map field, by region. demean: the map is drawn without the global mean."""
    W = DT.weights()
    pairs = earlier()
    ways = ("drift", "plain", "fitted")
    one, two = (dict.fromkeys(ways, 0) for _ in range(2))  # the weighted sums of the error and of its square
    weight = []
    for rows in np.array_split(np.arange(len(DT.LAT)), 12):
        c = (rows[:, None] * len(DT.LON) + np.arange(len(DT.LON))).ravel()
        f, o = (x.reshape(*x.shape[:-2], -1)[..., c] for x in (fc, ob))
        err = f.astype("float64") - o[at]
        left = DT.weekly(err - DT.drifts(err)["shrunk"][1])
        plain, fitted, given, has = follow(left, pairs, np.repeat(rows, len(DT.LON)))
        weight.append(given)
        for k, e in zip(ways, (left, left - plain, left - fitted)):
            one[k] = one[k] + e @ W[:, c].T
            two[k] = two[k] + e**2 @ W[:, c].T
    total = W.sum(1)
    mse = {}
    for k in ways:
        g = one[k][..., :1] / total[0] if demean else 0
        mse[k] = np.where(
            has[..., None], (two[k] - 2 * g * one[k]) / total + g**2 if demean else two[k] / total, np.nan
        )
    weight = np.concatenate(weight, -1).mean(0)
    area = np.cos(np.deg2rad(DT.LAT))
    out = {
        "starts": has.sum((0, 1)).tolist(),
        "weight": np.round(weight, 2).tolist(),
        "weight, 20S-20N": np.round(
            weight @ (area * (np.abs(DT.LAT) <= 20)) / area[np.abs(DT.LAT) <= 20].sum(), 2
        ).tolist(),
        "weight, 20-90N": np.round(weight @ (area * (DT.LAT >= 20)) / area[DT.LAT >= 20].sum(), 2).tolist(),
    }
    print(f"  {tag}: starts with an earlier one to go by, by week: {out['starts']}")
    print(f"  {tag}: weight given to the mean of four recent starts, 20S-20N: {out['weight, 20S-20N']}")
    print(f"  {tag}: weight given to the mean of four recent starts, 20-90N: {out['weight, 20-90N']}")
    for i, r in enumerate(DT.REGIONS):
        out[r] = {k: DT.change(mse["drift"][..., i], mse[k][..., i]) for k in ways[1:]}
        out[r]["rmse"] = np.round(np.sqrt(np.nanmean(mse["drift"][..., i], (0, 1))), 3).tolist()
        DT.tell(f"{tag} {r}", {k: out[r][k] for k in ways[1:]})
    return out


def corrections(err):
    """{way: (start, year, lead, x)}: what the recent starts take off an error (start, year, lead, x), each day its
    week's, every x taking one kappa together."""
    left = DT.weekly(err - DT.drifts(err)["shrunk"][1])
    plain, fitted, given, _ = follow(left, earlier(), np.zeros(err.shape[-1], int))
    print(f"  weight given to the mean of four recent starts, by week: {np.round(given.mean((0, 2)), 2).tolist()}")
    return {"plain": E.daily(plain), "fitted": E.daily(fitted)}


def main(a):
    import gefs_daily as GD

    days, at = DT.valid()
    print(f"{a.group}: weeks {DT.WEEKS}; the last {WINDOW} days; kappa one of {KAPPAS}", flush=True)
    tags = DT.GROUPS[a.group]
    fc = DT.hindcast([f"d_{t}" for t in tags], lambda z: {t: GD.unpack(t, z[f"d_{t}"]) for t in tags})
    out = {}
    for t in tags:
        ob = DT.observed(t, days)
        print(f"{t}: ERA5 read", flush=True)
        out[t] = fields(t, fc[t], ob, at, demean=t == "zg500")
        if t == "t2m" and a.fit:
            out["gwhdd"] = DT.degree_days(fc[t], ob, at, np.load(a.fit), also=corrections)
    Path(f"{a.out}.json").write_text(json.dumps(out))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("group", choices=E.MAPS)
    p.add_argument("--fit", help="t2m: the degree-day fit, to test the degree days too")
    p.add_argument("--out", required=True, help="without its suffix")
    main(p.parse_args())
