#!/usr/bin/env python3
"""Whether the part of an AIFS-SUBS forecast's error that goes with El Niño can be taken off: tested on years left out.

    python enso_test.py GROUP --nino nino_history.json --out OUT [--fit aifssubs_degdays_fit.npz]

GROUP is one of MAPS, drift_test.py's groups of map fields. The forecast, the truth, the weeks and the drift are that
script's: this one asks what is left to gain once the drift is off.

  index   Niño-3.4 less its 1991-2020 normal, the mean of the three months before the month of the start: what is
          known on the day a forecast is made
  slope   the error's regression on the index by week and grid point, one slope for all the start dates (each start
          about its own mean): the model's response to El Niño less ERA5's. Its sampling variance is a jackknife over
          the winters, and the slope is shrunk by the share of its square that sampling explains
  test    every year forecast with the drift and the slope of the others, the other starts of its two winters left
          out of the slope as well: the change of the root-mean-square error of the weekly means against the drift
          alone, in per cent, with the 95 % range from resampling years; over every year, and over the starts with the
          index ACTIVE or more from zero
  maps    ERA5's own slope, the model's less ERA5's, that shrunk, and its p-value (two-sided t; degrees of freedom:
          one less than the number of winters that carry the slope), by week; by region, the share of the area where
          it passes a false-discovery rate of FDR, and the model's slope as a multiple of ERA5's (the model's map
          projected on ERA5's, with the sampling noise of ERA5's slope taken out of its square; not given where less
          than SIGNAL of ERA5's slope is anything but noise)

OUT.json holds the test and OUT.npz the maps (week, latitude, longitude).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "gefs"), str(HERE.parent / "lib")]
import drift_test as DT
from hindcast import STARTS, YEARS

ACTIVE = 1.0  # K: an index this far from zero counts as an El Niño or La Niña start
SIGNAL = 0.25  # the least share of ERA5's slope that is not noise for the model's to be given as a multiple of it
FDR = 0.1
MAPS = [g for g, tags in DT.GROUPS.items() if tags and g != "telecon"]


def index(path):
    """(start, year): Niño-3.4 less its normal, the mean of the three months before the month of the start."""
    z = json.loads(Path(path).read_text())
    months = pd.PeriodIndex(z["months"], freq="M")
    three = pd.Series(z["series"]["nino34"]["anom"], index=months, dtype="float64").rolling(3).mean()
    n = np.array([[three[pd.Period(f"{y}-{md[:2]}", "M") - 1] for y in YEARS] for md in STARTS])
    if not np.isfinite(n).all():
        raise SystemExit(f"{path}: Niño-3.4 is missing for some of the hindcast's starts")
    return n


def winters():
    """(start, year): the winter each start belongs to, named by its January."""
    return np.array([[y + (md[:2] == "12") for y in YEARS] for md in STARTS])


def fit(e, n, use):
    """The regression of e (start, year, week, x) on n (start, year) over the pairs in use, each start about its own
    mean: (slope (week, x), each start's mean index, each pair's weight in the slope)."""
    m = use.astype("float64")
    mean = (n * m).sum(1, keepdims=True) / m.sum(1, keepdims=True)
    dn = (n - mean) * m
    return np.einsum("sy,sywx->wx", dn, e) / (dn**2).sum(), mean[:, 0], dn**2


def slope(e, n, use):
    """(slope, its sampling variance, each start's mean index, the degrees of freedom of slope / sqrt(variance)).
    The variance is a jackknife that leaves out one winter at a time, so a winter's starts count as one sample; the
    degrees of freedom are one less than the number of winters that carry the slope, (sum of their weights) squared
    over the sum of the squares, since a few strong events hold most of it."""
    b, mean, weight = fit(e, n, use)
    win = winters()
    groups = np.unique(win[use])
    each = np.stack([fit(e, n, use & (win != g))[0] for g in groups])
    var = ((each - each.mean(0)) ** 2).sum(0) * (len(groups) - 1) / len(groups)
    held = np.array([weight[win == g].sum() for g in groups])
    return b, var, mean, held.sum() ** 2 / (held**2).sum() - 1


def shrunk(b, var):
    return b * np.clip(1 - var / np.maximum(b**2, 1e-30), 0, 1)


def term(e, n):
    """(start, year, week, x): the part of each year's error that the index explains, from the slope of the others."""
    win = winters()
    out = np.empty_like(e)
    for j in range(len(YEARS)):
        b, var, mean, _ = slope(e, n, ~np.isin(win, win[:, j]))
        out[:, j] = shrunk(b, var) * (n[:, j] - mean)[:, None, None]
    return out


def daily(x):
    """(start, year, week, ...) -> (start, year, lead day, ...): each day takes its week's value."""
    return np.concatenate([np.repeat(x[:, :, k : k + 1], b - a + 1, 2) for k, (a, b) in enumerate(DT.WEEKS)], 2)


def passing(p):
    """Benjamini-Hochberg: which of the p-values pass a false-discovery rate of FDR."""
    flat = np.sort(p.ravel())
    k = np.nonzero(flat <= FDR * np.arange(1, flat.size + 1) / flat.size)[0]
    return p <= (flat[k[-1]] if k.size else -1.0)


def fields(tag, fc, ob, at, n, demean):
    """The test of one map field, by region, and its maps. demean: the map is drawn without the global mean."""
    from scipy import stats

    w = np.broadcast_to(np.cos(np.deg2rad(DT.LAT))[:, None], (len(DT.LAT), len(DT.LON))).reshape(-1)
    lat, lon = (x.reshape(-1) for x in np.meshgrid(DT.LAT, DT.LON, indexing="ij"))
    inside = np.array(
        [(lat >= s) & (lat <= t) & (((lon >= a) & (lon <= b)) | (lon + 360 <= b)) for s, t, a, b in DT.REGIONS.values()]
    )
    W = inside * w
    ways = ("drift", "enso")
    one, two = (dict.fromkeys(ways, 0) for _ in range(2))  # the weighted sums of the error and of its square
    keep = {k: [] for k in ("observed", "noise", "error", "variance")}
    every = np.ones(n.shape, bool)
    for c in np.array_split(np.arange(w.size), 12):
        f, o = (x.reshape(*x.shape[:-2], -1)[..., c] for x in (fc, ob))
        truth = o[at].astype("float64")
        err = f.astype("float64") - truth
        raw = DT.weekly(err)
        e = {"drift": DT.weekly(err - DT.drifts(err)["shrunk"][1])}
        e["enso"] = e["drift"] - term(raw, n)
        for k in ways:
            one[k] = one[k] + e[k] @ W[:, c].T
            two[k] = two[k] + e[k] ** 2 @ W[:, c].T
        b, var, _, dof = slope(raw, n, every)
        keep["error"].append(b)
        keep["variance"].append(var)
        seen, noise = slope(DT.weekly(truth), n, every)[:2]
        keep["observed"].append(seen)
        keep["noise"].append(noise)
    total = W.sum(1)
    mse = {}
    for k in ways:
        g = one[k][..., :1] / total[0] if demean else 0
        mse[k] = (two[k] - 2 * g * one[k]) / total + g**2 if demean else two[k] / total
    b, var, seen, noise = (np.concatenate(keep[k], -1) for k in ("error", "variance", "observed", "noise"))
    p = 2 * stats.t.sf(np.abs(b) / np.sqrt(np.maximum(var, 1e-30)), dof)
    sig = np.stack([passing(x) for x in p])
    model = seen + b
    active = np.abs(n) >= ACTIVE
    years = active.any(0)
    out = {}
    for i, r in enumerate(DT.REGIONS):
        signal = 1 - noise @ W[i] / (seen**2 @ W[i])
        ratio = (model * seen) @ W[i] / ((seen**2 - noise) @ W[i])
        out[r] = {
            "enso": DT.change(mse["drift"][..., i], mse["enso"][..., i]),
            "enso, active starts": DT.change(
                *(np.where(active[..., None], mse[k][..., i], np.nan)[:, years] for k in ways)
            ),
            "rmse": np.round(np.sqrt(mse["drift"][..., i].mean((0, 1))), 3).tolist(),
            "significant": np.round(sig @ W[i] / total[i], 3).tolist(),
            "signal": np.round(signal, 2).tolist(),
            "response": [round(float(x), 2) if ok else None for x, ok in zip(ratio, signal >= SIGNAL)],
        }
        DT.tell(f"{tag} {r}", {k: out[r][k] for k in ("enso", "enso, active starts")})
        print(f"  {'':32s} share of the area where the slope's error is significant: {out[r]['significant']}")
        print(f"  {'':32s} the model's slope as a multiple of ERA5's: {out[r]['response']}")
        print(f"  {'':32s} share of ERA5's slope that is not sampling noise: {out[r]['signal']}")
    shape = (len(DT.WEEKS), len(DT.LAT), len(DT.LON))
    maps = {"observed": seen, "error": b, "shrunk": shrunk(b, var), "p": p}
    return out, {k: v.reshape(shape).astype("float32") for k, v in maps.items()}


def main(a):
    import gefs_daily as GD

    n = index(a.nino)
    days, at = DT.valid()
    active = np.abs(n) >= ACTIVE
    print(
        f"{a.group}: index {n.min():+.2f} to {n.max():+.2f} K, {int(active.sum())} of {n.size} starts in "
        f"{int(active.any(0).sum())} years at {ACTIVE} K or more from zero; weeks {DT.WEEKS}",
        flush=True,
    )
    tags = DT.GROUPS[a.group]
    fc = DT.hindcast([f"d_{t}" for t in tags], lambda z: {t: GD.unpack(t, z[f"d_{t}"]) for t in tags})
    out = {"index": np.round(n, 2).tolist(), "starts": list(STARTS), "years": list(YEARS)}
    held = {"index": n}
    for t in tags:
        ob = DT.observed(t, days)
        print(f"{t}: ERA5 read", flush=True)
        out[t], maps = fields(t, fc[t], ob, at, n, demean=t == "zg500")
        held |= {f"{t}_{k}": v for k, v in maps.items()}
        if t == "t2m" and a.fit:
            out["gwhdd"] = DT.degree_days(
                fc[t], ob, at, np.load(a.fit), also=lambda err: {"enso": daily(term(DT.weekly(err), n))}
            )
    Path(f"{a.out}.json").write_text(json.dumps(out))
    np.savez_compressed(f"{a.out}.npz", **held)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("group", choices=MAPS)
    p.add_argument("--nino", required=True, help="the site's monthly Niño indices (assets/sst/data/nino_history.json)")
    p.add_argument("--fit", help="t2m: the degree-day fit, to test the degree days too")
    p.add_argument("--out", required=True, help="without its suffix")
    main(p.parse_args())
