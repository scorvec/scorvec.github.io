#!/usr/bin/env python3
"""What sets the severe reports of large jets apart from ordinary flights, in the air of past forecasts.

Reads what cases.py wrote. An index counts as its rank in its layer over 20-62N in all the hours, each hour with its
weight. Left out: whatever had lightning within STORM_KM and half an hour, whatever no lightning mapper looks at, and
pilots who name a storm. The score is the area under the ROC curve (0.5 is no skill) against the ordinary flights; its
90 % range comes from resampling days. The blends are fitted without the block of days they are scored on.

With two folders, of two models, the second is set against the first on the reports both have.

    python scripts/turbulence/score.py cases --out score.json
    python scripts/turbulence/score.py cases-gfs cases-ifs --out score.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from gdps_turb import logistic

STORM_KM = 100.0
US = (24, 50, -126, -66)
BLOCK, FOLDS, BOOT = 6, 8, 300  # days in a block; groups of blocks; resamples
FITS = dict(EDR="EDR 0.22+", severe="severe, large jets")


def load(folder, levels=(0, 600)):
    """The rows between two flight levels, the names of the indices and their ranks as -log10(1 - rank)."""
    got = [np.load(f) for f in sorted(folder.glob("**/part*.npz"))]
    print(f"{len(got)} parts, hours lost {sum(int(g['lost']) for g in got)}")
    names = [str(c) for c in got[0]["columns"]]
    table = np.concatenate([g["table"] for g in got])
    points = np.sort(np.concatenate([g["points"] for g in got], axis=-1), axis=-1)
    fl = table[:, names.index("alt")] / 30.48
    table = table[(fl >= levels[0]) & (fl < levels[1])]
    d = {n: table[:, i] for i, n in enumerate(names)}
    index = [n[2:] for n in names if n.startswith("i_")]
    layer = d["layer"].astype(int)
    x = np.empty((len(table), len(index)))
    for i, n in enumerate(index):
        for k in range(points.shape[1]):
            m = layer == k
            sample = points[i, k][np.isfinite(points[i, k])]  # none where the ground is higher
            x[m, i] = np.searchsorted(sample, d[f"i_{n}"][m]) / max(sample.size, 1)
    return d, index, -np.log10(1.0005 - x)


class Curve:
    """The area under the ROC curve of x, the ordinary flights weighted; ties count half. `times`: how often a day counts."""

    def __init__(self, x, case, null, w, at):
        o = np.flatnonzero(null)[np.argsort(x[null])]
        self.w, self.null, self.case = w[o], at[o], at[case]
        self.a, self.b = (np.searchsorted(x[o], x[case], side) for side in ("left", "right"))

    def __call__(self, times=None):
        w, m = (self.w, np.ones(self.case.size)) if times is None else (self.w * times[self.null], times[self.case])
        c = np.concatenate([[0], np.cumsum(w)])
        return float((m * (c[self.a] + c[self.b])).sum() / 2 / max(m.sum(), 1) / c[-1]) if c[-1] > 0 else np.nan


def ranged(xs, case, null, w, day):
    """{name: the area with its 90 % range over days}, and of each less the first, for the scores xs = {name: x}."""
    days, at = np.unique(day, return_inverse=True)
    rng = np.random.default_rng(0)
    draws = [np.bincount(rng.integers(0, days.size, days.size), minlength=days.size) for _ in range(BOOT)]
    out, gap, first = {}, {}, None
    for n, x in xs.items():
        curve = Curve(x, case, null, w, at)
        got = np.array([curve(), *(curve(t) for t in draws)])
        first = got if first is None else first
        for q, v in ((out, got), (gap, got - first)):
            q[n] = [round(float(z), 3) for z in (v[0], *np.nanpercentile(v[1:], [5, 95]))]
    return out, gap


def blended(x, case, null, w, day, rng):
    """The chance from all the indices together, for every row, from fits that never saw its days."""
    fold = (day // BLOCK) % FOLDS
    out = np.empty(len(x))
    for f in range(FOLDS):
        a, b = np.flatnonzero(case & (fold != f)), np.flatnonzero(null & (fold != f))
        b = rng.choice(b, 20 * a.size, p=w[b] / w[b].sum())
        q = np.concatenate([a, b])
        out[fold == f] = logistic(x[q], np.repeat([1.0, 0.0], [a.size, b.size]))[0](x[fold == f])
    return out


def groups(d):
    """The kinds of report scored, and the two they are set against."""
    kind, value = d["kind"], d["value"]
    edr = {f"EDR {e:.2f}+": (kind == 2) & (value >= e - 1e-4) for e in (0.22, 0.30, 0.45)}
    cases = {"severe, large jets": kind == 0, "pilots, moderate": (kind == 1) & (value == 3)} | edr
    return cases, {"ordinary flights": kind == 3, "pilots, none or light": (kind == 1) & (value <= 1)}


def places(d):
    us = (d["lat"] >= US[0]) & (d["lat"] <= US[1]) & (d["lon"] >= US[2]) & (d["lon"] <= US[3])
    return {"US": us, "elsewhere": ~us}


def clear(d):
    """Seen by a lightning mapper; and of those, no lightning near and no storm named."""
    seen = np.isfinite(d["lightning_km"])
    return seen, seen & (d["lightning_km"] > STORM_KM) & (d["storm"] == 0)


def show(title, got):
    print(f"\n{title}")
    for n, (m, lo, hi) in sorted(got.items(), key=lambda q: -q[1][0]):
        print(f"  {n:22s} {m:.3f}  [{lo:.3f}, {hi:.3f}]")


def single(folder, levels):
    """One model: every index and the blends."""
    d, index, x = load(folder, levels)
    rng = np.random.default_rng(0)
    w, day = d["weight"], d["time"] // 86400
    (cases, others), where, (seen, fair) = groups(d), places(d), clear(d)
    flights = others["ordinary flights"]
    out = dict(index=index, lightning={}, auc={}, n={}, within={})
    print("\nshare with lightning within", STORM_KM, "km, where a mapper looks:")
    for name, g in (cases | others).items():
        s = [round(float((w * (seen & ~fair))[g & seen & m].sum() / max(w[g & seen & m].sum(), 1)), 3) for m in where.values()]  # fmt: skip
        out["lightning"][name] = s
        print(f"  {name:24s} US {s[0]:.3f}  elsewhere {s[1]:.3f}  (unseen {np.mean(~seen[g]):.2f})")
    fit = {f"blend for {n}": blended(x, cases[k] & fair, flights & fair, w, day, rng) for n, k in FITS.items()}
    for place, here in where.items():
        for name, g in cases.items():
            for against, null in others.items():
                if against != "ordinary flights" and name.startswith("EDR"):
                    continue
                c, o = g & fair & here, null & fair & here
                key = f"{place} / {name} / {against}"
                out["n"][key] = [int(c.sum()), int(o.sum())]
                out["auc"][key] = ranged({n: x[:, i] for i, n in enumerate(index)} | fit, c, o, w, day)[0]
                show(f"{key}: {c.sum()} cases, {o.sum()} others", out["auc"][key])
        for n, v in fit.items():
            for name, g in cases.items():
                got = worst(v, g & fair & here, flights & fair & here, w)
                out["within"][f"{place} / {n} / {name}"] = got
                print(f"{place}, {n}: worst 1, 5, 10, 20 % of ordinary air holds {got} of {name}")
    return out


def worst(v, case, null, w):
    """The share of the cases in the worst 1, 5, 10 and 20 % of the ordinary flights' air."""
    o = np.flatnonzero(null)[np.argsort(-v[null])]
    c = np.cumsum(w[o]) / w[o].sum()
    return [round(float((v[case] >= v[o][np.searchsorted(c, q)]).mean()), 3) for q in (0.01, 0.05, 0.1, 0.2)]


def pair(folders, levels):
    """Two models on the same reports: the blends and TI1 of each, and the second less the first."""
    got = [load(f, levels) for f in folders]
    names = [f.name for f in folders]
    keys = [np.column_stack([d[k] for k in ("kind", "time", "lat", "lon", "alt", "value")]) for d, _, _ in got]
    code = np.unique(np.concatenate(keys), axis=0, return_inverse=True)[1].ravel()
    a, b = code[: len(keys[0])], code[len(keys[0]) :]
    _, i, j = np.intersect1d(a, b, return_indices=True)
    print(f"{len(i)} reports in both, of {len(a)} and {len(b)}")
    d = {k: v[i] for k, v in got[0][0].items()}
    w, day = d["weight"], d["time"] // 86400
    (cases, others), where, (_, fair) = groups(d), places(d), clear(d)
    flights = others["ordinary flights"] & fair
    xs = {}
    for name, (_, index, x), rows in zip(names, got, (i, j)):
        for n, k in FITS.items():
            xs[f"{name} blend for {n}"] = blended(x[rows], cases[k] & fair, flights, w, day, np.random.default_rng(0))
        for n in ("ti1", "ri"):
            xs[f"{name} {n}"] = x[rows, index.index(n if n in index else f"{n}_max")]  # the HRRR's: the box's largest
    out = {}
    half = len(xs) // 2
    for place, here in where.items():
        for name, g in cases.items():
            c, o = g & fair & here, flights & here
            key = f"{place} / {name}"
            print(f"\n{key}: {c.sum()} cases, {o.sum()} flights; {names[0]}, {names[1]}, the second less the first")
            for one, two in zip(list(xs)[:half], list(xs)[half:]):
                auc, gap = ranged({q: xs[q] for q in (one, two)}, c, o, w, day)
                hold = [worst(xs[q], c, o, w) for q in (one, two)]
                out[f"{key} / {two}"] = dict(auc=auc, gap=gap[two], within=hold)
                print(f"  {two:32s} {auc[one][0]:.3f} {auc[two][0]:.3f}  {gap[two][0]:+.3f} [{gap[two][1]:+.3f}, {gap[two][2]:+.3f}]  worst 1, 5, 10, 20 %: {hold[0]} {hold[1]}")  # fmt: skip
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path, nargs="+")
    ap.add_argument("--levels", type=int, nargs=2, default=(0, 600), help="flight levels scored: from, to below")
    ap.add_argument("--out", type=Path, default=Path("score.json"))
    a = ap.parse_args()
    got = pair(a.folder, a.levels) if len(a.folder) == 2 else single(a.folder[0], a.levels)
    a.out.write_text(json.dumps(got))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
