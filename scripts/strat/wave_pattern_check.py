#!/usr/bin/env python3
"""Is the week after the reflection index first passes 1 colder than the pressure map says? The same test on CMIP6.

    python wave_pattern_check.py --runs DIR        DIR: the files of wave_pattern.py run

Seen first in ERA5, so nothing is chosen again here. A case is a day the index (past 15 days only) rises above 1 after 10
days without a value above 1. Its temperature is compared with the pressure-map forecast whose weights come from the other
runs. The ranges resample whole winters within each model; the pooled value weighs the models equally.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import wave_pattern as W

DRAWS = 4000


def crossings(x: np.ndarray) -> list[tuple[int, int]]:
    """(winter, day) of each rise above 1 with none in the 10 days before."""
    return [
        (i, j)
        for i in range(x.shape[0])
        for j in range(1, x.shape[1])
        if x[i, j] > 1 and not (x[i, max(0, j - 10) : j] > 1).any()
    ]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", type=Path, required=True)
    files = sorted(ap.parse_args().runs.glob("*.npz"))
    runs = [W.table(dict(np.load(f))) for f in files]
    model = np.array([f.stem.split("_")[0] for f in files])
    weight = [1 / (model == m).sum() / len(r["y0"]) for m, r in zip(model, runs, strict=True)]
    size = sum(q * len(r["y0"]) for q, r in zip(weight, runs, strict=True))
    cov = sum(q * r["slp"].T @ r["slp"] for q, r in zip(weight, runs, strict=True)) / size
    val, vec = np.linalg.eigh(cov)
    lead = np.argsort(val)[::-1][: W.PCS]
    basis = {"persist": np.sqrt(np.average([(r["persist"] ** 2).mean() for r in runs]))}
    basis["slp"] = vec[:, lead] / np.sqrt(val[lead])
    X = [W.design(r, ("slp",), basis) for r in runs]
    G = [q * x.T @ x for q, x in zip(weight, X, strict=True)]
    penalty = np.diag([0.0] + [1.0] * W.PCS)
    rng = np.random.default_rng(3)
    for n, (first, last) in enumerate(W.LEADS):
        ridge = (0.01, 10**-1.5)[n]  # those the fit chose
        g = [q * x.T @ r[f"y{n}"] for q, x, r in zip(weight, X, runs, strict=True)]
        cases: dict[str, list] = {m: [] for m in np.unique(model)}
        for k, r in enumerate(runs):
            rest = [i for i in range(len(runs)) if i != k]
            b = np.linalg.solve(sum(G[i] for i in rest) + ridge * size * penalty, sum(g[i] for i in rest))
            winters = int(r["w"].max()) + 1
            y = r[f"y{n}"].reshape(winters, -1)
            miss = y - (X[k] @ b).reshape(winters, -1)
            y, miss = y - y.mean(0), miss - miss.mean(0)
            cases[model[k]] += [((k, i), y[i, j], miss[i, j]) for i, j in crossings(r["index"].reshape(winters, -1))]
        pooled = []
        for m, c in cases.items():
            _, inv = np.unique([f"{k}-{i}" for (k, i), *_ in c], return_inverse=True)
            v = np.array([x[1:] for x in c])
            s = np.stack([np.bincount(inv, v[:, q]) for q in (0, 1)], 1)
            count = np.bincount(inv)
            pick = rng.integers(0, len(count), (DRAWS, len(count)))
            boot = s[pick].sum(1) / count[pick].sum(1)[:, None]
            pooled.append((v.mean(0), boot))
            show(f"{m} ({len(c)} cases)", first, last, v.mean(0), boot)
        show("models together", first, last, np.mean([p[0] for p in pooled], 0), np.mean([p[1] for p in pooled], 0))
    return 0


def show(name: str, first: int, last: int, mean: np.ndarray, boot: np.ndarray) -> None:
    lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
    text = [
        f"{what} {mean[q]:+.2f} [{lo[q]:+.2f}, {hi[q]:+.2f}] K"
        for q, what in enumerate(("anomaly", "less the forecast"))
    ]
    print(f"days {first}-{last} | {name}: {' | '.join(text)}", flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
