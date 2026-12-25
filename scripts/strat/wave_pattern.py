#!/usr/bin/env python3
"""Which pattern of 100 hPa wave flux comes before cold in North America: learned on CMIP6 alone, to be tested on ERA5.

    python wave_pattern.py run --catalog pangeo-cmip6.csv --model CanESM5 --experiment historical --member r1i1p2f1 --out out/
    python wave_pattern.py fit --runs DIR --out wave_pattern_weights.npz

run   a CMIP6 run's Novembers to Marches (public Pangeo mirror), daily, as (winter, day, ...): v*T* at 100 hPa and sea-level
      pressure on boxes of 5 by 10 degrees north of 20N, and the 2 m temperature of 30-60N, 240-290E.
fit   ridge regressions of the temperature of days 1-7 and 8-14 on these predictors, every one an anomaly from the run's own
      smoothed normal and slow trend. The sets, fixed before any was tried:
        persist   the past 7 days' temperature
        index     persist + the regional reflection index (Siberia minus Canada, 15-day means)
        flux      persist + the flux maps of the past 7 days and of the 8 before
        slp       persist + the sea-level pressure map of the past 7 days
        slp_index, slp_flux   both
      Each map goes in as its leading patterns (PCS of them, from the pooled models). The ridge is the one that predicts
      best on runs left out; every model weighs the same.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
LAT, LON = np.arange(20, 90, 5.0), np.arange(0, 360, 10.0)  # the boxes' southern and western edges
STARTS = np.r_[0, np.cumsum([30, 31, 31, 28])]  # the day of the season each month starts on, November to March
DAYS = 151
FIRST = 30  # forecasts start in December
LEADS = ((1, 7), (8, 14))
SETS = {"persist": (), "index": ("index",), "flux": ("flux",), "slp": ("slp",), "slp_index": ("slp", "index"),
        "slp_flux": ("slp", "flux")}  # fmt: skip
PCS = 30
RIDGE = 10.0 ** np.arange(-4, 1.1, 0.5)


def season_day(month, day):
    """The day of the November-March season from 0, -1 outside it and on 29 February."""
    k = np.asarray(month)
    k = np.where(k > 10, k - 11, k + 1)
    ok = (k >= 0) & (k <= 4) & ~((np.asarray(month) == 2) & (np.asarray(day) == 29))
    return np.where(ok, STARTS[np.clip(k, 0, 4)] + np.asarray(day) - 1, -1)


def binned(a: np.ndarray, lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    """(time, lat, lon) -> the boxes' area means, (time, box latitude, box longitude)."""
    i, j = np.floor((lat - LAT[0]) / 5).astype(int), np.floor((lon % 360) / 10).astype(int)
    w = np.cos(np.deg2rad(lat))
    rows = np.stack([(a[:, i == k] * w[i == k][:, None]).sum(1) / w[i == k].sum() for k in range(len(LAT))], 1)
    return np.stack([rows[..., j == k].mean(-1) for k in range(len(LON))], -1)


def seasons(x: np.ndarray, winter: np.ndarray, day: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Days (time, ...) -> (winter, day of season, ...) of the winters held whole."""
    keep = day >= 0
    x, winter, day = x[keep], winter[keep], day[keep]
    names, n = np.unique(winter, return_counts=True)
    names = names[n == DAYS]
    at = np.isin(winter, names)
    out = np.full((len(names), DAYS, *x.shape[1:]), np.nan, "float32")
    out[np.searchsorted(names, winter[at]), day[at]] = x[at]
    return names, out


# ---------------------------------------------------------------------------------------------------------- run ---
def run(a) -> int:
    sys.path.insert(0, str(HERE))
    import cmip6_coupling_extract as CX

    t0 = time.time()
    st = CX.stores(CX.catalog(a.catalog), a.model, a.experiment, a.member, True)
    if "va" not in st:
        raise SystemExit("no daily v and T")
    das = {k: CX.open_var(st[k], k) for k in ("va", "ta", "psl", "tas")}
    dates = {k: {(t.year, t.month, t.day): i for i, t in enumerate(d.time.values)} for k, d in das.items()}
    common = sorted(set.intersection(*map(set, dates.values())))
    common = [c for c in common if season_day(c[1], c[2]) >= 0 and c[0] < common[0][0] + a.years]
    at = {k: np.array([dates[k][c] for c in common]) for k in das}

    def read(k, s, level=None):
        d = das[k]
        d = d.isel(lat=np.flatnonzero((d.lat.values >= LAT[0]) & (d.lat.values < 90)))
        for attempt in range(5):
            try:
                return CX._read(d, at[k][s], level), d.lat.values, d.lon.values
            except Exception as e:  # noqa: BLE001  (a storage hiccup)
                err = e
                time.sleep(5 * (attempt + 1))
        raise err

    def flux(s):
        v, lat, lon = read("va", s, 100)
        t = read("ta", s, 100)[0]
        return binned((v - v.mean(-1, keepdims=True)) * (t - t.mean(-1, keepdims=True)), lat, lon)

    def slp(s):
        x, lat, lon = read("psl", s)
        return binned(x / 100, lat, lon)

    def tas(s):
        x, lat, lon = read("tas", s)
        i, j = (lat >= 30) & (lat <= 60), (lon % 360 >= 240) & (lon % 360 <= 290)
        return np.average(x[:, i][..., j].mean(-1), axis=1, weights=np.cos(np.deg2rad(lat[i])))

    # contiguous pieces, a season's part each: what is read in one go stays small
    cuts = np.flatnonzero(np.diff(at["va"]) != 1) + 1
    parts = [p for q in np.split(np.arange(len(common)), cuts) for p in np.array_split(q, max(1, len(q) // 160))]
    ymd = np.array(common)
    winter, day = ymd[:, 0] + (ymd[:, 1] > 6), season_day(ymd[:, 1], ymd[:, 2])
    out = {}
    with ThreadPoolExecutor(a.workers) as pool:
        for name, f in (("tas", tas), ("slp", slp), ("flux", flux)):
            names, out[name] = seasons(np.concatenate(list(pool.map(f, parts))), winter, day)
            if not np.isfinite(out[name]).all():
                raise SystemExit(f"{name}: missing values")
            print(f"{name}: {out[name].shape}, {time.time() - t0:.0f} s", flush=True)
    a.out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out / f"{a.model}_{a.experiment}_{a.member}.npz", winter=names, **{k: v.astype("float16" if k == "flux" else "float32") for k, v in out.items()})  # fmt: skip
    return 0


# ---------------------------------------------------------------------------------------------------- predictors ---
def anomalies(x: np.ndarray) -> np.ndarray:
    """(winter, day, ...) less the smooth normal of the day and the slow trend of the winters."""
    shape, x = x.shape, x.reshape(len(x), DAYS, -1).astype("float64")
    d = np.polynomial.legendre.legvander(np.linspace(-1, 1, DAYS), 4)
    clim = d @ np.linalg.lstsq(d, np.nanmean(x, 0), rcond=None)[0]
    x = x - clim
    w = np.polynomial.legendre.legvander(np.linspace(-1, 1, len(x)), 3 if len(x) > 100 else 1)
    x -= (w @ np.linalg.lstsq(w, np.nanmean(x, 1), rcond=None)[0])[:, None]
    return x.reshape(shape)


def back(x: np.ndarray, first: int, last: int, days: np.ndarray) -> np.ndarray:
    """The mean from `first` to `last` days after each day (negative: before)."""
    c = np.concatenate([np.zeros_like(x[:, :1]), np.cumsum(x, 1)], 1)
    return (c[:, days + last + 1] - c[:, days + first]) / (last - first + 1)


def table(run: dict) -> dict:
    """A run's predictors and targets, (sample, ...); a sample is a day from December on, its winter in "w"."""
    days = np.arange(FIRST, DAYS - LEADS[-1][1])
    t, f, p = (anomalies(run[k]) for k in ("tas", "flux", "slp"))
    area = np.cos(np.deg2rad(LAT + 2.5))
    band = (LAT >= 45) & (LAT < 75)

    def box(lo, hi):
        x = f[..., np.isin(LON, np.arange(lo, hi, 10))].mean(-1)[..., band]
        x = back((x * area[band]).sum(-1) / area[band].sum(), -14, 0, days)
        return x / x.std()

    k = np.sqrt(area)[:, None]
    f, p = f * k, p * k
    maps = {"flux": np.concatenate([back(f, -6, 0, days), back(f, -14, -7, days)], 2), "slp": back(p, -6, 0, days)}
    flat = lambda x: x.reshape(x.shape[0] * x.shape[1], -1)  # noqa: E731
    out = {"persist": flat(back(t, -6, 0, days)), "index": flat(box(140, 200) - box(230, 280))}
    for name, x in maps.items():
        v = flat(x)
        out[name] = v / np.sqrt((v**2).mean(0).sum())  # the run's own size: a model's waves may be too strong
    out["index"] /= out["index"].std()
    out |= {f"y{n}": flat(back(t, a, b, days))[:, 0] for n, (a, b) in enumerate(LEADS)}
    return out | {"w": np.repeat(np.arange(len(t)), len(days))}


def design(t: dict, names, basis: dict) -> np.ndarray:
    return np.concatenate(
        [t["persist"] / basis["persist"], *[t[k] @ basis[k] if k in basis else t[k] for k in names]], 1
    )


# ---------------------------------------------------------------------------------------------------------- fit ---
def fit(a) -> int:
    files = sorted(a.runs.glob("*.npz"))
    runs = [table(dict(np.load(f))) for f in files]
    model = np.array([f.stem.split("_")[0] for f in files])
    weight = np.array([1 / (model == m).sum() / len(r["y0"]) for m, r in zip(model, runs, strict=True)])
    print({m: int((model == m).sum()) for m in np.unique(model)}, "winters", sum(int(r["w"].max()) + 1 for r in runs))
    basis = {"persist": np.sqrt(np.average([(r["persist"] ** 2).mean() for r in runs]))}
    for k in ("flux", "slp"):
        cov = sum(q * r[k].T @ r[k] for q, r in zip(weight, runs, strict=True)) / weight.dot(
            [len(r["y0"]) for r in runs]
        )
        val, vec = np.linalg.eigh(cov)
        lead = np.argsort(val)[::-1][:PCS]
        basis[k] = vec[:, lead] / np.sqrt(val[lead])
        print(k, f"{PCS} patterns hold {val[lead].sum() / val.sum():.0%} of the variance")
    out, report = {f"basis_{k}": v for k, v in basis.items()}, {}
    for name, names in SETS.items():
        X = [design(r, names, basis) for r in runs]
        G = [q * x.T @ x for q, x in zip(weight, X, strict=True)]
        for n in range(len(LEADS)):
            y = [r[f"y{n}"] for r in runs]
            g = [q * x.T @ v for q, x, v in zip(weight, X, y, strict=True)]
            total = sum(q * len(v) for q, v in zip(weight, y, strict=True))
            penalty = np.eye(X[0].shape[1])
            penalty[0, 0] = 0  # persistence is not shrunk

            def solve(lam, leave=None, G=G, g=g, penalty=penalty, total=total):
                keep = [i for i in range(len(runs)) if i != leave]
                return np.linalg.solve(sum(G[i] for i in keep) + lam * total * penalty, sum(g[i] for i in keep))

            err = [
                sum(weight[i] * ((y[i] - X[i] @ solve(lam, i)) ** 2).sum() for i in range(len(runs))) for lam in RIDGE
            ]
            lam = RIDGE[int(np.argmin(err))]
            r = [float(np.corrcoef(y[i], X[i] @ solve(lam, i))[0, 1]) for i in range(len(runs))]
            out[f"{name}_{n}"] = solve(lam)
            report[f"{name}_{n}"] = {"ridge": float(lam)} | {m: round(float(np.mean(np.array(r)[model == m])), 3) for m in np.unique(model)}  # fmt: skip
            print(name, f"days {LEADS[n][0]}-{LEADS[n][1]}, r on runs left out:", report[f"{name}_{n}"], flush=True)
    np.savez_compressed(a.out, report=json.dumps(report), **out)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run")
    for k in ("catalog", "model", "experiment", "member"):
        p.add_argument(f"--{k}", required=True)
    p.add_argument("--years", type=int, default=165)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--out", type=Path, required=True)
    p.set_defaults(do=run)
    p = sub.add_parser("fit")
    p.add_argument("--runs", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.set_defaults(do=fit)
    a = ap.parse_args()
    return a.do(a)


if __name__ == "__main__":
    raise SystemExit(main())
