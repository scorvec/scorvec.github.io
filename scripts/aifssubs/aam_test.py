#!/usr/bin/env python3
"""How far ahead AIFS-SUBS can forecast the atmosphere's angular momentum: the test on its hindcast.

    python aam_test.py read --out aifssubs_aam_hindcast.npz        every start's two-member mean, by lead day
    python aam_test.py score --series aifssubs_aam_hindcast.npz --out aam_test.json

`read` integrates the hindcast's zonal-mean winds on 18 levels (the share of each level above the ground) to the wind
term of the angular momentum, 1e25 kg m2/s, for the globe and each hemisphere, and takes ERA5's of the same days
(torque_history_era5.py's daily means, two days averaged to 00 UTC).
`score` works on departures from the mean of the same start date and lead over the other winters, the model's from its own
and ERA5's from its own, so the model's drift is out, and predicts ERA5's weekly and daily means by regression fitted
without the winter being predicted:

  persistence  from ERA5's departure at the start alone (a damped persistence)
  model        from the hindcast's alone
  both         from the two

Skill is 1 - MSE / MSE of the normal; the gain is that of `both` over persistence. Ranges are 95 %, from resampling
winters; a lead counts when its gain is above zero at Benjamini-Hochberg Q over the leads of a region. Two members stand
in for the hundred of a live run, so the live skill should be somewhat higher.
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "gefs"), str(HERE.parent / "lib")]
REGIONS = ("G", "NH", "SH")
A, G0 = 6.371e6, 9.80665
REF = HERE.parent / "mjo" / "data" / "reference"
WEEKS = {f"days {i}-{i + 6}": (i, i + 6) for i in range(1, 43, 7)}
DRAWS, Q = 5000, 0.05


def layers(lev) -> np.ndarray:
    """The thickness of each level's layer, Pa: halfway to its neighbours, the lowest down to 1013 hPa."""
    p = np.asarray(lev, dtype="float64")  # from the ground up
    edges = np.concatenate([[1013.25], (p[1:] + p[:-1]) / 2, [0.0]])
    return -np.diff(edges) * 100.0


def momentum(u, bg, lev, lat) -> np.ndarray:
    """(..., region): the wind term of the angular momentum, 1e25 kg m2/s, from zonal means (..., level, latitude)."""
    phi = np.deg2rad(np.asarray(lat, dtype="float64"))
    edge = np.concatenate([[np.pi / 2], (phi[1:] + phi[:-1]) / 2, [-np.pi / 2]])
    column = (u * (1.0 - bg) * layers(lev)[:, None]).sum(-2)
    ring = 2 * np.pi * A**3 / G0 * np.cos(phi) ** 2 * -np.diff(edge) * column / 1e25
    north = ring[..., phi > 0].sum(-1)
    south = ring[..., phi < 0].sum(-1)
    return np.stack([north + south, north, south], -1)


def era5() -> pd.DataFrame:
    """ERA5's daily wind term at 00 UTC (the mean of the days before and after), by region."""
    parts = [
        pd.read_csv(REF / f"torque_daily_{n}.csv.gz", index_col="date", parse_dates=True) for n in ("era5", "recent")
    ]
    d = pd.concat(parts)
    d = d[~d.index.duplicated(keep="last")].sort_index().asfreq("D")
    out = pd.DataFrame(
        {
            "G": d.aam_glob,
            "NH": d[["aam_b0030n", "aam_b3060n", "aam_b6090n"]].sum(axis=1, min_count=3),
            "SH": d[["aam_b9060s", "aam_b6030s", "aam_b3000s"]].sum(axis=1, min_count=3),
        }
    )
    return (out + out.shift(1)) / 2


def read(a):
    import drift_test as DT
    import tail_test as TT
    from hindcast import STARTS, YEARS

    valid, at = DT.valid()
    truth = era5()
    jobs = [(i, md, k, y) for i, md in enumerate(STARTS) for k, y in enumerate(YEARS)]

    def one(job):
        i, md, k, y = job
        z = TT.arrays(f"{DT.RELEASE}hc_{md}_{y}.npz", ("p_ep_u", "p_ep_bg", "p_ep_lev", "p_ep_lat", "ep_n"))
        n = float(z["ep_n"])
        when = valid[at[i, k]]
        first = when[0] - pd.Timedelta(days=1)
        return (
            momentum(z["p_ep_u"] / n, z["p_ep_bg"] / n, z["p_ep_lev"], z["p_ep_lat"]),
            truth.reindex(when)[list(REGIONS)].to_numpy(),
            truth.reindex([first])[list(REGIONS)].to_numpy()[0],
            first.strftime("%Y%m%d"),
        )

    with ThreadPoolExecutor(8) as pool:
        model, obs, start, date = zip(*pool.map(one, jobs))
    np.savez_compressed(
        a.out,
        start=np.array([j[1] for j in jobs]),
        date=np.array(date),
        model=np.stack(model).astype("float32"),
        era5=np.stack(obs).astype("float32"),
        first=np.stack(start).astype("float32"),
    )
    bias = (np.stack(model) - np.stack(obs)).mean(0)
    print(f"{len(jobs)} starts; hindcast less ERA5, days 1, 15 and 45:", bias[[0, 14, 44]].round(2).tolist())


def departures(x, start, winter):
    """Each start's x less the mean of the same start date in the other winters."""
    out = np.empty_like(x, dtype="float64")
    for i in range(len(x)):
        out[i] = x[i] - x[(start == start[i]) & (winter != winter[i])].mean(0)
    return out


def predicted(X, y, winter):
    """y from the columns of X, by least squares without the winter predicted."""
    out = np.empty_like(y)
    for w in np.unique(winter):
        mine = winter == w
        out[mine] = X[mine] @ np.linalg.lstsq(X[~mine], y[~mine], rcond=None)[0]
    return out


def fdr(p) -> list[bool]:
    p = np.asarray(p)
    order = np.sort(p)
    ok = order <= Q * np.arange(1, p.size + 1) / p.size
    return [bool(v) for v in p <= (order[ok].max() if ok.any() else -1)]


def score(a):
    z = np.load(a.series)
    start, date = z["start"].astype(str), pd.to_datetime(z["date"].astype(str))
    winter = np.asarray(date.year - (date.month < 7))
    model, truth, first = (departures(z[k], start, winter) for k in ("model", "era5", "first"))
    rng = np.random.default_rng(1)
    names = np.unique(winter)
    draws = rng.integers(0, len(names), (DRAWS, len(names)))
    spans = WEEKS | {f"day {d}": (d, d) for d in range(1, model.shape[1] + 1)}
    out = {"starts": len(start), "winters": len(names), "regions": {}}
    for r, reg in enumerate(REGIONS):
        rows = {}
        for name, (lo, hi) in spans.items():
            y, m = truth[:, lo - 1 : hi, r].mean(1), model[:, lo - 1 : hi, r].mean(1)
            columns = {"persistence": [first[:, r]], "model": [m], "both": [first[:, r], m]}
            miss = {k: (y - predicted(np.stack(c, 1), y, winter)) ** 2 for k, c in columns.items()}
            miss["normal"] = y**2
            by = {k: np.array([v[winter == w].sum() for w in names]) for k, v in miss.items()}
            row = {"r": round(float(np.corrcoef(m, y)[0, 1]), 3)}
            for k, over in (
                ("persistence", "normal"),
                ("model", "normal"),
                ("both", "normal"),
                ("gain", "persistence"),
            ):
                top = by["both" if k == "gain" else k]
                spread = 1 - top[draws].sum(1) / by[over][draws].sum(1)
                row[k] = [
                    round(float(v), 3) for v in (1 - top.sum() / by[over].sum(), *np.percentile(spread, [2.5, 97.5]))
                ]
                if k == "gain":
                    row["p"] = float(((spread <= 0).sum() + 1) / (DRAWS + 1))
            rows[name] = row
        for group in (list(WEEKS), [k for k in rows if k not in WEEKS]):
            for k, ok in zip(group, fdr([rows[k]["p"] for k in group])):
                rows[k]["adds"] = ok
        out["regions"][reg] = rows
        print(reg)
        for k in [*WEEKS, "day 15", "day 20", "day 25", "day 30", "day 40"]:
            v = rows[k]
            print(
                f"  {k:11s} r {v['r']:.2f}",
                *(f"{n} {v[n]}" for n in ("persistence", "model", "both", "gain")),
                v["adds"],
            )
    Path(a.out).write_text(json.dumps(out))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(required=True)
    p = sub.add_parser("read")
    p.add_argument("--out", required=True)
    p.set_defaults(run=read)
    p = sub.add_parser("score")
    p.add_argument("--series", required=True)
    p.add_argument("--out", required=True)
    p.set_defaults(run=score)
    a = ap.parse_args()
    a.run(a)
