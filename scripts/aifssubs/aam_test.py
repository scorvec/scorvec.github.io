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

  reference  from what is known at the start: ERA5's own departure, and the Nino-3.4 anomaly of the month before
  both       from those and the hindcast's departure

Skill is 1 - MSE / MSE of the normal; the gain is that of `both` over the reference. Ranges are 95 %, from resampling
winters; a week counts when its gain is above zero at Benjamini-Hochberg Q over the weeks of its region, and `last_day`
ends the weeks that count in every region without a break. HELD are the years the model was not trained on: too few to
decide anything, but their gain is given beside the rest's. Two members stand in for the hundred of a live run, so the
live skill should be somewhat higher. The hindcast's mean distance from ERA5 by lead day, all starts together, is the
drift the page takes off.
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
from momentum import REGIONS, momentum

REF = HERE.parent / "mjo" / "data" / "reference"
WEEKS = {f"days {i}-{i + 6}": (i, i + 6) for i in range(1, 43, 7)}
DRAWS, Q = 5000, 0.05
HELD = range(2007, 2012)
NINO = HERE.parents[1] / "assets" / "sst" / "data" / "nino_history.json"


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


def nino(dates) -> np.ndarray:
    """The Nino-3.4 anomaly of the month before each date."""
    doc = json.loads(NINO.read_text())
    by = dict(zip(doc["months"], doc["series"]["nino34"]["anom"]))
    return np.array([[by[f"{d - pd.DateOffset(months=1):%Y-%m}"]] for d in dates], dtype="float64")


def share(top, over, group, rng) -> tuple[list[float], float]:
    """1 - sum(top) / sum(over) with its 95 % range over the groups resampled, and its two-sided chance of being zero."""
    t, o = (np.array([v[group == g].sum() for g in np.unique(group)]) for v in (top, over))
    pick = rng.integers(0, len(t), (DRAWS, len(t)))
    spread = 1 - t[pick].sum(1) / o[pick].sum(1)
    est = [1 - t.sum() / o.sum(), *np.percentile(spread, [2.5, 97.5])]
    return [round(float(v), 3) for v in est], min(1.0, 2 * float(((spread <= 0).sum() + 1) / (DRAWS + 1)))


def score(a):
    z = np.load(a.series)
    start, date = z["start"].astype(str), pd.to_datetime(z["date"].astype(str))
    winter = np.asarray(date.year - (date.month < 7))
    held = np.isin(date.year, HELD)
    model, truth, first = (departures(z[k], start, winter) for k in ("model", "era5", "first"))
    warm = departures(nino(date), start, winter)[:, 0]
    rng = np.random.default_rng(1)
    out = {"starts": len(start), "winters": len(np.unique(winter)), "held_starts": int(held.sum()), "regions": {}}
    counts = np.ones(len(WEEKS), bool)
    for r, reg in enumerate(REGIONS):
        rows, p = {}, []
        for name, (lo, hi) in WEEKS.items():
            y, m = truth[:, lo - 1 : hi, r].mean(1), model[:, lo - 1 : hi, r].mean(1)
            known = [first[:, r], warm]
            ref, both = ((y - predicted(np.stack(c, 1), y, winter)) ** 2 for c in (known, [*known, m]))
            gain, chance = share(both, ref, winter, rng)
            p.append(chance)
            rows[name] = {
                "r": round(float(np.corrcoef(m, y)[0, 1]), 3),
                "reference": share(ref, y**2, winter, rng)[0],
                "both": share(both, y**2, winter, rng)[0],
                "gain": gain,
                "gain_held": share(both[held], ref[held], date.year[held], rng)[0],
            }
        adds = np.array(fdr(p))
        counts &= adds
        for row, ok in zip(rows.values(), adds):
            row["adds"] = bool(ok)
        out["regions"][reg] = rows
        print(reg, *(f"  {k}: {v}" for k, v in rows.items()), sep="\n")
    run = len(counts) if counts.all() else int(np.argmin(counts))
    out["last_day"] = [0, *(hi for _, hi in WEEKS.values())][run]
    drift = pd.DataFrame((z["model"] - z["era5"]).mean(0)).rolling(7, center=True, min_periods=1).mean()
    out["drift"] = {reg: drift[r].round(3).tolist() for r, reg in enumerate(REGIONS)}
    print("last day that adds:", out["last_day"])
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
