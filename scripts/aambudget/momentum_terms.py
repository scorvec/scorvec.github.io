"""The ERA5 half of the momentum budget study (momentum-budget.html): how the three torques behave from day to day, from
the site's daily torque series (torque_history_era5.py), 1979-2025.

Anomalies are departures from each calendar day's mean; torques are averaged over the days a centred one-day change of
momentum sees (1/4, 1/2, 1/4). Intervals: 95 %, 1000 draws of 30-day blocks.

    python scripts/aambudget/momentum_terms.py          # -> studies/momentum-budget/terms.json
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from numerics import terrain_mix

SITE = Path(__file__).resolve().parents[2]
SERIES = SITE / "scripts" / "mjo" / "data" / "reference" / "torque_daily_era5.csv.gz"
OUT = SITE / "studies" / "momentum-budget"
TORQUES = ("mtn", "fric", "gwd")
ALL_BELTS = ("b6090n", "b3060n", "b0030n", "b3000s", "b6030s", "b9060s")
WINTER = ("2024-11-01", "2025-03-31")  # drawn day by day
BELTS = {"b3060n": "30–60°N", "b0030n": "0–30°N", "b3000s": "30°S–0", "b6030s": "60–30°S"}
HADLEY_DAY = 86400 * 1e18 / 1e25  # one Hadley held for a day, 1e25 kg m2 s-1
BLOCK, DRAWS = 30, 1000


def series() -> pd.DataFrame:
    d = pd.read_csv(SERIES, index_col=0, parse_dates=True)
    return d[~d.index.duplicated()].asfreq("D")


def anomaly(s: pd.Series) -> pd.Series:
    return s - s.groupby([s.index.month, s.index.day]).transform("mean")


def change(s: pd.Series) -> pd.Series:
    """The centred one-day change of a momentum, as a torque in Hadley."""
    return (s.shift(-1) - s.shift(1)) / 2 / HADLEY_DAY


def seen(s: pd.Series) -> pd.Series:
    return 0.25 * s.shift(1) + 0.5 * s + 0.25 * s.shift(-1)


def interval(stat, n: int, block: int = BLOCK) -> list:
    rng = np.random.default_rng(1)
    starts = rng.integers(0, n // block, (DRAWS, n // block)) * block
    draws = np.array([stat((s[:, None] + np.arange(block)).ravel()) for s in starts])
    return np.percentile(draws, [2.5, 97.5], axis=0).T.round(4).tolist()


def main() -> None:
    d = series().loc["1979":"2025"]
    X = np.column_stack([anomaly(seen(d[f"{t}_glob"])) for t in TORQUES])
    parts = {"total": d.aam_glob + d.aamm_glob, "wind": d.aam_glob, "mass": d.aamm_glob}
    Y = {k: anomaly(change(v)).to_numpy() for k, v in parts.items()}
    whole = np.isfinite(X).all(1) & np.isfinite(Y["total"])
    X, Y = X[whole], {k: v[whole] for k, v in Y.items()}
    out = {"days": int(whole.sum()), "split": {}, "belts": {}}
    out["spread"] = dict(zip((*TORQUES, "change"), [*X.std(0).round(1).tolist(), round(float(Y["total"].std()), 1)]))
    for name, y in Y.items():

        def fit(i, y=y):
            return np.linalg.lstsq(X[i], y[i], rcond=None)[0]

        b, everything = fit(slice(None)), len(y)
        out["split"][name] = {
            "coefficients": dict(zip(TORQUES, b.round(3).tolist())),
            "interval": dict(zip(TORQUES, interval(fit, everything))),
            "explained": round(float(1 - (y - X @ b).var() / y.var()), 3),
        }
    for belt in BELTS:
        wind = anomaly(d[f"aam_{belt}"]).to_numpy()
        rows = {}
        for t in TORQUES:
            x = anomaly(d[f"{t}_{belt}"]).to_numpy()

            def r(i, x=x, wind=wind):
                return np.corrcoef(x[i], wind[i])[0, 1]

            rows[t] = {
                "r": round(float(r(slice(None))), 3),
                "interval": interval(r, len(x)),
                "westerly_days": round(float((d[f"{t}_{belt}"] > 0).mean() * 100), 1),
                "mean": round(float(d[f"{t}_{belt}"].mean()), 1),
            }
        out["belts"][belt] = rows
    n = d.loc["1991":"2020"]
    out["means"] = {c: round(float(n[f"{c}_glob"].mean()), 1) for c in ("mtn", "mtn1", "mtn25", "fric", "gwd")}
    out["budget"] = {b: {t: round(float(n[f"{t}_{b}"].mean()), 1) for t in TORQUES} for b in ALL_BELTS}
    day = d.loc[WINTER[0] : WINTER[1]].index
    torque = sum(seen(d[f"{t}_glob"]) for t in TORQUES)
    lines = {"change": change(parts["total"]), "torques": torque, "mtn": seen(d.mtn_glob)}
    out["winter"] = {"first": WINTER[0], **{k: v[day].round(1).tolist() for k, v in lines.items()}}
    out["winter"]["r"] = round(float(np.corrcoef(lines["change"][day], torque[day])[0, 1]), 2)
    gap = (torque - change(parts["total"])).loc["1991":"2020"]
    out["gap"] = {"mean": round(float(gap.mean()), 1), "sd": round(float(anomaly(gap).std()), 1)}
    out["hours"] = {h: round(float(n[f"mtn_glob_h{h}"].mean()), 1) for h in ("00", "06", "12", "18")}
    out["coarse_r"] = {
        c: round(float(np.corrcoef(anomaly(d.mtn_glob), anomaly(d[f"{c}_glob"]))[0, 1]), 3) for c in ("mtn1", "mtn25")
    }
    out["grids"] = [
        {"dx": dx, "dt": dt, "eps": eps, **{k: round(float(v), 3) for k, v in terrain_mix(dx, dt, eps).items()}}
        for dx, dt in ((25e3, 750.0), (15e3, 450.0), (9e3, 270.0), (5e3, 150.0), (2.5e3, 75.0))
        for eps in (0.0, 0.2)
    ]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "terms.json").write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k not in ("grids", "winter")}, ensure_ascii=False))
    for g in out["grids"]:
        print(g)


if __name__ == "__main__":
    main()
