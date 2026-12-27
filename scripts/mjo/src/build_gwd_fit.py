#!/usr/bin/env python3
"""The strengths and the trust of the gravity-wave torque estimate -> data/reference/gwd_fit.json, for gwd_forecast.py.

strengths  per latitude band and mountain range, ERA5's gravity-wave torque regressed on gwd_drag.py's two unscaled torques and the season,
           on samples of ERA5 (gwd_drag.py, gwd-drag.yml), with each torque's own seasonal normal
trust      per hemisphere, range and forecast day, ERA5's daily anomaly (torque_history_era5.py) regressed on the estimate
           from past control runs (gwd_forecast.py --runs, gwd-forecast.yml), a day pooled with its neighbours: the
           slope falls from 0.9 towards 0.2 as the run stops knowing the day, and the intercept takes off its standing
           distance from ERA5; s is the spread of what is left (the globe's, of the hemispheres' sum)

    python src/build_gwd_fit.py --samples samples/*/part.csv --forecasts forecasts/*/part.csv
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from aam_page import BANDS, RANGES, era5, harm_eval, harm_fit, in_years
from aam_page import NORMAL as YEARS
from gwd_forecast import DAYS, FIT, KINDS, daily, estimate, faded, seasons


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--samples", nargs="+", required=True)
    ap.add_argument("--forecasts", nargs="+", required=True)
    ap.add_argument("--out", default=str(FIT))
    a = ap.parse_args()
    s = pd.concat([pd.read_csv(f, index_col=0, parse_dates=True) for f in a.samples]).sort_index()
    x = seasons(s.index)
    fit = {"samples": len(s), "areas": {}}
    for b in (*BANDS["NH"], *BANDS["SH"], *RANGES):
        parts = s[[f"{k}_{b}" for k in KINDS]].to_numpy()
        k = np.linalg.lstsq(np.column_stack([parts, x]), s[f"era5_{b}"], rcond=None)[0][:2]
        normal = np.linalg.lstsq(x, parts, rcond=None)[0].T
        fit["areas"][b] = {"strength": k.round(4).tolist(), "normal": normal.round(4).tolist()}

    e = era5()
    norm = in_years(e.index, YEARS)
    runs = pd.concat([pd.read_csv(f, dtype={"init": str}) for f in a.forecasts])
    est = pd.concat([estimate(daily(r), pd.Timestamp(f"{i[:8]}T{i[8:]}"), fit) for i, r in runs.groupby("init")])
    fit |= {"runs": int(runs["init"].nunique()), "lead": {}}

    def observed(h):
        y = e[f"gwd_{h}"]
        return (y - harm_eval(harm_fit(e.index[norm], y[norm]), e.index)).reindex(est["mid"].dt.normalize()).to_numpy()

    for h in ("NH", "SH", *RANGES):
        obs = observed(h)
        ok = np.isfinite(obs)
        lines = {"slope": [], "intercept": [], "s": [], "r": []}
        for d in DAYS:
            near = ok & (np.abs(est["day"] - d) <= 1).to_numpy()
            slope, icpt = np.polyfit(est[h].to_numpy()[near], obs[near], 1)
            s = np.std(obs[near] - slope * est[h].to_numpy()[near] - icpt, ddof=2)
            only = ok & (est["day"] == d).to_numpy()
            r = np.corrcoef(est[h].to_numpy()[only], obs[only])[0, 1]
            for key, v in zip(lines, (slope, icpt, s, r)):
                lines[key].append(round(float(v), 3))
        fit["lead"][h] = lines
        print(h, lines)
    left = pd.Series(observed("G") - np.array(faded(est, fit)["G"]))
    fit["lead"]["G"] = {"s": [round(float(left[(np.abs(est["day"] - d) <= 1).to_numpy()].std()), 3) for d in DAYS]}
    with open(a.out, "w") as f:
        json.dump(fit, f, separators=(",", ":"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
