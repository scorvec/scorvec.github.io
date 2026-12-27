#!/usr/bin/env python3
"""Does the Hadley circulation account for the rise of angular momentum in El Nino? (a section of the El Nino torque
study, torque_enso_page.py)

The meridional overturning moves angular momentum up and poleward and cannot add any: the global total changes only
through the surface torques. A stronger cell could raise it through one route, stronger trades and so a larger
friction torque. Two tests on ERA5, with the study's own anomalies (1991-2020 harmonics, linear trend removed):

  months, 1979-2025  the slope on Nino-3.4 of the cells' strength and of the torques (24-month moving blocks), and
                     the Hadley term of angular momentum regressed on Nino-3.4 and the cells' strength together:
                     whether the cells' strength says anything about angular momentum once the SST is known
  weeks, 1979-2025   7-day means: the cells' strength against global angular momentum at leads and lags (years
                     resampled whole), and the torques that come with one standard deviation of it on the same days

The cells' strength is the peak mass streamfunction of each cell (build_hadley_clim.metrics) in the centred 7-day mean
of ERA5's zonal-mean meridional wind at 00 UTC, and the two added. The daily zonal means are the release
hadley-history-v1 (hadley-history.yml):

    gh release download hadley-history-v1 -D vbar
    python src/torque_enso_hadley.py --vbar vbar

Writes scripts/mjo/data/reference/torque_enso_study/hadley.json.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from quantmet.stats import block_bootstrap_indices

sys.path.insert(0, str(Path(__file__).parent))
import build_hadley_clim as H
import torque_enso_study as S

SPAN = (1979, 2025)
WEEK = 7
BLOCK = 24  # months, as the study's other monthly regressions
NBOOT = 2000
LAGS = range(-30, 31)
TORQUES = {
    "fric_trop": ("fric_b0030n", "fric_b3000s"),
    "fric_extra": ("fric_b9060s", "fric_b6030s", "fric_b3060n", "fric_b6090n"),
    "fric_glob": ("fric_glob",),
    "mtn_glob": ("mtn_glob",),
    "mtn_AND": ("mtn5_AND",),
    "net": ("fric_glob", "mtn_glob", "gwd_glob"),
}
RNG = np.random.default_rng(20261220)


def strength(folder: Path) -> pd.DataFrame:
    """Each day's cell strengths from the centred 7-day mean circulation: north, south (both positive) and their sum."""
    parts = [np.load(f) for f in sorted(folder.glob("vbar_*.npz"))]
    days = pd.DatetimeIndex(np.concatenate([p["date"] for p in parts]))
    v = np.concatenate([p["vbar"] for p in parts])
    flat = pd.DataFrame(v.reshape(len(days), -1), index=days).reindex(pd.date_range(days[0], days[-1]))
    week = flat.rolling(WEEK, center=True, min_periods=WEEK).mean().dropna()
    rows = {t: H.metrics(r.to_numpy().reshape(v.shape[1:]), H.LAT15) for t, r in week.iterrows()}
    m = pd.DataFrame.from_dict(rows, orient="index")
    out = pd.DataFrame({"north": m.nh_psi, "south": -m.sh_psi})
    out["both"] = out.north + out.south
    return out


def anomaly(s: pd.Series) -> pd.Series:
    a, _ = S.harmonic_anom(s)
    return S.detrend(a, SPAN)[0].loc[f"{SPAN[0]}-01-01" : f"{SPAN[1]}-12-31"]


def joint(y, x1, x2) -> dict:
    """y on x1 and x2 together: x2's coefficient, the correlation left once x1 is taken out of both, and a 95%
    interval and p for the coefficient from moving blocks."""
    Y, X = np.asarray(y, float), np.column_stack([np.ones(len(y)), x1, x2])
    fit = lambda rows: np.linalg.lstsq(X[rows], Y[rows], rcond=None)[0][2]  # noqa: E731
    every = np.arange(len(Y))
    draws = np.array([fit(i) for i in block_bootstrap_indices(len(Y), BLOCK, NBOOT, RNG, circular=False)])
    left = [v - np.polyval(np.polyfit(x1, v, 1), x1) for v in (Y, np.asarray(x2, float))]
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return {
        "coef": float(fit(every)),
        "lo": float(lo),
        "hi": float(hi),
        "p": float(min(1.0, 2 * min((draws <= 0).mean(), (draws >= 0).mean()) + 1 / NBOOT)),
        "r_partial": float(np.corrcoef(*left)[0, 1]),
        "n": len(Y),
    }


def months(an: pd.DataFrame, n34: pd.Series) -> dict:
    mon = an.resample("MS").mean().join(n34.rename("n34")).dropna()
    out = {"n": len(mon), "per_K": {}}
    for c in mon.columns.drop("n34"):
        out["per_K"][c] = S.block_boot_slope(mon.n34, mon[c], block=BLOCK, n=NBOOT, rng=RNG)
    out["aam_given_n34"] = joint(mon.aam, mon.n34, mon.both)
    out["r_both_aam"] = float(np.corrcoef(mon.both, mon.aam)[0, 1])
    return out


def year_boot(an: pd.DataFrame, pairs: dict) -> dict:
    """Correlations of column pairs (already lagged), with a 95% interval from resampling whole years."""
    years = np.unique(an.index.year)
    by = {y: an[an.index.year == y] for y in years}
    out = {k: {"r": float(an[a].corr(an[b]))} for k, (a, b) in pairs.items()}
    draws = {k: [] for k in pairs}
    for _ in range(NBOOT // 2):
        pick = pd.concat([by[y] for y in RNG.choice(years, len(years))])
        for k, (a, b) in pairs.items():
            draws[k].append(pick[a].corr(pick[b]))
    for k, d in draws.items():
        out[k]["lo"], out[k]["hi"] = (float(q) for q in np.percentile(d, [2.5, 97.5]))
    return out


def weeks(an: pd.DataFrame) -> dict:
    w = an.rolling(WEEK, center=True, min_periods=WEEK).mean()
    w["both"] = an.both  # already a 7-day mean
    w = w.dropna()
    lag_r = {int(k): float(w.both.shift(k).corr(w.aam)) for k in LAGS}  # positive: the cells lead
    best = max(lag_r, key=lag_r.get)
    w["both_led"] = w.both.shift(best)
    pairs = {"same_day": ("both", "aam"), "led": ("both_led", "aam")} | {f"r_{c}": ("both", c) for c in TORQUES}
    sd = float(w.both.std())
    ok = w.both_led.notna()
    return {
        "lags": lag_r,
        "best_lag": best,
        "sd_both": sd,
        "sd_aam": float(w.aam.std()),
        "aam_per_sd_led": float(np.polyfit(w.both_led[ok], w.aam[ok], 1)[0] * sd),
        "torque_per_sd": {c: float(np.polyfit(w.both, w[c], 1)[0] * sd) for c in TORQUES},
        "tests": year_boot(w, pairs),
        "n_days": len(w),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--vbar", type=Path, required=True, help="the folder of hadley-history-v1's files")
    ap.add_argument("--out", type=Path, default=S.REF / "torque_enso_study" / "hadley.json")
    a = ap.parse_args()
    df = S.load_era5().join(strength(a.vbar))
    for name, cols in TORQUES.items():
        df[name] = df[list(cols)].sum(axis=1, min_count=len(cols))
    an = pd.DataFrame({c: anomaly(df[c]) for c in ("both", "north", "south", *TORQUES)})
    an["aam"] = anomaly(df.aam_glob)
    an = an.dropna()
    res = {
        "span": [str(an.index[0].date()), str(an.index[-1].date())],
        "months": months(an, S.load_n34()),
        "weeks": weeks(an),
    }
    a.out.write_text(json.dumps(res, indent=1))
    m, w = res["months"], res["weeks"]
    for c, s in m["per_K"].items():
        print(f"per K  {c:10s} {s['slope']:+6.2f} [{s['lo']:+.2f}, {s['hi']:+.2f}] p={s['p']:.3f}")
    print("angular momentum on the cells given Nino-3.4:", m["aam_given_n34"])
    print(f"weeks: best lag {w['best_lag']} d, tests {w['tests']}")
    print("torques per sd:", w["torque_per_sd"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
