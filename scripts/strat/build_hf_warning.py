#!/usr/bin/env python3
"""The SSW warning threshold for the 100 hPa eddy heat flux products (reference/heatflux100_warning.json).

Question: how much upward wave activity, sustained, has preceded the sudden stratospheric warmings on record? The
heat flux products then read every member's forecast against that level. Everything here comes from two committed
references: ERA5's daily 45-75 N [v'T'] at 100 hPa (reference/vt100_era5.nc, 00/12 UTC averaged, from 1990-11) and
the SSW central dates of the stratosphere history (reference/strat_history_events.json, CP07 reversals; marginal
cases left out), so the record is the winters from 1990/91.

Metric: the trailing W-day mean of the daily flux. W = 10 by default: the vortex responds to the time-integrated
flux (Polvani & Waugh 2004), but a warning needs the pulse, not the season, and the 10-day mean leads the central
date by about two weeks, so a 15-day forecast can move it. A day is a WARNING when the metric is at or above the
threshold T; a warning EPISODE starts on a warning day with none in the GAP days before it. The outcome scored is an
SSW central date within the next LEAD days (30).

Season: December to February days only. The same level is reached in March about as often, but the major warmings
on the list do not follow it then (the vortex is already breaking down for the year: 4 of 83 March warning days of
the record were followed by one), and in November it is hardly ever reached. So a day outside the season is never a
warning day, and the products draw no meter for it.

Threshold: T maximises the Peirce skill score, hit rate minus false-alarm rate, with
  * hit rate: the share of the central dates with a warning day in the 30 days before, and
  * false-alarm rate: the share of the season's days with no central date in the next 30 days that are warning days.
The threshold and the window are chosen on the record, so the record's own scores at that choice flatter it. The
scores published are therefore OUT OF SAMPLE: each winter is scored with the window (of WINDOWS) and threshold chosen
on the other winters (leave one winter out), pooled over the winters:
  * the central dates warned, the Peirce skill score,
  * precision: the share of warning episodes followed by a central date within 30 days, against
  * the base rate: the share of the season's days with a central date in the next 30 days.
Their 90 % intervals come from a bootstrap over winters (2000 draws) that repeats the choice in every draw and scores
it on the winters the draw left out; the same draws give the interval of precision minus base rate. The in-sample
scores are kept beside them (in_sample) to show the difference. The lead is the days from an event's first warning
day (in the 30 before) to its central date at the published threshold.
Nothing is published unless the out-of-sample skill score and precision minus base rate both exclude zero.

For the forecasts' reference the file also carries `reach`: by start date, the share of the record's winters in which
the metric reached the threshold on a season day within the next 15 and 35 days (REACH; starts pooled over +-POOL
days).

    python scripts/strat/build_hf_warning.py            # writes reference/heatflux100_warning.json
    python scripts/strat/build_hf_warning.py --window 20 --dry-run
"""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

REF = Path(__file__).resolve().parent / "reference"
SERIES = REF / "vt100_era5.nc"
EVENTS = REF / "strat_history_events.json"
OUT = REF / "heatflux100_warning.json"
LEAD = 30  # days ahead an SSW counts as the outcome of a warning
PRE = 30  # days before a central date in which the precursor pulse is looked for
GAP = 10  # days without a warning day before a new episode starts
SEASON = (12, 1, 2)  # the months whose days can be warning days
SEASON_NAME = "December to February"
REACH = (15, 35)  # the forecasts' horizons, days: the reference share of periods that reach the threshold
POOL = 7  # start dates pooled on either side for that share
WINDOWS = (10, 20, 40)  # the windows the choice is made among
GRID = np.round(np.arange(10.0, 40.0, 0.5), 1)  # the thresholds tried, K m/s
N_BOOT = 2000
SEED = 20261017


def winter_of(d: pd.Timestamp) -> int:
    """The winter a date belongs to, named by its January: Nov-Dec go with the following year."""
    return d.year + 1 if d.month >= 7 else d.year


def load():
    v = xr.open_dataset(SERIES)
    s = pd.Series(v["nh_tot"].mean("hour").values, index=pd.DatetimeIndex(v.time.values)).asfreq("D")
    gaps = int(s.isna().sum())
    s = s.interpolate(limit=3)
    first = s.index[0] + pd.Timedelta(days=200)  # the first winter needs a full autumn behind it
    ev = sorted(
        pd.Timestamp(e["date"])
        for e in json.loads(EVENTS.read_text())["ssw"]
        if pd.Timestamp(e["date"]) >= first and not e.get("marginal")
    )
    return s, ev, gaps


def episodes(on: pd.Series) -> pd.DatetimeIndex:
    """The first day of every run of warning days that has no warning day in the GAP days before it."""
    before = on.shift(1, fill_value=False).rolling(GAP, min_periods=1).max().astype(bool)
    return on.index[(on & ~before).values]


class Record:
    """One window's counts by winter and threshold, so a set of winters can choose a threshold and another be scored.

    Per winter and threshold: (central dates, central dates warned, episodes, episodes followed by a central date,
    season days, season days followed, warning days, warning days followed)."""

    def __init__(self, s: pd.Series, ev: list, W: int):
        m = s.rolling(W, min_periods=W).mean()
        self.m = m.where(m.index.month.isin(SEASON))  # the metric on the season's days, NaN outside
        out = pd.Series(False, index=s.index)
        for d in ev:
            out.loc[d - pd.Timedelta(days=LEAD) : d] = True
        self.days = self.m.dropna()
        self.out = out.loc[self.days.index]
        wd = np.array([winter_of(d) for d in self.days.index])
        self.winters = sorted(set(wd.tolist()))
        self.pre = pd.Series([self.m.loc[d - pd.Timedelta(days=PRE) : d].max() for d in ev], index=ev).fillna(-np.inf)
        self.table = np.zeros((len(self.winters), len(GRID), 8))
        for j, T in enumerate(GRID):
            on = (self.m >= T).fillna(False)
            eps = episodes(on)
            followed = np.array([any(0 <= (x - d).days <= LEAD for x in ev) for d in eps], bool)
            we = np.array([winter_of(d) for d in eps])
            for i, w in enumerate(self.winters):
                mine = [d for d in ev if winter_of(d) == w]
                d_, o_ = self.days.values[wd == w], self.out.values[wd == w]
                self.table[i, j] = (
                    len(mine),
                    sum(self.pre.loc[d] >= T for d in mine),
                    (we == w).sum(),
                    followed[we == w].sum(),
                    len(d_),
                    o_.sum(),
                    (d_ >= T).sum(),
                    o_[d_ >= T].sum(),
                )

    def counts(self, ws, T: float) -> np.ndarray:
        """The counts of the winters ws (repeats kept) at the threshold T."""
        rows = [self.winters.index(w) for w in ws]
        return self.table[rows, int(np.argmin(np.abs(GRID - T)))].sum(axis=0)


def rates(c: np.ndarray) -> dict:
    with np.errstate(invalid="ignore", divide="ignore"):
        hit, fa = c[1] / c[0], (c[6] - c[7]) / (c[4] - c[5])
        return {"hit_rate": hit, "false_alarm_rate": fa, "peirce_skill": hit - fa, "precision": c[3] / c[2],
                "base_rate": c[5] / c[4], "lift": c[3] / c[2] - c[5] / c[4]}  # fmt: skip


def choose(recs: dict, ws) -> tuple[int, float]:
    """The window and threshold with the best Peirce skill on the winters ws (the first of ties)."""
    best = (-np.inf, WINDOWS[0], float(GRID[0]))
    for W, r in recs.items():
        rows = [r.winters.index(w) for w in ws]
        c = r.table[rows].sum(axis=0)  # (threshold, count)
        with np.errstate(invalid="ignore", divide="ignore"):
            pss = c[:, 1] / c[:, 0] - (c[:, 6] - c[:, 7]) / (c[:, 4] - c[:, 5])
        if np.isfinite(pss).any() and np.nanmax(pss) > best[0]:
            j = int(np.nanargmax(pss))
            best = (float(pss[j]), W, float(GRID[j]))
    return best[1], best[2]


def scored(recs: dict, fit, test) -> np.ndarray:
    """The counts of the winters `test` with the choice made on `fit`."""
    W, T = choose(recs, fit)
    return recs[W].counts(test, T)


def reach_table(m: pd.Series, T: float, n: int) -> dict:
    """By start date (MM-DD), the share of winters in which the season's metric reached T within the next n days;
    start dates POOL days either side are pooled. Only starts with a season day ahead of them are listed."""
    ahead = m[::-1].rolling(n, min_periods=1).max()[::-1].shift(-1).dropna()
    hit = (ahead >= T).astype(float)
    out = {}
    for d in pd.date_range("2023-07-01", "2024-06-30"):  # one pass over a year with a leap day
        near = {(d + pd.Timedelta(days=k)).strftime("%m-%d") for k in range(-POOL, POOL + 1)}
        x = hit[np.isin(hit.index.strftime("%m-%d"), sorted(near))]
        if d.strftime("%m-%d") in set(hit.index.strftime("%m-%d")) and len(x):
            out[d.strftime("%m-%d")] = round(float(x.mean()), 3)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--window", type=int, default=10)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    W = a.window
    s, ev, gaps = load()
    recs = {w: Record(s, ev, w) for w in dict.fromkeys((*WINDOWS, W))}
    r = recs[W]
    winters = r.winters
    by_T = [rates(r.counts(winters, T)) for T in GRID]
    T = float(GRID[int(np.argmax([x["peirce_skill"] for x in by_T]))])
    c_in = r.counts(winters, T)
    ins = rates(c_in)
    # the lead from an event's first warning day to its central date (events whose precursor crossed T)
    lead_of = {}
    for d in ev:
        win = r.m.loc[d - pd.Timedelta(days=PRE) : d]
        c = win[win >= T]
        if len(c):
            lead_of[d] = int((d - c.index[0]).days)
    leads = list(lead_of.values())
    # out of sample: every winter scored with the choice made on the others
    fam = {w: recs[w] for w in WINDOWS}
    c_oos = sum(scored(fam, [x for x in winters if x != w], [w]) for w in winters)
    oos = rates(c_oos)
    # its intervals: winters drawn with replacement choose, the winters left out are scored
    rng = np.random.default_rng(SEED)
    boot = []
    for _ in range(N_BOOT):
        draw = rng.choice(winters, size=len(winters), replace=True)
        left = sorted(set(winters) - set(draw.tolist()))
        c = scored(fam, list(draw), left)
        if c[0] and c[2]:
            boot.append(rates(c))

    def ci(key):
        x = [b[key] for b in boot]
        return [round(float(np.nanpercentile(x, 5)), 3), round(float(np.nanpercentile(x, 95)), 3)]

    doc = {
        "built": datetime.now(UTC).strftime("%Y-%m-%d"),
        "metric": f"trailing {W}-day mean of the daily (00/12 UTC) 100 hPa [v'T'], 45-75N, K m s-1",
        "window_days": W,
        "lead_days": LEAD,
        "season": SEASON_NAME,
        "season_months": list(SEASON),
        "threshold": T,
        "record": f"{s.index[0]:%Y-%m-%d} to {s.index[-1]:%Y-%m-%d} (ERA5), {len(winters)} winters, {gaps} interpolated days",
        "n_winters": len(winters),
        "n_events": len(ev),
        "events": [
            {
                "date": d.strftime("%Y-%m-%d"),
                "max_pre30": None if not np.isfinite(r.pre.loc[d]) else round(float(r.pre.loc[d]), 1),
                "lead_first_warning": lead_of.get(d),
            }
            for d in ev
        ],
        "scores": "out of sample: each winter scored with the window and threshold chosen on the other winters",
        "events_warned": int(c_oos[1]),
        "hit_rate": round(oos["hit_rate"], 3),
        "false_alarm_rate": round(oos["false_alarm_rate"], 3),
        "peirce_skill": round(oos["peirce_skill"], 3),
        "peirce_skill_ci90": ci("peirce_skill"),
        "episodes": int(c_oos[2]),
        "episodes_followed": int(c_oos[3]),
        "precision": round(oos["precision"], 3),
        "precision_ci90": ci("precision"),
        "base_rate": round(oos["base_rate"], 3),
        "base_rate_ci90": ci("base_rate"),
        "lift_ci90": ci("lift"),
        "in_sample": {
            "events_warned": int(c_in[1]),
            "episodes": int(c_in[2]),
            "episodes_followed": int(c_in[3]),
            **{k: round(ins[k], 3) for k in ("hit_rate", "false_alarm_rate", "peirce_skill", "precision", "base_rate")},
        },
        "n_warning_days": int(c_in[6]),
        "n_season_days": int(c_in[4]),
        "lead_days_first_warning": {
            "median": float(np.median(leads)) if leads else None,
            "p25": float(np.percentile(leads, 25)) if leads else None,
            "p75": float(np.percentile(leads, 75)) if leads else None,
            "n": len(leads),
        },
        "season_metric_quantiles": {k: round(float(r.days.quantile(q)), 1) for k, q in (("p50", 0.5), ("p90", 0.9))},
        "reach": {str(n): reach_table(r.m, T, n) for n in REACH},
        "skill_by_threshold": [
            [float(t), round(x["peirce_skill"], 3), round(x["hit_rate"], 3), round(x["false_alarm_rate"], 3)]
            for t, x in zip(GRID, by_T)
        ],
    }
    doc["significant"] = bool(doc["peirce_skill_ci90"][0] > 0 and doc["lift_ci90"][0] > 0)
    print(
        f"W={W} d: T={T} K m/s; in sample {int(c_in[1])}/{len(ev)} events warned, false alarm {ins['false_alarm_rate']:.2f}, "
        f"PSS {ins['peirce_skill']:.2f}, {int(c_in[3])}/{int(c_in[2])} episodes followed vs base {ins['base_rate']:.2f}; "
        f"out of sample {int(c_oos[1])}/{len(ev)} warned, PSS {oos['peirce_skill']:.2f} {ci('peirce_skill')}, "
        f"{int(c_oos[3])}/{int(c_oos[2])} episodes followed = {oos['precision']:.2f} {ci('precision')} vs base "
        f"{oos['base_rate']:.2f}, difference {ci('lift')}; lead median {doc['lead_days_first_warning']['median']} d "
        f"(n {len(leads)}); {int(c_in[6])} warning days of {int(c_in[4])}"
    )
    if not doc["significant"]:
        print("::warning::skill or odds interval includes zero: nothing written")
        return 1
    if not a.dry_run:
        OUT.write_text(json.dumps(doc, indent=1) + "\n")
        print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
