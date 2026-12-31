#!/usr/bin/env python3
"""The angular-momentum page's data (aam.html): length of day, the hemispheric budget, the mountain ranges, AAM by
latitude, the run-to-run view, the length-of-day forecast's own track record, the test of the
measured day length against the atmosphere, what the oceans and land water add, and El Nino's push, in one JSON.

Inputs, nothing fetched here:
  earth_rotation.csv.gz        IERS length of day (raw, tide-free; I/P) and GFZ's atmospheric share (earth_rotation.py)
  torque_daily_era5.csv.gz     ERA5 daily budget 1959 -> 2026-10-03 (torque_history_era5.py, torque-history.yml)
  torque_daily_recent.csv.gz   the same, extended every run to the latest ERA5T day (--append --start auto)
  --members                    this run's IFS-ENS members (aam.py --members-out)
  --phase                      the by-latitude fragment (aam_phase.py --json-out)
  --torque                     the torque forecast (torque_forecast.py: torque_ranges.json)
  aam_forecast_archive{,_ifs}.nc  every archived run's ensemble-mean AAM (AIFS-ENS to 2026-10-16, IFS-ENS since)
  torque_forecast_{archive,backfill}_ifs.nc  IFS-ENS runs' daily mountain and friction torque anomalies
  earth_rotation_water.csv.gz  GFZ ESMGFZ v2 atmosphere, ocean, land water and sea level (earth_rotation.py --water)
  torque_range_forecasts_ifs.csv.gz  every IFS-ENS run's mountain torque anomaly by range, added to here each run
  mtn_cold_surge.json          winter temperature composites around strong Rockies and Himalaya torque days
  nino_history.json            the ENSO pages' monthly Nino-3.4 and El Nino events (assets/sst/data)
  lod_prediction_archive.csv.gz  each day's IERS Bulletin A prediction (earth_rotation.py), from 2026-11-29

Day length from angular momentum: dLOD = 86 400 s x dchi3, with chi3 = 0.998 h / (C_m Omega) for the winds and
0.756 dM_mass / (C_m Omega) for the mass term (Eubanks 1993, after Barnes et al. 1983), C_m the mantle's polar moment
of inertia.
"Normal" day length = the slow part (the tide-free day length less the atmosphere's share, smoothed with a local
linear fit, Gaussian sigma 120 days: the core and the long-period rest) + its 1993-2020 seasonal cycle.

    python src/aam_page.py --members m.json --phase p.json --torque ../../assets/sst/data/torque_ranges.json \
        --out ../../assets/sst/data/aam_page.json
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from doycal import noleap_doy
from quantmet.stats import benjamini_hochberg
from scipy.stats import binomtest

REF = Path(__file__).resolve().parent.parent / "data" / "reference"
ROT = REF / "earth_rotation.csv.gz"
HIST = REF / "torque_daily_era5.csv.gz"
RECENT = REF / "torque_daily_recent.csv.gz"
ARCHIVES = (("AIFS-ENS", REF / "aam_forecast_archive.nc"), ("IFS-ENS", REF / "aam_forecast_archive_ifs.nc"))
# IFS-ENS runs' daily torque anomalies (torque_forecast.py): the live runs, then the past ones torque-backfill.yml added
TQ_ARCHIVES = (REF / "torque_forecast_archive_ifs.nc", REF / "torque_forecast_backfill_ifs.nc")
RANGE_ARCHIVE = REF / "torque_range_forecasts_ifs.csv.gz"
PRED_ARCHIVE = REF / "lod_prediction_archive.csv.gz"
WATER_TAB = REF / "earth_rotation_water.csv.gz"
NINO = Path(__file__).resolve().parents[3] / "assets" / "sst" / "data" / "nino_history.json"  # the ENSO pages' table

DAY_S = 86400.0
SCALE = 1e25  # 10^25 kg m^2 s^-1
CM_OMEGA = 7.1236e37 * 7.292115e-5  # mantle polar moment of inertia x Omega
K_MR = DAY_S * 1e3 * SCALE * 0.998 / CM_OMEGA  # ms of day length per 10^25 of wind AAM (0.166)
K_MM = DAY_S * 1e3 * SCALE * 0.756 / CM_OMEGA  # ... per 10^25 of mass-term AAM (0.126)
HADLEY_PER = SCALE / DAY_S / 1e18  # Hadley (10^18 N m) per 10^25 kg m^2 s^-1 a day (115.7)
US_PER_HADLEY = K_MR * 1e3 / HADLEY_PER  # microseconds of day length gained per Hadley held one day (1.43)
PPB_PER_MS = 1e9 / (DAY_S * 1e3)  # day length in ms -> rotation-rate change in parts per billion (11.6)

BANDS = {"NH": ("b0030n", "b3060n", "b6090n"), "SH": ("b9060s", "b6030s", "b3000s")}
TERMS = ("aam", "aamm", "mtn", "fric", "gwd")
RANGES = {
    "HIM": "Himalaya/Tibet",
    "ROC": "Rockies/W. N.America",
    "AND": "Andes",
    "GRL": "Greenland",
    "ANT": "Antarctica",
    "ALP": "Alps/Europe",
}
NORMAL = (1991, 2020)  # the ERA5 normals
RANGE_HALF = 7  # days either side of a calendar day that count towards its lowest and highest value
LOD_NORMAL = (1993, 2020)  # the IERS series starts in 1992
DRAG_DAYS = 60  # days of ERA5 before the gravity-wave torque's forecast
OFFSET_RUNS = 60  # forecast runs set beside ERA5 for the standing offset
SUBS = (
    Path(__file__).resolve().parents[3] / "assets/aifssubs/data/aifssubs_aam.json"
)  # the AIFS-SUBS members' momentum (scripts/aifssubs/momentum.py)
SUBS_TEST = REF / "aifssubs_aam_test.json"  # its hindcast's skill and drift (scripts/aifssubs/aam_test.py)
SUBS_BACK, SUBS_OLD = 75, 4  # days of ERA5 drawn before it; days after which a run is too old to show
SHARE_DAYS = 10  # the days on which the members' share beats how often it is usual (torque_members_test.py)
SHARE_HALF = 30  # days either side of a date that count towards how often a torque is usual then
RANGE_RUNS, RANGE_LEADS = 10, 5  # the runs, and the first days of each, that give the offset over a mountain range
ABOVE_DAYS = 60  # the days counted against the record
OBS_DAYS = 120  # observed window of the budget and range charts
ABS_DAYS = 365  # observed window of the chart of the angular momentum itself: one turn of the seasons
LOD_DAYS = 730  # daily window of the day-length chart
SLOW_SIGMA = 120.0  # days
BOOT = 2000
BLOCK_DAYS = 10
MIN_BLOCKS = 8  # blocks a statistic needs before it is shown
# the spans (days) over which the measured and the atmosphere's changes in day length are compared
CHECK_LAGS = (1, 2, 3, 5, 7, 10, 15, 20, 30, 45, 60, 90)
CHECK_N = 10  # the headline and year-by-year timescale, days
CHECK_BLOCK = 30  # shortest bootstrap block, days (and at least twice the lag: overlapping changes share days)
SURGE = REF / "mtn_cold_surge.json"  # winter temperatures around a strong mountain-torque day (build_mtn_cold_surge.py)
ENSO_LAGS = tuple(range(-6, 13))  # months; positive: Nino-3.4 leads
ENSO_BLOCK = 24  # bootstrap block, months (ENSO's memory)
STEP_SIGMA = 10.0  # a one-day change this many robust standard deviations out is a break in a series, not a change
RNG = np.random.default_rng(20261129)
FDR_Q = 0.05  # every figure's tests held to one false discovery rate together (Benjamini-Hochberg)


# ── small tools ──────────────────────────────────────────────────────────────
def harm_X(dates, k: int) -> np.ndarray:
    w = 2 * np.pi * np.asarray(noleap_doy(dates), dtype=float) / 365.0
    return np.column_stack([np.ones_like(w)] + [f(j * w) for j in range(1, k + 1) for f in (np.cos, np.sin)])


def harm_fit(dates, y, k: int = 4) -> np.ndarray:
    y = np.asarray(y, dtype=float)
    ok = np.isfinite(y)
    return np.linalg.lstsq(harm_X(dates, k)[ok], y[ok], rcond=None)[0]


def harm_eval(coef, dates) -> np.ndarray:
    return harm_X(dates, (len(coef) - 1) // 2) @ coef


def in_years(idx: pd.DatetimeIndex, years) -> np.ndarray:
    return (idx.year >= years[0]) & (idx.year <= years[1])


def seasonal_sd(dates, anom, fit_mask) -> callable:
    """1-sigma of a daily anomaly by time of year: a two-harmonic fit to its square over the normal years."""
    coef = harm_fit(dates[fit_mask], np.asarray(anom)[fit_mask] ** 2, k=2)
    return lambda d: np.sqrt(np.clip(harm_eval(coef, d), 0, None))


def seasonal_range(dates, y, fit_mask, half: int = RANGE_HALF) -> callable:
    """The lowest and highest daily value by time of year over the years of the mask, each calendar day taking the days
    within `half` of it in every year, then smoothed over the same span."""
    doy = np.asarray(noleap_doy(dates[fit_mask]), dtype=int) - 1
    v = np.asarray(y, dtype=float)[fit_mask]
    lo, hi = np.full(365, np.inf), np.full(365, -np.inf)
    for shift in range(-half, half + 1):
        at = (doy + shift) % 365
        np.minimum.at(lo, at, v)
        np.maximum.at(hi, at, v)
    # the window leaves steps where one extreme day enters and leaves it: a running mean of the same length
    lo, hi = (
        np.convolve(np.r_[e[-half:], e, e[:half]], np.full(2 * half + 1, 1 / (2 * half + 1)), "valid") for e in (lo, hi)
    )

    def at_dates(d):
        i = np.asarray(noleap_doy(d), dtype=int) - 1
        return lo[i], hi[i]

    return at_dates


def record(e: pd.DataFrame) -> dict:
    """The globe's momentum against every earlier year of ERA5: each of the last ABOVE_DAYS days beside the highest
    daily value within RANGE_HALF days of its date in any year before."""
    y = e["aam_G"].dropna()
    last = y.iloc[-ABOVE_DAYS:]
    old = y[y.index.year < last.index[0].year]
    doy, at = (np.asarray(noleap_doy(d), dtype=int) for d in (old.index, last.index))
    away = np.abs(at[:, None] - doy[None])
    near = np.minimum(away, 365 - away) <= RANGE_HALF
    high = np.array([old.to_numpy()[k].max() for k in near])
    return {
        "years": [int(old.index.year.min()), int(old.index.year.max())],
        "days": len(last),
        "above": int((last.to_numpy() > high).sum()),
        "today": bool(last.iloc[-1] > high[-1]),
    }


def loclin(t: np.ndarray, y: np.ndarray, t_eval: np.ndarray, sigma: float) -> np.ndarray:
    """Local linear (Gaussian-weighted) fit of y(t) at t_eval; one-sided near the ends, so it extrapolates the trend."""
    ok = np.isfinite(y)
    t, y = t[ok], y[ok]
    out = np.full(len(t_eval), np.nan)
    for i, te in enumerate(t_eval):
        m = np.abs(t - te) < 3 * sigma
        if m.sum() < 60:
            continue
        x = t[m] - te
        w = np.exp(-0.5 * (x / sigma) ** 2)
        s0, s1, s2 = w.sum(), (w * x).sum(), (w * x * x).sum()
        t0, t1 = (w * y[m]).sum(), (w * x * y[m]).sum()
        out[i] = (s2 * t0 - s1 * t1) / (s0 * s2 - s1 * s1)
    return out


def r(x, nd: int = 3):
    """A JSON-safe list: rounded, NaN -> null."""
    a = np.asarray(x, dtype=float)
    return (
        [None if not math.isfinite(v) else round(float(v), nd) for v in a.ravel()]
        if a.ndim <= 1
        else [r(v, nd) for v in a]
    )


def stamp(s: str) -> pd.Timestamp:
    """'2026-11-29T00Z' or '2026-11-29T00:00Z' -> Timestamp."""
    s = s.rstrip("Z")
    return pd.Timestamp(s + ":00" if len(s) == 13 else s)


def days(idx) -> list:
    return [pd.Timestamp(t).strftime("%Y-%m-%d") for t in idx]


def clean(o):
    """NaN/inf -> None through a nested structure (the fragments are written with Python's json, which allows NaN)."""
    if isinstance(o, float):
        return o if math.isfinite(o) else None
    if isinstance(o, dict):
        return {k: clean(v) for k, v in o.items()}
    if isinstance(o, list):
        return [clean(v) for v in o]
    return o


def boot_p(boots) -> float:
    """Two-sided bootstrap p of a statistic against zero: twice its smaller tail share, never below 1/len(boots)."""
    b = np.asarray(boots, float)
    return float(min(1.0, max(2 * min((b <= 0).mean(), (b >= 0).mean()), 1 / b.size)))


def fdr(p, sign=None) -> list[bool]:
    """One figure's tests at false discovery rate FDR_Q (None: untested), and of the sign a test needs where given
    (sign[i] True: the estimate points the way the figure claims)."""
    ok = benjamini_hochberg(np.array([np.nan if x is None else x for x in p], float), FDR_Q)
    return [bool(k) and (sign is None or bool(sign[i])) for i, k in enumerate(ok)]


# ── length of day ────────────────────────────────────────────────────────────
def length_of_day(init: pd.Timestamp, until: pd.Timestamp) -> tuple[dict, pd.DataFrame]:
    """The day-length block and the daily table it came from (normal included, for the forecast). The day length
    dated d spans 00 UTC on d-1 to 00 UTC on d+1, so the atmosphere's is the mean of GFZ's days d-1 and d."""
    df = pd.read_csv(ROT, parse_dates=["date"]).set_index("date").sort_index()
    df = df.reindex(pd.date_range(df.index[0], max(df.index[-1], until), freq="D"))
    if "lod_b" not in df:  # a table from before the final values were kept: no check this run
        df["lod_b"] = np.nan
    obs = df.flag == "I"
    day = df.atm_mass + df.atm_motion
    atm = (day + day.shift(1)) / 2
    t = (df.index - df.index[0]).days.to_numpy(dtype=float)
    rest = (df.lod_tf - atm).where(obs)
    df["slow"] = loclin(t, rest.to_numpy(), t, SLOW_SIGMA)
    seas = harm_fit(
        df.index[in_years(df.index, LOD_NORMAL) & obs], (df.lod_tf - df.slow)[in_years(df.index, LOD_NORMAL) & obs], k=3
    )
    df["normal"] = df.slow + harm_eval(seas, df.index)
    base = in_years(df.index, LOD_NORMAL) & atm.notna()
    acoef = harm_fit(df.index[base], atm[base], k=3)
    df["atm"] = atm
    df["atm_anom"] = atm - harm_eval(acoef, df.index)  # the atmosphere's share of the departure
    df["dev"] = df.lod_tf - df.normal

    last = df.index[obs][-1]
    lastg = atm.last_valid_index()
    w = df[(df.index > last - pd.Timedelta(days=LOD_DAYS)) & (df.index <= until)]
    wo = w.flag == "I"
    wp = w.flag == "P"
    monthly = df.lod_tf.where(obs).resample("MS").mean().dropna()
    block = {
        "source": "IERS Bulletin A (finals2000A); atmosphere: GFZ ESMGFZ",
        "last_obs": last.strftime("%Y-%m-%d"),
        "last_atm": lastg.strftime("%Y-%m-%d") if lastg is not None else None,
        "dates": days(w.index),
        "n_obs": int(wo.sum()),
        "lod": r(w.lod.where(wo)),
        "lod_tf": r(w.lod_tf.where(wo)),
        "lod_b": r(w.lod_b),  # the IERS final values (Bulletin B), about a month behind
        "atm": r(w.atm),  # the atmosphere's day length (GFZ), unadjusted: the comparison of changes uses it
        "pred_tf": r(w.lod_tf.where(wp)),  # IERS's own prediction
        "normal": r(w.normal),
        "atm_line": r(w.slow + w.atm),  # the slow part plus the atmosphere's share: lies on lod_tf where they agree
        "dev": r(w.dev.where(wo)),
        "dev_atm": r(w.atm_anom),
        "monthly": {"dates": days(monthly.index), "lod_tf": r(monthly)},
        "now": {
            "lod": round(float(df.lod[last]), 3),
            "lod_tf": round(float(df.lod_tf[last]), 3),
            "dev": round(float(df.dev[last]), 3),
            "ppb": round(float(df.dev[last] * PPB_PER_MS), 1),
            "atm": round(float(df.atm_anom[lastg]), 3) if lastg is not None else None,
        },
    }
    return block, df


# ── ERA5 budget ──────────────────────────────────────────────────────────────
def era5() -> pd.DataFrame:
    cols = ["date"] + [f"{t}_{b}" for t in TERMS for b in ("glob", *BANDS["NH"], *BANDS["SH"])]
    cols += [f"{t}_{c}" for t in ("mtn5", "gwd") for c in RANGES]
    parts = [pd.read_csv(f, usecols=cols) for f in (HIST, RECENT) if f.exists()]
    d = pd.concat(parts).drop_duplicates("date", keep="last")
    d = d.set_index(pd.to_datetime(d.pop("date"))).sort_index()
    out = pd.DataFrame(index=d.index)
    for t in TERMS:
        out[f"{t}_G"] = d[f"{t}_glob"]
        for h, bs in BANDS.items():
            out[f"{t}_{h}"] = d[[f"{t}_{b}" for b in bs]].sum(axis=1, min_count=len(bs))
    for c in RANGES:
        out[f"rng_{c}"] = d[f"mtn5_{c}"]
        out[f"gwd_{c}"] = d[f"gwd_{c}"]
    return out.asfreq("D")


def budget(e: pd.DataFrame, fc: dict | None, tq: dict | None) -> tuple[dict, dict]:
    """Observed (ERA5) and forecast budget per region, anomalies on 1991-2020; also the climatological pieces the
    meter and the forecast need."""
    norm = in_years(e.index, NORMAL)
    win = e.index > e.index[-1] - pd.Timedelta(days=OBS_DAYS)
    obs = {"dates": days(e.index[win])}
    aux = {}
    for reg in ("G", "NH", "SH"):
        o = {}
        for t in TERMS:
            y = e[f"{t}_{reg}"]
            coef = harm_fit(e.index[norm], y[norm])
            aux[f"{t}_{reg}"] = coef
            o[t] = r((y - harm_eval(coef, e.index))[win], 2)
        m = e[f"aam_{reg}"] + e[f"aamm_{reg}"]
        dmdt = pd.Series(np.gradient(m.to_numpy()) * HADLEY_PER, index=e.index)  # centred, per day -> Hadley
        coef = harm_fit(e.index[norm], dmdt[norm])
        an = dmdt - harm_eval(coef, e.index)
        aux[f"dmdt_{reg}"] = coef
        aux[f"dmdt_sd_{reg}"] = seasonal_sd(e.index, an.to_numpy(), norm & an.notna().to_numpy())
        net = sum(e[f"{t}_{reg}"] - harm_eval(aux[f"{t}_{reg}"], e.index) for t in ("mtn", "fric"))
        o["dmdt"] = r(an[win], 2)
        o["dmdt_abs"] = r(dmdt[win], 2)
        o["net_sd"] = r(seasonal_sd(e.index, net.to_numpy(), norm & net.notna().to_numpy())(e.index[win]), 2)
        obs[reg] = o
    rng = {}
    for c in RANGES:
        y = e[f"rng_{c}"]
        coef = harm_fit(e.index[norm], y[norm])
        rng[c] = r((y - harm_eval(coef, e.index))[win], 2)
    obs["ranges"] = rng
    out = {"obs": obs}

    if fc is not None:
        valid = pd.to_datetime(fc["valid"])
        mid = valid[1:] - (valid[1:] - valid[:-1]) / 2
        f = {"valid": [v.strftime("%Y-%m-%dT%H:%M") for v in valid], "mid": [v.strftime("%Y-%m-%dT%H:%M") for v in mid]}
        for reg, key in (("G", "global"), ("NH", "nh"), ("SH", "sh")):
            mr = np.asarray(fc[key]["mr"], dtype=float)
            mrc = harm_eval(aux[f"aam_{reg}"], valid)
            mm = np.asarray(fc[key]["mm_change"], dtype=float)
            an = mr - mrc
            mtot = mr + mm
            span = (valid[1:] - valid[:-1]).total_seconds().to_numpy() / DAY_S
            dmdt = np.diff(mtot, axis=1) / span * HADLEY_PER
            cl = (np.diff(mrc) + np.diff(harm_eval(aux[f"aamm_{reg}"], valid))) / span * HADLEY_PER
            f[reg] = {
                "mr_anom": {
                    "mean": r(an.mean(0)),
                    "p10": r(np.percentile(an, 10, 0)),
                    "p90": r(np.percentile(an, 90, 0)),
                },
                "dmdt": {
                    "mean": r(dmdt.mean(0), 2),
                    "p10": r(np.percentile(dmdt, 10, 0), 2),
                    "p90": r(np.percentile(dmdt, 90, 0), 2),
                    "anom": r((dmdt - cl).mean(0), 2),
                    "clim": r(cl, 2),
                    "sd": r(aux[f"dmdt_sd_{reg}"](mid), 2),
                },
            }
        if tq and "hemi" in tq and stamp(tq["init"]) == stamp(fc["init"]):
            f["torque_mid"] = tq["valid"]
            for reg in ("G", "NH", "SH"):
                f[reg]["fric"] = tq["hemi"][reg]["fric"]
                f[reg]["mtn"] = tq["hemi"][reg]["mtn"]
                f[reg]["net_sd"] = tq.get("hemi_sd", {}).get(reg)
        out["fc"] = f
    if tq:
        out["ranges_fc"] = {
            "init": tq["init"],
            "valid": tq["valid"],
            "series": {c: tq["ranges"].get(nm) for c, nm in RANGES.items()},
            "sd": {c: tq["sd"].get(nm) for c, nm in RANGES.items()},
            "names": RANGES,
        }
    return out, aux


# ── the forecast in day length, and the run-to-run view ─────────────────────
def absolute(e: pd.DataFrame, fc: dict | None, aux: dict) -> dict:
    """The winds' angular momentum itself, not its anomaly, for the globe and each hemisphere: ERA5 over the last
    ABS_DAYS days, the 1991-2020 normal, its 1-sigma of a single day and the lowest and highest daily value of
    every year before by time of year (through the forecast's end), and the IFS-ENS members' mean and 10-90 % range."""
    norm = in_years(e.index, NORMAL)
    win = e.index > e.index[-1] - pd.Timedelta(days=ABS_DAYS)
    before = e.index < e.index[win][0]
    end = pd.to_datetime(fc["valid"][-1]).normalize() if fc else e.index[-1]
    span = pd.date_range(e.index[win][0], max(end, e.index[-1]))
    out = {"dates": days(e.index[win]), "span": days(span)}
    if fc:
        out["valid"] = [v.strftime("%Y-%m-%dT%H:%M") for v in pd.to_datetime(fc["valid"])]
    for reg, key in (("G", "global"), ("NH", "nh"), ("SH", "sh")):
        y, coef = e[f"aam_{reg}"], aux[f"aam_{reg}"]
        an = (y - harm_eval(coef, e.index)).to_numpy()
        low, high = seasonal_range(e.index, y, before & np.isfinite(y.to_numpy()))(span)
        o = {
            "obs": r(y[win]),
            "normal": r(harm_eval(coef, span)),
            "sd": r(seasonal_sd(e.index, an, norm & np.isfinite(an))(span)),
            "low": r(low),
            "high": r(high),
        }
        if fc:
            mr = np.asarray(fc[key]["mr"], dtype=float)
            o["fc"] = {"mean": r(mr.mean(0)), "p10": r(np.percentile(mr, 10, 0)), "p90": r(np.percentile(mr, 90, 0))}
        out[reg] = o
    return out


def weeks(e: pd.DataFrame, aux: dict) -> dict:
    """The angular momentum of the coming weeks from AIFS-SUBS: the members' mean and 10-90 % range with the hindcast's
    drift taken off, to the last day the hindcast adds to what is known at the start, beside the last SUBS_BACK days of
    ERA5, the normal and the lowest and highest of earlier years. {} without a recent run."""
    if not (SUBS.exists() and SUBS_TEST.exists()):
        return {}
    run, test = json.loads(SUBS.read_text()), json.loads(SUBS_TEST.read_text())
    init, n = pd.Timestamp(run["init"]), test["last_day"]
    if pd.Timestamp.now() - init > pd.Timedelta(days=SUBS_OLD) or not n:
        return {}
    win = e.index > e.index[-1] - pd.Timedelta(days=SUBS_BACK)
    valid = pd.date_range(init + pd.Timedelta(days=1), periods=n)
    span = pd.date_range(e.index[win][0], valid[-1])
    norm, before = in_years(e.index, NORMAL), e.index.year < e.index[win][0].year
    out = {"init": f"{init:%Y-%m-%d}", "members": run["members"], "last_day": n, "dates": days(e.index[win])}
    out |= {"span": days(span), "valid": days(valid)}
    for reg in ("G", "NH", "SH"):
        y, coef = e[f"aam_{reg}"], aux[f"aam_{reg}"]
        an = (y - harm_eval(coef, e.index)).to_numpy()
        low, high = seasonal_range(e.index, y, before & np.isfinite(y.to_numpy()))(span)
        drift = np.array(test["drift"][reg][:n])
        out[reg] = {
            "obs": r(y[win]),
            "normal": r(harm_eval(coef, span)),
            "sd": r(seasonal_sd(e.index, an, norm & np.isfinite(an))(span)),
            "low": r(low),
            "high": r(high),
            "fc": {k: r(np.array(run[reg][k][:n]) - drift) for k in ("mean", "p10", "p90")},
        }
    return out


def lod_forecast(fc: dict, rot: pd.DataFrame) -> dict:
    valid = pd.to_datetime(fc["valid"])
    mr = np.asarray(fc["global"]["mr"], dtype=float)
    mm = np.asarray(fc["global"]["mm_change"], dtype=float)
    dl = K_MR * (mr - mr[:, :1]) + K_MM * mm  # members x leads, ms
    d0 = valid[0].normalize()
    flag = rot.flag.get(d0)
    anchor = rot.lod_tf.get(d0)
    if anchor is None or not np.isfinite(anchor):
        return {}
    normal = rot.normal.reindex(valid.normalize()).to_numpy()
    lod = anchor + dl
    return {
        "valid": [v.strftime("%Y-%m-%dT%H:%M") for v in valid],
        "anchor": round(float(anchor), 3),
        "anchor_flag": flag,
        "mean": r(lod.mean(0)),
        "p10": r(np.percentile(lod, 10, 0)),
        "p90": r(np.percentile(lod, 90, 0)),
        "members": r(lod, 3),
        "dev_mean": r(lod.mean(0) - normal),
        "change15": {
            "mean": round(float(dl[:, -1].mean()), 3),
            "p10": round(float(np.percentile(dl[:, -1], 10)), 3),
            "p90": round(float(np.percentile(dl[:, -1], 90)), 3),
        },
    }


def winds_offset(e: pd.DataFrame) -> dict:
    """ERA5's angular momentum less the forecast's at its start, by region: the mean over the last OFFSET_RUNS runs
    ERA5 has reached. The forecast's winds are summed on 14 levels, ERA5's over the whole column, so the two sit a
    nearly constant distance apart (about 0.3 of 19 globally, day-to-day spread 0.08) that would draw as a drop where
    the forecast begins."""
    a = xr.open_dataset(ARCHIVES[-1][1]).sel(lead=0)
    init = pd.to_datetime(a.init.values)
    noon = e.index + pd.Timedelta(hours=12)  # ERA5's daily means
    ok = np.flatnonzero(init <= noon[-1])[-OFFSET_RUNS:]
    out = {}
    t, t0 = (
        x.as_unit("ns").asi8 for x in (init, noon)
    )  # one unit: pandas 3 reads the two files' dates in different ones
    for reg, key in (("G", "global"), ("NH", "nh"), ("SH", "sh")):
        era = np.interp(t[ok], t0, e[f"aam_{reg}"].to_numpy())
        out[key] = float(np.nanmean(era - a.fc_mean.sel(region=key).values[ok]))
    return out


def bridge(e: pd.DataFrame, offset: dict, aux: dict, tqs: dict, init: pd.Timestamp) -> dict:
    """The days between ERA5's last and the newest run, from the runs made since: each run's momentum at its start
    (its analysis) and its torques over its first day, on ERA5's scale (the standing offsets taken off)."""
    a = xr.open_dataset(ARCHIVES[-1][1]).sel(lead=0).fc_mean
    t = pd.to_datetime(a.init.values)
    keep = (t > e.index[-1] + pd.Timedelta(hours=12)) & (t <= init)
    out = {"valid": [v.strftime("%Y-%m-%dT%H:%M") for v in t[keep]]}
    q = xr.concat([xr.open_dataset(p)["anom"].load() for p in TQ_ARCHIVES if p.exists()], "init")
    q = q.isel(init=~q.get_index("init").duplicated()).sortby("init").sel(day=1)
    tq = pd.to_datetime(q.init.values)
    kq = (tq >= e.index[-1] + pd.Timedelta(days=1)) & (tq < init)
    out["torque_valid"] = [(v + pd.Timedelta(hours=12)).strftime("%Y-%m-%dT%H:%M") for v in tq[kq]]
    for reg, key in (("G", "global"), ("NH", "nh"), ("SH", "sh")):
        m = a.sel(region=key).values[keep] + offset[key]
        out[reg] = {"aam": r(m), "anom": r(m - harm_eval(aux[f"aam_{reg}"], t[keep]), 2)}
        for term in ("mtn", "fric"):
            off = tqs.get(reg, {}).get("bias", {}).get(term) or [0.0]
            out[reg][term] = r(q.sel(region=reg, term=term).values[kq] - off[0], 2)
    return out


def add_drag(fc: dict, since: dict, gw: dict) -> None:
    """The gravity-wave torque estimated from the control run (gwd_forecast.py), beside the mountain torque: over the
    forecast, and over the bridge where every one of its days has one."""
    first = gw["first_days"]
    at = {(pd.Timestamp(t) + pd.Timedelta(hours=12)).strftime("%Y-%m-%dT%H:%M"): i for i, t in enumerate(first["init"])}
    rows = [at.get(t) for t in since["torque_valid"]]
    for reg in ("G", "NH", "SH"):
        fc[reg]["gwd"] = gw[reg]
        if None not in rows:
            since[reg]["gwd"] = [first[reg][i] for i in rows]


def drag(e: pd.DataFrame, gw: dict) -> dict:
    """The gravity-wave torque on its own, globe, hemispheres and ranges: ERA5's anomalies of the last DRAG_DAYS days,
    the first days of the runs since, and the newest run's estimate with the 10-90 % range its past errors give."""
    init = stamp(gw["init"])
    first = pd.DatetimeIndex(pd.to_datetime(gw["first_days"]["init"])) + pd.Timedelta(hours=12)
    since = first > e.index[-1] + pd.Timedelta(hours=12)
    norm, win = in_years(e.index, NORMAL), e.index[-DRAG_DAYS:]
    text = lambda t: t.strftime("%Y-%m-%dT%H:%M").tolist()  # noqa: E731
    mids = pd.DatetimeIndex([init + pd.Timedelta(hours=24 * d + 12) for d in range(len(gw["G"]))])
    out = {
        "valid": text(mids),
        "obs_valid": text(win + pd.Timedelta(hours=12)),
        "since": text(first[since]),
        "areas": {},
    }
    for c in ("G", "NH", "SH", *RANGES):
        y = e[f"gwd_{c}"]
        anom = y - harm_eval(harm_fit(e.index[norm], y[norm]), e.index)
        mean, half = np.array(gw[c]), 1.2816 * np.array(gw["s"][c])
        out["areas"][c] = {
            "obs": r(anom[win], 2),
            "since": r(np.array(gw["first_days"][c])[since], 2),
            "mean": r(mean, 2),
            "p10": r(mean - half, 2),
            "p90": r(mean + half, 2),
            "sd": round(float(seasonal_sd(e.index, anom.to_numpy(), norm & anom.notna().to_numpy())(mids[:1])[0]), 3),
        }
    return out


def member_share(tq: dict, offset: dict, anomalies: dict, mids: pd.DatetimeIndex) -> dict:
    """How many of the members put each range's torque one and two standard deviations above and below normal on each
    of the first SHARE_DAYS days (percent), and how often ERA5 1991-2020 was there within SHARE_HALF days of the date: the deviation is
    the year's, and the northern ranges swing more in winter. `differs`: the share beyond one is not the usual one
    (binomial, false discovery rate 5 % over the ranges, days and signs)."""
    out, tests = {"n": 0, "days": SHARE_DAYS, "ranges": {}}, []
    mids = mids[:SHARE_DAYS]
    for c, y in anomalies.items():
        x, sd = np.array(tq["members"][RANGES[c]], float) - offset[c], tq["sd"][RANGES[c]]
        z, usual = x[:, :SHARE_DAYS] / sd, y.to_numpy() / sd
        doy, near = noleap_doy(y.index), []
        for d in noleap_doy(mids):
            gap = np.abs(doy - d)
            near.append(usual[np.minimum(gap, 365 - gap) <= SHARE_HALF])
        rows = {"p10": r(np.percentile(x, 10, axis=0), 2), "p90": r(np.percentile(x, 90, axis=0), 2)}
        for sign, way in (("up", 1), ("down", -1)):
            for k in (1, 2):
                rows[f"{sign}{k}"] = r(100 * (way * z >= k).mean(0), 0)
                rows[f"{sign}{k}_usual"] = r([100 * (way * v >= k).mean() for v in near], 1)
            for i, v in enumerate(near):
                hits = int((way * z[:, i] >= 1).sum())
                tests.append(binomtest(hits, len(z), float((way * v >= 1).mean())).pvalue)
        out["n"], out["ranges"][c] = len(z), rows
    flat, n = fdr(tests), len(mids)
    for i, rows in enumerate(out["ranges"].values()):
        rows["up_differs"], rows["down_differs"] = (
            flat[2 * i * n : (2 * i + 1) * n],
            flat[(2 * i + 1) * n : (2 * i + 2) * n],
        )
    return out


def range_forecasts(e: pd.DataFrame, tq: dict) -> dict:
    """This run's mountain torque by range on ERA5's scale. The run joins the archive of the runs before it; the
    forecasts' standing offset from ERA5 over each range (the mean difference over days 1 to RANGE_LEADS of the last
    OFFSET_RUNS runs, once RANGE_RUNS of them are in ERA5: two models on two terrains, so nearly the same every day) is
    taken off. Also the first day of every run since ERA5 ends, the same way."""
    codes = list(RANGES)
    if any(tq["ranges"].get(RANGES[c]) is None for c in codes):
        return {}
    init = stamp(tq["init"])
    row = pd.DataFrame({c: tq["ranges"][RANGES[c]] for c in codes})
    row.insert(0, "day", np.arange(1, len(row) + 1))
    row.insert(0, "init", init)
    old = pd.read_csv(RANGE_ARCHIVE, parse_dates=["init"]) if RANGE_ARCHIVE.exists() else row.iloc[:0]
    arc = pd.concat([d for d in (old[old.init != init], row) if len(d)]).sort_values(["init", "day"])
    arc.to_csv(RANGE_ARCHIVE, index=False)
    arc = arc[arc.init.isin(sorted(arc.init.unique())[-OFFSET_RUNS:])]
    mid = pd.DatetimeIndex(arc.init + pd.to_timedelta(arc.day * 24 - 12, unit="h"))  # each forecast day's middle
    noon = e.index + pd.Timedelta(hours=12)
    x, x0 = (np.asarray((t - noon[0]) / pd.Timedelta(days=1)) for t in (mid, noon))
    norm = in_years(e.index, NORMAL)
    since = ((arc.day == 1) & (mid > noon[-1]) & (arc.init < init)).to_numpy()
    out = {
        "series": {},
        "offset": {},
        "n_runs": 0,
        "since": {"valid": [t.strftime("%Y-%m-%dT%H:%M") for t in mid[since]], "series": {}},
    }
    normal = {}
    for c in codes:
        y = e[f"rng_{c}"]
        anom = y - harm_eval(harm_fit(e.index[norm], y[norm]), e.index)
        normal[c] = anom[norm]
        era = np.interp(x, x0, anom.to_numpy(), right=np.nan)
        miss = pd.Series(arc[c].to_numpy() - era, index=arc.init)[(arc.day <= RANGE_LEADS).to_numpy()].dropna()
        out["n_runs"] = int(miss.index.nunique())
        off = float(miss.mean()) if out["n_runs"] >= RANGE_RUNS else 0.0
        out["offset"][c] = round(off, 2)
        out["series"][c] = r(row[c].to_numpy() - off, 2)
        out["since"]["series"][c] = r(arc[c].to_numpy()[since] - off, 2)
    if tq.get("members"):
        out["members"] = member_share(tq, out["offset"], normal, mid[(arc.init == init).to_numpy()])
    return out


def run_to_run(offset: dict, aux: dict, n: int = 14) -> dict:
    name, path = ARCHIVES[-1]
    a = xr.open_dataset(path)
    inits = pd.to_datetime(a.init.values)[-n:]
    out = {"model": name, "runs": []}
    for it in inits:
        valid = pd.to_datetime([it + pd.Timedelta(days=int(lead)) for lead in a.lead.values])
        run = {"init": it.strftime("%Y-%m-%dT%HZ"), "valid": [v.strftime("%Y-%m-%dT%H:%M") for v in valid]}
        for reg, key in (("G", "global"), ("NH", "nh"), ("SH", "sh")):
            fcv = a.fc_mean.sel(region=key, init=it).values + offset[key]
            run[key] = r(fcv - harm_eval(aux[f"aam_{reg}"], valid), 2)
        out["runs"].append(run)
    return out


# ── the day-length forecast's track record ──────────────────────────────────
def skill(rot: pd.DataFrame) -> dict:
    """Each archived run's ensemble-mean change in day length (winds only: the archive holds no mass term), by lead,
    against two truths: the IERS's measured tide-free change over the same days, and the change in GFZ's atmospheric
    share (the atmosphere alone). Skill against the departure from normal at the start holding, so that the seasonal
    cycle earns nothing, with a block bootstrap over start dates (BLOCK_DAYS-day blocks); a lead counts only with MIN_BLOCKS blocks and the 95% interval above zero."""
    truths = {
        "lod": (rot.lod_tf.where(rot.flag == "I").dropna(), rot.normal),
        "atm": (rot.atm.dropna(), rot.atm - rot.atm_anom),
    }
    out = {"leads": list(range(1, 16)), "block_days": BLOCK_DAYS}
    for key, (ob, normal) in truths.items():
        out[key] = skill_vs(ob, normal.reindex(ob.index))
    # the model the page shows: the running one once it has a record, else the one before it
    ready = [n for n, _ in reversed(ARCHIVES) if any(any(out[k].get(n, {}).get("significant", ())) for k in truths)]
    out["shown"] = ready[0] if ready else ARCHIVES[-1][0]
    return out


def skill_vs(ob: pd.Series, normal: pd.Series) -> dict:
    t0 = pd.Timestamp("2000-01-01")
    tday = (ob.index - t0).days.to_numpy(dtype=float)

    def at(ts, y=ob):
        x = (ts - t0) / pd.Timedelta(days=1)
        if not len(tday) or x < tday[0] or x > tday[-1]:
            return np.nan
        return float(np.interp(x, tday, y.to_numpy()))

    rows = []
    for name, path in ARCHIVES:
        if not path.exists():
            continue
        a = xr.open_dataset(path)
        g = a.fc_mean.sel(region="global").values  # (init, lead)
        leads = a.lead.values.astype(int)
        for i, it in enumerate(pd.to_datetime(a.init.values)):
            o0 = at(it)
            if not np.isfinite(o0) or not np.isfinite(g[i, 0]):
                continue
            for j, lead in enumerate(leads):
                end = it + pd.Timedelta(days=int(lead))
                oL = at(end) if lead >= 1 else np.nan
                if np.isfinite(oL) and np.isfinite(g[i, j]):
                    rows.append(
                        (name, it, int(lead), K_MR * (g[i, j] - g[i, 0]), oL - o0, at(end, normal) - at(it, normal))
                    )
    out = {}
    if not rows:
        return out
    df = pd.DataFrame(rows, columns=["model", "init", "lead", "fc", "obs", "ref"])
    for name, d in df.groupby("model"):
        res = {
            "n_runs": int(d.init.nunique()),
            "first": d.init.min().strftime("%Y-%m-%d"),
            "last": d.init.max().strftime("%Y-%m-%d"),
        }
        blk = ((d.init - d.init.min()) / pd.Timedelta(days=BLOCK_DAYS)).astype(int).to_numpy()
        cols = {k: [] for k in ("ss", "lo", "hi", "p", "r", "rmse", "rmse_persist", "n")}
        for lead in range(1, 16):
            m = (d.lead == lead).to_numpy()
            f, o, ref, b = d.fc.to_numpy()[m], d.obs.to_numpy()[m], d.ref.to_numpy()[m], blk[m]
            ub = np.unique(b)
            if len(ub) < MIN_BLOCKS:
                for k in cols:
                    cols[k].append(None)
                continue
            idx = {k: np.flatnonzero(b == k) for k in ub}
            boots = []
            for _ in range(BOOT):
                pick = np.concatenate([idx[k] for k in RNG.choice(ub, len(ub))])
                boots.append(1 - np.mean((f[pick] - o[pick]) ** 2) / np.mean((ref[pick] - o[pick]) ** 2))
            ql, qh = np.percentile(boots, [2.5, 97.5])
            cols["ss"].append(round(float(1 - np.mean((f - o) ** 2) / np.mean((ref - o) ** 2)), 3))
            cols["lo"].append(round(float(ql), 3))
            cols["hi"].append(round(float(qh), 3))
            cols["p"].append(boot_p(boots))
            cols["r"].append(round(float(np.corrcoef(f, o)[0, 1]), 3))
            cols["rmse"].append(round(float(np.sqrt(np.mean((f - o) ** 2))), 4))
            cols["rmse_persist"].append(round(float(np.sqrt(np.mean((ref - o) ** 2))), 4))
            cols["n"].append(len(f))
        res.update(cols)
        res["significant"] = fdr(cols["p"], [x is not None and x > 0 for x in cols["ss"]])
        out[name] = res
    return out


def vs_bulletin_a(rot: pd.DataFrame) -> dict:
    """The IFS-ENS day-length forecast against the IERS's own (Bulletin A, whose predictions take in NCEP's
    angular-momentum forecasts), both scored on the change in the final (Bulletin B) day length from day s+1 to s+1+L,
    s the Bulletin A issue's last observed day and s+1 the 00 UTC run's start (Bulletin A comes out later that day).
    IFS-ENS: ensemble-mean winds term, as skill(). Per lead: rms errors and the IFS-ENS mean-square error against
    Bulletin A's, 1 - mse_ifs / mse_a, with a block bootstrap over issues (BLOCK_DAYS); a lead counts with MIN_BLOCKS
    blocks, and differs only where the 95% interval leaves zero."""
    name, path = ARCHIVES[-1]
    if not PRED_ARCHIVE.exists() or not path.exists():
        return {}
    pa = pd.read_csv(PRED_ARCHIVE, parse_dates=["issue", "date"])
    truth = rot.lod_b.dropna()
    a = xr.open_dataset(path)
    g = a.fc_mean.sel(region="global")
    inits = pd.to_datetime(a.init.values)
    leads = a.lead.values.astype(int)
    rows = []
    for s, p in pa.groupby("issue"):
        start = s + pd.Timedelta(days=1)
        if start not in inits:
            continue
        pred = p.set_index("date").lod_tf
        fi = g.sel(init=start).values
        for L in range(1, 15):
            d1 = start + pd.Timedelta(days=L)
            j0, j1 = np.flatnonzero(leads == 0), np.flatnonzero(leads == L)
            vals = (pred.get(start), pred.get(d1), truth.get(start), truth.get(d1))
            if not len(j0) or not len(j1) or any(v is None or not np.isfinite(v) for v in vals):
                continue
            rows.append((s, L, vals[1] - vals[0], K_MR * (fi[j1[0]] - fi[j0[0]]), vals[3] - vals[2]))
    out = {"model": name, "leads": list(range(1, 15)), "block_days": BLOCK_DAYS, "n_issues": int(pa.issue.nunique())}
    if not rows:
        return out
    df = pd.DataFrame(rows, columns=["issue", "lead", "a", "ifs", "obs"])
    out.update(first=df.issue.min().strftime("%Y-%m-%d"), last=df.issue.max().strftime("%Y-%m-%d"))
    blk = ((df.issue - df.issue.min()) / pd.Timedelta(days=BLOCK_DAYS)).astype(int).to_numpy()
    cols = {k: [] for k in ("rmse_a", "rmse_ifs", "gain", "lo", "hi", "p", "n")}
    for L in out["leads"]:
        m = (df.lead == L).to_numpy()
        ea, ei, b = (df.a - df.obs).to_numpy()[m] ** 2, (df.ifs - df.obs).to_numpy()[m] ** 2, blk[m]
        ub = np.unique(b)
        if len(ub) < MIN_BLOCKS:
            for k in cols:
                cols[k].append(None)
            continue
        idx = {k: np.flatnonzero(b == k) for k in ub}
        boots = []
        for _ in range(BOOT):
            pick = np.concatenate([idx[k] for k in RNG.choice(ub, len(ub))])
            boots.append(1 - ei[pick].mean() / ea[pick].mean())
        ql, qh = np.percentile(boots, [2.5, 97.5])
        cols["rmse_a"].append(round(float(np.sqrt(ea.mean())), 4))
        cols["rmse_ifs"].append(round(float(np.sqrt(ei.mean())), 4))
        cols["gain"].append(round(float(1 - ei.mean() / ea.mean()), 3))
        cols["lo"].append(round(float(ql), 3))
        cols["hi"].append(round(float(qh), 3))
        cols["p"].append(boot_p(boots))
        cols["n"].append(int(m.sum()))
    out.update(cols)
    out["significant"] = fdr(cols["p"])
    return out


# ── the torque forecasts against ERA5 ────────────────────────────────────────
def torque_skill(e: pd.DataFrame, aux: dict) -> dict:
    """The IFS-ENS forecasts of the surface torques against ERA5. Each archived 00 UTC run's ensemble-mean mountain
    and friction torque anomalies, forecast day d being calendar day d-1 after the start, are summed over the first L
    days into the day length they add (US_PER_HADLEY: a torque spins the atmosphere up and the Earth down), and set
    against ERA5's anomalies (on its 1991-2020 normals, as the budget) summed over the same days. Per region and L:
    the skill 1 - MSE / mean(ERA5^2) (0 = no better than the normal), the rms error in microseconds, both with 95%
    intervals from resampling 10-day blocks of runs, and whether the mountain or the friction error is the larger
    (their mean-square gap on the same resamples). Also the newest run with all its days in ERA5, day by day.
    The forecasts carry a standing offset from ERA5 (`bias`, Hadley by forecast day): each run is scored with the
    mean error of the runs outside its own block taken off."""
    parts = [xr.open_dataset(p)["anom"].load() for p in TQ_ARCHIVES if p.exists()]
    if not parts:
        return {}
    a = xr.concat(parts, "init")
    a = a.isel(init=~a.get_index("init").duplicated()).sortby("init")  # a live run wins over its backfilled copy
    a = a.isel(init=pd.to_datetime(a.init.values).hour == 0).transpose("init", "region", "term", "day")
    inits = pd.to_datetime(a.init.values)
    if not len(inits):  # 12 UTC runs only so far
        return {}
    nday = a.sizes["day"]
    after = pd.to_timedelta(np.arange(nday), unit="D")

    blk = ((inits - inits.min()) / pd.Timedelta(days=BLOCK_DAYS)).astype(int).to_numpy()
    onehot = (blk[:, None] == np.unique(blk)[None]).astype(float)  # [init, block]
    bias = {}

    def summed(reg, t):  # forecast and ERA5, (init, L): the day length the first L days' torque adds, microseconds
        ob = e[f"{t}_{reg}"] - harm_eval(aux[f"{t}_{reg}"], e.index)
        o = np.stack([ob.reindex(it + after).to_numpy() for it in inits])
        f = a.sel(region=reg, term=t).values
        # the forecast's standing offset from ERA5 at each lead (two models on two terrains; most of it went when the
        # forecast's torque moved to the model's own terrain): removed with the mean error of the runs outside the
        # run's own 10-day block
        d = np.where(np.isfinite(o), f - o, np.nan)
        tot, cnt = np.nansum(d, axis=0), np.isfinite(d).sum(axis=0)
        bsum, bcnt = onehot.T @ np.nan_to_num(d), onehot.T @ np.isfinite(d)  # [block, day]
        out = (tot[None] - bsum) / np.maximum(cnt[None] - bcnt, 1)
        bias[reg, t] = tot / np.maximum(cnt, 1)
        f = f - onehot @ out
        return np.cumsum(f, axis=1) * US_PER_HADLEY, np.cumsum(o, axis=1) * US_PER_HADLEY

    stat = ("ss", "lo", "hi", "rms", "rms_lo", "rms_hi")
    out = {"model": "IFS-ENS", "leads": list(range(1, nday + 1))}
    for reg in ("G", "NH", "SH"):
        f, o = {}, {}
        for t in ("mtn", "fric"):
            f[t], o[t] = summed(reg, t)
        f["both"], o["both"] = f["mtn"] + f["fric"], o["mtn"] + o["fric"]
        res = {t: {k: [None] * nday for k in stat} for t in f}
        res["gap"], res["n_runs"] = [None] * nday, [0] * nday
        ps = {t: [None] * nday for t in f}
        gap = [(None, None)] * nday  # (p, the term with the larger error)
        for j in range(nday):
            ok = np.isfinite(o["both"][:, j]) & np.isfinite(f["both"][:, j])
            res["n_runs"][j] = int(ok.sum())
            ub, b = np.unique(blk[ok], return_inverse=True)
            if len(ub) < MIN_BLOCKS:
                continue
            picks = RNG.integers(0, len(ub), size=(BOOT, len(ub)))
            n = np.bincount(b, minlength=len(ub)).astype(float)
            se = {}
            for t in f:
                se[t] = np.bincount(b, weights=(f[t][ok, j] - o[t][ok, j]) ** 2, minlength=len(ub))
                so = np.bincount(b, weights=o[t][ok, j] ** 2, minlength=len(ub))
                ss_b = 1 - se[t][picks].sum(1) / so[picks].sum(1)
                rms_b = np.sqrt(se[t][picks].sum(1) / n[picks].sum(1))
                vals = (1 - se[t].sum() / so.sum(), *np.percentile(ss_b, [2.5, 97.5]))
                vals += (np.sqrt(se[t].sum() / n.sum()), *np.percentile(rms_b, [2.5, 97.5]))
                for k, v in zip(stat, vals):
                    res[t][k][j] = round(float(v), 3)
                ps[t][j] = boot_p(ss_b)
            gb = (se["mtn"] - se["fric"])[picks].sum(1) / n[picks].sum(1)
            gap[j] = (boot_p(gb), "mtn" if np.median(gb) > 0 else "fric")
        # the region's figure: every term and day held to one false discovery rate, and the gap row to another
        terms = list(f)
        flat = fdr(
            [x for t in terms for x in ps[t]],
            [x is not None and x > 0 for t in terms for x in res[t]["ss"]],
        )
        for i, t in enumerate(terms):
            res[t]["significant"] = flat[i * nday : (i + 1) * nday]
        res["gap"] = [w if k else None for k, (_, w) in zip(fdr([g[0] for g in gap]), gap)]  # whose error is larger
        res["bias"] = {t: r(bias[reg, t], 2) for t in ("mtn", "fric")}  # Hadley, forecast less ERA5, by forecast day
        out[reg] = res

    ob = summed("G", "mtn")[1] + summed("G", "fric")[1]  # ERA5's days, the same for every region
    seen = inits[np.isfinite(ob[:, 0])]
    if len(seen):
        out["first"], out["last_init"] = seen[0].strftime("%Y-%m-%d"), seen[-1].strftime("%Y-%m-%d")
    done = np.flatnonzero(np.isfinite(ob[:, -1]))
    if len(done):  # the newest run with every day in ERA5
        i = done[-1]
        last = {"init": inits[i].strftime("%Y-%m-%d"), "end": days(inits[i] + after + pd.Timedelta(days=1))}
        for reg in ("G", "NH", "SH"):
            last[reg] = {}
            for t in ("mtn", "fric"):
                fc_s, ob_s = summed(reg, t)
                last[reg][f"fc_{t}"], last[reg][f"obs_{t}"] = r(fc_s[i], 1), r(ob_s[i], 1)
        out["last"] = last
    return out


# ── the day length against the atmosphere ────────────────────────────────────
def explained(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """The share of the variance of `a` that `b` accounts for on the 1:1 line, along the last axis, NaN-aware."""
    return 1 - np.nanvar(a - b, axis=-1) / np.nanvar(a, axis=-1)


def block_picks(length: int, span: int, nb: int):
    """BOOT moving-block resamples of a series: nb blocks of `span` steps, as index arrays, 250 at a time (that keeps
    the index array small)."""
    for k in range(0, BOOT, 250):
        starts = RNG.integers(0, length - span + 1, size=(min(250, BOOT - k), nb))
        yield (starts[:, :, None] + np.arange(span)).reshape(len(starts), -1)


def agreement(dx: np.ndarray, dy: np.ndarray, n: int) -> dict | None:
    """How well the atmosphere's n-day changes `dy` account for the measured ones `dx` (daily, one calendar, NaN where
    missing): the share of the measured variance they explain on the 1:1 line (no fitted slope), the correlation, the
    slope of measured on atmosphere and the rms of the measured change and of what is left. The 95% interval is a
    moving-block bootstrap over calendar blocks of max(CHECK_BLOCK, 2n) days; None with fewer than MIN_BLOCKS."""
    ok = np.isfinite(dx) & np.isfinite(dy)
    span = max(CHECK_BLOCK, 2 * n)
    nb = len(dx) // span
    if nb < MIN_BLOCKS or ok.sum() < nb * span // 2:
        return None
    x, y = np.where(ok, dx, np.nan), np.where(ok, dy, np.nan)
    vals = [explained(x[pick], y[pick]) for pick in block_picks(len(dx), span, nb)]
    lo, hi = np.percentile(np.concatenate(vals), [2.5, 97.5])
    a, b = x[ok], y[ok]
    return {
        "ve": round(float(explained(a, b)), 3),
        "lo": round(float(lo), 3),
        "hi": round(float(hi), 3),
        "r": round(float(np.corrcoef(a, b)[0, 1]), 3),
        "slope": round(float(np.cov(a, b)[0, 1] / np.var(b, ddof=1)), 3),
        "rms_lod": round(float(np.std(a)), 4),
        "rms_resid": round(float(np.std(a - b)), 4),
        "n": int(ok.sum()),
        "p": boot_p(np.concatenate(vals)),
        "significant": bool(lo > 0),  # this test alone; check() holds each figure's tests to FDR_Q
    }


def check(rot: pd.DataFrame) -> dict:
    """The measured day length's changes against the atmosphere's (GFZ) over the same days: by lag since GFZ begins
    and over the last year of IERS final values, and year by year at CHECK_N days. The truth is Bulletin B, the IERS
    final values: Bulletin A's combination took in atmospheric angular momentum until February 2010. Changes, not
    levels, so the page's normal plays no part."""
    x, y = rot.lod_b, rot.atm
    both = x.notna() & y.notna()
    if both.sum() < 365:
        return {}
    first, last = x.index[both][0], x.index[x.notna()][-1]
    keep = (rot.index >= first) & (rot.index <= last)
    windows = {"all": keep, "year": keep & (rot.index > last - pd.Timedelta(days=365))}
    out = {"truth": "IERS Bulletin B", "lags": list(CHECK_LAGS), "n_head": CHECK_N}
    for key, m in windows.items():
        res = {"first": rot.index[m & both][0].strftime("%Y-%m-%d"), "last": last.strftime("%Y-%m-%d")}
        cols = {k: [] for k in ("ve", "lo", "hi", "r", "slope", "rms_lod", "rms_resid", "n", "p")}
        for n in CHECK_LAGS:
            g = agreement(x.diff(n)[m].to_numpy(), y.diff(n)[m].to_numpy(), n)
            for k in cols:
                cols[k].append(g[k] if g else None)
        cols["significant"] = fdr(cols["p"], [v is not None and v > 0 for v in cols["ve"]])
        res.update(cols)
        out[key] = res
    i = CHECK_LAGS.index(CHECK_N)
    out["now"] = {k: out["year"][k][i] for k in ("ve", "lo", "hi", "r", "rms_resid", "significant")}
    years = {k: [] for k in ("year", "ve", "lo", "hi", "r", "p")}
    dx, dy = x.diff(CHECK_N), y.diff(CHECK_N)
    for yr in range(first.year, last.year + 1):
        m = keep & (rot.index.year == yr)
        g = agreement(dx[m].to_numpy(), dy[m].to_numpy(), CHECK_N) if m.sum() >= 240 else None
        if g:
            years["year"].append(yr)
            for k in ("ve", "lo", "hi", "r", "p"):
                years[k].append(g[k])
    years["significant"] = fdr(years["p"], [v > 0 for v in years["ve"]])
    out["years"] = years
    return out


# ── oceans and land water ────────────────────────────────────────────────────
def matched(s: pd.Series) -> pd.Series:
    """A daily series over the day length's two days: the mean of days d-1 and d."""
    return (s + s.shift(1)) / 2


def breaks(s: pd.Series) -> pd.DatetimeIndex:
    """Days on which a daily series jumps: a one-day change beyond STEP_SIGMA robust standard deviations."""
    d = s.diff()
    sig = 1.4826 * np.nanmedian(np.abs(d - np.nanmedian(d)))
    return s.index[(d.abs() > STEP_SIGMA * sig).to_numpy()] if sig > 0 else s.index[:0]


def compare(dx: np.ndarray, dys: dict, n: int) -> dict | None:
    """agreement() for several candidate series at once, in order, on the days all of them have, with the gain of each
    over the one before it from the same bootstrap resamples (paired)."""
    ok = np.isfinite(dx) & np.all([np.isfinite(v) for v in dys.values()], axis=0)
    span = max(CHECK_BLOCK, 2 * n)
    nb = len(dx) // span
    if nb < MIN_BLOCKS or ok.sum() < nb * span // 2:
        return None
    x = np.where(ok, dx, np.nan)
    ys = {k: np.where(ok, v, np.nan) for k, v in dys.items()}
    boots = {k: [] for k in ys}
    for pick in block_picks(len(dx), span, nb):
        for k, y in ys.items():
            boots[k].append(explained(x[pick], y[pick]))
    boots = {k: np.concatenate(v) for k, v in boots.items()}
    a = x[ok]
    out = {"n": int(ok.sum()), "rms_lod": round(float(np.std(a)), 4)}
    prev = None
    for k, y in ys.items():
        b = y[ok]
        ve = float(explained(a, b))
        lo, hi = np.percentile(boots[k], [2.5, 97.5])
        out[k] = {
            "ve": round(ve, 4),
            "lo": round(float(lo), 4),
            "hi": round(float(hi), 4),
            "slope": round(float(np.cov(a, b)[0, 1] / np.var(b, ddof=1)), 3),
            "rms_resid": round(float(np.std(a - b)), 4),
        }
        if prev is not None:
            g = boots[k] - boots[prev]
            glo, ghi = np.percentile(g, [2.5, 97.5])
            out[k]["gain"] = round(ve - out[prev]["ve"], 4)
            out[k]["gain_lo"], out[k]["gain_hi"] = round(float(glo), 4), round(float(ghi), 4)
            out[k]["gain_p"] = boot_p(g)  # water() holds every lag's gain to FDR_Q
        prev = k
    return out


def water(rot: pd.DataFrame) -> dict:
    """What the oceans, land water and sea level add to the atmosphere in accounting for the measured day length
    (Bulletin B), from GFZ's mass-conserving ESMGFZ v2 set, atmosphere included, so the steps differ only by the
    water: by lag as in check(), and over the year as the seasonal cycle the atmosphere leaves (measured less the
    atmosphere, less its centred 365-day mean, by calendar month) against the water's, with intervals from resampling
    whole years. A change or a 365-day window across a break in any series is left out."""
    if not WATER_TAB.exists():
        return {}
    w = pd.read_csv(WATER_TAB, parse_dates=["date"]).set_index("date").reindex(rot.index)

    def part(*cols):
        return sum(w.get(c, 0.0) for c in cols)

    raw = {
        "atm": part("atm_mass", "atm_motion"),
        "ocn": part("ocn_mass", "ocn_motion"),
        "hyd": part("hyd_mass", "hyd_motion"),
        "slam": part("slam_mass"),
    }
    found = [(k, d) for k, v in raw.items() for d in breaks(v)]
    brk = pd.Series(0.0, index=rot.index)
    for _, d in found:  # a break on day d moves the two-day means of d and d+1
        brk[brk.index.isin([d, d + pd.Timedelta(days=1)])] = 1.0
    cum = brk.cumsum()
    m = {k: matched(v) for k, v in raw.items()}
    steps = {"atm": m["atm"], "ocn": m["atm"] + m["ocn"], "all": m["atm"] + m["ocn"] + m["hyd"] + m["slam"]}
    x = rot.lod_b
    have = x.notna() & steps["all"].notna()
    if have.sum() < 3 * 365:
        return {}
    first, last = x.index[have][0], x.index[have][-1]
    span = (rot.index >= first) & (rot.index <= last)
    out = {"first": first.strftime("%Y-%m-%d"), "last": last.strftime("%Y-%m-%d"), "lags": list(CHECK_LAGS)}
    out["breaks"] = [{"part": k, "date": d.strftime("%Y-%m-%d")} for k, d in found]
    rows = {k: {f: [] for f in ("ve", "lo", "hi", "slope", "gain", "gain_lo", "gain_hi", "gain_p")} for k in steps}
    for n in CHECK_LAGS:
        clean_n = (cum.diff(n) == 0).to_numpy() & span
        dx = np.where(clean_n, x.diff(n).to_numpy(), np.nan)
        g = compare(dx, {k: v.diff(n).to_numpy() for k, v in steps.items()}, n)
        for k in steps:
            for f in rows[k]:
                v = g[k].get(f) if g else None
                rows[k][f].append(v)
    gains = [k for k in steps if any(v is not None for v in rows[k]["gain_p"])]  # every step after the first
    flat = fdr(
        [v for k in gains for v in rows[k]["gain_p"]],
        [v is not None and v > 0 for k in gains for v in rows[k]["gain"]],
    )
    for k in steps:
        rows[k]["gain_sig"] = [False] * len(CHECK_LAGS)
    for i, k in enumerate(gains):
        rows[k]["gain_sig"] = flat[i * len(CHECK_LAGS) : (i + 1) * len(CHECK_LAGS)]
    out.update(rows)

    # over the year
    half = 182
    near = (cum.shift(-half) - cum.shift(half + 1)).fillna(1).to_numpy() > 0  # a break within half a year
    yr = {
        "resid": x - m["atm"],
        "water": m["ocn"] + m["hyd"] + m["slam"],
        "ocn": m["ocn"],
        "land": m["hyd"] + m["slam"],
    }
    an = {k: (v - v.rolling(365, center=True, min_periods=330).mean()).where(~near & span) for k, v in yr.items()}
    tab = pd.DataFrame(an)
    tab["y"], tab["mo"] = tab.index.year, tab.index.month
    cnt = tab.groupby(["y", "mo"]).count().min(axis=1).unstack()
    mon = {k: tab.groupby(["y", "mo"])[k].mean().unstack() for k in yr}
    good = (cnt >= 20).all(axis=1)  # years with every month at least 20 days of every series
    years = good.index[good]
    if len(years) < 8:
        return out
    arr = {k: mon[k].loc[years].to_numpy() for k in yr}  # (year, month)
    picks = RNG.integers(0, len(years), size=(BOOT, len(years)))
    bm = {k: arr[k][picks].mean(axis=1) for k in yr}  # (BOOT, month)

    def share(r, wv):
        return 1 - np.var(r - wv, axis=-1) / np.var(r, axis=-1)

    clim = {k: arr[k].mean(axis=0) for k in yr}
    ve_b = share(bm["resid"], bm["water"])
    lo, hi = np.percentile(ve_b, [2.5, 97.5])
    season = {"years": [int(years[0]), int(years[-1])], "n_years": len(years)}
    for k in yr:
        season[k] = r(clim[k], 4)
        season[k + "_lo"], season[k + "_hi"] = (r(q, 4) for q in np.percentile(bm[k], [2.5, 97.5], axis=0))
    season.update(
        ve=round(float(share(clim["resid"], clim["water"])), 3),
        lo=round(float(lo), 3),
        hi=round(float(hi), 3),
        significant=bool(lo > 0),
        range_resid=round(float(np.ptp(clim["resid"])), 4),
        range_water=round(float(np.ptp(clim["water"])), 4),
    )
    out["season"] = season
    return out


# ── El Nino ──────────────────────────────────────────────────────────────────
def boot_fit(x: np.ndarray, y: np.ndarray, block: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """BOOT moving-block resamples of the least-squares slope and intercept of y on x, and of their correlation."""
    idx = np.concatenate(list(block_picks(len(x), block, len(x) // block)))
    xb, yb = x[idx], y[idx]
    xa, ya = xb - xb.mean(axis=1, keepdims=True), yb - yb.mean(axis=1, keepdims=True)
    sxy, sxx, syy = (xa * ya).sum(axis=1), (xa**2).sum(axis=1), (ya**2).sum(axis=1)
    slope = sxy / sxx
    return slope, yb.mean(axis=1) - slope * xb.mean(axis=1), sxy / np.sqrt(sxx * syy)


def enso(rot: pd.DataFrame) -> dict:
    """The atmosphere's push on the day length (GFZ less its seasonal cycle, monthly means of months with 20 days or
    more) against Nino-3.4 (the ENSO pages' monthly anomaly). The link is fitted on the years before the current El
    Nino, so that event is held out: the same-month regression and correlation, and correlations at lags, with
    moving-block bootstrap intervals (ENSO_BLOCK months). The big El Ninos are lined up from January of their onset
    year; the current one is set against what Nino-3.4 alone predicts (the fit plus the 95% range of its held-out
    residuals, each year's from a fit without that year). Since its onset (the first month at +0.5 or more) its mean
    departure is ranked among every span of that length in the fit years."""
    if not NINO.exists():
        return {}
    nh = json.loads(NINO.read_text())
    months = pd.to_datetime([m + "-01" for m in nh["months"]])
    n34 = pd.Series(nh["series"]["nino34"]["anom"], index=months, dtype=float)
    daily = rot.atm_anom
    atm = daily.resample("MS").mean().where(daily.resample("MS").count() >= 20)
    df = pd.DataFrame({"atm": atm, "n34": n34}).loc[atm.first_valid_index() : atm.last_valid_index()]
    events = [e for e in nh["events"] if e.get("default") and e["onset"] >= df.index[0].year]
    cur = events[-1] if events and events[-1].get("peakOni") is None else None  # still developing
    held = pd.Timestamp(cur["onset"], 1, 1) if cur else df.index[-1] + pd.offsets.MonthBegin(1)
    fit = df[df.index < held].dropna()
    if len(fit) // ENSO_BLOCK < MIN_BLOCKS:
        return {}
    x, y = fit.n34.to_numpy(), fit.atm.to_numpy()
    slope, icpt = np.polyfit(x, y, 1)
    sb, ib, rb = boot_fit(x, y, ENSO_BLOCK)
    grid = np.linspace(min(x.min(), df.n34.min()), max(x.max(), df.n34.max()), 25)
    band = np.percentile(ib[:, None] + sb[:, None] * grid[None], [2.5, 97.5], axis=0)
    r_lo, r_hi = np.percentile(rb, [2.5, 97.5])
    s_lo, s_hi = np.percentile(sb, [2.5, 97.5])
    out = {
        "fit": [int(fit.index[0].year), int(fit.index[-1].year)],
        "n": len(fit),
        "r": round(float(np.corrcoef(x, y)[0, 1]), 3),
        "r_lo": round(float(r_lo), 3),
        "r_hi": round(float(r_hi), 3),
        "slope": round(float(slope), 4),
        "slope_lo": round(float(s_lo), 4),
        "slope_hi": round(float(s_hi), 4),
        "significant": bool(r_lo > 0),
        "line": {"x": r(grid, 2), "y": r(icpt + slope * grid, 4), "lo": r(band[0], 4), "hi": r(band[1], 4)},
        "scatter": {"n34": r(x, 2), "atm": r(y), "t": [d.strftime("%Y-%m") for d in fit.index]},
    }

    lag = {k: [] for k in ("r", "lo", "hi", "p")}
    before = df[df.index < held]
    for k in ENSO_LAGS:  # positive k: Nino-3.4 leads
        pair = pd.DataFrame({"x": before.n34.shift(k), "y": before.atm}).dropna().to_numpy()
        rb = boot_fit(pair[:, 0], pair[:, 1], ENSO_BLOCK)[2]
        lo, hi = np.percentile(rb, [2.5, 97.5])
        lag["r"].append(round(float(np.corrcoef(pair[:, 0], pair[:, 1])[0, 1]), 3))
        lag["lo"].append(round(float(lo), 3))
        lag["hi"].append(round(float(hi), 3))
        lag["p"].append(boot_p(rb))
    lag["sig"] = fdr(lag["p"])
    out["lags"] = {"k": list(ENSO_LAGS), **lag}

    resid = pd.Series(np.nan, index=fit.index)
    for yr in sorted(set(fit.index.year)):
        mine = fit.index.year == yr
        b1, b0 = np.polyfit(x[~mine], y[~mine], 1)
        resid[mine] = y[mine] - (b0 + b1 * x[mine])
    q_lo, q_hi = np.percentile(resid, [2.5, 97.5])
    out["events"] = []
    for e in events:
        ev = df.reindex(pd.date_range(pd.Timestamp(e["onset"], 1, 1), periods=18, freq="MS"))
        item = {
            "label": e["label"].replace(" (current)", ""),
            "year": int(e["onset"]),
            "current": e is cur,
            "atm": r(ev.atm),
            "n34": r(ev.n34, 2),
        }
        if e is cur:
            pred = icpt + slope * ev.n34
            item.update(pred=r(pred, 4), pred_lo=r(pred + q_lo, 4), pred_hi=r(pred + q_hi, 4))
        out["events"].append(item)

    now = df[df.index >= held].dropna()
    on = now.index[now.n34 >= 0.5]
    if len(on):
        since = now[now.index >= on[0]]
        k, push = len(since), float(since.atm.mean())
        dep = float((since.atm - (icpt + slope * since.n34)).mean())
        spans = resid.rolling(k).mean().dropna()
        ahead = spans[spans >= dep]
        p = (len(ahead) + 1) / (len(spans) + 1)
        out["onset"] = {
            "month": on[0].strftime("%Y-%m"),
            "last": since.index[-1].strftime("%Y-%m"),
            "months": k,
            "push": round(push, 3),
            "push_rank": int((fit.atm.rolling(k).mean() > push).sum()) + 1,
            "departure": round(dep, 3),
            "p": round(p, 3),
            "significant": bool(p < 0.05),
            "ahead_years": sorted({int(d.year) for d in ahead.index}),
        }
    return out


# ── the spin-up meter ────────────────────────────────────────────────────────
def meter(bud: dict) -> dict | None:
    fc = bud.get("fc")
    if not fc:
        return None
    out = {"us_per_hadley": round(US_PER_HADLEY, 3)}
    for reg in ("G", "NH", "SH"):
        d = fc[reg]["dmdt"]
        out[reg] = {"now": d["mean"][0], "p10": d["p10"][0], "p90": d["p90"][0], "clim": d["clim"][0], "sd": d["sd"][0]}
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--members", help="aam.py --members-out")
    ap.add_argument("--phase", help="aam_phase.py --json-out")
    ap.add_argument("--torque", help="torque_forecast.py --series-out")
    ap.add_argument("--gwd", help="gwd_forecast.py --out")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    def load(p):
        return json.loads(Path(p).read_text()) if p and Path(p).exists() else None

    fc, ph, tq, gw = load(a.members), load(a.phase), load(a.torque), load(a.gwd)
    init = stamp(fc["init"]) if fc else pd.Timestamp.now().normalize()
    until = init + pd.Timedelta(days=16)

    lod, rot = length_of_day(init, until)
    e = era5()
    offset = winds_offset(e)
    for key, off in offset.items() if fc else ():  # the forecast's winds on ERA5's scale
        fc[key]["mr"] = (np.asarray(fc[key]["mr"], dtype=float) + off).tolist()
    bud, aux = budget(e, fc, tq)
    tqs = torque_skill(e, aux)
    for reg in ("G", "NH", "SH"):  # the forecast torques drawn in the budget lose the same standing offset
        for t in ("mtn", "fric"):
            off = tqs.get(reg, {}).get("bias", {}).get(t)
            cur = (bud.get("fc") or {}).get(reg, {}).get(t)
            if off and cur and len(off) == len(cur):
                bud["fc"][reg][t] = [None if v is None else round(v - b, 2) for v, b in zip(cur, off)]
                bud["fc"]["offset_removed"] = True
    if tq:
        fixed = range_forecasts(e, tq)
        for k in ("offset", "n_runs", "since", "members"):
            bud["ranges_fc"][k] = fixed.get(k)
        bud["ranges_fc"]["series"] = fixed.get("series") or bud["ranges_fc"]["series"]
    since = bridge(e, offset, aux, tqs, init)
    if gw and fc and stamp(gw["init"]) == init:
        add_drag(bud["fc"], since, gw)
        bud["drag"] = drag(e, gw)
    doc = {
        "made": pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%d %H:%M UTC"),
        "init": fc["init"] if fc else None,
        "model": fc["model"] if fc else None,
        "k": {
            "ms_per_1e25_wind": round(K_MR, 4),
            "ms_per_1e25_mass": round(K_MM, 4),
            "ppb_per_ms": round(PPB_PER_MS, 3),
        },
        "lod": lod,
        "absolute": absolute(e, fc, aux),
        "weeks": weeks(e, aux),
        "record": record(e),
        "bridge": since,
        "budget": bud,
        "meter": meter(bud),
        "lod_fc": lod_forecast(fc, rot) if fc else {},
        "runs": run_to_run(offset, aux),
        "skill": skill(rot),
        "vs_bulletin_a": vs_bulletin_a(rot),  # not drawn yet: the page gets a view once leads are significant
        "torque_skill": tqs,
        "check": check(rot),
        "water": water(rot),
        "enso": enso(rot),
        "surge": json.loads(SURGE.read_text()) if SURGE.exists() else {},
    }
    if ph:
        keep = slice(None, None, 2)  # every 3 degrees
        doc["zonal"] = {
            "lat": ph["lat"][keep],
            "unit": ph["unit"],
            "obs_t": ph["obs_t"],
            "obs": [row[keep] for row in ph["obs"]],
            "fc_t": ph["fc_t"],
            "fc": [row[keep] for row in ph["fc"]],
        }
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(clean(doc), separators=(",", ":"), allow_nan=False))
    print(f"wrote {a.out} ({Path(a.out).stat().st_size / 1e3:.0f} kB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
