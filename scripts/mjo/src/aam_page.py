#!/usr/bin/env python3
"""The angular-momentum page's data (aam.html): length of day, the hemispheric budget, the mountain ranges, AAM by
latitude, the phase orbits, the run-to-run view, the length-of-day forecast's own track record, the test of the
measured day length against the atmosphere, what the oceans and land water add, and El Nino's push, in one JSON.

Inputs, nothing fetched here:
  earth_rotation.csv.gz        IERS length of day (raw, tide-free; I/P) and GFZ's atmospheric share (earth_rotation.py)
  torque_daily_era5.csv.gz     ERA5 daily budget 1959 -> 2026-10-03 (torque_history_era5.py, torque-history.yml)
  torque_daily_recent.csv.gz   the same, extended every run to the latest ERA5T day (--append --start auto)
  --members                    this run's IFS-ENS members (aam.py --members-out)
  --phase                      the by-latitude and orbit fragment (aam_phase.py --json-out)
  --torque                     the torque forecast (torque_map_anim.py: torque_ranges.json)
  aam_forecast_archive{,_ifs}.nc  every archived run's ensemble-mean AAM (AIFS-ENS to 2026-10-16, IFS-ENS since)
  torque_forecast_{archive,backfill}_ifs.nc  IFS-ENS runs' daily mountain and friction torque anomalies
  earth_rotation_water.csv.gz  GFZ ESMGFZ v2 atmosphere, ocean, land water and sea level (earth_rotation.py --water)
  mtn_cold_surge.json          winter temperature composites around strong Rockies and Himalaya torque days
  nino_history.json            the ENSO pages' monthly Nino-3.4 and El Nino events (assets/sst/data)
  enso_forecast.json, lod_outlook_hindcast.csv  the seasonal models' Nino-3.4: this month's issue (assets/sst/data)
                               and their 1993-2016 hindcasts (build_lod_outlook_hindcast.py), for the outlook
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
import itertools
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from doycal import noleap_doy
from quantmet.stats import benjamini_hochberg

REF = Path(__file__).resolve().parent.parent / "data" / "reference"
ROT = REF / "earth_rotation.csv.gz"
HIST = REF / "torque_daily_era5.csv.gz"
RECENT = REF / "torque_daily_recent.csv.gz"
ARCHIVES = (("AIFS-ENS", REF / "aam_forecast_archive.nc"), ("IFS-ENS", REF / "aam_forecast_archive_ifs.nc"))
# IFS-ENS runs' daily torque anomalies (torque_map_anim.py): the live runs, then the past ones torque-backfill.yml added
TQ_ARCHIVES = (REF / "torque_forecast_archive_ifs.nc", REF / "torque_forecast_backfill_ifs.nc")
AAM_CLIM = REF / "aam_clim.nc"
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
LOD_NORMAL = (1993, 2020)  # the IERS series starts in 1992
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
OUTLOOK_HC = REF / "lod_outlook_hindcast.csv"  # the seasonal models' Nino-3.4 hindcasts (build_lod_outlook_hindcast.py)
ENSO_FC = NINO.parent / "enso_forecast.json"  # the ENSO forecasts page's members, this month's issue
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
    cols += [f"mtn5_{c}" for c in RANGES]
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
            mrc = np.asarray(fc[key]["mr_clim"], dtype=float)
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
    ABS_DAYS days, the 1991-2020 normal and its 1-sigma of a single day by time of year (through the forecast's end),
    and the IFS-ENS members' mean and 10-90 % range."""
    norm = in_years(e.index, NORMAL)
    win = e.index > e.index[-1] - pd.Timedelta(days=ABS_DAYS)
    end = pd.to_datetime(fc["valid"][-1]).normalize() if fc else e.index[-1]
    span = pd.date_range(e.index[win][0], max(end, e.index[-1]))
    out = {"dates": days(e.index[win]), "span": days(span)}
    if fc:
        out["valid"] = [v.strftime("%Y-%m-%dT%H:%M") for v in pd.to_datetime(fc["valid"])]
    for reg, key in (("G", "global"), ("NH", "nh"), ("SH", "sh")):
        y, coef = e[f"aam_{reg}"], aux[f"aam_{reg}"]
        an = (y - harm_eval(coef, e.index)).to_numpy()
        o = {
            "obs": r(y[win]),
            "normal": r(harm_eval(coef, span)),
            "sd": r(seasonal_sd(e.index, an, norm & np.isfinite(an))(span)),
        }
        if fc:
            mr = np.asarray(fc[key]["mr"], dtype=float)
            o["fc"] = {"mean": r(mr.mean(0)), "p10": r(np.percentile(mr, 10, 0)), "p90": r(np.percentile(mr, 90, 0))}
        out[reg] = o
    return out


def absolute_figure(A: dict, model: str | None, init: str | None, out: Path) -> None:
    """The page's first figure, from ``absolute``: the winds' angular momentum of the globe and of each hemisphere
    through the year, each line named at its end, over its dashed normal and the normal's 1-sigma band."""
    import sys

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt

    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "lib"))
    import house

    house.apply()
    span, obs_t = pd.to_datetime(A["span"]), pd.to_datetime(A["dates"])
    fc_t = pd.to_datetime(A["valid"]) if "valid" in A else None
    fig, ax = plt.subplots(figsize=(13, 6.6))
    fig.subplots_adjust(left=0.065, right=0.8, top=0.86, bottom=0.085)
    num = lambda v: np.array([np.nan if x is None else x for x in v], dtype=float)  # noqa: E731
    ends = []
    for reg, name, colour in (
        ("G", "Globe", house.INK),
        ("NH", "Northern Hemisphere", "#2a6db0"),
        ("SH", "Southern Hemisphere", "#b4541f"),
    ):
        R = A[reg]
        normal, sd, obs = num(R["normal"]), num(R["sd"]), num(R["obs"])
        ax.fill_between(span, normal - sd, normal + sd, color=colour, alpha=0.12, lw=0)
        ax.plot(span, normal, color=colour, lw=1.3, ls=(0, (5, 3)))
        ax.plot(obs_t, obs, color=colour, lw=2.6)
        end = obs[np.isfinite(obs)][-1]
        if fc_t is not None and "fc" in R:
            f = {k: num(v) for k, v in R["fc"].items()}
            ax.fill_between(fc_t, f["p10"], f["p90"], color=colour, alpha=0.3, lw=0)
            ax.plot(fc_t, f["mean"], color=colour, lw=2.6)
            end = f["mean"][-1]
        ends.append([end, end, f"{name} {end:.1f}", colour])
    # each line named at its end, the names moved apart where two lines end together
    room = 0.055 * np.diff(ax.get_ylim())[0]
    ends.sort(key=lambda e: e[0])
    for lo, hi in itertools.pairwise(ends):
        hi[1] = max(hi[1], lo[1] + room)
    for _, at, text, colour in ends:
        ax.annotate(
            text,
            (1, at),
            xycoords=("axes fraction", "data"),
            xytext=(8, 0),
            textcoords="offset points",
            ha="left",
            va="center",
            fontsize=11.5,
            fontweight="bold",
            color=colour,
            annotation_clip=False,
        )
    if fc_t is not None:
        ax.axvline(fc_t[0], color=house.MUTED, lw=1.0, ls=":")
        ax.annotate(
            "forecast",
            (fc_t[0], 1),
            xycoords=("data", "axes fraction"),
            xytext=(3, -4),
            textcoords="offset points",
            ha="left",
            va="top",
            fontsize=9.5,
            color=house.MUTED,
        )
    ax.axhline(0, color=house.ROLE["zero"], lw=1.0)
    ax.set_xlim(span[0], span[-1])
    ax.xaxis.set_major_locator(mdates.MonthLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    ax.set_ylabel("angular momentum of the winds, 10²⁵ kg m² s⁻¹")
    ax.grid(color="#dcd8cf", lw=0.8)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    run = (
        f" and {model}, run of {pd.Timestamp(init[:16]):%-d %b %Y %H} UTC"
        if model and init and fc_t is not None
        else ""
    )
    fig.text(
        0.065,
        0.955,
        f"Angular momentum of the winds: the globe and each hemisphere · ERA5{run}",
        fontsize=14,
        fontweight="bold",
        color=house.INK,
        va="top",
    )
    fig.text(
        0.065,
        0.905,
        "Solid: analysed, then the forecast mean with the range of four fifths of the members. "
        "Dashed: the 1991–2020 normal, shaded ±1σ of a single day.",
        fontsize=10,
        color=house.MUTED,
        va="top",
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=120, facecolor="white", pil_kwargs={"quality": 90, "method": 6})
    plt.close(fig)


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


def run_to_run(n: int = 14) -> dict:
    name, path = ARCHIVES[-1]
    a = xr.open_dataset(path)
    clim = xr.open_dataset(AAM_CLIM)
    inits = pd.to_datetime(a.init.values)[-n:]
    out = {"model": name, "runs": []}
    for it in inits:
        valid = pd.to_datetime([it + pd.Timedelta(days=int(lead)) for lead in a.lead.values])
        x = 2 * np.pi * noleap_doy(valid) / 365.25  # the harmonics of aam.eval_clim (build_aam_clim.py)
        X = np.column_stack([np.ones_like(x), np.cos(x), np.sin(x), np.cos(2 * x), np.sin(2 * x)])
        run = {"init": it.strftime("%Y-%m-%dT%HZ"), "valid": [v.strftime("%Y-%m-%dT%H:%M") for v in valid]}
        for key in ("global", "nh", "sh"):
            fcv = a.fc_mean.sel(region=key, init=it).values
            run[key] = r(fcv - X @ clim.coeffs.sel(region=key).values, 2)
        out["runs"].append(run)
    return out


# ── the day-length forecast's track record ──────────────────────────────────
def skill(rot: pd.DataFrame) -> dict:
    """Each archived run's ensemble-mean change in day length (winds only: the archive holds no mass term), by lead,
    against two truths: the IERS's measured tide-free change over the same days, and the change in GFZ's atmospheric
    share (the atmosphere alone). Skill against no change (persistence), with a block bootstrap over start dates
    (BLOCK_DAYS-day blocks); a lead counts only with MIN_BLOCKS blocks and the 95% interval above zero."""
    truths = {
        "lod": rot.lod_tf.where(rot.flag == "I").dropna(),
        "atm": rot.atm.dropna(),
    }
    out = {"leads": list(range(1, 16)), "block_days": BLOCK_DAYS}
    for key, ob in truths.items():
        out[key] = skill_vs(ob)
    return out


def skill_vs(ob: pd.Series) -> dict:
    t0 = pd.Timestamp("2000-01-01")
    tday = (ob.index - t0).days.to_numpy(dtype=float)

    def at(ts):
        x = (ts - t0) / pd.Timedelta(days=1)
        if not len(tday) or x < tday[0] or x > tday[-1]:
            return np.nan
        return float(np.interp(x, tday, ob.to_numpy()))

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
                oL = at(it + pd.Timedelta(days=int(lead))) if lead >= 1 else np.nan
                if np.isfinite(oL) and np.isfinite(g[i, j]):
                    rows.append((name, it, int(lead), K_MR * (g[i, j] - g[i, 0]), oL - o0))
    out = {}
    if not rows:
        return out
    df = pd.DataFrame(rows, columns=["model", "init", "lead", "fc", "obs"])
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
            f, o, b = d.fc.to_numpy()[m], d.obs.to_numpy()[m], blk[m]
            ub = np.unique(b)
            if len(ub) < MIN_BLOCKS:
                for k in cols:
                    cols[k].append(None)
                continue
            idx = {k: np.flatnonzero(b == k) for k in ub}
            boots = []
            for _ in range(BOOT):
                pick = np.concatenate([idx[k] for k in RNG.choice(ub, len(ub))])
                boots.append(1 - np.mean((f[pick] - o[pick]) ** 2) / np.mean(o[pick] ** 2))
            ql, qh = np.percentile(boots, [2.5, 97.5])
            cols["ss"].append(round(float(1 - np.mean((f - o) ** 2) / np.mean(o**2)), 3))
            cols["lo"].append(round(float(ql), 3))
            cols["hi"].append(round(float(qh), 3))
            cols["p"].append(boot_p(boots))
            cols["r"].append(round(float(np.corrcoef(f, o)[0, 1]), 3))
            cols["rmse"].append(round(float(np.sqrt(np.mean((f - o) ** 2))), 4))
            cols["rmse_persist"].append(round(float(np.sqrt(np.mean(o**2))), 4))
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


# ── the months ahead, from the seasonal models' Nino-3.4 ─────────────────────
def outlook(rot: pd.DataFrame) -> dict:
    """The atmosphere's push on the day length in the months ahead: the same-month fit on Nino-3.4 (as enso) applied
    to the multi-model mean Nino-3.4 forecast of this month's issue. It is tested first on the models' 1993-2016
    hindcasts: every start month's forecast, through a fit made without the verifying year, against the atmosphere's
    monthly mean, as the skill 1 - sum(err^2) / sum(obs^2) against the normal with a 95% interval from resampling the
    years. Only the lead months whose interval lies above zero are given, each with the 95% range of its hindcast
    errors; `beyond` marks a forecast Nino-3.4 outside the fitted months' range."""
    if not (OUTLOOK_HC.exists() and ENSO_FC.exists() and NINO.exists()):
        return {}
    nh = json.loads(NINO.read_text())
    n34 = pd.Series(
        nh["series"]["nino34"]["anom"], index=pd.to_datetime([m + "-01" for m in nh["months"]]), dtype=float
    )
    daily = rot.atm_anom
    atm = daily.resample("MS").mean().where(daily.resample("MS").count() >= 20)
    df = pd.DataFrame({"atm": atm, "n34": n34}).dropna()
    hc = pd.read_csv(OUTLOOK_HC)
    years = np.sort(hc.year.unique())
    base = df.n34[(df.index.year >= years[0]) & (df.index.year <= years[-1])]
    off = base.groupby(
        base.index.month
    ).mean()  # the models' anomalies are from their hindcast years: onto the observed normal
    hc["valid"] = [pd.Timestamp(y, m, 1) + pd.DateOffset(months=k - 1) for m, y, k in zip(hc.start, hc.year, hc.lead)]
    hc["obs"] = hc.valid.map(df.atm)
    fits = {y: np.polyfit(*df.loc[df.index.year != y, ["n34", "atm"]].to_numpy().T, 1) for y in set(hc.valid.dt.year)}
    x = hc.n34 + hc.valid.dt.month.map(off)
    hc["pred"] = [fits[v.year][1] + fits[v.year][0] * q for v, q in zip(hc.valid, x)]
    hc = hc.dropna(subset=["obs", "pred"])
    fc = json.loads(ENSO_FC.read_text())
    members = [np.array(m["n34"], float) for m in fc["models"].values()]  # [lead, member] per model
    mean = np.mean([m.mean(1) for m in members], axis=0)
    slope, icpt = np.polyfit(df.n34, df.atm, 1)
    out = {"issue": fc["issue"], "models": len(members), "hindcast": [int(years[0]), int(years[-1])], "months": []}
    out["fit_max"] = round(float(df.n34.max()), 2)
    rng = np.random.default_rng(1993)  # its own stream: a month at the edge of significance does not come and go
    for k, month in enumerate(fc["valid_months"], start=1):
        q = hc[hc.lead == k]
        yr = q.year.to_numpy()
        e2 = pd.Series((q.pred - q.obs).to_numpy() ** 2).groupby(yr).sum().reindex(years, fill_value=0.0).to_numpy()
        o2 = pd.Series(q.obs.to_numpy() ** 2).groupby(yr).sum().reindex(years, fill_value=0.0).to_numpy()
        picks = rng.integers(0, len(years), size=(BOOT, len(years)))
        lo, hi = np.percentile(1 - e2[picks].sum(1) / o2[picks].sum(1), [2.5, 97.5])
        if len(q) < MIN_BLOCKS * 12 or not lo > 0:
            continue  # not shown: no skill over the normal at 95%
        x0 = float(mean[k - 1] + off[pd.Timestamp(month + "-01").month])
        e_lo, e_hi = np.percentile((q.obs - q.pred).to_numpy(), [2.5, 97.5])
        pred = icpt + slope * x0
        out["months"].append(
            {
                "month": month,
                "lead": k,
                "n34": round(x0, 2),
                "pred": round(float(pred), 3),
                "lo": round(float(pred + e_lo), 3),
                "hi": round(float(pred + e_hi), 3),
                "skill": round(float(1 - e2.sum() / o2.sum()), 3),
                "skill_lo": round(float(lo), 3),
                "skill_hi": round(float(hi), 3),
                "n": len(q),
                "beyond": bool(x0 > df.n34.max() or x0 < df.n34.min()),
            }
        )
    tail = atm.dropna().iloc[-24:]
    out["obs"] = {"months": [d.strftime("%Y-%m") for d in tail.index], "atm": r(tail.to_numpy())}
    out["slope"] = round(float(slope), 4)
    return out if out["months"] else {}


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
    ap.add_argument("--torque", help="torque_map_anim.py --series-out")
    ap.add_argument("--out", required=True)
    ap.add_argument("--figure", help="the figure of the angular momentum itself (absolute_figure)")
    a = ap.parse_args()

    def load(p):
        return json.loads(Path(p).read_text()) if p and Path(p).exists() else None

    fc, ph, tq = load(a.members), load(a.phase), load(a.torque)
    init = stamp(fc["init"]) if fc else pd.Timestamp.now().normalize()
    until = init + pd.Timedelta(days=16)

    lod, rot = length_of_day(init, until)
    e = era5()
    bud, aux = budget(e, fc, tq)
    tqs = torque_skill(e, aux)
    for reg in ("G", "NH", "SH"):  # the forecast torques drawn in the budget lose the same standing offset
        for t in ("mtn", "fric"):
            off = tqs.get(reg, {}).get("bias", {}).get(t)
            cur = (bud.get("fc") or {}).get(reg, {}).get(t)
            if off and cur and len(off) == len(cur):
                bud["fc"][reg][t] = [None if v is None else round(v - b, 2) for v, b in zip(cur, off)]
                bud["fc"]["offset_removed"] = True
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
        "budget": bud,
        "meter": meter(bud),
        "lod_fc": lod_forecast(fc, rot) if fc else {},
        "runs": run_to_run(),
        "skill": skill(rot),
        "vs_bulletin_a": vs_bulletin_a(rot),  # not drawn yet: the page gets a view once leads are significant
        "torque_skill": tqs,
        "check": check(rot),
        "water": water(rot),
        "enso": enso(rot),
        "outlook": outlook(rot),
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
        doc["orbit"] = ph["orbit"]
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(clean(doc), separators=(",", ":"), allow_nan=False))
    print(f"wrote {a.out} ({Path(a.out).stat().st_size / 1e3:.0f} kB)")
    if a.figure:
        absolute_figure(doc["absolute"], doc["model"], doc["init"], Path(a.figure))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
