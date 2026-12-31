#!/usr/bin/env python3
"""MJO impact composites by RMM phase and calendar month, CMIP6 against observed.

Analysis on the reductions written by cmip6_mjo_extract.py and mjo_obs_prepare.py; writes the compact site reference
scripts/mjo/data/reference/mjo_impacts_site.npz (+ .json) that the Actions renderer (mjo_impacts_render.py) draws. The
model screen, the validation, the observed composites and the checks ran once offline; compose and reference run in
Actions (.github/workflows/mjo-impacts-ref.yml) on every member of the screened models (cmip6_mjo_members.csv in
data/reference), reading the observed composites and the checks from the release that keeps the CMIP6 reductions.

RMM for a CMIP6 run (Wheeler & Hendon 2004, projected onto the observed W&H EOFs in data/reference/eofs.nc):
  15S-15N cos-weighted means of OLR (rlut), u850 and u250 (the `day` table has no 200 hPa: 250 hPa stands in) ->
  anomalies from the run's own mean + 3 annual harmonics (calendar-aware: 360-day and noleap runs use their own year)
  -> minus the previous 120-day mean -> each field divided by its own zonal-and-time standard deviation -> projected
  on the observed EOFs -> RMM1/RMM2 BAND-PASSED 20-100 days and renormalised to unit variance (removes ENSO: see
  bandpass()). Phase from atan2(RMM2, RMM1) in the standard 45-degree sectors (phase 1 = [-180, -135) degrees); active
  = amplitude >= 1.
Observed RMM: the site's ERA5 RMM (rmm_era5.py, three-field, 1979 onwards), band-passed the same way.
Impact fields (v2), per grid cell:
  0.   (fields: tas, pr, prsn = snowfall, z500, psl, u850, u250, chi; observed snowfall from ERA5, era5_snowfall.py)
  1+2. a TIME-VARYING seasonal cycle and a SMOOTH NONLINEAR trend in one regression: the mean and 3 annual harmonics, each
       multiplied by a natural cubic spline in time with knots every ~12 years (smooth_anomalies(); 36-year CMIP6 runs get
       4 knots, ERA5 1979-2024 5, GPCP 1997-2024 3), so a seasonal cycle that changes (Arctic DJF warming) and a forced
       response that is not a straight line are both removed. A model with several members is fitted on all of them
       together (= on its ensemble mean), so the forced part is the model's, not one member's decade of internal weather;
       the daily ensemble mean is not subtracted (with two members it holds half of each member's own MJO). The fit is
       solved a block of cells at a time (smooth_fit()), so a model with dozens of members fits in memory.
  3.   a spectral HIGH-PASS at 120 days (highpass(): every Fourier component with a period over 120 days removed, the same
       FFT method as the index's 20-100-day band-pass): removes ENSO and the rest of the interannual variability. The
       first and last 60 days of each run are dropped. A centred 121-day running mean fails this check: a boxcar cuts
       off gradually (it passes 78 % of a 150-day and 17 % of a one-year oscillation) and leaves 0.5-5.5 % of the
       variance beyond 120 days on the test cells (detrendcheck_runmean.json). detrendcheck() verifies all of it on test
       cells.
Periods (PERIODS): the seasons DJF, MAM, JJA, SON and the extended winter NDJFM, plus single calendar months (a third of
a season's sample), and each season split by ENSO state (enso_class: El Nino / neutral / La Nina from each run's own
Nino-3.4, and from ONI for the observed record). Composites: over the active days t in phase p whose calendar month is in the period, the mean anomaly
over a LAG WINDOW: days t-2..t+2 for "same day" (lag 0) and t+8..t+12 for "10 days later" (lag 10) (LAGWIN); snowfall
over a week, t-3..t+3 and t+7..t+13, drawn as the week's total (FIELD_WIN). The same over three phases at a time
(TRIPLES: 8-1-2, 1-2-3, ...), an event then being a run of consecutive days in any of the three.
Kelvin waves: each record's 15S-15N OLR filtered to the convectively coupled Kelvin band (kelvin_filter; Wheeler &
Kiladis 1999), the passage over 90W and over 60W = the filtered OLR's minimum there, at least 1 standard deviation
below zero (kelvin_days); composites over two-day windows from 4 days before to 11 days after it (KW_WINS), seasons and
NDJFM only, each passage one event. The waves are not separated from the MJO they often travel inside.
v1 (single-day lags, centred three-month windows, mean + 3 fixed harmonics + a linear trend, no high-pass, 80 %
agreement) is kept in the archive's cmip6_mjo/comp_v1; its January/April/July/October windows are exactly DJF/MAM/JJA/SON.
Precipitation and snowfall also as % of the period's normal (cells with a normal under 0.5 / 0.1 mm/day not scored).

Tests (every tested cell is drawn, the significant ones dotted):
  CMIP6  each model's composite (members pooled and day-weighted, so a model counts once whatever its number of
         members; a model needs >= 30 active days in the phase-month); across-model one-sample t-test,
         Benjamini-Hochberg FDR 10 % over the map AND >= 60 % of the models agreeing on the sign (7 of 11; the first
         v2 reference, on up to two members a model, used two-thirds and v1 80 %). The reference reports the robust
         area under 60 % and under two-thirds (robust_area).
  obs    days are autocorrelated and an MJO passage lasts days, so the unit is the EVENT: a run of consecutive active
         days in one phase, each day carrying its whole lag window. Event-block bootstrap (2,000 resamples) of the
         day-weighted composite -> z -> two-sided p, BH-FDR 10 % over the map; a phase-month needs >= 8 events to be
         tested at all.

    python mjo_impacts.py validate          # this RMM machinery on ERA5 vs the observed RMM, and the u250-for-u200 proxy
    python mjo_impacts.py screen            # MJO realism of every candidate model (E/W ratio, propagation)
    python mjo_impacts.py compose M1 M2 ... # per-model composites for the screened models -> archive
    python mjo_impacts.py obs               # observed composites + event bootstrap -> archive
    python mjo_impacts.py detrendcheck      # low-frequency power and seasonal-mean trends left in the anomalies
    python mjo_impacts.py reference M1 M2 ...  # multi-model statistics + masks -> the committed site reference
"""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from quantmet.mjo import rmm_project
from quantmet.stats import benjamini_hochberg

HERE = Path(__file__).resolve().parent
REF = HERE.parent / "data" / "reference"
sys.path.insert(0, str(HERE.parents[1] / "lib"))
from localdirs import env_dir

ARC = env_dir("DATA_ARCHIVE", "cmip6_mjo")
RED, OBS, COMP = ARC / "red", ARC / "obs", ARC / "comp"
SITE_LAGS = (0, 10)
LAGWIN = {0: (-2, 2), 10: (8, 12)}  # days averaged for each site lag (v2; v1 used the single day t+lag)
FIELD_WIN = {"prsn": {0: (-3, 3), 10: (7, 13)}}  # snowfall: a week centred on each lag, drawn as the week's total
PCT_MIN = {"pr": 0.5, "prsn": 0.1}  # mm/day: cells with a smaller normal get no % of normal
# three phases at a time: 8-1-2, 1-2-3, ..., 7-8-1 (groups 8-15 after the eight single phases)
TRIPLES = tuple(((p - 2) % 8 + 1, p, p % 8 + 1) for p in range(1, 9))
# convectively coupled Kelvin waves (Wheeler & Kiladis 1999 band) passing a base longitude over the Americas: the day of
# the filtered OLR's minimum there, at least KW_Z standard deviations below zero, each passage at least KW_SEP days from
# the next stronger one; composites over two-day windows from 4 days before to 11 days after, seasons and NDJFM only
KW_BASES = (270.0, 300.0)  # 90W (Central America, the eastern Pacific), 60W (South America)
KW_WINS = tuple((a, a + 1) for a in range(-4, 12, 2))
KW_Z, KW_SEP, KW_NP = 1.0, 4, 5
KW_BAND = {"k": (1, 14), "period": (2.5, 20.0), "h": (8.0, 90.0)}  # eastward wavenumbers, days, equivalent depth (m)
HP_CUT = 120  # fields: every Fourier component with a period over HP_CUT days removed
HP_HALF = 60  # ... and the first / last HP_HALF days of each record dropped (filter edges)
# band: the tropics (15S-15N), trop: 45S-45N, both all the way round
FIELDS = (
    "tas_na",
    "tas_sa",
    "pr_na",
    "pr_sa",
    "prsn_na",
    "pr_band",
    "u850_band",
    "chi_trop",
    "z500_nh",
    "psl_nh",
    "u250_nh",
)
SRCFILE = {"u850": "ua"}  # a field stored in another variable's reduction file (<model>_<member>_ua.npz)
MIN_DAYS, MIN_EVENTS, AGREE, ALPHA = 30, 8, 0.6, 0.10
# the committed reference rounds each variable to this step, a tenth of its finest colour step or less
STEP = {"tas": 0.005, "pr": 0.01, "prpct": 0.2, "u850": 0.02, "u250": 0.05, "psl": 0.05, "chi": 0.05, "z500": 0.2}
AGREE_ALT = 2 / 3  # a stricter sign-agreement rule, whose robust area the reference reports alongside (robust_area)
# Model screen, FIXED before any composite is looked at (Ahn et al. 2020, Le et al. 2021 find good-MJO CMIP6 models at an
# east/west ratio of ~2 and a propagation pattern r of ~0.8 against observations). Fallback if fewer than 6 pass: 1.8 / 0.75.
EW_MIN, PROP_MIN = 2.0, 0.80
EW_MIN2, PROP_MIN2 = 1.8, 0.75
# near-duplicate atmospheres: at most CAP per family, the best (E/W x r) first, so the across-model test is not stacked
FAMILY = {
    "EC-Earth3": "ecearth",
    "EC-Earth3-Veg": "ecearth",
    "EC-Earth3-CC": "ecearth",
    "EC-Earth3-AerChem": "ecearth",
    "EC-Earth3-Veg-LR": "ecearth",
    "CMCC-CM2-SR5": "cmcc",
    "CMCC-ESM2": "cmcc",
    "CMCC-CM2-HR4": "cmcc",
    "CESM2": "cesm",
    "CESM2-WACCM": "cesm",
    "CESM2-FV2": "cesm",
    "TaiESM1": "cesm",
    "MPI-ESM1-2-HR": "mpi",
    "MPI-ESM1-2-LR": "mpi",
    "MPI-ESM-1-2-HAM": "mpi",
    "AWI-ESM-1-1-LR": "mpi",
    "HadGEM3-GC31-LL": "ukmo",
    "HadGEM3-GC31-MM": "ukmo",
    "UKESM1-0-LL": "ukmo",
    "ACCESS-CM2": "ukmo",
    "CNRM-CM6-1": "cnrm",
    "CNRM-CM6-1-HR": "cnrm",
    "CNRM-ESM2-1": "cnrm",
    "BCC-CSM2-MR": "bcc",
    "BCC-ESM1": "bcc",
    "INM-CM4-8": "inm",
    "INM-CM5-0": "inm",
    "IPSL-CM6A-LR": "ipsl",
    "IPSL-CM5A2-INCA": "ipsl",
}
FAMILY_CAP = 2
MONTH_NAMES = [
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
]
PERIODS = [
    ("djf", "DJF", [12, 1, 2]),
    ("mam", "MAM", [3, 4, 5]),
    ("jja", "JJA", [6, 7, 8]),
    ("son", "SON", [9, 10, 11]),
    ("ndjfm", "NDJFM", [11, 12, 1, 2, 3]),
] + [(f"m{k:02d}", MONTH_NAMES[k - 1], [k]) for k in range(1, 13)]
# each season split by ENSO state: key season_class -> class (+1 El Nino, 0 neutral, -1 La Nina)
ENSO_SPLIT = (("nino", "El Niño", 1), ("neutral", "neutral", 0), ("nina", "La Niña", -1))
PERIOD_ENSO = {}
for _k, _lab, _mons in PERIODS[:5]:
    for _c, _cl, _v in ENSO_SPLIT:
        PERIODS.append((f"{_k}_{_c}", f"{_lab} · {_cl}", _mons))
        PERIOD_ENSO[f"{_k}_{_c}"] = _v
NP = len(PERIODS)
# a month is El Nino / La Nina when its 3-month mean Nino-3.4 anomaly (detrended) is at least ENSO_Z standard deviations
# from zero: 0.6 sd is 0.5 C on the observed ONI (sd ~0.85 C, 1979-2024), so each run is classed in its own ENSO's units
ENSO_Z = 0.6
KNOT_YEARS = 12  # spline knot spacing of the time-varying seasonal cycle and trend (a ~25-30-year low-pass)


# ----------------------------------------------------------------------------------------------------------- basics
def year_frac(dates, calendar):
    d = pd.Series(dates)
    y = d.str.slice(0, 4).astype(int).values
    m = d.str.slice(5, 7).astype(int).values
    dd = d.str.slice(8, 10).astype(int).values
    if calendar in ("360_day",):
        doy = (m - 1) * 30 + dd
        n = 360.0
    else:
        cum = np.array([0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334])
        if calendar in ("noleap", "365_day"):
            leap = np.zeros(len(y), bool)
        elif calendar in ("all_leap", "366_day"):
            leap = np.ones(len(y), bool)
        elif calendar == "julian":
            leap = y % 4 == 0
        else:  # standard / gregorian / proleptic_gregorian
            leap = (y % 4 == 0) & ((y % 100 != 0) | (y % 400 == 0))
        doy = cum[m - 1] + dd + ((m > 2) & leap)
        n = np.where(leap, 366.0, 365.0)
    return y, m, (doy - 1) / n


def design(frac, t, harm=3, trend=True):
    cols = [np.ones_like(frac)]
    for k in range(1, harm + 1):
        cols += [np.cos(2 * np.pi * k * frac), np.sin(2 * np.pi * k * frac)]
    if trend:
        cols.append((t - t.mean()) / (t.std() + 1e-9))
    return np.column_stack(cols)


def anomalies(Y, frac, t, trend=True):
    """Y (n, ...) -> anomalies from mean + 3 harmonics (+ linear trend); also the fitted climatology without trend."""
    sh = Y.shape
    Y2 = Y.reshape(sh[0], -1).astype(np.float64)
    ok = np.isfinite(Y2)
    X = design(frac, t, trend=trend)
    Yf = np.where(ok, Y2, 0.0)
    B = np.linalg.lstsq(X, Yf, rcond=None)[0]
    fit = X @ B
    clim = design(frac, t, trend=False) @ B[: 1 + 6]
    A = np.where(ok, Y2 - fit, np.nan)
    return A.reshape(sh).astype(np.float32), clim.reshape(sh).astype(np.float32)


def ns_basis(x, K):
    """Natural cubic spline basis (K columns, the constant included) on x in [0, 1], K equally spaced knots
    (Hastie et al., ESL 5.2.1): linear beyond the boundary knots, so the ends do not flap."""
    x = np.asarray(x, float)
    xi = np.linspace(0.0, 1.0, K)
    if K <= 2:
        return np.column_stack([np.ones_like(x), x][:K])

    def d(k):
        return (np.clip(x - xi[k], 0, None) ** 3 - np.clip(x - xi[-1], 0, None) ** 3) / (xi[-1] - xi[k])

    return np.column_stack([np.ones_like(x), x] + [d(k) - d(K - 2) for k in range(K - 2)])


def n_knots(ndays, days_per_year=365.25):
    return max(3, int(np.rint(ndays / days_per_year / KNOT_YEARS)) + 1)


def smooth_design(frac, x, K, harm=3):
    """Mean + `harm` annual harmonics, each with a spline-in-time coefficient: (n, (1 + 2 harm) K)."""
    B = ns_basis(x, K)
    H = [np.ones_like(frac)]
    for k in range(1, harm + 1):
        H += [np.cos(2 * np.pi * k * frac), np.sin(2 * np.pi * k * frac)]
    return np.column_stack([h[:, None] * B for h in H])


def smooth_fit(Ys, fracs, K, block=512):
    """Ys: list of (n_i, cells) daily fields (a model's members, or one observed series) on a common time axis (index
    day i of each maps to x = i / (n_i - 1)). ONE fit of the time-varying seasonal cycle + smooth trend to all of them
    (= to their ensemble mean) -> coefficients (terms, cells). Solved `block` cells at a time, so a model with many
    members is never held whole in float64."""
    X = np.vstack([smooth_design(f, np.linspace(0.0, 1.0, len(f)), K) for f in fracs])
    Ys = [np.asarray(y).reshape(len(y), -1) for y in Ys]
    nc = Ys[0].shape[1]
    B = np.empty((X.shape[1], nc))
    for c0 in range(0, nc, block):
        Y = np.vstack([y[:, c0 : c0 + block] for y in Ys]).astype(np.float64)
        ok = np.isfinite(Y)
        Bb = np.linalg.lstsq(X, np.where(ok, Y, 0.0), rcond=None)[0]
        for c in np.flatnonzero(~ok.all(axis=0)):  # cells with gaps: fit on their finite days only
            r = ok[:, c]
            Bb[:, c] = np.linalg.lstsq(X[r], Y[r, c], rcond=None)[0] if r.sum() > 3 * X.shape[1] else np.nan
        B[:, c0 : c0 + block] = Bb
    return B


def smooth_apply(y, frac, K, B):
    """One series' anomalies from the joint fit B (smooth_fit) and its fitted climatology, both (n, cells) float32."""
    Y = np.asarray(y, np.float64).reshape(len(y), -1)
    fit = smooth_design(frac, np.linspace(0.0, 1.0, len(frac)), K) @ B
    return np.where(np.isfinite(Y), Y - fit, np.nan).astype(np.float32), fit.astype(np.float32)


def smooth_anomalies(Ys, fracs, K):
    """smooth_fit on all of Ys, then each member's anomalies and each member's fitted climatology."""
    B = smooth_fit(Ys, fracs, K)
    out = [smooth_apply(y, f, K, B) for y, f in zip(Ys, fracs)]
    return [a for a, _ in out], [c for _, c in out]


def _window_mean(A, rows, a, b, min_frac=0.5):
    """NaN-aware mean of A[t+a .. t+b] for each t in rows (A (n, cells)); NaN where the window leaves the record or
    fewer than min_frac of its days are finite."""
    n = A.shape[0]
    S = np.zeros((len(rows), A.shape[1]))
    C = np.zeros((len(rows), A.shape[1]))
    for k in range(a, b + 1):
        X = A[np.clip(rows + k, 0, n - 1)]
        ok = np.isfinite(X)
        S += np.where(ok, X, 0.0)
        C += ok
    out = np.where(C >= min_frac * (b - a + 1), S / np.maximum(C, 1), np.nan)  # noqa: SIM300  variable C (maths notation), not a constant
    out[(rows + a < 0) | (rows + b >= n)] = np.nan
    return out.astype(np.float32)


def highpass(A, cut=HP_CUT, edge=HP_HALF):
    """Spectral high-pass of the anomalies (A (n, cells)), per cell: every Fourier component with a period over `cut` days
    (and the mean) removed. Removes ENSO and other slow variability from the impact fields, as bandpass() does from the
    index; gaps are zero-filled for the transform and restored as NaN, and the first and last `edge` days are NaN."""
    A = np.asarray(A, np.float32)
    n = A.shape[0]
    ok = np.isfinite(A)
    F = np.fft.rfft(np.where(ok, A, 0.0).astype(np.float64), axis=0)
    F[np.fft.rfftfreq(n) < 1.0 / cut] = 0.0
    y = np.fft.irfft(F, n=n, axis=0).astype(np.float32)
    y[~ok] = np.nan
    y[:edge] = np.nan
    y[n - edge :] = np.nan
    return y


def band_mean(a, lat):
    """cos-weighted latitude mean (t, lat, lon) -> (t, lon), NaN-aware: CMIP6 u850 is masked below ground over the Andes and
    the East African highlands; any longitude still empty is filled along longitude (cyclic)."""
    a = a.astype(np.float64)
    w = np.cos(np.deg2rad(lat))[None, :, None]
    ok = np.isfinite(a)
    num = np.nansum(np.where(ok, a, 0.0) * w, axis=1)
    den = np.sum(ok * w, axis=1)
    out = np.where(den > 0, num / np.where(den > 0, den, 1.0), np.nan)
    bad = ~np.isfinite(out)
    if bad.any():
        nl = out.shape[1]
        x = np.arange(nl)
        for t in np.flatnonzero(bad.any(axis=1)):
            g = np.isfinite(out[t])
            if g.sum() >= 2:
                out[t, ~g] = np.interp(x[~g], np.r_[x[g] - nl, x[g], x[g] + nl], np.tile(out[t, g], 3))
    return out


def rmm_from_band(olr, u850, uup, frac, t, eofs, olr_sign=1.0):
    """Daily (t, lon) band means -> RMM1, RMM2 (unit variance), projected by quantmet.mjo.rmm_project; a zero OLR with
    zero OLR EOFs gives the wind-only index (u850 + upper u)."""
    comps = []
    for x in (olr * olr_sign, u850, uup):
        a, _ = anomalies(x, frac, t, trend=False)
        a = a.astype(np.float64)
        c = np.cumsum(np.nan_to_num(a), axis=0)
        prev = np.full_like(a, np.nan)
        prev[120:] = (c[119:-1] - np.concatenate([np.zeros((1, a.shape[1])), c[:-121]])) / 120.0
        a = a - prev
        sd = np.nanstd(a)
        a = a / sd if sd > 0 else np.zeros_like(a)
        comps.append(a)
    e = np.concatenate([eofs[f"eof_{k}"][:2] for k in ("olr", "u850", "u200")], axis=1)
    r1, r2 = rmm_project(*comps, e, (1.0, 1.0, 1.0))
    r1 = r1 / np.nanstd(r1)
    r2 = r2 / np.nanstd(r2)
    return r1, r2


def phase_amp(r1, r2):
    ang = np.degrees(np.arctan2(r2, r1))
    ph = (np.floor((ang + 180.0) / 45.0).astype(int) % 8) + 1
    return ph, np.hypot(r1, r2)


def load_eofs():
    import xarray as xr

    e = xr.open_dataset(REF / "eofs.nc")
    return {k: e[k].values for k in ("eof_olr", "eof_u850", "eof_u200")}


# ------------------------------------------------------------------------------------------------ ENSO removal
# The RMM removes only the previous 120-day mean, so a strong El Nino's standing OLR/wind pattern projects on it as a slow
# "phase 6-8". A linear Nino-3.4 regression (the W&H route) was tried first and removed almost nothing (R^2 0.04), so BOTH
# indices are band-passed 20-100 days instead (bandpass(); historical composites need no real-time filter), which removes
# ENSO, the seasonal cycle and synoptic noise alike, for the observed index over its whole record and for every CMIP6 run.
def _prev120(x):
    c = np.cumsum(np.nan_to_num(x))
    out = np.full_like(x, np.nan, dtype=float)
    out[120:] = (c[119:-1] - np.concatenate([[0.0], c[:-121]])) / 120.0
    return out


def enso_class(months, vals, dates, oni=False):
    """Each day's ENSO class (+1 El Nino, 0 neutral, -1 La Nina, -9 unknown) from a monthly Nino-3.4 series (months
    "YYYY-MM") over the months the days cover: anomalies from its own calendar-month means, a quadratic trend removed
    (the forced warming) and a centred 3-month mean (oni: the series is CPC's ONI, which is all of that already), then
    in its own standard deviations, +/- ENSO_Z. Calendar-agnostic: a day takes its month's class."""
    m = pd.Series(months)
    keep = ((m >= dates[0][:7]) & (m <= dates[-1][:7])).values
    m = m[keep].reset_index(drop=True)
    v = pd.to_numeric(pd.Series(vals)[keep], errors="coerce").values.astype(float)
    if not oni:
        mon = m.str.slice(5, 7).astype(int).values
        for k in range(1, 13):
            v[mon == k] -= np.nanmean(v[mon == k])
        tt = np.arange(len(v), dtype=float)
        ok = np.isfinite(v)
        v[ok] -= np.polyval(np.polyfit(tt[ok], v[ok], 2), tt[ok])
        v = pd.Series(v).rolling(3, center=True, min_periods=3).mean().values
    z = v / np.nanstd(v)
    cls = np.where(z >= ENSO_Z, 1, np.where(z <= -ENSO_Z, -1, 0))
    cls[~np.isfinite(z)] = -9
    lut = dict(zip(m, cls))
    return np.array([lut.get(d[:7], -9) for d in dates])


def daily_n34(months, vals, dates):
    """Monthly Nino-3.4 -> anomalies (own calendar-month mean and quadratic trend removed) -> daily by linear interpolation
    between mid-months -> predictors [N34, N34 - previous 120-day mean]."""
    m = pd.Series(months)
    mon = m.str.slice(5, 7).astype(int).values
    v = np.asarray(vals, float).copy()
    for k in range(1, 13):
        v[mon == k] -= np.nanmean(v[mon == k])
    tt = np.arange(len(v), dtype=float)
    ok = np.isfinite(v)
    v[ok] -= np.polyval(np.polyfit(tt[ok], v[ok], 2), tt[ok])
    # calendar-agnostic time axis in months (360-day and noleap runs have dates pandas cannot parse)
    mid = m.str.slice(0, 4).astype(int).values * 12 + m.str.slice(5, 7).astype(int).values - 1 + 0.5
    D = pd.Series(dates)
    dd = (
        D.str.slice(0, 4).astype(int).values * 12
        + D.str.slice(5, 7).astype(int).values
        - 1
        + (D.str.slice(8, 10).astype(int).values - 0.5) / 31.0
    )
    d = np.interp(dd, mid, np.nan_to_num(v))
    return np.column_stack([d, d - np.nan_to_num(_prev120(d))])


def remove_enso(r1, r2, X, fit, renorm=True):
    """OLS of RMM1/RMM2 on X over the fit mask, removed everywhere the fit applies; returns r1, r2 and the R^2."""
    ok = fit & np.isfinite(r1) & np.isfinite(r2)
    A = np.column_stack([np.ones(ok.sum()), X[ok]])
    out, r2s = [], []
    for r in (r1, r2):
        b = np.linalg.lstsq(A, r[ok], rcond=None)[0]
        pred = np.column_stack([np.ones(len(r)), X]) @ b
        new = r.copy()
        new[fit] = r[fit] - (pred[fit] - b[0])
        r2s.append(1 - np.nanvar(r[ok] - A @ b) / np.nanvar(r[ok]))
        if renorm:
            new = new / np.nanstd(new)
        out.append(new)
    return out[0], out[1], r2s


def bandpass(x, lo=20.0, hi=100.0, edge=60):
    """20-100-day FFT band-pass of a daily series (NaN gaps linearly filled first), renormalised to unit variance; the first
    and last `edge` days are set to NaN (filter end effects). Removes ENSO, the seasonal cycle and synoptic noise."""
    x = np.asarray(x, float).copy()
    n = len(x)
    ok = np.isfinite(x)
    x[~ok] = np.interp(np.flatnonzero(~ok), np.flatnonzero(ok), x[ok])
    x -= x.mean()
    F = np.fft.rfft(x)
    f = np.fft.rfftfreq(n)
    F[(f < 1.0 / hi) | (f > 1.0 / lo)] = 0.0
    y = np.fft.irfft(F, n=n)
    y[:edge] = np.nan
    y[-edge:] = np.nan
    return y / np.nanstd(y)


def obs_rmm():
    """The observed RMM (rmm_era5.nc, three-field), band-passed 20-100 d over its whole record from 1979 (ENSO-free
    throughout, the same filter as the models) -> dates, phase, amplitude, and the unfiltered index's phase and
    amplitude."""
    import rmm_era5

    s = rmm_era5.load()
    full = pd.date_range(s.index[0], s.index[-1])
    s = s.reindex(full)
    r1, r2 = bandpass(s.rmm1.values), bandpass(s.rmm2.values)
    ph, amp = phase_amp(r1, r2)
    ph0, amp0 = phase_amp(s.rmm1.values, s.rmm2.values)
    return np.array(full.strftime("%Y-%m-%d")), ph, amp, ph0, amp0, None


# ------------------------------------------------------------------------------------------------------- composites
def inner(n):
    """Days whose field filter and every window (MJO lags, snowfall weeks, Kelvin-wave days) stay inside the record (the
    same event set for every window and field)."""
    wins = [*LAGWIN.values(), *KW_WINS, *(w for f in FIELD_WIN.values() for w in f.values())]
    t = np.arange(n)
    return (t >= HP_HALF - min(a for a, _ in wins)) & (t < n - HP_HALF - max(b for _, b in wins))


def windows(var):
    """The day windows (a, b) of the site lags for a field variable."""
    return [FIELD_WIN.get(var, LAGWIN)[L] for L in SITE_LAGS]


def mjo_groups(ph, active):
    """(16, n) bool: the active days in each RMM phase 1-8, then in each three-phase group of TRIPLES."""
    one = [active & (ph == p) for p in range(1, 9)]
    return np.array(one + [one[a - 1] | one[b - 1] | one[c - 1] for a, b, c in TRIPLES])


def kelvin_filter(olr):
    """(t, lon) daily band-mean OLR -> its convectively coupled Kelvin wave part: a space-time FFT keeping eastward
    wavenumbers, periods and equivalent depths in KW_BAND (Wheeler & Kiladis 1999). The band mean over 15S-15N is the
    symmetric component's. Gaps are zero-filled."""
    x = np.asarray(olr, float)
    x = x - np.nanmean(x, axis=0)
    x[~np.isfinite(x)] = 0.0
    nt, nl = x.shape
    f = np.fft.fftfreq(nt)[:, None]  # cycles per day
    s = np.fft.fftfreq(nl, 1.0 / nl)[None, :]  # zonal wavenumber
    fa, sa = np.abs(f), np.abs(s)
    k0, k1 = KW_BAND["k"]
    p0, p1 = KW_BAND["period"]

    def fk(h):  # the Kelvin wave's frequency (cycles per day) at equivalent depth h: omega = k sqrt(g h)
        return np.sqrt(9.81 * h) * sa / (2 * np.pi * 6.371e6) * 86400.0

    keep = (np.sign(f) == -np.sign(s)) & (sa >= k0) & (sa <= k1) & (fa >= 1 / p1) & (fa <= 1 / p0)
    keep &= (fa >= fk(KW_BAND["h"][0])) & (fa <= fk(KW_BAND["h"][1]))
    return np.fft.ifft2(np.where(keep, np.fft.fft2(x), 0.0)).real


def kelvin_days(kw, lon, ok):
    """(len(KW_BASES), n) bool: the day each Kelvin wave's convection crosses each base longitude (kw: kelvin_filter
    output): a minimum over +/- 2 days at least KW_Z standard deviations (of the days in `ok`) below zero, the
    strongest first, each at least KW_SEP days from one already kept."""
    out = np.zeros((len(KW_BASES), len(kw)), bool)
    for i, b in enumerate(KW_BASES):
        s = kw[:, int(np.argmin(np.abs((lon - b + 180) % 360 - 180)))]
        loc = ok.copy()
        for d in (1, 2):
            loc[d:] &= s[d:] <= s[:-d]
            loc[:-d] &= s[:-d] <= s[d:]
        cand = np.flatnonzero(loc & (s <= -KW_Z * np.std(s[ok])))
        taken = np.zeros(len(s), bool)
        for t in cand[np.argsort(s[cand])]:
            if not taken[max(0, t - KW_SEP + 1) : t + KW_SEP].any():
                out[i, t] = True
                taken[t] = True
    return out


def kelvin_stats(kw, lon, days, years):
    """Per base: passages a year, the filtered OLR's standard deviation (W m-2), and the lag (days) of the largest
    correlation from 90W to 60W (the waves' speed across South America)."""
    i = [int(np.argmin(np.abs((lon - b + 180) % 360 - 180))) for b in KW_BASES]
    a, b = kw[:, i[0]], kw[:, i[-1]]
    cc = [np.corrcoef(a[: len(a) - L], b[L:])[0, 1] for L in range(6)]
    return {
        "per_year": [round(float(d.sum() / years), 1) for d in days],
        "sd": [round(float(np.std(kw[:, j])), 2) for j in i],
        "lag_90w_60w": int(np.argmax(cc)),
    }


def runs(mask):
    """Event id per day of one group: a run of consecutive days in the group is one event; -1 outside it."""
    start = mask & ~np.r_[False, mask[:-1]]
    return np.where(mask, np.cumsum(start) - 1, -1)


def group_days(groups, months, enso=None, nper=NP):
    """{(group, period): day indices} for the first nper PERIODS; a split period needs each day's ENSO class (enso_class),
    and has no days without it."""
    sels = {}
    for g, mask in enumerate(groups):
        for mo, (key, _, mons) in enumerate(PERIODS[:nper]):
            sel = mask & np.isin(months, mons)
            if key in PERIOD_ENSO:
                sel = sel & (enso == PERIOD_ENSO[key]) if enso is not None else np.zeros_like(sel)
            sels[g, mo] = np.flatnonzero(sel)
    return sels


def count_days(groups, months, enso=None, nper=NP):
    D = np.zeros((len(groups), nper), int)
    for (g, mo), idx in group_days(groups, months, enso, nper).items():
        D[g, mo] = len(idx)
    return D


def composite(anom, groups, months, wins, boot=0, rng=None, enso=None, nper=NP):
    """anom (n, cells), groups (G, n) bool (mjo_groups, kelvin_days) -> mean[window, group, period, cells],
    days[group, period], events[group, period]; with boot: SE from an event bootstrap. Each day t of a group
    contributes the mean of anom over each window t+a..t+b, so an event (a run of consecutive days in the group: runs)
    is resampled with the whole window of every one of its days."""
    nc = anom.shape[1]
    sels = group_days(groups, months, enso, nper)
    evs = [runs(m) for m in groups]
    M = np.full((len(wins), len(groups), nper, nc), np.nan, np.float32)
    D = np.zeros((len(groups), nper), int)
    NE = np.zeros((len(groups), nper), int)
    for (g, mo), idx in sels.items():
        D[g, mo] = len(idx)
        NE[g, mo] = len(np.unique(evs[g][idx]))
    SE = np.full_like(M, np.nan) if boot else None
    rows = np.unique(np.concatenate([*sels.values(), np.zeros(0, int)]))
    for wi, (a, b) in enumerate(wins):
        W = _window_mean(anom, rows, a, b)  # only the days some group uses (a Kelvin wave's are ~2 % of the record)
        for (g, mo), idx in sels.items():
            if len(idx) == 0:
                continue
            X = W[np.searchsorted(rows, idx)]
            if not np.isfinite(X).any():
                continue
            M[wi, g, mo] = np.nanmean(X, axis=0)
            if not boot:
                continue
            ue, inv = np.unique(evs[g][idx], return_inverse=True)
            if len(ue) < 2:
                continue
            ok = np.isfinite(X)
            S = np.zeros((len(ue), nc))
            C = np.zeros((len(ue), nc))
            np.add.at(S, inv, np.where(ok, X, 0.0))
            np.add.at(C, inv, ok.astype(float))
            R = rng.integers(0, len(ue), size=(boot, len(ue)))
            Wt = np.zeros((boot, len(ue)))
            np.add.at(Wt, (np.repeat(np.arange(boot), len(ue)), R.ravel()), 1.0)
            bm = (Wt @ S) / np.where((Wt @ C) > 0, Wt @ C, np.nan)
            SE[wi, g, mo] = np.nanstd(bm, axis=0)
    return M, D, NE, SE


def area_share(mask, lat):
    """cos(latitude)-weighted share of the map inside `mask` (lag, phase, period, cells on a lat x lon grid), averaged
    over the eight phases -> {lag: {period: share}}."""
    w = np.repeat(np.cos(np.deg2rad(lat)), mask.shape[-1] // len(lat))
    s = (mask * w).sum(axis=-1).mean(axis=1) / w.sum()
    return {
        str(L): {k: round(float(s[i, j]), 3) for j, (k, _, _) in enumerate(PERIODS)} for i, L in enumerate(SITE_LAGS)
    }


def pct_of_normal(X, Nm, lo):
    """X as % of the normal Nm (broadcast); NaN where the normal is under lo."""
    return 100.0 * X / np.where(Nm >= lo, Nm, np.nan)


def month_normal(clim, months):
    """Normal for each period (same months as the composites), (NP, cells)."""
    return np.stack([np.nanmean(clim[np.isin(months, mons)], axis=0) for _, _, mons in PERIODS])


# --------------------------------------------------------------------------------------------------------- commands
def validate():
    """This file's RMM machinery (rmm_from_band: each record's own mean and harmonics, previous 120-day mean, own standard
    deviations), as applied to every CMIP6 run, on ERA5's band means (the release asset of rmm-era5.yml, in OBS) against
    the observed RMM, 1979-2024; then u250 in place of u200 (WB2, 2014-2018)."""
    import rmm_era5
    import xarray as xr

    eofs = load_eofs()
    z = np.load(OBS / rmm_era5.BANDS)
    d = pd.DatetimeIndex(z["time"].astype("datetime64[ns]"))
    k = (d.year >= 1979) & (d.year <= 2024)
    D = d[k].strftime("%Y-%m-%d").values
    _, _, frac = year_frac(D, "standard")
    t = np.arange(len(D), dtype=float)
    r1, r2 = rmm_from_band(z["olr"][k], z["u850"][k], z["u200"][k], frac, t, eofs)
    o = rmm_era5.load().reindex(d[k])
    ok = np.isfinite(r1) & np.isfinite(o.rmm1.values)
    c1 = np.corrcoef(r1[ok], o.rmm1.values[ok])[0, 1]
    c2 = np.corrcoef(r2[ok], o.rmm2.values[ok])[0, 1]
    ph, amp = phase_amp(r1, r2)
    oph, oamp = phase_amp(o.rmm1.values, o.rmm2.values)
    act = ok & (amp >= 1) & (oamp >= 1)
    same = np.mean(ph[act] == oph[act])
    near = np.mean(np.minimum((ph[act] - oph[act]) % 8, (oph[act] - ph[act]) % 8) <= 1)
    print(
        f"this machinery on ERA5 vs the observed RMM 1979-2024: r(RMM1) {c1:.3f}, r(RMM2) {c2:.3f}; phase identical on "
        f"{100 * same:.0f} % and within one phase on {100 * near:.0f} % of days active in both"
    )
    res = {
        "machinery_vs_observed_rmm": {
            "r_rmm1": round(c1, 3),
            "r_rmm2": round(c2, 3),
            "same_phase": round(same, 3),
            "within_one": round(near, 3),
            "years": "1979-2024",
        }
    }
    # u250 vs u200 (WB2 1.5-degree zarr, 00Z, 2014-2018)
    ds = xr.open_zarr(
        "gs://weatherbench2/datasets/era5/1959-2023_01_10-6h-240x121_equiangular_with_poles_conservative.zarr",
        storage_options={"token": "anon"},
    )
    u = ds["u_component_of_wind"].sel(time=slice("2014-01-01", "2018-12-31"), level=[850, 250, 200])
    u = u.isel(time=(u.time.dt.hour == 0).values).sel(latitude=slice(-15, 15))
    u = u.interp(longitude=np.arange(0, 360, 2.5)).transpose("time", "level", "latitude", "longitude").load()
    d2 = pd.DatetimeIndex(u.time.values).strftime("%Y-%m-%d").values
    _, _, f2 = year_frac(d2, "standard")
    t2 = np.arange(len(d2), dtype=float)
    bm = {L: band_mean(u.sel(level=L).values, u.latitude.values) for L in (850, 250, 200)}
    z = {**eofs, "eof_olr": np.zeros_like(eofs["eof_olr"])}
    a1, a2 = rmm_from_band(np.zeros_like(bm[850]), bm[850], bm[200], f2, t2, z)
    b1, b2 = rmm_from_band(np.zeros_like(bm[850]), bm[850], bm[250], f2, t2, z)
    ok = np.isfinite(a1) & np.isfinite(b1)
    pa, aa = phase_amp(a1, a2)
    pb, ab = phase_amp(b1, b2)
    act = ok & (aa >= 1) & (ab >= 1)
    res["u250_for_u200"] = {
        "r_rmm1": round(float(np.corrcoef(a1[ok], b1[ok])[0, 1]), 3),
        "r_rmm2": round(float(np.corrcoef(a2[ok], b2[ok])[0, 1]), 3),
        "same_phase": round(float(np.mean(pa[act] == pb[act])), 3),
        "amp_ratio": round(float(np.nanmedian(ab[ok] / aa[ok])), 3),
        "years": "2014-2018, 00Z, wind-only",
    }
    print("u250 in place of u200 (wind-only RMM, ERA5 2014-2018):", res["u250_for_u200"])
    (ARC / "validate.json").write_text(json.dumps(res, indent=1))


def _spectra_prop(band_pr, lat, dates, calendar):
    """E/W ratio (k 1-3, 30-96 d, Nov-Apr) and the Indian Ocean lag-regression Hovmoller of 10S-10N rain."""
    y, m, frac = year_frac(dates, calendar)
    sel = np.abs(lat) <= 10.0 + 1e-6
    x = band_mean(band_pr[:, sel, :], lat[sel])
    a, _ = anomalies(x, frac, np.arange(len(x), dtype=float), trend=True)
    a = np.nan_to_num(a.astype(np.float64))
    n, nl = a.shape
    east = west = 0.0
    for yy in np.unique(y)[:-1]:
        s = np.flatnonzero((y == yy) & (m == 11) & (np.r_[0, np.diff(m)] != 0))
        if not len(s):
            continue
        s = s[0]
        seg = a[s : s + 180]
        if len(seg) < 180:
            continue
        seg = (seg - seg.mean(0)) * np.hanning(180)[:, None]
        F = np.fft.fft2(seg)  # (freq, k)
        P = np.abs(F) ** 2
        fr = np.fft.fftfreq(180)
        kk = np.fft.fftfreq(nl, 1.0 / nl)
        per = np.where(fr != 0, 1.0 / np.abs(fr), np.inf)
        fb = (per >= 30) & (per <= 96)
        for ki in (1, 2, 3):
            # eastward: frequency and wavenumber of opposite sign in numpy's convention exp(i(k x - w t)) mapping
            e_ = P[np.ix_(fb & (fr > 0), kk == -ki)].sum() + P[np.ix_(fb & (fr < 0), kk == ki)].sum()
            w_ = P[np.ix_(fb & (fr > 0), kk == ki)].sum() + P[np.ix_(fb & (fr < 0), kk == -ki)].sum()
            east += e_
            west += w_
    ew = east / west if west > 0 else np.nan
    # 20-100 d band-pass via FFT, Nov-Apr days, regressed on the 75-85E box
    F = np.fft.rfft(a, axis=0)
    f = np.fft.rfftfreq(n)
    keep = (f >= 1 / 100) & (f <= 1 / 20)
    bp = np.fft.irfft(F * keep[:, None], n=n, axis=0)
    lon = np.arange(0, 360, 2.5)
    box = bp[:, (lon >= 75) & (lon <= 85)].mean(1)
    win = np.isin(m, [11, 12, 1, 2, 3, 4])
    lags = np.arange(-20, 21)
    H = np.zeros((len(lags), nl))
    idx = np.flatnonzero(win)
    idx = idx[(idx >= 20) & (idx < n - 20)]
    bx = box[idx]
    bx = (bx - bx.mean()) / bx.std()
    for i, L in enumerate(lags):
        H[i] = (bp[idx + L] * bx[:, None]).mean(0)
    return float(ew), H


def screen():
    import glob

    base = OBS / "gpcp.npz"
    o = np.load(base)
    lat = np.arange(-15, 15.01, 2.5)
    ew_o, H_o = _spectra_prop(o["pr_band"].astype(np.float32), lat, o["dates"], "standard")
    lon = np.arange(0, 360, 2.5)
    reg = (lon >= 60) & (lon <= 180)
    print(f"GPCP 1997-2024: E/W {ew_o:.2f}", flush=True)
    rows = [{"model": "OBS (GPCP)", "member": "", "ew": round(ew_o, 2), "prop_r": 1.0}]
    for f in sorted(glob.glob(str(RED / "*_pr.npz"))):
        name = Path(f).name[:-7]
        model, member = name.rsplit("_", 1)
        d = np.load(f)
        ew, H = _spectra_prop(d["pr_band"].astype(np.float32), lat, d["dates"], str(d["calendar"]))
        a, b = H[:, reg].ravel(), H_o[:, reg].ravel()
        r = float(np.corrcoef(a, b)[0, 1])
        rows.append({"model": model, "member": member, "ew": round(ew, 2), "prop_r": round(r, 3)})
        print(f"{model:18s} {member:12s} E/W {ew:5.2f}  propagation r {r:+.2f}", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(ARC / "screen.csv", index=False)
    np.savez_compressed(ARC / "screen_hov.npz", obs=H_o)


def select():
    """Apply the fixed screen and the family cap to screen.csv -> selected.json (the models used)."""
    df = pd.read_csv(ARC / "screen.csv")
    mod = df[~df.model.str.startswith("OBS")].copy()
    ew, pr_ = EW_MIN, PROP_MIN
    mod["pass"] = (mod.ew >= ew) & (mod.prop_r >= pr_)
    if mod["pass"].sum() < 6:
        ew, pr_ = EW_MIN2, PROP_MIN2
        mod["pass"] = (mod.ew >= ew) & (mod.prop_r >= pr_)
    mod["score"] = mod.ew * mod.prop_r
    mod["family"] = mod.model.map(lambda m: FAMILY.get(m, m))
    chosen = []
    for _fam, g in mod[mod["pass"]].sort_values("score", ascending=False).groupby("family", sort=False):
        chosen += list(g.model[:FAMILY_CAP])
    out = {
        "thresholds": {"ew": ew, "prop_r": pr_},
        "family_cap": FAMILY_CAP,
        "selected": sorted(chosen),
        "screen": [
            dict(model=r.model, member=r.member, ew=float(r.ew), prop_r=float(r.prop_r), **{"pass": bool(r["pass"])})
            for _, r in mod.sort_values("score", ascending=False).iterrows()
        ]
        + [
            dict(
                model="OBS (GPCP)",
                member="",
                ew=float(df[df.model.str.startswith("OBS")].ew.iloc[0]),
                prop_r=1.0,
                **{"pass": True},
            )
        ],
    }
    (ARC / "selected.json").write_text(json.dumps(out, indent=1))
    print(
        f"thresholds E/W >= {ew}, r >= {pr_}: {int(mod['pass'].sum())} pass; after the family cap {len(chosen)}: {sorted(chosen)}"
    )


def _member_rmm(model, member, eofs):
    r = np.load(RED / f"{model}_{member}_rlut.npz")
    u = np.load(RED / f"{model}_{member}_ua.npz")
    dates = r["dates"]
    assert (u["dates"] == dates).all(), "rlut/ua dates differ"
    cal = str(r["calendar"])
    lat = r["lat_band"]
    _, months, frac = year_frac(dates, cal)
    t = np.arange(len(dates), dtype=float)
    olr = band_mean(r["rlut_band"].astype(np.float32), lat)
    u8 = band_mean(u["u850_band"].astype(np.float32), lat)
    u2 = band_mean(u["u250_band"].astype(np.float32), lat)
    r1, r2 = rmm_from_band(olr, u8, u2, frac, t, eofs)
    r1, r2 = bandpass(r1), bandpass(r2)  # ENSO-free, as the observed index
    ph, amp = phase_amp(r1, r2)
    return dates, cal, months, frac, t, ph, amp, olr, r["lon_band"]


def compose(models):
    """Per-model composites (members pooled, day-weighted), saved to comp/<model>.npz: by MJO phase group (mjo_groups)
    and, as kw_<field>, by Kelvin-wave passage (kelvin_days)."""
    import glob

    eofs = load_eofs()
    COMP.mkdir(parents=True, exist_ok=True)
    for model in models:
        mems = sorted({Path(f).name[len(model) + 1 : -7] for f in glob.glob(str(RED / f"{model}_*_ua.npz"))})
        acc = {}
        days = np.zeros((2 * 8, NP))
        kdays = np.zeros((len(KW_BASES), KW_NP))
        stats = []
        run = {}
        for mem in mems:
            dates, _cal, months, frac, _t, ph, amp, olr, lon = _member_rmm(model, mem, eofs)
            ok = inner(len(amp))
            active = np.isfinite(amp) & (amp >= 1) & ok
            fn = RED / f"{model}_{mem}_n34.npz"  # the run's own ENSO (a member without Amon ts sits out the split)
            enso = enso_class(np.load(fn)["months"], np.load(fn)["n34"], dates) if fn.exists() else None
            kw = kelvin_filter(olr)
            kd = kelvin_days(kw, lon, ok & np.isfinite(olr).all(axis=1))
            run[mem] = (dates, months, frac, mjo_groups(ph, active), kd, enso)
            # propagation sanity: mean phase step on consecutive active days (eastward = +)
            st = ((ph[1:] - ph[:-1] + 4) % 8 - 4)[active[1:] & active[:-1]]
            stats.append(
                {
                    "member": mem,
                    "active_frac": round(float(active.mean()), 3),
                    "east_steps": round(float(np.mean(st > 0)), 3),
                    "west_steps": round(float(np.mean(st < 0)), 3),
                    "kelvin": kelvin_stats(kw, lon, kd, len(dates) / 365.25),
                }
            )
            days += count_days(run[mem][3], months, enso)
            kdays += count_days(kd, months, nper=KW_NP)
            print(
                f"  {model} {mem}: active {stats[-1]['active_frac']:.2f}, eastward steps {stats[-1]['east_steps']:.2f}, "
                f"Kelvin waves {stats[-1]['kelvin']}",
                flush=True,
            )
        fields = {}
        for fld in FIELDS:
            var, grid = fld.split("_")
            Ys, used = [], []
            for mem in mems:
                f = RED / f"{model}_{mem}_{SRCFILE.get(var, var)}.npz"
                if not f.exists():
                    continue
                d = np.load(f)
                dates = run[mem][0]
                if not (d["dates"] == dates).all():
                    j = pd.Index(d["dates"]).get_indexer(dates)
                    if (j < 0).any():
                        print(f"  {model} {mem} {fld}: dates misaligned, skipped")
                        continue
                    Y = d[f"{var}_{grid}"][j]
                else:
                    Y = d[f"{var}_{grid}"]
                Ys.append(Y.reshape(len(Y), -1))  # kept float16 as stored: a model may have dozens of members
                used.append(mem)
            if not Ys:
                continue
            fields[fld] = used
            K = n_knots(len(Ys[0]))
            B = smooth_fit(Ys, [run[mem][2] for mem in used], K)
            for mem, Y in zip(used, Ys):
                _, months, frac, groups, kd, enso = run[mem]
                A, C = smooth_apply(Y, frac, K, B)
                A = highpass(A)
                for key, (M, D, _, _) in (
                    (fld, composite(A, groups, months, windows(var), enso=enso)),
                    (f"kw_{fld}", composite(A, kd, months, KW_WINS, nper=KW_NP)),
                ):
                    acc.setdefault(key, [np.zeros_like(np.nan_to_num(M)), np.zeros((*M.shape[:3], 1))])
                    acc[key][0] += np.nan_to_num(M) * D[None, :, :, None]
                    acc[key][1] += D[None, :, :, None]
                if var in PCT_MIN:
                    Nm = month_normal(C, months)
                    acc.setdefault(f"{fld}_normal", [np.zeros_like(Nm), 0])
                    acc[f"{fld}_normal"][0] += Nm
                    acc[f"{fld}_normal"][1] += 1
            print(f"  {model} {fld}: {len(used)} member(s) fitted together, {K} knots", flush=True)
        out = {"days": days, "kw_days": kdays}
        for k, (s, n) in acc.items():
            out[k] = (
                (s / np.maximum(n, 1)).astype(np.float32)
                if not k.endswith("_normal")
                else (s / max(n, 1)).astype(np.float32)
            )
            if not k.endswith("_normal"):
                out[k][np.broadcast_to(n, out[k].shape) == 0] = np.nan
        np.savez_compressed(COMP / f"{model}.npz", **out)
        (COMP / f"{model}.json").write_text(
            json.dumps({"members": mems, "fields": fields, "stats": stats, "periods": [k for k, _, _ in PERIODS]})
        )
        print(f"{model}: {len(mems)} members, fields {sorted(k for k in out if k != 'days')}", flush=True)


def obs():
    """Observed composites by MJO phase group and by Kelvin-wave passage, with their event-bootstrap standard errors."""
    import rmm_era5

    rng = np.random.default_rng(20260927)
    od, oph, oamp, _, _, _ = obs_rmm()
    idx = pd.DataFrame({"phase": oph, "amp": oamp}, index=od)
    n = json.loads((HERE.parents[2] / "assets" / "sst" / "data" / "nino_history.json").read_text())
    oni = (n["months"], n["series"]["oni"]["anom"])  # CPC ONI: already a 3-month mean of relative anomalies
    # Kelvin waves from ERA5's RMM-band OLR (15S-15N), filtered over its whole record
    zb = np.load(OBS / rmm_era5.BANDS)
    bd = pd.DatetimeIndex(zb["time"].astype("datetime64[ns]"))
    assert (np.diff(bd.values).astype("timedelta64[D]").astype(int) == 1).all(), "band means not daily"
    kwo = pd.DataFrame(kelvin_filter(zb["olr"]), index=bd.strftime("%Y-%m-%d"))
    out = {}
    meta = {}
    for fld, (f, key) in {
        "tas_na": ("era5_t2m.npz", "tas_na"),
        "tas_sa": ("era5_t2m.npz", "tas_sa"),
        "z500_nh": ("era5_z500.npz", "z500_nh"),
        "psl_nh": ("era5_slp.npz", "psl_nh"),
        "u250_nh": ("era5_u250.npz", "u250_nh"),
        "u850_band": ("era5_u850.npz", "u850_band"),
        "chi_trop": ("era5_chi.npz", "chi_trop"),
        "pr_na": ("gpcp.npz", "pr_na"),
        "pr_sa": ("gpcp.npz", "pr_sa"),
        "prsn_na": ("era5_snow.npz", "prsn_na"),
        "pr_band": ("gpcp.npz", "pr_band"),
    }.items():
        d = np.load(OBS / f)
        dates = d["dates"]
        k = dates <= od[-1]
        dates = dates[k]
        Y = d[key][k].astype(np.float32)
        b = idx.reindex(dates)
        ph = b.phase.fillna(0).astype(int).values
        amp = b.amp.values
        _, months, frac = year_frac(dates, "standard")
        assert (pd.to_datetime(dates).to_series().diff().dropna() == pd.Timedelta(days=1)).all(), (
            f"{fld}: dates not daily"
        )
        ok = inner(len(dates))
        active = np.isfinite(amp) & (amp >= 1) & ok
        K = n_knots(len(dates))
        (A,), (C,) = smooth_anomalies([Y.reshape(len(Y), -1)], [frac], K)
        A = highpass(A)
        enso = enso_class(*oni, dates, oni=True)
        kw = kwo.reindex(dates).values
        kd = kelvin_days(kw, zb["lon"], ok & np.isfinite(kw).all(axis=1))
        for pre, groups, wins, nper, en in (
            ("", mjo_groups(ph, active), windows(fld.split("_")[0]), NP, enso),
            ("kw_", kd, KW_WINS, KW_NP, None),
        ):
            M, D, NE, SE = composite(A, groups, months, wins, boot=2000, rng=rng, enso=en, nper=nper)
            out[f"{pre}{fld}"] = M
            out[f"{pre}{fld}_se"] = SE
            out[f"{pre}{fld}_days"] = D
            out[f"{pre}{fld}_events"] = NE
        if fld.split("_")[0] in PCT_MIN:
            out[f"{fld}_normal"] = month_normal(C, months)
        meta[fld] = {
            "period": f"{dates[0]}..{dates[-1]}",
            "days": len(dates),
            "knots": K,
            "kelvin": kelvin_stats(np.nan_to_num(kw), zb["lon"], kd, len(dates) / 365.25),
        }
        print(
            f"obs {fld}: {meta[fld]}, median events per phase-period {int(np.median(out[f'{fld}_events'][:8]))}, "
            f"per three-phase group {int(np.median(out[f'{fld}_events'][8:]))}, Kelvin passages per season "
            f"{int(np.median(out[f'kw_{fld}_events']))}",
            flush=True,
        )
    np.savez_compressed(COMP / "OBS.npz", **out)
    (COMP / "OBS.json").write_text(json.dumps(meta))


def _cmip6_test(S, Dd):
    """S (model, window, group, period, cells) composites, Dd (model, group, period) days -> the multi-model mean, the
    robust mask (FDR over the map AND >= AGREE of the models agreeing on the sign), the FDR mask, the agreement and the
    number of models."""
    from scipy import stats as st

    S = np.where((Dd >= MIN_DAYS)[:, None, :, :, None], S, np.nan)
    n = np.sum(np.isfinite(S), axis=0)
    # the mean is left blank where fewer than 5 models have the cell: no test
    with np.errstate(invalid="ignore", divide="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # cells no model tests: all-NaN slices
        mm = np.nanmean(S, axis=0)
        # one-sample t-test across the models, written out (scipy's NaN-omitting path loops over every cell)
        t = mm / (np.nanstd(S, axis=0, ddof=1) / np.sqrt(n))
        p = 2 * st.t.sf(np.abs(t), np.maximum(n - 1, 1))
    p[n < 5] = np.nan
    agree = np.maximum(np.nansum(S > 0, 0), np.nansum(S < 0, 0)) / np.maximum(n, 1)
    fdr = np.zeros(p.shape, bool)
    for ix in np.ndindex(p.shape[:3]):
        fdr[ix] = benjamini_hochberg(p[ix], ALPHA)
    mm = np.where(n < 5, np.nan, mm)
    return mm, fdr & (agree >= AGREE - 1e-9), fdr, agree, n


def _obs_test(M, SE, NE):
    """Observed composites M (window, group, period, cells), their bootstrap SE and events NE (group, period) -> the
    FDR mask. The event bootstrap's standard error over n events is low by sqrt((n - 1) / n) and the ratio follows
    Student's t with n - 1 degrees of freedom, not a normal: with 8 events a normal test passes 13 % of null cells at a
    nominal 5 %."""
    from scipy import stats as st

    ne = np.maximum(NE, 2)[None, :, :, None].astype(float)
    pp = 2 * st.t.sf(np.abs(M / (SE * np.sqrt(ne / (ne - 1)))), ne - 1)
    pp = np.where((NE >= MIN_EVENTS)[None, :, :, None], pp, np.nan)
    sig = np.zeros(pp.shape, bool)
    for ix in np.ndindex(pp.shape[:3]):
        sig[ix] = benjamini_hochberg(pp[ix], ALPHA)
    return sig


def drawn(R):
    """What the renderer draws of the reference: no snowfall, single months or observed ENSO split (too few cases to
    tell), each field rounded to STEP. -> (arrays, the periods kept)."""
    keep = [i for i, (k, _, _) in enumerate(PERIODS) if not (k[0] == "m" and k[1:].isdigit())]
    whole = [i for i in keep if PERIODS[i][0] not in PERIOD_ENSO]
    if keep[: len(whole)] != whole:
        raise ValueError("the periods split by ENSO state come after the whole ones")
    out = {}
    for k, full in R.items():
        v = full
        data, _, name = k.partition("_")
        if k.endswith("_raw") or name.startswith("prsn"):
            continue
        if data in ("obs", "cmip6"):  # the period is the last axis of the counts, the one before the cells of the rest
            axis = v.ndim - 1 if k.endswith(("_events", "_nmod")) else v.ndim - 2
            v = np.take(v, whole if data == "obs" else keep, axis=axis)
        if v.dtype == np.float16:
            step = STEP[name.split("_")[0]]
            v = (np.round(v.astype(np.float64) / step) * step).astype(np.float16)
        out[k] = v
    return out, [[PERIODS[i][0], PERIODS[i][1]] for i in keep]


def reference(models):
    """Multi-model means, observed composites and their masks -> the committed reference: by MJO phase group (window =
    site lag, group = phases 1-8 then TRIPLES) under <data>_<field>, and by Kelvin-wave passage under <data>kw_<field>
    as (base, window, period, cells); <the same>_sig the robust (CMIP6) or significant (observed) cells."""
    from cmip6_mjo_extract import GRIDS

    O = np.load(COMP / "OBS.npz")
    R = {}
    summ = {
        "models": models,
        "lags": list(SITE_LAGS),
        "fields": list(FIELDS),
        "robust_frac": {},
        "obs_sig_frac": {},
        "robust_frac_seasons": {},
        "robust_area": {},
        "robust_area_three": {},
        "obs_sig_frac_seasons": {},
        "obs_sig_frac_seasons_three": {},
        "kelvin_robust_area": {},
        "kelvin_obs_sig_frac": {},
        "periods": [[k, lab] for k, lab, _ in PERIODS],
        "triples": [list(t) for t in TRIPLES],
    }
    SEAS = [i for i, (k, _, _) in enumerate(PERIODS) if k in ("djf", "mam", "jja", "son")]
    for fld in FIELDS:
        var, grid = fld.split("_")
        lat = GRIDS[grid][0]
        Ms, Ks, Ds, KDs, Nms, used = [], [], [], [], [], []
        for m in models:
            f = COMP / f"{m}.npz"
            if not f.exists():
                continue
            z = np.load(f)
            if fld not in z.files:
                continue
            Ms.append(z[fld])
            Ks.append(z[f"kw_{fld}"])
            Ds.append(z["days"])
            KDs.append(z["kw_days"])
            Nms.append(z[f"{fld}_normal"] if var in PCT_MIN else None)
            used.append(m)
        variants = [(fld, None)] + ([(f"{var}pct_{grid}", "pct")] if var in PCT_MIN else [])
        for name, kind in variants:
            for kw in (False, True):
                pre, cut = ("kw_", KW_NP) if kw else ("", NP)  # Kelvin waves: the seasons and NDJFM
                # snowfall by MJO phase: the week's total (its windows are FIELD_WIN's weeks); by Kelvin wave: per day
                scale = 7.0 if var == "prsn" and kind is None and not kw else 1.0

                if Ms:
                    S = np.stack(Ks if kw else Ms) * scale  # (model, window, group, period, cells)
                    if kind == "pct":
                        S = pct_of_normal(S, np.stack(Nms)[:, None, None, :cut], PCT_MIN[var])
                    mm, sig, fdr, agree, n = _cmip6_test(S, np.stack(KDs if kw else Ds))
                    nmod = n.max(axis=-1).astype(np.int16)
                    summ.setdefault("models_used", {})[name] = used
                    if kw:
                        # (base, window, period, cells): a base reads like an MJO lag, a window like a phase
                        R[f"cmip6kw_{name}"] = mm.astype(np.float16).transpose(1, 0, 2, 3)
                        R[f"cmip6kw_{name}_sig"] = sig.transpose(1, 0, 2, 3)
                        R[f"cmip6kw_{name}_nmod"] = nmod.transpose(1, 0, 2)
                        w = np.repeat(np.cos(np.deg2rad(lat)), sig.shape[-1] // len(lat))
                        shr = (sig * w).sum(-1).mean(0) / w.sum()  # (base, period), mean over the windows
                        summ["kelvin_robust_area"][name] = {
                            f"{360 - b:.0f}W": {PERIODS[j][0]: round(float(shr[i, j]), 3) for j in range(KW_NP)}
                            for i, b in enumerate(KW_BASES)
                        }
                    else:
                        summ["robust_area"][name] = {
                            f"{a:.3g}": area_share((fdr & (agree >= a - 1e-9))[:, :8], lat) for a in (AGREE, AGREE_ALT)
                        }
                        summ["robust_area_three"][name] = area_share(sig[:, 8:], lat)
                        summ["robust_frac_seasons"][name] = round(float(np.mean(sig[:, :8][:, :, SEAS])), 3)
                        summ["robust_frac"][name] = round(float(np.mean(sig[:, :8])), 3)
                        R[f"cmip6_{name}"] = mm.astype(np.float16)
                        R[f"cmip6_{name}_sig"] = sig
                        R[f"cmip6_{name}_raw"] = mm.astype(np.float16)
                        R[f"cmip6_{name}_nmod"] = nmod
                # observed
                M, SE, NE = O[f"{pre}{fld}"] * scale, O[f"{pre}{fld}_se"] * scale, O[f"{pre}{fld}_events"]
                if kind == "pct":
                    Nm = O[f"{fld}_normal"][None, None, :cut]
                    M, SE = pct_of_normal(M, Nm, PCT_MIN[var]), pct_of_normal(SE, Nm, PCT_MIN[var])
                sig = _obs_test(M, SE, NE)
                shown = np.where((NE >= MIN_EVENTS)[None, :, :, None], M, np.nan)
                if kw:
                    R[f"obskw_{name}"] = shown.astype(np.float16).transpose(1, 0, 2, 3)
                    R[f"obskw_{name}_sig"] = sig.transpose(1, 0, 2, 3)
                    R[f"obskw_{name}_events"] = NE.astype(np.int16)  # (base, period)
                    summ["kelvin_obs_sig_frac"][name] = round(float(np.mean(sig)), 3)
                else:
                    R[f"obs_{name}"] = shown.astype(np.float16)
                    R[f"obs_{name}_sig"] = sig
                    R[f"obs_{name}_raw"] = M.astype(np.float16)
                    R[f"obs_{name}_events"] = NE.astype(np.int16)
                    summ["obs_sig_frac"][name] = round(float(np.mean(sig[:, :8])), 3)
                    summ["obs_sig_frac_seasons"][name] = round(float(np.mean(sig[:, :8][:, :, SEAS])), 3)
                    summ["obs_sig_frac_seasons_three"][name] = round(float(np.mean(sig[:, 8:][:, :, SEAS])), 3)

    # teleconnection realism and CMIP6-vs-observed agreement (raw composites, lag +10 d)
    def wpat(a, b, lat):
        w = np.repeat(np.cos(np.deg2rad(lat)), a.size // len(lat))
        ok = np.isfinite(a) & np.isfinite(b)
        if ok.sum() < 20:
            return np.nan
        a, b, w = a[ok], b[ok], w[ok]
        a = a - np.average(a, weights=w)
        b = b - np.average(b, weights=w)
        return float(np.sum(w * a * b) / np.sqrt(np.sum(w * a * a) * np.sum(w * b * b)))

    L10 = SITE_LAGS.index(10)
    latn = GRIDS["nh"][0]
    nh20 = np.repeat(latn >= 20, len(GRIDS["nh"][1]))
    oz = O["z500_nh"][L10].astype(np.float64)  # (phase, month, cells)
    tele = {}
    for m in models:
        f = COMP / f"{m}.npz"
        if not f.exists() or "z500_nh" not in np.load(f).files:
            continue
        mz = np.load(f)["z500_nh"][L10].astype(np.float64)
        rs = [wpat(mz[q, 0][nh20], oz[q, 0][nh20], latn[latn >= 20]) for q in range(8)]  # period 0 = DJF
        amp = np.nanmean([np.nanstd(mz[q, 0][nh20]) / np.nanstd(oz[q, 0][nh20]) for q in range(8)])
        tele[m] = {"djf_lag10_pattern_r": round(float(np.nanmean(rs)), 3), "amp_ratio": round(float(amp), 2)}
    summ["teleconnection_djf_lag10"] = tele
    agree = {}
    for name in [k[len("cmip6_") : -len("_raw")] for k in R if k.startswith("cmip6_") and k.endswith("_raw")]:
        g = name.split("_")[-1]
        lat = GRIDS[g][0]
        mm = R[f"cmip6_{name}_raw"][1].astype(np.float64)
        oo = R[f"obs_{name}_raw"][1].astype(np.float64)
        rr = [[wpat(mm[q, mo], oo[q, mo], lat) for mo in range(NP)] for q in range(8)]
        ar = [[np.nanstd(mm[q, mo]) / np.nanstd(oo[q, mo]) for mo in range(NP)] for q in range(8)]
        agree[name] = {
            "pattern_r_lag10_median_seasons": round(
                float(np.nanmedian([[rr[q][mo] for mo in SEAS] for q in range(8)])), 3
            ),
            "pattern_r_lag10_by_period": {
                PERIODS[mo][0]: round(float(np.nanmean([rr[q][mo] for q in range(8)])), 3) for mo in range(NP)
            },
            "amp_ratio_lag10_median_seasons": round(
                float(np.nanmedian([[ar[q][mo] for mo in SEAS] for q in range(8)])), 2
            ),
        }
    summ["cmip6_vs_obs"] = agree
    for g in ("na", "sa", "band", "trop", "nh"):
        R[f"lat_{g}"] = GRIDS[g][0]
        R[f"lon_{g}"] = GRIDS[g][1]
    selj = json.loads((ARC / "selected.json").read_text()) if (ARC / "selected.json").exists() else {}
    summ["screen"] = selj.get("screen", [])
    summ["thresholds"] = selj.get("thresholds", {})
    summ["validation"] = json.loads((ARC / "validate.json").read_text()) if (ARC / "validate.json").exists() else {}
    cj = {m: json.loads((COMP / f"{m}.json").read_text()) for m in models if (COMP / f"{m}.json").exists()}
    summ["members"] = {m: j["members"] for m, j in cj.items()}
    nm = [len(j["members"]) for j in cj.values()]
    nz = [len(j["fields"].get("z500_nh", [])) for j in cj.values()]
    ns = [len(j["fields"].get("prsn_na", [])) for j in cj.values()]
    summ["members_note"] = (
        f"{sum(nm)} historical members in all ({min(nm)} to {max(nm)} per model), 1979&ndash;2014; the 500&nbsp;hPa "
        f"composites use the {sum(nz)} members of {sum(n > 0 for n in nz)} models with daily 500&nbsp;hPa height, "
        f"the snowfall composites the {sum(ns)} members of {sum(n > 0 for n in ns)} models with daily snowfall."
    )
    summ["period_note"] = "seasons DJF/MAM/JJA/SON, extended winter NDJFM, and single calendar months"
    summ["index_note"] = (
        "RMM1/RMM2 band-passed 20-100 d and renormalised, observed (ERA5 RMM, 1979-2024) and CMIP6 alike"
    )
    summ["field_filter"] = {
        "highpass_days": HP_CUT,
        "edge_days_dropped": HP_HALF,
        "knot_years": KNOT_YEARS,
        "harmonics": 3,
        "knots": {k: v.get("knots") for k, v in json.loads((COMP / "OBS.json").read_text()).items()},
    }
    # each observed field's record (ERA5 fields differ: the local store holds some years only)
    summ["obs_periods"] = {k: v["period"] for k, v in json.loads((COMP / "OBS.json").read_text()).items()}
    summ["detrendcheck"] = (
        json.loads((ARC / "detrendcheck.json").read_text()) if (ARC / "detrendcheck.json").exists() else {}
    )
    summ["lag_windows"] = {str(k): list(v) for k, v in LAGWIN.items()}
    summ["field_windows"] = {f: {str(k): list(v) for k, v in w.items()} for f, w in FIELD_WIN.items()}
    # the Kelvin waves: the band, the passage rule, and each record's passages a year, filtered-OLR standard deviation
    # (W m-2) and 90W -> 60W lag (days); CMIP6 as each model's median over its members
    summ["kelvin"] = {
        "bases": [f"{360 - b:.0f}W" for b in KW_BASES],
        "windows": [list(w) for w in KW_WINS],
        "band": KW_BAND,
        "z": KW_Z,
        "sep_days": KW_SEP,
        "obs": json.loads((COMP / "OBS.json").read_text())["tas_na"]["kelvin"],
        "cmip6": {
            m: {
                k: np.median([s_["kelvin"][k] for s_ in j["stats"]], axis=0).round(2).tolist()
                for k in ("per_year", "sd", "lag_90w_60w")
            }
            for m, j in cj.items()
        },
    }
    summ["tests"] = {
        "agree": round(AGREE, 4),
        "alpha": ALPHA,
        "min_models": 5,
        "min_days": MIN_DAYS,
        "min_events": MIN_EVENTS,
        "boot": 2000,
    }
    summ["ensocheck"] = json.loads((ARC / "ensocheck.json").read_text()) if (ARC / "ensocheck.json").exists() else {}
    # the committed reference carries only what the renderer draws; the composites of every period stay in the archive
    arrays, summ["periods"] = drawn(R)
    np.savez_compressed(COMP / "reference_raw.npz", **{k: v for k, v in R.items() if k.endswith("_raw")})
    np.savez_compressed(REF / "mjo_impacts_site.npz", **arrays)
    (REF / "mjo_impacts_site.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ, indent=1))


def detrendcheck(models=("CESM2", "MPI-ESM1-2-HR", "CNRM-CM6-1")):
    """What is left at low frequency in the impact-field anomalies, on test cells, for v1 (mean + 3 fixed harmonics +
    linear trend), steps 1+2 (time-varying harmonics + spline trend) and the final field (+ 120-day high-pass):
    the share of variance at periods over 120 days, and the trend (per decade) of the DJF and JJA seasonal means with
    its standard error, plus the change of the DJF mean between the first and the last decade (a drifting seasonal cycle)."""
    from cmip6_mjo_extract import GRIDS

    cells = {
        "central US tas": ("tas_na", 40.0, 265.0),
        "Alaska tas": ("tas_na", 65.0, 210.0),
        "Colombia pr": ("pr_sa", 5.0, 286.0),
        "SE Brazil pr": ("pr_sa", -21.0, 313.0),
        "Arctic z500": ("z500_nh", 80.0, 0.0),
    }
    obsf = {"tas": ("era5_t2m.npz", "tas_{g}"), "pr": ("gpcp.npz", "pr_{g}"), "z500": ("era5_z500.npz", "z500_{g}")}

    def cell(fld, la, lo):
        g = fld.split("_")[1]
        lat, lon = GRIDS[g]
        return int(np.argmin(np.abs(lat - la)) * len(lon) + np.argmin(np.abs((lon - lo + 180) % 360 - 180)))

    def metrics(a, dates):
        a = np.asarray(a, float)
        ok = np.isfinite(a)
        i0, i1 = np.flatnonzero(ok)[[0, -1]]
        x = a[i0 : i1 + 1].copy()
        x[~np.isfinite(x)] = 0.0
        x -= x.mean()
        P = np.abs(np.fft.rfft(x)) ** 2
        f = np.fft.rfftfreq(len(x))
        low = float(P[(f > 0) & (f < 1 / 120)].sum() / P[f > 0].sum())
        d = pd.Series(dates)
        y = d.str.slice(0, 4).astype(int).values
        m = d.str.slice(5, 7).astype(int).values
        out = {"var_frac_gt120d": round(low, 4)}
        for sea, mons in (("DJF", [12, 1, 2]), ("JJA", [6, 7, 8])):
            sy = np.where(m == 12, y + 1, y) if sea == "DJF" else y
            k = np.isin(m, mons) & ok
            s_ = pd.Series(a[k]).groupby(sy[k]).agg(["mean", "size"])
            s_ = s_[s_["size"] >= 80]["mean"]
            if len(s_) < 10:
                continue
            X = np.column_stack([np.ones(len(s_)), (s_.index.values - s_.index.values.mean()) / 10.0])
            b, res = np.linalg.lstsq(X, s_.values, rcond=None)[:2]
            se = float(np.sqrt(res[0] / (len(s_) - 2) / np.sum(X[:, 1] ** 2))) if len(res) else np.nan
            out[f"{sea}_trend_per_decade"] = round(float(b[1]), 4)
            out[f"{sea}_trend_se"] = round(se, 4)
            if sea == "DJF":
                out["DJF_last_minus_first_decade"] = round(float(s_.values[-10:].mean() - s_.values[:10].mean()), 4)
        return out

    res = {}
    for name, (fld, la, lo) in cells.items():
        var, g = fld.split("_")
        c = cell(fld, la, lo)
        # observed
        f, key = obsf[var]
        d = np.load(OBS / f)
        dates = d["dates"]
        k = dates <= "2024-02-24"
        dates = dates[k]
        Y = d[key.format(g=g)][k].astype(np.float32).reshape(k.sum(), -1)[:, [c]]
        _, _months, frac = year_frac(dates, "standard")
        t = np.arange(len(dates), dtype=float)
        a1, _ = anomalies(Y, frac, t, trend=True)
        (a2,), _ = smooth_anomalies([Y], [frac], n_knots(len(dates)))
        a3 = highpass(a2)
        res[f"obs | {name}"] = {
            "v1": metrics(a1[:, 0], dates),
            "steps 1+2": metrics(a2[:, 0], dates),
            "final": metrics(a3[:, 0], dates),
        }
        # CMIP6
        for model in models:
            import glob

            fs = sorted(glob.glob(str(RED / f"{model}_*_{var}.npz")))
            if not fs:
                continue
            Ys, fr, ds = [], [], []
            for f_ in fs:
                z = np.load(f_)
                cal = str(z["calendar"])
                dd = z["dates"]
                Ys.append(z[f"{var}_{g}"].astype(np.float32).reshape(len(dd), -1)[:, [c]])
                ds.append(dd)
                fr.append(year_frac(dd, cal)[2])
            t = np.arange(len(ds[0]), dtype=float)
            a1, _ = anomalies(Ys[0], fr[0], t, trend=True)
            A2, _ = smooth_anomalies(Ys, fr, n_knots(len(ds[0])))
            res[f"{model} ({len(fs)} member{'s' if len(fs) > 1 else ''}) | {name}"] = {
                "v1": metrics(a1[:, 0], ds[0]),
                "steps 1+2": metrics(A2[0][:, 0], ds[0]),
                "final": metrics(highpass(A2[0])[:, 0], ds[0]),
            }
        print(name, json.dumps({k: v for k, v in res.items() if k.endswith(name)}, indent=None), flush=True)
    (ARC / "detrendcheck.json").write_text(json.dumps(res, indent=1))


def ensocheck(models):
    """DJF active-day fraction (amplitude >= 1) by ENSO class, observed (the ERA5 RMM unfiltered and band-passed) and
    CMIP6. Without the CMIP6 reductions at hand (the observed-only rebuild) the previous file's CMIP6 part is kept."""
    n = json.loads((HERE.parents[2] / "assets" / "sst" / "data" / "nino_history.json").read_text())
    oni = dict(zip(n["months"], n["series"]["oni"]["anom"]))
    d, _ph, amp, _ph0, amp0, _r2s = obs_rmm()
    df = pd.DataFrame({"date": d, "amp": amp, "amp0": amp0})
    df["y"] = df.date.str.slice(0, 4).astype(int)
    df["m"] = df.date.str.slice(5, 7).astype(int)
    df = df[df.m.isin([12, 1, 2])]
    df["season"] = np.where(df.m == 12, df.y + 1, df.y)
    rows = []
    for sy, g in df.groupby("season"):
        fin = g[np.isfinite(g.amp.values.astype(float))]
        if len(g) < 85 or len(fin) < 75:  # filter end effects blank the record's last season
            continue
        o = oni.get(f"{sy}-01")
        rows.append((sy, o, float((fin.amp >= 1).mean()), float((g.amp0 >= 1).mean())))
    t = pd.DataFrame(rows, columns=["season", "oni", "active_fixed", "active_raw"])

    def cls(o):
        return "strong El Nino" if o >= 1.5 else "El Nino" if o >= 0.5 else "La Nina" if o <= -0.5 else "neutral"

    t["cls"] = t.oni.map(cls)
    out = {"method": "RMM1/RMM2 band-passed 20-100 d (whole record) and renormalised", "obs": {}, "obs_by_season": {}}
    for era, sel in (("all", t.season > 0),):
        g = t[sel]
        out["obs"][era] = {
            c: {
                "n": int((g.cls == c).sum()),
                "active_raw": round(float(g[g.cls == c].active_raw.mean()), 2),
                "active_fixed": round(float(g[g.cls == c].active_fixed.mean()), 2),
            }
            for c in ("strong El Nino", "El Nino", "neutral", "La Nina")
            if (g.cls == c).any()
        }
    for sy in (2016, 2024):
        r = t[t.season == sy]
        if len(r):
            out["obs_by_season"][f"{sy - 1}/{str(sy)[2:]}"] = {
                "raw": round(float(r.active_raw.iloc[0]), 2),
                "fixed": round(float(r.active_fixed.iloc[0]), 2),
            }
    from scipy import stats as st

    g = t[t.season <= 2024]
    a, b = g[g.cls == "strong El Nino"].active_fixed, g[g.cls == "neutral"].active_fixed
    out["obs_mwu_strong_vs_neutral_fixed_p"] = (
        round(float(st.mannwhitneyu(a, b).pvalue), 3) if len(a) and len(b) else None
    )
    # CMIP6: per run, DJF seasons classed by the run's own DJF Nino-3.4 anomaly (in its own sd units x obs sd)
    import glob

    eofs = load_eofs()
    mod = {}
    if not glob.glob(str(RED / "*_ua.npz")):
        prev = ARC / "ensocheck.json"
        mod = json.loads(prev.read_text()).get("cmip6", {}) if prev.exists() else {}
        print(f"no CMIP6 reductions in {RED}: the CMIP6 part ({len(mod)} models) is kept from the previous file")
        models = []
    for m in models:
        vals = {c: [] for c in ("strong El Nino", "El Nino", "neutral", "La Nina")}
        for f in glob.glob(str(RED / f"{m}_*_ua.npz")):
            mem = Path(f).name[len(m) + 1 : -7]
            if not (RED / f"{m}_{mem}_n34.npz").exists():
                continue
            dates, _cal, months, _frac, _tt, _ph, amp_, *_ = _member_rmm(m, mem, eofs)
            z = np.load(RED / f"{m}_{mem}_n34.npz")
            mm = pd.Series(z["months"])
            v = z["n34"].astype(float)
            mon = mm.str.slice(5, 7).astype(int).values
            for k in range(1, 13):
                v[mon == k] -= v[mon == k].mean()
            ser = dict(zip(mm, v))
            yy = pd.Series(dates).str.slice(0, 4).astype(int).values
            season = np.where(months == 12, yy + 1, yy)
            for sy in np.unique(season):
                sel_ = (season == sy) & np.isin(months, [12, 1, 2]) & np.isfinite(amp_)
                if sel_.sum() < 75:
                    continue
                o = np.mean([ser.get(f"{sy - 1}-12", np.nan), ser.get(f"{sy}-01", np.nan), ser.get(f"{sy}-02", np.nan)])
                if np.isfinite(o):
                    vals[cls(o)].append(float((amp_[sel_] >= 1).mean()))
        mod[m] = {c: {"n": len(v_), "active": round(float(np.mean(v_)), 2)} for c, v_ in vals.items() if v_}
    out["cmip6"] = mod
    (ARC / "ensocheck.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


def main() -> int:
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "validate":
        validate()
    elif cmd == "screen":
        screen()
    elif cmd == "select":
        select()
    elif cmd == "ensocheck":
        ensocheck(sys.argv[2:])
    elif cmd == "compose":
        compose(sys.argv[2:])
    elif cmd == "obs":
        obs()
    elif cmd == "detrendcheck":
        detrendcheck()
    elif cmd == "reference":
        reference(sys.argv[2:])
    else:
        print(__doc__)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
