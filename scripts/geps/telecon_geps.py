#!/usr/bin/env python3
"""Teleconnection indices from every GEPS member, days 1-35 — plumes,
weekly probabilities, change vs the previous run, and an observed tail.

The projectors come from build_telecon_patterns.py (CPC-style RPCA of NCEP/NCAR
R1 500 hPa height for the NH patterns, SLP EOF1 for the AO and AAO). Here they
are applied to three things on the same 2.5 deg grid and in the same units:

  members    every GEPS member's de-drifted anomaly (forecast.py: forecast minus
             the lead-matched GEPS8 hindcast climatology, re-based onto
             1991-2020 with the ERA5 period shift, exactly as the maps are),
             so the forecast index carries no model drift;
  observed   GEPS's own 00Z analyses (day 0, ensemble mean) for the last
             weeks, against the NCEP 1991-2020 day-of-year climatology — the
             tail the forecast should join. (NCEP/NCAR R1 ended in March 2026,
             so the reanalysis cannot supply a current tail; the Datamart
             keeps ~25 days of analyses and telecon/analysis/ keeps them from
             there on.) For sea-level pressure the tail is the DAILY
             MEAN of the 00Z run's 0/6/12/18 h steps, not the instantaneous
             00Z analysis: a fixed-UTC pressure difference between Tahiti and
             Darwin (or the east Pacific and Indonesia) carries the S1/S2
             atmospheric tides as a constant ~1-2 hPa offset, 0.6-1 seasonal sd
             of the SOI/EQSOI, and the daily-mean climatology it is compared
             with has none. Four 6-hourly samples cancel both tides exactly,
             which is also how forecast.py builds every member day. Days that
             have left the Datamart fall back to the 00Z field plus the mean
             (daily - 00Z) offset measured on the days that have both. The
             500 hPa tail stays instantaneous (the tide there is metres at
             20-90N against index sigmas of 50-100 m).
  CPC        CPC's own published daily AO/NAO/PNA/AAO, drawn as markers on the
             tail, so the reader can see how closely this reproduction tracks
             the operational index (r in the validation file). For the two
             SLP ENSO indices (SOI, EQSOI — slp box differences, negative in
             El Nino) CPC publishes monthly values only: those are drawn as
             a bar across each month, put in daily-index units with the
             pattern file's monthly_sd (the std of monthly means of the
             annually standardized daily index) and the seasonal factor; the
             SOI also gets the Long Paddock (Queensland) daily SOI as markers.
             EPO and WPO get ERA5 markers on PSL's boxes (era5_epo_wpo.py):
             PSL's own daily series were built on R1 and ended with it.

When telecon/hindcast_indices.nc exists (telecon_hindcast.py), every weekly
probability is also CALIBRATED: the hindcast starts within +-45 days of the
init day-of-year give, per index and week, the anomaly correlation r (skill),
the regression obs = a*fcst + b and its residual spread s, and the live
ensemble-mean weekly index m becomes P(week >= +0.5) from the regression's
predictive distribution (cal_cdf: Student t, widened for the fit's own
uncertainty on the effective sample). With no skill that collapses to
climatology, which is the honest week-5 answer. The hindcast mean is 4 members
against 21 live, so a is a touch conservative. The hindcast is de-drifted
leave-one-year-out (each start against a climatology and an ERA5 re-basing
normal without its own season), so r is out of sample and the regression is
fitted on forecasts made the way the live one is. A week counts as skilful only
when r >= SKILL_MIN AND r is significant at P_MAX: a one-sided t-test on the
effective sample size n (1 - r1 r2) / (1 + r1 r2), r1 r2 the lag-1
autocorrelations of the forecast and observed weekly series over consecutive
hindcast starts (Bretherton et al. 1999; the starts are 1-3 days apart, so their
weeks overlap and n_eff is far below n) - the GEFS page's test (gefs_telecon.py)
- AND it passes Benjamini-Hochberg at FDR_Q over every index x week cell of the
init.

The calibration itself is tested by CROSS-VALIDATION on the same pool: each
year's season is scored with the regression refitted on the other years
(cross_validate), giving the PIT of the observed weekly index (its probit z
should be N(0, 1)) and reliability counts of P(>= +0.5) and P(<= -0.5). A cell
is flagged miscalibrated when the mean of z (bias) or its standard deviation
(over- or under-confidence) departs from 0 or 1 under a bootstrap over hindcast
years (a season's starts share weather; years are close to independent) and the
departure survives Benjamini-Hochberg at FDR_Q over every test of the init.

Everything is in standard deviations of the DAILY index over 1991-2020, so
"+1" means a day at the 84th percentile of daily variability, and a WEEKLY
mean of +1 is a strong signal. Probabilities are member fractions of a 21-
member ensemble, so they resolve to about 5% and 0%/100% mean "no member",
not certainty.

Outputs (figs/ and the site's assets/geps/)
  geps_telecon_series.webp   one panel per index: observed tail, CPC markers,
                             p10-p90 and p25-p75 bands, ensemble mean, and
                             the previous run's mean on the common days
  geps_telecon_probs.webp    weeks 1-5 x indices: P(<= -0.5), neutral,
                             P(>= +0.5) as stacked bars, weekly mean and its
                             change vs the previous run
  geps_telecon_probs_nao.webp  the same for the NAO by its four definitions
                             (CPC; Hurrell's and Jones's station pairs and
                             Hurrell's principal component in sea-level
                             pressure) and the Greenland Blocking Index, which
                             also get plumes but stay off the series board
  geps_telecon_reliability.webp  the cross-validated test of the calibration:
                             reliability diagrams and PIT histograms by week,
                             and the cells flagged miscalibrated
  telecon.json               all of the above as numbers, for the page table

    python telecon_geps.py --cycle 20260903
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import pyproj  # noqa: F401  before xarray/eccodes: eccodes preloads its own libproj
import numpy as np
import pandas as pd
import xarray as xr
from quantmet.stats import benjamini_hochberg
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
import house
import member_detail as MD
import palette
import telecon_board
import telecon_runs

house.apply()
import matplotlib.dates as mdates

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1] / "scripts" / "lib")]
import paths
import archive
import month_blend
import refpack
import render_maps as rm  # (reref)
import forecast as fcmod  # (_grab, coarsen25)
import era5_epo_wpo
from telecon_io import (
    cpc_daily,
    cpc_monthly,
    cpc_soi_monthly,
    cpc_eqsoi_monthly,
    longpaddock_daily_soi,
    CPC,
    TC,
    period_shift,
)

sys.path.insert(0, str(paths.REPO / "scripts" / "strat"))
import strat_maps as sm  # (100 hPa gribs)
import strat_series as ss  # (members())

LIVE = paths.LIVE
FIGS = paths.FIGS
SITE = paths.SITE_ASSETS
TCR = paths.TC_REF  # static reference: patterns, validation, hindcast indices
WEEKS = [(1, 7), (8, 14), (15, 21), (22, 28), (29, 35)]
ORDER = [
    "ao",
    "nao",
    "pna",
    "epo",
    "wpo",
    "soi",
    "eqsoi",
    "ea",
    "wp",
    "epnp",
    "eawr",
    "sca",
    "tnh",
    "pol",
    "nam100",
    "aao",
    "nao_hurrell",
    "nao_pc",
    "nao_jones",
    "gbi",
]
# the NAO's other definitions and the Greenland Blocking Index: drawn behind the NAO's own picker, not on the boards
NAO_FLAVOURS = ("nao_hurrell", "nao_pc", "nao_jones", "gbi")
SKILL_MIN = 0.25  # hindcast anomaly correlation below this = "no skill", shaded
P_MAX = 0.05  # ... and so is a correlation not significant at this level (one-sided, on n_eff)
FDR_Q = 0.10  # ... or one that fails Benjamini-Hochberg at this rate over every index x week cell of the init
INK, MUTED = "#2f2c28", "#5a5650"  # annotation greys: the lighter ones were hard to read
TAIL_DAYS = 45
ANA = paths.ANA  # GEPS day-0 ensemble-mean fields at 2.5 deg, one npz per day
WINDOW_DOY = 45  # hindcast starts pooled for skill/calibration
THR = 0.5  # +-0.5 sd of the daily index = "positive"/"negative" phase
CV_BINS = 10  # PIT and reliability-diagram bins of the cross-validated test
BOOT = 2000  # bootstrap draws over hindcast years for the PIT tests
CPC_URL = {
    "ao": "cwlinks/norm.daily.ao.cdas.z1000.19500101_current.csv",
    "nao": "cwlinks/norm.daily.nao.cdas.z500.19500101_current.csv",
    "pna": "cwlinks/norm.daily.pna.cdas.z500.19500101_current.csv",
    "aao": "cwlinks/norm.daily.aao.cdas.z700.19790101_current.csv",
}
CPC_MONTHLY_URL = {
    "soi": ("https://www.cpc.ncep.noaa.gov/data/indices/soi", "soi.txt"),
    "eqsoi": ("https://www.cpc.ncep.noaa.gov/data/indices/reqsoi.for", "reqsoi.for"),
}
LONGPADDOCK_URL = (
    "https://data.longpaddock.qld.gov.au/SeasonalClimateOutlook/SouthernOscillationIndex/"
    "SOIDataFiles/DailySOI1887-1989Base.txt"
)


STAMPS = TC / "refreshed.json"  # when each file was last fetched; mtimes do not survive the frames-branch round trip


def refresh(url, dest, max_age_h=12):
    """Re-download a file the source updates daily, unless this pipeline fetched it within max_age_h. A failed
    refresh keeps the copy already held (the overlay is then a few days short, not missing)."""
    if os.environ.get("GEPS_OFFLINE") == "1":
        return
    try:
        st = json.loads(STAMPS.read_text()) if STAMPS.exists() else {}
    except ValueError:
        st = {}
    key = str(dest.relative_to(TC)) if dest.is_relative_to(TC) else str(dest)
    if (
        dest.exists()
        and key in st
        and pd.Timestamp.utcnow().tz_localize(None) - pd.Timestamp(st[key]) < pd.Timedelta(hours=max_age_h)
    ):
        return
    import webget

    try:
        b = webget.get(url, timeout=300)
    except Exception as e:  # noqa: BLE001
        print(f"  (refresh failed {dest.name}: {str(e)[:60]})")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(b)
    st[key] = pd.Timestamp.utcnow().tz_localize(None).isoformat()
    STAMPS.parent.mkdir(parents=True, exist_ok=True)
    STAMPS.write_text(json.dumps(st, indent=0))


class Patterns:
    def __init__(self):
        self.ds = xr.open_dataset(TCR / "patterns.nc")
        self.meta = json.loads((TCR / "validation.json").read_text())
        self.ids = [i for i in ORDER if i in self.meta] + [i for i in self.meta if i not in ORDER]
        # CPC does not define every pattern in every month (EP/NP is not a
        # leading mode in Aug-Sep, TNH only Dec-Feb): an index is shown only
        # for valid months in which CPC itself publishes it, judged by at
        # least half of the base years having a value in that calendar month.
        cm = cpc_monthly().loc["1991":"2020"]
        self.defined = {}
        for sid, m in self.meta.items():
            name = m.get("cpc")
            if m["field"] == "slp" or name not in cm:
                self.defined[sid] = set(range(1, 13))
            else:
                ok = cm[name].notna().groupby(cm.index.month).sum()
                self.defined[sid] = {int(k) for k, v in ok.items() if v >= 15}
        lat = self.ds.lat.values
        self.w = np.sqrt(np.clip(np.cos(np.deg2rad(lat.astype("float64"))), 0, None))[:, None] * np.ones(
            (1, self.ds.lon.size)
        )

    def index(self, sid, anom, months, doys):
        """anom: array (..., lat, lon) on the NCEP grid (z500 m / slp hPa);
        months, doys: calendar month and day-of-year key (refpack.noleap_doy) of each sample.
        Returns the daily index in SEASONAL standard deviations (the std of
        the 1991-2020 daily projection within +-15 days of that day of year)."""
        m = self.meta[sid]
        a = np.asarray(anom, dtype="float64")
        if m.get("demean"):
            lat = self.ds.lat.values
            cosw = (np.cos(np.deg2rad(lat)) * (lat >= 20))[:, None] * np.ones((1, self.ds.lon.size))
            a = a - (np.nan_to_num(a) * cosw).sum(axis=(-2, -1), keepdims=True) / cosw.sum()
        P = self.ds.projector.sel(index=sid).values.astype("float64")  # (month, lat, lon)
        std = self.ds.std_month_z500.values.astype("float64") if m["standardize"] else None
        raw = month_blend.project(np.nan_to_num(a * self.w), doys, months, P, std, self.defined[sid])
        out = raw / refpack.at_key(self.ds.sigma_doy.sel(index=sid).values, doys)
        undefined = ~np.isin(np.asarray(months), sorted(self.defined[sid]))
        out[undefined] = np.nan
        return out

    def title(self, sid, sep=" — "):
        """An index's display name; the NAO's other definitions carry "NAO" in their own name."""
        name = self.meta[sid]["name"]
        return name if sid.startswith("nao_") else f"{sid.upper()}{sep}{name}"

    def to_seasonal(self, sid, doys):
        """Factor that converts an ANNUALLY standardized value (CPC/PSL
        convention, and the hindcast file when it says so) to seasonal sd. doys: refpack.noleap_doy keys."""
        return self.meta[sid]["sigma_daily"] / refpack.at_key(self.ds.sigma_doy.sel(index=sid).values, doys)


def members_anom(tag, cycle, base):
    p = archive.members_path(tag, cycle)  # this run's live file, or the previous cycle's archive
    if p is None:
        return None
    d = xr.open_dataset(p)
    a = d[f"{tag}_anom"].load()  # (L, number, latitude, longitude)
    # same 1991-2020 re-basing as the maps: period shift on the ensemble-mean
    # shape, then broadcast — it is a function of valid date only
    r = rm.reref(tag, a.mean("number"), base)
    if r is not None:
        a = a + r.values[:, None]
    if tag == "mslp":
        a = a * 0.01  # Pa -> hPa, NCEP slp units
    return a


def analysis_field(tag, day):
    """GEPS 00Z day-0 ensemble mean on the 2.5 deg grid, cached; None if the
    Datamart no longer has it."""
    ANA.mkdir(parents=True, exist_ok=True)
    f = ANA / f"{tag}_{day:%Y%m%d}.npz"
    if f.exists():
        return np.load(f)["v"]
    var, _ = fcmod.VARS[tag]
    m = fcmod._grab(day.strftime("%Y%m%d"), var, 0)
    if m is None:
        return None
    v = fcmod.coarsen25(m).values.astype("float32")
    np.savez_compressed(f, v=v)
    return v


DAILY_MEAN_TAGS = ("mslp",)  # tail fields taken as the 00Z run's 0-18 h daily mean
TIDE_MIN_PAIRS = 10


def analysis_daily(tag, day):
    """GEPS 00Z-run daily mean (steps 0, 6, 12, 18 h, ensemble mean) on the
    2.5 deg grid, cached; None if the Datamart no longer has the steps."""
    f = ANA / f"{tag}_dm_{day:%Y%m%d}.npz"
    if f.exists():
        return np.load(f)["v"]
    v0 = analysis_field(tag, day)
    if v0 is None:
        return None
    var, _ = fcmod.VARS[tag]
    parts = [v0]
    for L in (6, 12, 18):
        q = ANA / f"{tag}_P{L:03d}_{day:%Y%m%d}.npz"  # an extended cycle's own first day: forecast.py kept it
        if q.exists():
            parts.append(np.load(q)["v"])
            continue
        m = fcmod._grab(day.strftime("%Y%m%d"), var, L)
        if m is None:
            return None
        parts.append(fcmod.coarsen25(m).values.astype("float32"))
    v = np.mean(parts, axis=0).astype("float32")
    np.savez_compressed(f, v=v)
    return v


_CW = {}


def model_clim25(tag):
    """GEPS8 climatology at lead 0.5 (the day-1 mean, i.e. the analysis) on the
    2.5 deg grid, day-of-year axis wrapped."""
    if tag not in _CW:
        cv = refpack.clim(tag).sel(L=0.5, method="nearest").astype("float64")
        cv = xr.concat([cv, cv.isel(X=0).assign_coords(X=360.0)], dim="X")
        cv = cv.interp(Y=fcmod.LAT25, X=fcmod.LON25)
        _CW[tag] = xr.concat(
            [
                cv.isel(doy=-1).assign_coords(doy=cv.doy[-1] - 366),
                cv,
                cv.isel(doy=0).assign_coords(doy=cv.doy[0] + 366),
            ],
            dim="doy",
        )
    return _CW[tag]


def observed(pat, end, days=TAIL_DAYS):
    """Standardized indices from GEPS day-0 analyses for the last `days`.

    The analysis is anomalised exactly like the forecast — against the GEPS8
    climatology (here at lead 0.5, the day-1 mean) and re-based to 1991-2020
    with the ERA5 period shift — not against the NCEP climatology. Against
    NCEP's it carried the systematic GEPS-vs-R1 height offset, which
    projected onto the monopole-ish patterns (EA, POL) as a spurious +1 sd
    step at the forecast seam."""
    fields = {}
    # 100 hPa: lead-0 ensemble mean, NCEP climatology (no model climatology exists)
    ts, vs = [], []
    for k in range(days, -1, -1):
        d = end - pd.Timedelta(days=k)
        f = ANA / f"z100_{d:%Y%m%d}.npz"
        if f.exists():
            vs.append(np.load(f)["v"])
            ts.append(d)
            continue
        g = sm.fetch(d.strftime("%Y%m%d"), "00", "HGT", 100, 0)
        m = sm.ens_mean(g) if g else None
        if m is None:
            continue
        m = m.rename({dd: n for dd, n in (("lat", "latitude"), ("lon", "longitude")) if dd in m.dims})
        v = fcmod.coarsen25(m).values.astype("float32")
        np.savez_compressed(f, v=v)
        vs.append(v)
        ts.append(d)
    if ts:
        t = pd.DatetimeIndex(ts)
        an = np.stack(vs) - refpack.at_doy(pat.ds["clim_doy_z100"].values, t)
        fields["z100"] = (t, an, t.month.values, refpack.noleap_doy(t))
    for tag, fld in (("zg500", "z500"), ("mslp", "slp")):
        cw = model_clim25(tag)
        shift = period_shift(tag)
        ts, vs = [], []
        inst, pairs = [], []  # 00Z-only days; (daily mean - 00Z) where both exist
        for k in range(days, -1, -1):
            d = end - pd.Timedelta(days=k)
            v = analysis_field(tag, d)
            if v is None:
                continue
            if tag in DAILY_MEAN_TAGS:
                vd = analysis_daily(tag, d)
                if vd is not None:
                    pairs.append(vd - v)
                    v = vd
                else:
                    inst.append(len(ts))
            an = v - cw.interp(doy=float(refpack.noleap_doy(d))).values
            if shift is not None:
                an = an + refpack.at_doy(shift, d)
            ts.append(d)
            vs.append(an)
        if not ts:
            continue
        t = pd.DatetimeIndex(ts)
        an = np.stack(vs)
        if inst:
            if len(pairs) >= TIDE_MIN_PAIRS:
                an[inst] += np.mean(pairs, axis=0)
                print(
                    f"  {tag} tail: {len(ts) - len(inst)} daily-mean days, {len(inst)} on the 00Z field "
                    f"+ the mean (daily - 00Z) tide offset of {len(pairs)} days"
                )
            else:
                print(
                    f"  {tag} tail: {len(inst)} days on the instantaneous 00Z field, uncorrected "
                    f"(only {len(pairs)} daily-mean days to measure the tide offset)"
                )
        if tag == "mslp":
            an = an * 0.01  # Pa -> hPa
        fields[fld] = (t, an, t.month.values, refpack.noleap_doy(t))
    out = {}
    for sid in pat.ids:
        fld = pat.meta[sid]["field"]
        if fld not in fields:
            continue
        t, an, mo, dy = fields[fld]
        out[sid] = pd.Series(pat.index(sid, an, mo, dy), index=t)
    return out


def cal_cdf(x, c: dict, m):
    """P(observed weekly index <= x) for the ensemble mean m under the hindcast regression c: Student t on
    n_eff - 2 degrees of freedom centred on a*m + b, scale s * sqrt(1 + 1/n_eff + (m - xbar)^2 / (Sxx n_eff / n)) -
    the fit's own uncertainty, counted on the effective sample because neighbouring starts share their weeks (the
    SEAS5 calibration's form). x and m broadcast."""
    from scipy.stats import t as tdist

    m = np.asarray(m, dtype="float64")
    w = np.sqrt(1.0 + 1.0 / c["n_eff"] + (m - c["xbar"]) ** 2 / (c["sxx"] * c["n_eff"] / c["n"]))
    return tdist.cdf((np.asarray(x) - (c["a"] * m + c["b"])) / (c["s"] * w), max(c["n_eff"] - 2.0, 1.0))


def lag1(x, nxt):
    """Correlation of x with its value at the next hindcast start (pairs where one exists), 0 when too few."""
    ok = nxt >= 0
    if ok.sum() < 10:
        return 0.0
    a, b_ = x[ok], x[nxt[ok]]
    good = np.isfinite(a) & np.isfinite(b_)
    if good.sum() < 10 or np.std(a[good]) == 0 or np.std(b_[good]) == 0:
        return 0.0
    return float(np.corrcoef(a[good], b_[good])[0, 1])


def fit(f, o, nxt):
    """The regression obs = a*fcst + b of paired weekly means (NaN = no pair; nxt as lag1 takes it), its residual
    spread s, the anomaly correlation r and its one-sided p on the effective sample size; None below 30 pairs."""
    from scipy.stats import t as tdist

    ok = np.isfinite(f) & np.isfinite(o)
    if ok.sum() < 30:
        return None
    r1, r2 = lag1(np.where(ok, f, np.nan), nxt), lag1(np.where(ok, o, np.nan), nxt)
    f, o = f[ok], o[ok]
    r = float(np.corrcoef(f, o)[0, 1])
    a, b = np.polyfit(f, o, 1)
    n = int(ok.sum())
    neff = float(np.clip(n * (1 - r1 * r2) / (1 + r1 * r2), 3, n))
    tt = r * np.sqrt(max(neff - 2, 1) / max(1 - r * r, 1e-9))
    return dict(
        n=n,
        n_eff=neff,
        p=float(tdist.sf(tt, max(neff - 2, 1))),
        r=r,
        a=float(a),
        b=float(b),
        s=float(np.std(o - (a * f + b), ddof=2)),
        obs_sd=float(o.std()),
        fc_sd=float(f.std()),
        xbar=float(f.mean()),
        sxx=float(((f - f.mean()) ** 2).sum()),
    )


def cross_validate(f, o, nxt, year):
    """Each hindcast year's season scored with the regression refitted on the other years: the probit of the PIT of
    the observed weekly index (N(0, 1) if the calibration is right), P(>= +THR) and P(<= -THR); NaN where unscored."""
    from scipy.stats import norm

    z, pp, pn = (np.full(f.shape, np.nan) for _ in range(3))
    for y in np.unique(year):
        own = year == y
        c = fit(np.where(own, np.nan, f), np.where(own, np.nan, o), nxt)
        sc = own & np.isfinite(f) & np.isfinite(o)
        if c is None or not sc.any():
            continue
        z[sc] = norm.ppf(np.clip(cal_cdf(o[sc], c, f[sc]), 1e-6, 1 - 1e-6))
        pp[sc] = 1.0 - cal_cdf(THR, c, f[sc])
        pn[sc] = cal_cdf(-THR, c, f[sc])
    return z, pp, pn


def reliability(z, pp, pn, o, year, rng):
    """The cross-validated test of one index x week: PIT histogram and reliability-diagram counts, the mean and
    standard deviation of z with 95% intervals and two-sided p from a bootstrap over hindcast years."""
    from scipy.stats import norm

    ok = np.isfinite(z)
    edges = np.linspace(0.0, 1.0, CV_BINS + 1)

    def rel(p, event):
        k = np.clip(np.digitize(p, edges) - 1, 0, CV_BINS - 1)
        n = np.bincount(k, minlength=CV_BINS)
        with np.errstate(invalid="ignore"):
            mp = np.bincount(k, p, CV_BINS) / n
            fo = np.bincount(k, event.astype(float), CV_BINS) / n
        return dict(
            n=n.tolist(),
            p=[round(float(v), 3) if c else None for v, c in zip(mp, n)],
            o=[round(float(v), 3) if c else None for v, c in zip(fo, n)],
        )

    yrs = np.unique(year[ok])
    nb = np.array([(year[ok] == y).sum() for y in yrs], dtype="float64")
    s1 = np.array([z[ok][year[ok] == y].sum() for y in yrs])
    s2 = np.array([(z[ok][year[ok] == y] ** 2).sum() for y in yrs])
    W = rng.multinomial(len(yrs), np.full(len(yrs), 1.0 / len(yrs)), size=BOOT)
    N = W @ nb
    mb = (W @ s1) / N
    sb = np.sqrt(np.clip((W @ s2) / N - mb**2, 0, None) * N / (N - 1))
    m, sd = float(z[ok].mean()), float(z[ok].std(ddof=1))

    def p2(x, null):
        return float(max(2.0 * min(np.mean(x <= null), np.mean(x >= null)), 1.0 / BOOT))

    return dict(
        n=int(ok.sum()),
        years=len(yrs),
        pit=np.histogram(norm.cdf(z[ok]), edges)[0].tolist(),
        z_mean=round(m, 3),
        z_mean_ci=[round(float(v), 3) for v in np.percentile(mb, [2.5, 97.5])],
        p_bias=round(p2(mb, 0.0), 4),
        z_sd=round(sd, 3),
        z_sd_ci=[round(float(v), 3) for v in np.percentile(sb, [2.5, 97.5])],
        p_spread=round(p2(sb, 1.0), 4),
        rel_pos=rel(pp[ok], o[ok] >= THR),
        rel_neg=rel(pn[ok], o[ok] <= -THR),
    )


def calibration(base):
    """Per index and week: skill and a regression calibration from the
    hindcast starts within +-WINDOW_DOY days of the init day-of-year, with the
    effective sample size and one-sided p of r (the skill test), and the
    cross-validated reliability of that calibration."""
    q = TCR / "hindcast_indices.nc"
    if not q.exists():
        return {}
    ds = xr.open_dataset(q)
    if ds.attrs.get("dedrift") != "leave-one-year-out":
        print("::warning::hindcast_indices.nc is de-drifted in sample - no calibration (rebuild telecon_hindcast.py)")
        return {}
    S = pd.DatetimeIndex(ds.S.values)
    d = ((refpack.noleap_doy(S) - refpack.noleap_doy(base) + 182.5) % 365) - 182.5
    win = np.abs(d) <= WINDOW_DOY
    year = (S[win] - pd.to_timedelta(d[win], unit="D")).year.values  # the season each start belongs to
    day = ds.L.values + 0.5
    gap = np.diff(S[win].values).astype("timedelta64[D]").astype(int)
    nxt = np.r_[np.where(gap <= 7, np.arange(1, len(gap) + 1), -1), -1]  # the next start of the same season
    rng = np.random.default_rng(0)
    out = {}
    for sid in ds.index.values:
        F = ds.fcst.sel(index=sid).values[win]
        O = ds.obs.sel(index=sid).values[win]
        rows = []
        for w0, w1 in WEEKS:
            sel = (day >= w0) & (day <= w1)
            f = np.nanmean(F[:, sel], 1)
            o = np.nanmean(O[:, sel], 1)
            c = fit(f, o, nxt)
            if c is None:
                rows.append(None)
                continue
            rows.append(
                dict(
                    n=c["n"],
                    n_eff=round(c["n_eff"], 1),
                    p=float(f"{c['p']:.3g}"),
                    r=round(c["r"], 2),
                    a=round(c["a"], 2),
                    b=round(c["b"], 2),
                    s=round(c["s"], 2),
                    obs_sd=round(c["obs_sd"], 2),
                    fc_sd=round(c["fc_sd"], 2),
                    xbar=round(c["xbar"], 3),
                    sxx=round(c["sxx"], 3),
                    cv=reliability(*cross_validate(f, o, nxt, year), o, year, rng),
                )
            )
        out[str(sid)] = rows
    # one family per gate: every index x week cell of this init is tested, so both also need Benjamini-Hochberg
    cells = [c for rows in out.values() for c in rows if c]
    if cells:
        for c, k in zip(cells, benjamini_hochberg(np.array([c["p"] for c in cells]), FDR_Q)):
            c["fdr_ok"] = bool(k)
        flag = benjamini_hochberg(np.array([c["cv"][k] for c in cells for k in ("p_bias", "p_spread")]), FDR_Q)
        for i, c in enumerate(cells):
            c["cv"]["miscal_bias"], c["cv"]["miscal_spread"] = bool(flag[2 * i]), bool(flag[2 * i + 1])
    return out


def members_z100(pat, cycle, base):
    """All members' 100 hPa height at 00Z, days 1-35, 2.5 deg, anomalised
    against the NCEP 1991-2020 day-of-year climatology. There is no GEPS8
    hindcast at 100 hPa, so this index is NOT de-drifted the way the others
    are — a plain anomaly against the reanalysis, with the hemispheric mean
    removed in the projection, which is what makes an annular mode."""
    cache = LIVE / f"geps_members_z100_{cycle}.nc"
    held = archive.members_path("z100", cycle)  # this run's cache, or the previous cycle's archive
    if held is not None:
        return xr.open_dataset(held)["z100_anom"].load()
    if cycle != os.environ.get("GEPS_CYCLE", cycle):
        return None  # never re-fetch an older cycle's 35 steps
    clim = pat.ds["clim_doy_z100"].values
    fields, leads = [], []
    for L in range(24, 841, 24):
        f = sm.fetch(cycle, "00", "HGT", 100, L)
        mm = ss.members(f) if f else None
        if mm is None:
            continue
        mm = mm.rename({d: n for d, n in (("lat", "latitude"), ("lon", "longitude")) if d in mm.dims})
        c = fcmod.coarsen25(mm).values.astype("float32")  # (number, 73, 144)
        valid = base + pd.Timedelta(hours=L)
        fields.append(c - refpack.at_doy(clim, valid)[None])
        leads.append(L // 24)
    if not fields:
        return None
    a = xr.DataArray(
        np.stack(fields),
        dims=("L", "number", "latitude", "longitude"),
        coords={"L": leads, "number": np.arange(fields[0].shape[0]), "latitude": fcmod.LAT25, "longitude": fcmod.LON25},
    )
    xr.Dataset({"z100_anom": a}).to_netcdf(cache, encoding={"z100_anom": {"zlib": True, "complevel": 4}})
    return a


def forecast(pat, cycle):
    base = pd.Timestamp(cycle)
    fields = {"z500": members_anom("zg500", cycle, base), "slp": members_anom("mslp", cycle, base)}
    if any(pat.meta[i]["field"] == "z100" for i in pat.ids):
        try:
            fields["z100"] = members_z100(pat, cycle, base)
        except Exception as e:  # noqa: BLE001
            print(f"  (100 hPa members unavailable: {str(e)[:60]})")
            fields["z100"] = None
    if all(v is None for v in fields.values()):
        return None
    out = {}
    for sid in pat.ids:
        a = fields.get(pat.meta[sid]["field"])
        if a is None:
            continue
        # day L of a daily-mean field is the UTC day base + L - 1 (the 24 h ending at step 24L); the 100 hPa height is
        # the instantaneous step 24L itself, dated 12 h before it so it falls inside the forecast day it closes
        off = pd.Timedelta(hours=12) if pat.meta[sid]["field"] == "z100" else pd.Timedelta(days=1)
        valid = base + pd.to_timedelta(a.L.values, unit="D") - off
        mo = np.repeat(valid.month.values, a.sizes["number"])
        dy = np.repeat(refpack.noleap_doy(valid), a.sizes["number"])
        flat = a.values.reshape(-1, a.sizes["latitude"], a.sizes["longitude"])
        idx = pat.index(sid, flat, mo, dy).reshape(a.sizes["L"], a.sizes["number"])
        if not np.isfinite(idx).any():
            print(f"  {sid}: not a CPC-defined pattern in {valid[0]:%b}–{valid[-1]:%b} — left out")
            continue
        out[sid] = (pd.DatetimeIndex(valid), idx)
    return out


def _finite(v):
    """Rounded list with None where a day has no value (a pattern CPC does not define in that month): JSON has no NaN."""
    return [round(float(x), 2) if np.isfinite(x) else None for x in v]


def weekly_stats(t, M, base, prev=None, cal=None):
    rows = []
    for k, (w0, w1) in enumerate(WEEKS):
        sel = (t >= base + pd.Timedelta(days=w0 - 1)) & (t < base + pd.Timedelta(days=w1)) & np.isfinite(M).all(1)
        if not sel.any():
            continue
        wm = M[sel].mean(0)  # per-member weekly mean
        row = dict(
            week=k + 1,
            d0=(base + pd.Timedelta(days=w0 - 1)).strftime("%Y-%m-%d"),
            d1=(base + pd.Timedelta(days=w1 - 1)).strftime("%Y-%m-%d"),
            ndays=int(sel.sum()),
            mean=round(float(wm.mean()), 2),
            p10=round(float(np.percentile(wm, 10)), 2),
            p25=round(float(np.percentile(wm, 25)), 2),
            p50=round(float(np.percentile(wm, 50)), 2),
            p75=round(float(np.percentile(wm, 75)), 2),
            p90=round(float(np.percentile(wm, 90)), 2),
            p_neg=round(float((wm <= -THR).mean()), 3),
            p_pos=round(float((wm >= THR).mean()), 3),
            p_strong_neg=round(float((wm <= -1.0).mean()), 3),
            p_strong_pos=round(float((wm >= 1.0).mean()), 3),
        )
        if prev is not None:
            pt, pM = prev
            psel = (
                (pt >= base + pd.Timedelta(days=w0 - 1)) & (pt < base + pd.Timedelta(days=w1)) & np.isfinite(pM).all(1)
            )
            if psel.any():
                pw = pM[psel].mean(0)
                row["prev_mean"] = round(float(pw.mean()), 2)
                row["prev_ndays"] = int(psel.sum())
                row["prev_p_neg"] = round(float((pw <= -THR).mean()), 3)
                row["prev_p_pos"] = round(float((pw >= THR).mean()), 3)
        if cal and k < len(cal) and cal[k]:
            c = cal[k]
            m = row["mean"]
            row.update(
                skill_r=c["r"],
                no_skill=bool(c["r"] < SKILL_MIN or c["p"] > P_MAX or not c.get("fdr_ok", True)),
                skill_p=c["p"],
                cal_n_eff=c["n_eff"],
                cal_n=c["n"],
                cal_a=c["a"],
                cal_b=c["b"],
                cal_s=c["s"],
                cal_mean=round(float(c["a"] * m + c["b"]), 2),
                cal_p_pos=round(1.0 - cal_cdf(THR, c, m), 3),
                cal_p_neg=round(cal_cdf(-THR, c, m), 3),
                cal_p_strong_pos=round(1.0 - cal_cdf(1.0, c, m), 3),
                cal_p_strong_neg=round(cal_cdf(-1.0, c, m), 3),
                cal_cv=c["cv"],
            )
        else:  # no hindcast to test the week against: masked as a week without skill
            row["no_skill"] = True
        rows.append(row)
    return rows


# ── figures ─────────────────────────────────────────────────────────────────
def _plume_panel(ax, pat, sid, base, prev_cycle, fc, pfc, obs, cpc, big=False):
    t, M = fc[sid]
    m = pat.meta[sid]
    fs = 1.25 if big else 1.0
    ax.axhspan(-THR, THR, color="#000", alpha=0.035, lw=0)
    ax.fill_between(
        t, np.nanpercentile(M, 10, 1), np.nanpercentile(M, 90, 1), color="#2c4a72", alpha=0.16, lw=0, label="p10–p90"
    )
    ax.fill_between(
        t, np.nanpercentile(M, 25, 1), np.nanpercentile(M, 75, 1), color="#2c4a72", alpha=0.28, lw=0, label="p25–p75"
    )
    ax.plot(t, np.nanmean(M, 1), color="#16335c", lw=2.2 * fs, label="ensemble mean")
    if pfc and sid in pfc:
        pt, pM = pfc[sid]
        keep = (pt >= t[0]) & (pt <= t[-1])
        if keep.any():
            ax.plot(
                pt[keep],
                np.nanmean(pM, 1)[keep],
                ls=(0, (4, 2)),
                color="#c8781e",
                lw=1.7 * fs,
                label=f"previous run mean, init {pd.Timestamp(prev_cycle):%b %d}",
            )
    if sid in obs and len(obs[sid]):
        o = obs[sid]
        ax.plot(
            o.index, o.values, color=house.ROLE["observed"], lw=1.5 * fs, label="GEPS 00Z analysis, same projection"
        )
        ax.plot(o.index, o.values, "o", color=house.ROLE["observed"], ms=2.4 * fs)
    if sid in cpc and cpc[sid] is not None:
        c = cpc[sid].loc[base - pd.Timedelta(days=TAIL_DAYS) : base + pd.Timedelta(days=2)]
        if len(c):
            ax.plot(
                c.index,
                c.values,
                "x",
                color="#8a1d1d",
                ms=3.6 * fs,
                mew=1.0,
                label="ERA5 daily index, PSL's boxes"
                if sid in era5_epo_wpo.BOXES
                else f"published daily index ({m.get('daily_reference', 'CPC; ERA5 for EPO/WPO')})",
            )
    if f"{sid}_monthly" in cpc and cpc[f"{sid}_monthly"] is not None:
        c = cpc[f"{sid}_monthly"]
        first = True
        for t0, v in c.items():
            t1 = min(t0 + pd.offsets.MonthEnd(0), base)
            if t1 < base - pd.Timedelta(days=TAIL_DAYS) or t0 > base:
                continue
            ax.plot(
                [t0, t1],
                [v, v],
                color="#8a1d1d",
                lw=1.8 * fs,
                solid_capstyle="butt",
                label="published monthly index (CPC), in daily-index sd" if first else None,
            )
            first = False
    ax.axhline(0, color="#555", lw=0.9)
    ax.axvline(base, color="#8a8680", lw=0.8, ls=":")
    ax.set_xlim(base - pd.Timedelta(days=TAIL_DAYS), t[-1] + pd.Timedelta(days=1))
    ylim = max(
        2.0,
        float(np.nanmax(np.abs(np.r_[np.nanpercentile(M, [5, 95], 1).ravel(), obs[sid].values if sid in obs else 0])))
        * 1.1,
    )
    ax.set_ylim(-ylim, ylim)
    ax.set_ylabel("seasonal sd", fontsize=8.5 * fs)
    ref = m.get("reference", "CPC")
    rt = (
        f"r vs {ref} daily {m['r_daily']:+.2f}"
        if "r_daily" in m
        else f"r vs {ref} monthly {m['r_monthly']:+.2f}"
        + (f" · vs {m['daily_reference']} daily {m['r_daily_ref']:+.2f}" if "r_daily_ref" in m else "")
        if "r_monthly" in m
        else "no external reference"
    )
    ax.set_title(pat.title(sid), fontsize=9.6 * fs, fontweight="bold", loc="left", pad=4)
    ax.text(
        0.985,
        0.955,
        rt,
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=6.9 * fs,
        color=MUTED,
        bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=1.2),
    )
    ax.tick_params(labelsize=8 * fs)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    # every 14 days on the 4-column board: at 10 the last label runs into the next panel's first
    ax.xaxis.set_major_locator(mdates.DayLocator(interval=14 if not big else 5))
    ax.grid(alpha=0.25, lw=0.5)


def plot_plumes(pat, cycle, prev_cycle, fc, pfc, obs, cpc):
    """One large plume per index, for the page's index dropdown."""
    base = pd.Timestamp(cycle)
    for sid in [i for i in pat.ids if i in fc]:
        fig = plt.figure(figsize=(12.4, 5.6))
        ax = fig.add_axes([0.06, 0.11, 0.91, 0.79])
        _plume_panel(ax, pat, sid, base, prev_cycle, fc, pfc, obs, cpc, big=True)
        ax.legend(fontsize=8, ncol=3, loc="lower left", framealpha=0.92)
        house.legend_room(ax)
        fig.suptitle(
            f"GEPS extended ensemble, 21 members · init {base:%Y-%m-%d} 00Z"
            + (f" · dashed: previous run {pd.Timestamp(prev_cycle):%b %d}" if prev_cycle else ""),
            fontsize=10.5,
            y=0.985,
            va="top",
            color=INK,
        )
        fig.text(
            0.5,
            0.012,
            "seasonal standard deviations of the daily index (std within ±15 d of the date, 1991–2020); "
            "shaded band ±0.5 sd = neutral"
            + (
                "; anomaly against the NCEP climatology (no 100 hPa hindcast to de-drift against)"
                if pat.meta[sid]["field"] == "z100"
                else "; forecast de-drifted against the lead-matched GEPS hindcast climatology"
            ),
            ha="center",
            va="bottom",
            fontsize=8,
            color=MUTED,
        )
        for d in (FIGS, SITE):
            fig.savefig(
                d / f"geps_telecon_plume_{sid}.webp",
                dpi=105,
                facecolor="white",
                pil_kwargs={"quality": 88, "method": 6},
            )
        plt.close(fig)
    print(f"  geps_telecon_plume_*.webp ({sum(1 for i in pat.ids if i in fc)})")


def plot_series(pat, cycle, fc, obs):
    """The board: every main index on one chart (scripts/lib/telecon_board.py)."""
    import textwrap

    import telecon_board

    base = pd.Timestamp(cycle)
    ids = [i for i in pat.ids if i in fc and i not in NAO_FLAVOURS]
    note = "\n".join(
        textwrap.wrap(
            "seasonal standard deviations of the daily index (1991–2020, within ±15 d of the date); forecast de-drifted "
            "against the lead-matched GEPS hindcast climatology (NAM 100: plain anomaly, no 100 hPa hindcast); "
            "observed: GEPS 00Z analyses, anomalised the same way",
            150,
        )
    )
    rows = [
        (
            telecon_board.short(sid),
            pat.meta[sid]["name"],
            (list(obs[sid].index), obs[sid].values) if sid in obs and len(obs[sid]) else None,
            fc[sid],
        )
        for sid in ids
    ]
    fig = telecon_board.figure(
        f"Teleconnection indices · GEPS extended ensemble, 21 members · init {base:%Y-%m-%d} 00Z", rows, base, note
    )
    for d in (FIGS, SITE):
        d.mkdir(parents=True, exist_ok=True)
        fig.savefig(d / "geps_telecon_series.webp", dpi=105, facecolor="white", pil_kwargs={"quality": 88, "method": 6})
    plt.close(fig)


def has_hindcast(row):
    return "skill_r" in row


def plot_probs(pat, cycle, prev_cycle, weeks, nao=False):
    """The weekly phase probabilities of the main indices, or (nao) of the NAO's definitions and the GBI."""
    from matplotlib.patches import Rectangle

    base = pd.Timestamp(cycle)
    ids = [i for i in pat.ids if i in weeks and (i in NAO_FLAVOURS or (nao and i == "nao")) == nao]
    n = len(ids)
    has_cal = any("skill_r" in r for sid in ids for r in weeks[sid])
    H = 0.80 * n + 2.6  # inches; the margins below are fixed in inches so a five-row figure keeps its note clear
    fig = plt.figure(figsize=(13.6, H))
    ax = fig.add_axes([0.205, 1.15 / H, 0.765, 1.0 - 2.75 / H])
    W = len(WEEKS)
    bw = 0.78

    def bar(y, h, pn, pp, x0, txt=True):
        pz = max(0.0, 1.0 - pn - pp)
        ax.barh(y, pn * bw, left=x0, height=h, color="#2c5fa8", lw=0)
        ax.barh(y, pz * bw, left=x0 + pn * bw, height=h, color="#d9d6d0", lw=0)
        ax.barh(y, pp * bw, left=x0 + (pn + pz) * bw, height=h, color="#b4453c", lw=0)
        if txt:
            for frac, off in ((pn, pn / 2), (pp, pn + pz + pp / 2)):
                if frac >= 0.15:
                    ax.text(
                        x0 + off * bw,
                        y,
                        f"{frac * 100:.0f}%",
                        ha="center",
                        va="center",
                        fontsize=7.4,
                        color="white",
                        fontweight="bold",
                    )

    for r_, sid in enumerate(ids):
        y = n - 1 - r_
        for row in weeks[sid]:
            x = row["week"] - 1
            x0 = x - bw / 2
            bar(y + 0.10, 0.44, row["p_neg"], row["p_pos"], x0, txt=not row.get("no_skill"))
            dm = f"  Δ{round(row['mean'] - row['prev_mean'], 1) + 0.0:+.1f}" if "prev_mean" in row else ""
            line = f"mean {row['mean']:+.1f}{dm}"
            if "skill_r" in row:
                bar(y - 0.24, 0.16, row["cal_p_neg"], row["cal_p_pos"], x0, txt=False)
                ax.text(
                    x0 + bw + 0.03,
                    y - 0.24,
                    f"{row['cal_p_neg'] * 100:.0f}/{row['cal_p_pos'] * 100:.0f}",
                    ha="left",
                    va="center",
                    fontsize=7.0,
                    color=INK,
                )
                line += f"  ·  skill r {row['skill_r']:+.2f}"
                if row.get("no_skill"):
                    # the raw bar still shows what the members say; the hatch says not to trust it
                    ax.add_patch(
                        Rectangle(
                            (x0 - 0.01, y - 0.335),
                            bw + 0.02,
                            0.685,
                            facecolor="white",
                            alpha=0.55,
                            edgecolor="#8a8680",
                            hatch="////",
                            lw=0.6,
                            zorder=5,
                        )
                    )
                    ax.text(
                        x,
                        y + 0.10,
                        f"no skill  ({row['p_neg'] * 100:.0f}% / {row['p_pos'] * 100:.0f}%)",
                        ha="center",
                        va="center",
                        fontsize=7.4,
                        fontweight="bold",
                        color=INK,
                        zorder=6,
                        bbox=dict(facecolor="white", edgecolor="none", pad=1.0),
                    )
            elif not has_hindcast(row):
                ax.add_patch(
                    Rectangle(
                        (x0 - 0.01, y - 0.335),
                        bw + 0.02,
                        0.685,
                        facecolor="white",
                        alpha=0.55,
                        edgecolor="#8a8680",
                        hatch="////",
                        lw=0.6,
                        zorder=5,
                    )
                )
                ax.text(
                    x0 + bw / 2,
                    y - 0.24,
                    "no hindcast — skill untested",
                    ha="center",
                    va="center",
                    fontsize=6.8,
                    color=MUTED,
                    style="italic",
                    zorder=6,
                    bbox=dict(facecolor="white", edgecolor="none", pad=1.0),
                )
            ax.text(x, y - 0.45, line, ha="center", va="center", fontsize=7.3, color=INK)
    ax.set_xlim(-0.5, W - 0.5)
    ax.set_ylim(-0.7, n - 0.4)
    ax.set_yticks(range(n))
    ax.set_yticklabels(
        [
            "NAO, CPC 500 hPa pattern"
            if nao and sid == "nao"
            else pat.title(sid, "  ").replace("Northern Annular Mode, 100 hPa", "N. Annular Mode 100 hPa")
            for sid in ids
        ][::-1],
        fontsize=8.8,
    )
    ax.set_xticks(range(W))
    ax.set_xticklabels(
        [
            f"Week {k + 1}\n{base + pd.Timedelta(days=w0 - 1):%b %d} – {base + pd.Timedelta(days=w1 - 1):%b %d}"
            for k, (w0, w1) in enumerate(WEEKS)
        ],
        fontsize=8.8,
    )
    ax.tick_params(length=0)
    for sp in ("top", "right", "left", "bottom"):
        ax.spines[sp].set_visible(False)
    ax.xaxis.set_ticks_position("top")
    from matplotlib.patches import Patch

    handles = [
        Patch(color="#2c5fa8", label=f"P(weekly mean ≤ −{THR} sd)"),
        Patch(color="#d9d6d0", label="neutral"),
        Patch(color="#b4453c", label=f"P(weekly mean ≥ +{THR} sd)"),
    ]
    fig.legend(
        handles=handles, loc="upper center", bbox_to_anchor=(0.59, 1.0 - 0.85 / H), ncol=3, fontsize=8.4, frameon=False
    )
    fig.suptitle(
        ("NAO definitions and Greenland blocking" if nao else "Teleconnection phase probabilities")
        + f" by week — GEPS 21 members · init {base:%Y-%m-%d}"
        + (f"  ·  Δ = change in weekly mean vs the {pd.Timestamp(prev_cycle):%b %d} run" if prev_cycle else ""),
        fontsize=12.5,
        fontweight="bold",
        y=1.0 - 0.23 / H,
        va="top",
    )
    note = "upper bar: raw member fractions (21 members → 5% steps; 0% = no member, not certainty)" + (
        "; index in seasonal sd for the time of year\nthin lower bar: hindcast-calibrated probabilities — observed weekly index regressed on the forecast one over\n"
        f"2001–2020 GEPS8 starts within ±45 d of this date, each de-drifted without its own year; skill r = anomaly "
        "correlation of the hindcast mean, out of sample;\n"
        f"hatched = r below {SKILL_MIN} or not significant (one-sided {P_MAX:.0%}, effective n, false discovery rate "
        f"{FDR_Q:.0%} over all cells), no usable skill"
        if has_cal
        else ""
    )
    fig.text(0.5, 0.09 / H, note, ha="center", va="bottom", fontsize=7.8, color=MUTED)
    name = "geps_telecon_probs_nao.webp" if nao else "geps_telecon_probs.webp"
    for d in (FIGS, SITE):
        fig.savefig(d / name, dpi=105, facecolor="white", pil_kwargs={"quality": 88, "method": 6})
    plt.close(fig)
    print(f"  {name}")


def miscalibrated(cv):
    """What the cross-validated test flags in one cell, in words; '' when nothing is significant."""
    out = []
    if cv["miscal_bias"]:
        out.append(f"observed {'above' if cv['z_mean'] > 0 else 'below'} the calibrated forecast")
    if cv["miscal_spread"]:
        out.append("over-confident" if cv["z_sd"] > 1 else "under-confident")
    return ", ".join(out)


def plot_reliability(pat, cycle, weeks):
    """The cross-validated test of the calibrated probabilities, pooled over the indices: reliability diagrams of
    P(>= +THR) and P(<= -THR) and PIT histograms by week, and every cell the bootstrap flags."""
    base = pd.Timestamp(cycle)
    cells = [(sid, r) for sid in pat.ids if sid in weeks for r in weeks[sid] if "cal_cv" in r]
    if not cells:
        return
    import textwrap

    fig = plt.figure(figsize=(13.6, 7.0))
    W = len(WEEKS)
    flags = []
    for k in range(W):
        rows = [(sid, r["cal_cv"]) for sid, r in cells if r["week"] == k + 1]
        if not rows:
            continue
        ax = fig.add_axes([0.055 + k * 0.188, 0.5, 0.15, 0.29])  # square: 0.15 x 13.6 = 0.29 x 7.0
        ax.plot([0, 1], [0, 1], color="#8a8680", lw=0.9, ls=(0, (3, 2)))
        for key, col, lab in (("rel_pos", "#b4453c", f"P(≥ +{THR})"), ("rel_neg", "#2c5fa8", f"P(≤ −{THR})")):
            n = np.sum([cv[key]["n"] for _, cv in rows], 0).astype(float)
            sp = np.sum([[c * (v or 0.0) for c, v in zip(cv[key]["n"], cv[key]["p"])] for _, cv in rows], 0)
            so = np.sum([[c * (v or 0.0) for c, v in zip(cv[key]["n"], cv[key]["o"])] for _, cv in rows], 0)
            keep = n >= 30
            ax.plot(sp[keep] / n[keep], so[keep] / n[keep], "-o", color=col, lw=2.0, ms=4.5, label=lab)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_aspect("equal")
        ax.tick_params(labelsize=7.8)
        ax.grid(alpha=0.25, lw=0.5)
        ax.set_title(
            f"Week {k + 1}  {base + pd.Timedelta(days=WEEKS[k][0] - 1):%b %d} – "
            f"{base + pd.Timedelta(days=WEEKS[k][1] - 1):%b %d}",
            fontsize=9.6,
            fontweight="bold",
            loc="left",
            pad=4,
        )
        ax.set_xlabel("forecast probability", fontsize=8.2)
        if k == 0:
            ax.set_ylabel("observed frequency", fontsize=8.2)
            ax.legend(fontsize=7.6, loc="upper left", frameon=False, handlelength=1.6)
        bx = fig.add_axes([0.055 + k * 0.188, 0.13, 0.15, 0.25])
        pit = np.sum([cv["pit"] for _, cv in rows], 0).astype(float)
        bx.bar(
            (np.arange(CV_BINS) + 0.5) / CV_BINS,
            pit / pit.sum() * CV_BINS,
            width=1.0 / CV_BINS - 0.012,
            color="#6f6b64",
            lw=0,
        )
        bx.axhline(1.0, color=INK, lw=0.9, ls=(0, (3, 2)))
        bx.set_xlim(0, 1)
        bx.set_ylim(0, max(2.0, float((pit / pit.sum() * CV_BINS).max()) * 1.12))
        bx.tick_params(labelsize=7.8)
        bx.set_xlabel("PIT of the observed weekly index", fontsize=8.2)
        if k == 0:
            bx.set_ylabel("density (1 = calibrated)", fontsize=8.2)
        flags += [f"{sid.upper()} wk{k + 1} {miscalibrated(cv)}" for sid, cv in rows if miscalibrated(cv)]
    fig.suptitle(
        f"Calibration check — cross-validated on the 2001–2020 GEPS8 hindcast · starts within ±{WINDOW_DOY} d of "
        f"{base:%b %d}",
        fontsize=11.5,
        fontweight="bold",
        y=0.975,
        va="top",
        color=INK,
    )
    sub = (
        "each hindcast year scored with the regression refitted on the other years, pooled over the "
        f"{len({sid for sid, _ in cells})} calibrated indices · upper: reliability of the calibrated phase "
        "probabilities (bins with ≥ 30 forecasts; on the diagonal = reliable) · lower: PIT histogram of the observed "
        "weekly index (flat = calibrated; U = over-confident, dome = under-confident)"
    )
    fig.text(
        0.5,
        0.925,
        "\n".join(textwrap.wrap(sub, 200)),
        ha="center",
        va="top",
        fontsize=8.4,
        color=MUTED,
    )
    verdict = (
        "Significantly miscalibrated (bootstrap over hindcast years, false discovery rate "
        f"{FDR_Q:.0%} over every index, week and test): " + "; ".join(flags)
        if flags
        else "No index and week is significantly miscalibrated: the mean and spread of the probit PIT are consistent "
        f"with N(0, 1) under a bootstrap over hindcast years at a false discovery rate of {FDR_Q:.0%}."
    )
    fig.text(0.5, 0.012, "\n".join(textwrap.wrap(verdict, 190)), ha="center", va="bottom", fontsize=8.2, color=INK)
    for d in (FIGS, SITE):
        fig.savefig(
            d / "geps_telecon_reliability.webp", dpi=105, facecolor="white", pil_kwargs={"quality": 88, "method": 6}
        )
    plt.close(fig)
    print(f"  geps_telecon_reliability.webp ({len(flags)} cells flagged)")


def previous_cycle(cycle):
    have = sorted(
        {q.name.split("_")[-1][:8] for q in LIVE.glob("geps_members_zg500_*.nc")}
        | set(archive.cycles("geps_members_zg500"))
    )
    older = [c for c in have if c < cycle]
    return older[-1] if older else None


RUNS = TC / "runs"  # every member's indices of the last runs
RUNS_KEPT = telecon_runs.SHOW + 1


def plot_runs(pat, cycle, prev_cycle, fc, pfc, obs) -> list[str]:
    """The run-to-run figures (scripts/lib/telecon_runs.py) from the kept runs and this one -> the runs' dates."""
    RUNS.mkdir(parents=True, exist_ok=True)
    for c, f in ((prev_cycle, pfc), (cycle, fc)):
        if f:
            np.savez_compressed(
                RUNS / f"geps_telecon_{c}.npz", **{sid: M.astype("float16") for sid, (_, M) in f.items()}
            )
    for old in sorted(RUNS.glob("geps_telecon_*.npz"))[:-RUNS_KEPT]:
        old.unlink()
    base = pd.Timestamp(cycle)
    ids = [sid for sid in pat.ids if sid in fc]
    history = telecon_runs.history(RUNS, "geps", {sid: telecon_runs.run(base.date(), *fc[sid]) for sid in ids})
    seen = {sid: obs[sid].dropna() for sid in ids if sid in obs}
    telecon_runs.draw(
        "geps",
        "GEPS",
        palette.MODEL["geps"],
        {sid: pat.meta[sid]["name"] for sid in ids},
        [sid for sid in ids if sid not in NAO_FLAVOURS],
        telecon_board.short,
        history,
        {sid: (o.index, o.values) for sid, o in seen.items()},
        [((base + pd.Timedelta(days=a - 1)).date(), (base + pd.Timedelta(days=b - 1)).date()) for a, b in WEEKS],
        SITE,
    )
    return telecon_runs.dates(history)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cycle", required=True)
    ap.add_argument("--prev")
    a = ap.parse_args()
    os.environ.setdefault("GEPS_CYCLE", a.cycle)
    paths.ensure()
    pat = Patterns()
    base = pd.Timestamp(a.cycle)
    fc = forecast(pat, a.cycle)
    if not fc:
        print("no member files for this cycle — run forecast.py first")
        return 1
    prev_cycle = a.prev or previous_cycle(a.cycle)
    pfc = forecast(pat, prev_cycle) if prev_cycle else None
    print(f"cycle {a.cycle}, previous {prev_cycle or 'none'}, {len(fc)} indices", flush=True)
    obs = observed(pat, base)
    cpc = {}
    for sid, u in CPC_URL.items():
        refresh(f"https://ftp.cpc.ncep.noaa.gov/{u}", CPC / f"{sid}.daily.csv")
        c = cpc_daily(sid)
        cpc[sid] = None if c is None else c * pat.to_seasonal(sid, refpack.noleap_doy(c.index))
    for sid, s in era5_epo_wpo.refresh(TC / "era5", base - pd.Timedelta(days=TAIL_DAYS)).items():
        if sid in pat.meta and len(s):  # metres: the projector's annual sd, then seasonal
            cpc[sid] = s / pat.meta[sid]["sigma_daily"] * pat.to_seasonal(sid, refpack.noleap_doy(s.index))
    for sid, (url, fname) in CPC_MONTHLY_URL.items():  # SOI / EQSOI: CPC monthly, standardized
        if sid not in pat.meta:
            continue
        refresh(url, CPC / fname)
        try:
            cm = cpc_soi_monthly() if sid == "soi" else cpc_eqsoi_monthly()
        except Exception as e:  # noqa: BLE001
            print(f"  ({sid} monthly overlay failed: {str(e)[:60]})")
            continue
        cm = cm.loc[base - pd.Timedelta(days=TAIL_DAYS + 31) :]
        mid = refpack.noleap_doy(cm.index + pd.Timedelta(days=14))
        cpc[f"{sid}_monthly"] = cm * pat.meta[sid]["monthly_sd"] * pat.to_seasonal(sid, mid)
    if "soi" in pat.meta:  # Long Paddock daily SOI
        refresh(LONGPADDOCK_URL, TC / "longpaddock" / "DailySOI1887-1989Base.txt")
        lp = longpaddock_daily_soi()
        if lp is not None:
            lp = lp / lp.loc["1991":"2020"].std()
            cpc["soi"] = lp * pat.to_seasonal("soi", refpack.noleap_doy(lp.index))
    cal = calibration(base)
    print(
        f"  hindcast calibration: {'yes, ' + str(len(cal)) + ' indices' if cal else 'none (run telecon_hindcast.py)'}"
    )
    weeks = {sid: weekly_stats(t, M, base, pfc.get(sid) if pfc else None, cal.get(sid)) for sid, (t, M) in fc.items()}
    for sid in pat.ids:
        if sid not in weeks:
            continue
        w = weeks[sid]
        print(
            f"  {sid:5s} "
            + "  ".join(
                f"wk{r['week']} {r['mean']:+.1f} "
                f"[{r['p_neg'] * 100:.0f}/{r['p_pos'] * 100:.0f}]"
                + (f" Δ{round(r['mean'] - r['prev_mean'], 1) + 0.0:+.1f}" if "prev_mean" in r else "")
                + (
                    f" r{r['skill_r']:+.2f} cal[{r['cal_p_neg'] * 100:.0f}/{r['cal_p_pos'] * 100:.0f}]"
                    if "skill_r" in r
                    else ""
                )
                for r in w
            ),
            flush=True,
        )
    if (
        "ao" in fc
    ):  # every member's AO and NAO, for the stratosphere page's one-member view; the perturbed, then the control
        t, M = fc["ao"]
        names = [*(str(i) for i in range(1, M.shape[1])), "Control"]
        js = MD.series(base, t + pd.Timedelta(hours=12), names, "ao", M.T, 2)  # daily means
        if "nao" in fc:
            js["nao"] = MD.series(base, t + pd.Timedelta(hours=12), names, "nao", fc["nao"][1].T, 2)["nao"]
        (SITE / "data").mkdir(parents=True, exist_ok=True)
        (SITE / "data" / "geps_ao_members.json").write_text(json.dumps(js))
    plot_series(pat, a.cycle, fc, obs)
    plot_plumes(pat, a.cycle, prev_cycle, fc, pfc, obs, cpc)
    plot_probs(pat, a.cycle, prev_cycle, weeks)
    plot_probs(pat, a.cycle, prev_cycle, weeks, nao=True)
    plot_reliability(pat, a.cycle, weeks)
    # numbers for the page
    js = {
        "cycle": a.cycle,
        "prev_cycle": prev_cycle,
        "runs": plot_runs(pat, a.cycle, prev_cycle, fc, pfc, obs),
        "generated": pd.Timestamp.utcnow().strftime("%Y-%m-%dT%H:%MZ"),
        "threshold": THR,
        "skill_min": SKILL_MIN,
        "skill_p_max": P_MAX,
        "skill_fdr_q": FDR_Q,
        "hindcast": "GEPS8 2001-2020, 4-member mean, de-drifted leave-one-year-out, vs NCEP/NCAR R1" if cal else None,
        "calibration_test": (
            "cal_cv per week: every hindcast year's season scored with the regression refitted on the other years; "
            "pit = PIT histogram counts, rel_pos / rel_neg = reliability-diagram bins (n, mean forecast, observed "
            "frequency) of P(>= +threshold) / P(<= -threshold); z = probit PIT, mean and sd with 95% intervals and "
            f"p from {BOOT} bootstrap draws over hindcast years; miscal_* = significant after Benjamini-Hochberg at "
            "skill_fdr_q over every test of the run"
        )
        if cal
        else None,
        "units": "seasonal sd: std of the 1991-2020 daily index within +-15 d of the day of year",
        "n_members": int(next(iter(fc.values()))[1].shape[1]),
        "indices": {},
    }
    for sid in [i for i in pat.ids if i in fc]:
        t, M = fc[sid]
        m = pat.meta[sid]
        rec = {
            "name": m["name"],
            "set": "nao" if sid in NAO_FLAVOURS else "main",
            "cpc": m.get("cpc"),
            "field": m["field"],
            "reference": m.get("reference", "CPC" if m.get("cpc") else None),
            "has_hindcast": any("skill_r" in r for r in weeks[sid]),
            "defined_months": sorted(pat.defined[sid]),
            "r_daily": m.get("r_daily"),
            "r_monthly": m.get("r_monthly"),
            "r_daily_ref": m.get("r_daily_ref"),
            "daily_reference": m.get("daily_reference"),
            "weeks": weeks[sid],
            "daily": {
                "t": [x.strftime("%Y-%m-%d") for x in t],
                "mean": _finite(np.nanmean(M, 1)),
                "p10": _finite(np.nanpercentile(M, 10, 1)),
                "p90": _finite(np.nanpercentile(M, 90, 1)),
            },
        }
        if sid in obs and len(obs[sid]):
            o = obs[sid].dropna()
            rec["obs"] = {"t": [x.strftime("%Y-%m-%d") for x in o.index], "v": np.round(o.values, 2).tolist()}
        js["indices"][sid] = rec
    for d in (TC, SITE):
        d.mkdir(parents=True, exist_ok=True)
        (d / "telecon.json").write_text(json.dumps(js, allow_nan=False))
    print("  telecon.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
