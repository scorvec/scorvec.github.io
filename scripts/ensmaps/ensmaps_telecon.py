#!/usr/bin/env python3
"""Teleconnections, days 1-15, for circulation.html#telecon15: the twelve teleconnection indices (telecon15.IDS: the AO
from sea-level pressure, eleven from 500 hPa height) of every member of the newest IFS-ENS, AIFS-ENS, GEFS and GEPS runs, each model's ensemble mean calibrated against its
own archived runs, and the chance of each index's positive and negative phase at the leads where that model has
enough archived runs to be calibrated. An index CPC does not define in any of the forecast's months gets a figure saying so. No
download: each ensmaps job leaves its members' fields in the Actions cache (Capture, from ensmaps.py), and `run` reads
the newest run of each model there.

  fields       each member's instantaneous 500 hPa height and sea-level pressure at 00Z of each day of a 00Z run (12Z
               of a 12Z run), days 1-15, remapped conservatively from the model's grid onto the patterns' 2.5 deg grid
               20-90N (latlon.remap), in whole metres and tenths of hPa, as the verification database keeps its
               members (z500_acc.run_fields): not the maps' daily means, since the hindcast is read at one hour
  indices      telecon15.Ref: the GEFS page's projectors on the anomaly from ERA5 1991-2020 at that hour, in seasonal
               sd of the daily index; the ensemble mean is the mean of the members' indices (the index is linear),
               at a lead where at least MIN_SHARE of the members are complete
  calibration  per model, index and lead, from the hindcast table (telecon15.py hindcast: every 00Z run the database
               holds, from z500_acc.SINCE for the 500 hPa indices and MSL_SINCE for the AO, against ERA5 at 00Z), the runs started within WINDOW days of this
               run's day of the year in any year: the regression obs = a m + b of ERA5's index on the ensemble-mean
               index m, its residual sd s, and the correlation r with its one-sided p on the effective sample
               n (1 - r1 r2) / (1 + r1 r2) (Bretherton et al. 1999; r1, r2 the lag-1 autocorrelations of the forecast
               and observed series over consecutive daily starts), from MIN_RUNS runs. Past ALL_YEAR_FROM hours a and b
               are the average of that fit's and of the same regression on the starts of the whole year: replayed on
               January 2025 to December 2026 with only what was known at each start (replay), 2 to 3 % less squared
               error at days 10 and 15 than the season's fit alone, no gain by day 7. The GEFS page's fit
               (gefs_telecon.py, telecon_geps.fit) on daily starts and single days. A 12Z run takes the 00Z runs' fit
               at the same lead in hours.
  skill        a lead is skilful only when r >= SKILL_MIN, p <= P_MAX and it passes Benjamini-Hochberg at FDR_Q over
               every model x index x lead of the update: the skill figure's colour. With MASK the other figures
               hatch the leads that fail, no demonstrated skill, and give them no probability (off for now)
  probability  P(index >= +THR) and P(index <= -THR) from the regression's predictive Student t (cal_cdf: n_eff - 2
               degrees of freedom, s widened for the fit's own uncertainty), at the leads with a fit
  blend        per index, every model with a run on record, from their newest common start: at each lead the models'
               predictive distributions mixed with equal weights (DelSole 2007 on why equal weights are hard to beat),
               a model's its calibrated Student t, or where it has too few archived runs for a fit its members' own
               mean and spread (blend, mixture)
  observed     ERA5's index at 00Z of the last TAIL_DAYS days, from the same table (ERA5T, about a week behind), and
               on the days after ERA5's last, to the newest run's start, the IFS analysis': the step-0 500 hPa height
               and sea-level pressure of the IFS control's 00Z run of the day, and of its run at the newest start
               when that is 12Z (ECMWF open data, Google Cloud mirror), remapped and projected as the members' fields
               (analysis); each run's members and mean are drawn from the analysis at its start
  record       each run's indices, kept as the runs arrive in one record per model (RECORD, the KEEP_DAYS newest days of
               runs; scripts/strat/run_record.py's layout: per index the members' mean and 10th/90th percentiles at each
               valid time, and every member of the newest run), so the run-to-run figure needs nothing but the record
  outputs      per index the members and means (<id>_plume.webp), the phase probabilities (<id>_prob.webp), the last
               SHOW runs' ensemble means against valid date (<id>_runs.webp) and the hindcast skill with each cell's
               sample (<id>_skill.webp) in FIG (the frames store); the numbers in JSON

    python scripts/ensmaps/ensmaps_telecon.py run --fields f/*.npz --ref telecon15_ref.npz --table tbl --site .
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
import textwrap
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[0] / "lib")]
import palette
import telecon15 as T
from latlon import G25N, remap, slot366

MODELS = {"ifs": "IFS-ENS", "aifs": "AIFS-ENS", "gefs": "GEFS", "geps": "GEPS"}  # ensmaps keys, the database's names
SHORT = {"nao": "NAO", "ao": "AO", "pna": "PNA", "epo": "EPO", "wpo": "WPO", "ea": "EA", "wp": "WP", "epnp": "EP/NP", "eawr": "EA/WR",
         "sca": "SCA", "tnh": "TNH", "pol": "POL", "nao_hurrell": "NAO-H", "nao_jones": "NAO-J", "nao_pc": "NAO-PC",
         "gbi": "GBI"}  # fmt: skip
COLORS = palette.MODEL
WINDOW = 45  # days of the year either side of the run's: the hindcast starts its calibration pools
MIN_RUNS = 30
ALL_YEAR_FROM = 168  # lead hours past which the whole year's starts count half in the correction
ERA5_LAG = 7  # days ERA5 runs behind, for what a past run could have been corrected with
MASK = False  # hatch the leads without demonstrated skill and give them no probability
SKILL_MIN = 0.25  # hindcast correlation below this = no demonstrated skill
P_MAX = 0.05  # ... and so is a correlation not significant at this level (one-sided, on the effective sample)
FDR_Q = 0.10  # ... or one that fails Benjamini-Hochberg at this rate over every model x index x lead of the update
THR = 0.5  # +-0.5 seasonal sd: the positive and negative phases
MIN_SHARE = 0.8  # the members complete at a lead for its ensemble mean
TAIL_DAYS = 21
ANALYSIS = "IFS analysis"
FIG = "assets/telecon15/fig"
JSON_OUT = "assets/sst/data/telecon15.json"
RECORD = "assets/sst/data/runs/telecon15_{}.json"  # each model's runs, beside the stratosphere products' records
KEEP_DAYS = 10
SHOW = 8  # runs drawn over one another: four days of 00 and 12Z runs
NEG, POS, NEUTRAL = "#3f6f8f", "#b4541f", "#e4e2dc"  # the site's cool and warm tokens, its rule grey
TALL_W = 7.0  # inches: a one-column figure for a phone
NOT_SIG = "#dcd9d1"  # tested, not skilful (verify_figs.NOT_SIG)
BLEND_INK = "#3d3a35"  # the blend's line: none of the models' colours
NU_MIN = 2.0
QC_RUNS = 3


def log(*a):
    print(*a, file=sys.stderr, flush=True)


# ── the fields, from ensmaps.py ───────────────────────────────────────────────────────────────────────────────────────
# each field's arrays in a capture: values, which members are complete at each lead, the values' scale to m / hPa
SAVED = {"z500": ("z", "ok", 1.0), "msl": ("msl", "ok_msl", 0.1)}


class Capture:
    """Each member's 500 hPa height and sea-level pressure at the steps of telecon15.LEADS, on the patterns' grid. A
    failure is logged and ends that field's capture, never the maps: put and save catch everything."""

    def __init__(self, n: int):
        self.x = {f: np.full((n, len(T.LEADS), *G25N.shape), np.nan, np.float32) for f in SAVED}
        self.row = {s: k for k, s in enumerate(T.LEADS)}
        self.error = {}

    def put(self, i: int, step: int, v: np.ndarray, lat: np.ndarray, lon: np.ndarray, field: str = "z500") -> None:
        k = self.row.get(step)
        if k is None or field in self.error:
            return
        try:
            self.x[field][i, k] = remap(v, lat, lon, G25N)
        except Exception as e:  # noqa: BLE001
            self.error[field] = f"{type(e).__name__}: {e}"
            log(f"::warning::teleconnection {field} fields: {self.error[field]}; none saved for this run")

    def save(self, path: Path, model: str, cycle: str, init: pd.Timestamp) -> bool:
        """The fields captured without error (a failed one saved as no member complete), unless both failed."""
        try:
            if len(self.error) == len(SAVED):
                return False
            out = {}
            for f, (key, ok_key, scale) in SAVED.items():
                x = self.x[f] / scale
                ok = np.isfinite(x).all((2, 3)) & (f not in self.error)
                out[key] = np.where(ok[..., None, None], np.round(np.nan_to_num(x)), 0).astype(np.int16)
                out[ok_key] = ok
            path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                path,
                model=model,
                cycle=cycle,
                init=f"{init:%Y-%m-%dT%H}:00Z",
                lead_h=np.array(T.LEADS, np.int16),
                **out,
            )
            leads = {f: int(out[ok_key].any(0).sum()) for f, (_, ok_key, _) in SAVED.items()}
            log(f"  teleconnection fields: {path} ({path.stat().st_size / 1e6:.1f} MB, leads {leads})")
            return True
        except Exception as e:  # noqa: BLE001
            log(f"::warning::teleconnection fields not saved: {type(e).__name__}: {e}")
            return False


def load(paths: list[Path]) -> list[dict]:
    """The newest run of each model among the files, in MODELS order."""
    runs = {}
    for p in paths:
        with np.load(p) as z:
            r = {k: z[k] for k in z.files}
        key = str(r["model"])
        r["key"], r["cycle"] = key, str(r["cycle"])
        r["init"] = pd.Timestamp(str(r["init"])).tz_localize(None)
        if key in MODELS and (key not in runs or r["cycle"] > runs[key]["cycle"]):
            runs[key] = r
    return [runs[k] for k in MODELS if k in runs]


def member_indices(ref: T.Ref, r: dict) -> tuple[pd.DatetimeIndex, np.ndarray, np.ndarray]:
    """(valid times, members' indices (member, lead, index; NaN where a member's field is incomplete, or not captured:
    the sea-level pressure of runs from before the AO), the ensemble mean (lead, index; NaN at a lead with fewer than
    MIN_SHARE of the members))."""
    t = pd.DatetimeIndex(r["init"] + pd.to_timedelta(r["lead_h"].astype(int), unit="h"))
    n, nl = r["ok"].shape
    tt = pd.DatetimeIndex(np.tile(t.values, n))
    have = {f: (r[key], r[ok_key], scale) for f, (key, ok_key, scale) in SAVED.items() if key in r}
    anom = {f: ref.anomaly(x.reshape(n * nl, *G25N.shape) * scale, tt, f) for f, (x, _, scale) in have.items()}
    v = ref.index(anom, tt).reshape(n, nl, -1)
    mean = np.full(v.shape[1:], np.nan)
    for k, f in enumerate(ref.field):
        if f not in have:
            continue
        ok = have[f][1]
        v[~ok, k] = np.nan
        enough = ok.sum(0) >= np.ceil(MIN_SHARE * n)
        mean[enough, k] = np.nansum(v[:, enough, k], 0) / ok.sum(0)[enough]
    mean[~np.isfinite(v).any(0)] = np.nan  # an index CPC does not define on the date
    return t, v, mean


def _grib(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The one field of a GRIB file on its regular latitude-longitude grid: (values (lat, lon), lat, lon)."""
    import eccodes as ec

    with open(path, "rb") as fh:
        h = ec.codes_grib_new_from_file(fh)
        try:
            ni, nj = ec.codes_get(h, "Ni"), ec.codes_get(h, "Nj")
            lat0, lat1 = (
                ec.codes_get(h, "latitudeOfFirstGridPointInDegrees"),
                ec.codes_get(h, "latitudeOfLastGridPointInDegrees"),
            )
            lon0, dlon = (
                ec.codes_get(h, "longitudeOfFirstGridPointInDegrees"),
                ec.codes_get(h, "iDirectionIncrementInDegrees"),
            )
            v = ec.codes_get_values(h).reshape(nj, ni)
        finally:
            ec.codes_release(h)
    return v, np.linspace(lat0, lat1, nj), lon0 + dlon * np.arange(ni)  # fmt: skip


def analysis(ref: T.Ref, obs: pd.DataFrame | None, last: pd.Timestamp) -> pd.DataFrame:
    """The indices of the IFS analysis at 00Z of each day after ERA5's last (TAIL_DAYS back without ERA5) to `last`,
    and at `last` itself when it is 12Z, as rows of the ERA5 table (valid and one column per index); a time the
    mirror lacks, or a field that fails its plausibility check, is left out, and nothing at all is a warning, never a
    failure."""
    first = (
        obs["valid"].max() + pd.Timedelta(days=1)
        if obs is not None and len(obs)
        else last - pd.Timedelta(days=TAIL_DAYS)
    )
    days = pd.date_range(first.normalize(), last.normalize())
    if last.hour == 12:
        days = days.append(pd.DatetimeIndex([last]))
    if not len(days):
        return pd.DataFrame(columns=["valid", *ref.ids])
    try:
        sys.path.insert(0, str(HERE.parents[0] / "ecmwf"))
        import store as E
    except ImportError as e:
        log(f"::warning::IFS analysis: {e}; the gap after ERA5 stays empty")
        return pd.DataFrame(columns=["valid", *ref.ids])
    specs = {"z500": (E.Spec("ifs", "fc", "gh", "pl", (500,), (0,)), 1.0, (4000, 6200)),
             "msl": (E.Spec("ifs", "fc", "msl", "sfc", (), (0,)), 0.01, (900, 1090))}  # fmt: skip
    rows = []
    for day in days:
        cyc = E.Cycle(f"{day:%Y%m%d}", f"{day:%H}")
        try:
            x = {}
            for f, (spec, scale, (lo, hi)) in specs.items():
                v, lat, lon = _grib(E.ensure(cyc, spec))
                v = remap(v * scale, lat, lon, G25N)  # metres; Pa -> hPa
                if not (np.isfinite(v).all() and lo <= v.min() and v.max() <= hi):
                    raise ValueError(f"{f} out of range: {np.nanmin(v):.0f}..{np.nanmax(v):.0f}")
                x[f] = v[None]
        except Exception as e:  # noqa: BLE001  the figures never wait on the analysis
            log(f"::warning::IFS analysis {day:%Y-%m-%d %H}Z: {type(e).__name__}: {e}")
            continue
        tt = pd.DatetimeIndex([day])
        v = ref.index({f: ref.anomaly(a, tt, f) for f, a in x.items()}, tt)[0]
        rows.append({"valid": day, **dict(zip(ref.ids, v, strict=True))})
    log(
        f"IFS analysis: {len(rows)} of {len(days)} times after ERA5's last ({days[0]:%Y-%m-%d} to {days[-1]:%Y-%m-%d %H}Z)"
    )
    return pd.DataFrame(rows, columns=["valid", *ref.ids])


# ── calibration (the GEFS and GEPS pages' fit, on daily starts) ───────────────────────────────────────────────────────
def lag1(x: np.ndarray, nxt: np.ndarray) -> float:
    """Correlation of x with its value at the next start (pairs where one exists), 0 when too few
    (telecon_geps.lag1)."""
    ok = nxt >= 0
    if ok.sum() < 10:
        return 0.0
    a, b = x[ok], x[nxt[ok]]
    good = np.isfinite(a) & np.isfinite(b)
    if good.sum() < 10 or np.std(a[good]) == 0 or np.std(b[good]) == 0:
        return 0.0
    return float(np.corrcoef(a[good], b[good])[0, 1])


def fit(f: np.ndarray, o: np.ndarray, nxt: np.ndarray) -> dict | None:
    """The regression o = a f + b of paired values (NaN = no pair; nxt as lag1 takes it), its residual sd s, the
    correlation r and its one-sided p on the effective sample; None below MIN_RUNS pairs (telecon_geps.fit)."""
    from scipy.stats import t as tdist

    ok = np.isfinite(f) & np.isfinite(o)
    if ok.sum() < MIN_RUNS:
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
        xbar=float(f.mean()),
        sxx=float(((f - f.mean()) ** 2).sum()),
    )


def cal_cdf(x, c: dict, m):
    """P(observed index <= x) for the ensemble mean m under the regression c: Student t on n_eff - 2 degrees of freedom
    centred on a m + b, scale s sqrt(1 + 1/n_eff + (m - xbar)^2 / (sxx n_eff / n)) - the fit's own uncertainty, counted
    on the effective sample (telecon_geps.cal_cdf)."""
    from scipy.stats import t as tdist

    m = np.asarray(m, np.float64)
    w = np.sqrt(1.0 + 1.0 / c["n_eff"] + (m - c["xbar"]) ** 2 / (c["sxx"] * c["n_eff"] / c["n"]))
    return tdist.cdf((np.asarray(x) - (c["a"] * m + c["b"])) / (c["s"] * w), max(c["n_eff"] - 2.0, 1.0))


def pairs(fc: pd.DataFrame, obs: pd.DataFrame, model: str) -> pd.DataFrame:
    """The model's hindcast rows with ERA5's index on each valid day (obs_<id>), where ERA5 has it."""
    f = fc[fc["model"] == model].copy()
    f["valid"] = f["init"] + pd.to_timedelta(f["lead_h"].astype(int), unit="h")
    o = obs.set_index("valid")[list(T.IDS)].add_prefix("obs_")
    return f.join(o, on="valid", how="inner")


def near(p: pd.DataFrame, t0: pd.Timestamp) -> pd.DataFrame:
    """The rows whose start is within WINDOW days of t0's day of the year, any year."""
    d = (slot366(pd.DatetimeIndex(p["init"])) - slot366(pd.DatetimeIndex([t0]))[0] + 183) % 366 - 183
    return p[np.abs(d) <= WINDOW]


def calibrate(fc: pd.DataFrame | None, obs: pd.DataFrame | None, model: str, t0: pd.Timestamp) -> dict:
    """{(index, lead_h): fit or None} of one model from the runs started within WINDOW days of t0's day of the year,
    with the whole year's past ALL_YEAR_FROM hours."""
    out = dict.fromkeys(((s, lead) for s in T.IDS for lead in T.LEADS), None)
    if fc is None or obs is None:
        return out
    p = pairs(fc, obs, model)
    if p.empty:
        return out
    for lead, g in near(p, t0).sort_values("init").groupby("lead_h"):
        pos = {t: k for k, t in enumerate(g["init"])}
        nxt = np.array([pos.get(t + pd.Timedelta(days=1), -1) for t in g["init"]])
        for s in T.IDS:
            out[s, int(lead)] = fit(g[s].to_numpy(np.float64), g[f"obs_{s}"].to_numpy(np.float64), nxt)
    for lead, g in p[p["lead_h"] > ALL_YEAR_FROM].groupby("lead_h"):
        season = near(g, t0)
        for s in T.IDS:
            if c := out[s, int(lead)]:
                year = g[[s, f"obs_{s}"]].dropna().to_numpy(np.float64)
                c["a"], c["b"] = (0.5 * (np.array([c["a"], c["b"]]) + np.polyfit(*year.T, 1))).tolist()
                c["s"] = float((season[f"obs_{s}"] - c["a"] * season[s] - c["b"]).pow(2).sum() / (c["n"] - 2)) ** 0.5
    return out


def replay(p: pd.DataFrame, s: str, lead: int) -> pd.Series:
    """Index s of the pairs p at one lead (by start), each run corrected as calibrate would have done on its day: from
    the starts whose valid day ERA5 had reached by then. NaN where those were fewer than MIN_RUNS."""
    g = p[p["lead_h"] == lead].drop_duplicates("init").set_index("init").sort_index()
    x, y = g[s].to_numpy(np.float64), g[f"obs_{s}"].to_numpy(np.float64)
    ok = np.isfinite(x) & np.isfinite(y)
    day = (g.index - pd.Timestamp("2000-01-01")).days.to_numpy()
    known = ok & (day[None] + lead / 24 + ERA5_LAG <= day[:, None])
    doy = slot366(pd.DatetimeIndex(g.index))
    season = known & (np.abs((doy[None] - doy[:, None] + 183) % 366 - 183) <= WINDOW)
    x0, y0 = np.where(ok, x, 0.0), np.where(ok, y, 0.0)

    def line(use):
        n = np.maximum(use.sum(1), 1)
        mx, my = use @ x0 / n, use @ y0 / n
        with np.errstate(divide="ignore", invalid="ignore"):
            a = (use @ (x0 * y0) / n - mx * my) / (use @ (x0 * x0) / n - mx * mx)
        return a * x + my - a * mx

    v = 0.5 * (line(season) + line(known)) if lead > ALL_YEAR_FROM else line(season)
    return pd.Series(np.where(season.sum(1) >= MIN_RUNS, v, np.nan), g.index)


def raw(fc: pd.DataFrame, obs: pd.DataFrame, model: str, t0: pd.Timestamp) -> dict:
    """{(index, lead_h): (r, n)}: the plain correlation of the model's ensemble-mean index with ERA5's over the same
    starts as calibrate, before any calibration or gate, whatever their number."""
    out = {}
    p = pairs(fc, obs, model)
    for lead, g in near(p, t0).groupby("lead_h") if not p.empty else ():
        for s in T.IDS:
            f, o = g[s].to_numpy(np.float64), g[f"obs_{s}"].to_numpy(np.float64)
            ok = np.isfinite(f) & np.isfinite(o)
            out[s, int(lead)] = (float(np.corrcoef(f[ok], o[ok])[0, 1]) if ok.sum() > 2 else np.nan, int(ok.sum()))
    return out


def gate(cal: dict) -> None:
    """Mark every fitted cell of the update (model x index x lead) skilful or not: r >= SKILL_MIN, p <= P_MAX and
    Benjamini-Hochberg at FDR_Q over all of them."""
    from quantmet.stats import benjamini_hochberg

    cells = [c for per in cal.values() for c in per.values() if c]
    if not cells:
        return
    for c, k in zip(cells, benjamini_hochberg(np.array([c["p"] for c in cells]), FDR_Q), strict=True):
        c["fdr_ok"] = bool(k)
        c["skilful"] = bool(k and c["r"] >= SKILL_MIN and c["p"] <= P_MAX)


def skilful(c: dict | None) -> bool:
    return bool(c and c.get("skilful"))


def masked(c: dict | None) -> bool:
    """A lead the figures hatch: MASK is on and the lead has no demonstrated skill."""
    return MASK and not skilful(c)


# ── the blend ─────────────────────────────────────────────────────────────────────────────────────────────────────────
def predictive(c: dict, x) -> tuple:
    """(location, scale, degrees of freedom) of cal_cdf's Student t for the predictor x under the fit c (at least
    NU_MIN degrees of freedom)."""
    x = np.asarray(x, np.float64)
    w = np.sqrt(1.0 + 1.0 / c["n_eff"] + (x - c["xbar"]) ** 2 / (c["sxx"] * c["n_eff"] / c["n"]))
    return c["a"] * x + c["b"], c["s"] * w, max(c["n_eff"] - 2.0, NU_MIN)


def mixture(parts: list) -> tuple:
    """The equal-weight mixture of frozen distributions: its mean, 10th and 90th percentiles, and the chance of the
    negative and of the positive phase (at or beyond THR)."""
    from scipy.optimize import brentq

    def cdf(x: float) -> float:
        return float(np.mean([d.cdf(x) for d in parts]))

    lo, hi = min(d.ppf(0.001) for d in parts), max(d.ppf(0.999) for d in parts)
    q10, q90 = (brentq(lambda x, q=q: cdf(x) - q, lo, hi) for q in (0.1, 0.9))
    return float(np.mean([d.mean() for d in parts])), q10, q90, cdf(-THR), 1.0 - cdf(THR)


SD_PER_RANGE = 1.0 / 2.5631  # a normal's sd from its 10-90 % range


def blend(ref: T.Ref, runs: list[dict], rec: dict, cal: dict) -> dict:
    """Per index: the blend's models (every one with runs on record, two at least) and its forecast from the newest
    start the records hold for all of them: at each lead they all reach, the mixture of their predictive distributions
    (mixture) - a model's calibrated Student t from its ensemble mean where it has a fit (``fitted`` names those), else
    a normal on its members' mean and 10-90 % range."""
    from scipy.stats import norm
    from scipy.stats import t as tdist

    keys = [r["key"] for r in runs if rec.get(r["key"])]
    out = {}
    for sid in ref.ids:
        e = {"models": keys if len(keys) > 1 else []}
        held = [{x["init"] for x in rec[k] if sid in x} for k in e["models"]]
        if held and (common := set.intersection(*held)):
            init = max(common)
            t = pd.DatetimeIndex(pd.Timestamp(init) + pd.to_timedelta(list(T.LEADS), unit="h"))
            at = [next(x for x in rec[k] if x["init"] == init) for k in keys]
            f, p10, p90 = (np.stack([pd.Series(_arr(x[sid][q]), index=pd.DatetimeIndex(x["valid"])).reindex(t).to_numpy()
                                     for x in at]) for q in ("mean", "p10", "p90"))  # fmt: skip
            mean, lo, hi = (np.full(len(t), np.nan) for _ in range(3))
            prob, fitted = {}, {}
            for j, lead in enumerate(T.LEADS):
                parts, fits = [], []
                for i, k in enumerate(keys):
                    if c := cal[k][sid, lead]:
                        m, sc, nu = predictive(c, f[i, j])
                        parts.append(tdist(nu, loc=float(m), scale=float(sc)))
                        fits.append(k)
                    else:
                        parts.append(norm(loc=f[i, j], scale=(p90[i, j] - p10[i, j]) * SD_PER_RANGE))
                if not all(
                    np.isfinite(d.mean()) and np.isfinite(d.ppf(0.9)) and d.ppf(0.1) < d.ppf(0.9) for d in parts
                ):
                    continue
                mean[j], lo[j], hi[j], pn, pq = mixture(parts)
                prob[lead], fitted[lead] = (float(mean[j]), pn, pq), fits
            e |= {"init": pd.Timestamp(init), "valid": t, "mean": mean, "lo": lo, "hi": hi, "prob": prob,
                  "fitted": fitted, "reach": np.isfinite(f).all(0)}  # fmt: skip
        out[sid] = e
    return out


# ── figures ───────────────────────────────────────────────────────────────────────────────────────────────────────────
def _plt():
    sys.path.insert(0, str(HERE.parents[0] / "verify"))
    import matplotlib.pyplot as plt
    import verify_figs as VF

    VF.style()
    return plt, VF


def ink_on(face, ink: str) -> str:
    """White or the ink, whichever contrasts more with the cell's colour (WCAG relative luminance)."""
    from matplotlib.colors import to_rgb

    def lum(c) -> float:
        v = np.array(to_rgb(c))
        v = np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4)
        return float(v @ [0.2126, 0.7152, 0.0722])

    f = lum(face)
    return "white" if 1.05 / (f + 0.05) > (f + 0.05) / (lum(ink) + 0.05) else ink


def run_label(r: dict) -> str:
    return f"{MODELS[r['key']]} · {r['ok'].shape[0]} members · {r['init']:%-d %b %HZ} run"


def date_ticks(ax, t0, t1, nc: float) -> None:
    """A tick every few days from t0, as many as a panel of an nc-column figure holds (a date label takes about
    0.8 in at the house type scale): a calendar locator restarts at each month and puts 31 Oct beside 1 Nov."""
    import matplotlib.dates as mdates

    step = max(int(np.ceil((pd.Timestamp(t1) - pd.Timestamp(t0)).days * 0.8 / (14.0 / nc))), 1)
    ax.set_xticks(pd.date_range(pd.Timestamp(t0).normalize(), t1, freq=f"{step}D"))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%-d %b"))


def spans(t: pd.DatetimeIndex, bad: np.ndarray) -> list[tuple]:
    """The runs of consecutive leads marked bad, as (start, end) half a day either side."""
    out, k = [], 0
    while k < len(t):
        if bad[k]:
            j = k
            while j + 1 < len(t) and bad[j + 1]:
                j += 1
            out.append((t[k] - pd.Timedelta(hours=12), t[j] + pd.Timedelta(hours=12)))
            k = j + 1
        else:
            k += 1
    return out


def blend_label(b: dict) -> str:
    return f"Blend: {', '.join(MODELS[k] for k in b['models'])} · {b['init']:%-d %b %HZ}"


def panel_title(label: str, nc: int, tall: bool = False) -> str:
    """A panel's title on as many lines as a column of an nc-column figure holds: three columns take about 30
    characters at the house type scale and a tall figure's one 44, so the label breaks at its " · " separators (a longer
    part at its spaces)."""
    if nc < 3 and not tall:
        return label
    width = 44 if tall else 30
    lines = [""]
    for part in label.split(" · "):
        if lines[-1] and len(lines[-1]) + 3 + len(part) <= width:
            lines[-1] += " · " + part
        else:
            lines += textwrap.wrap(part, width)
    return "\n".join(lines[1:] if not lines[0] else lines)


def heading(fig, text: str, tall: bool) -> None:
    fig.suptitle(textwrap.fill(text, 46) if tall else text, x=0.01, ha="left")


def grid(n: int, tall: bool = False) -> tuple[int, int, float]:
    """Rows, columns and the height-to-width ratio of a figure of n panels; tall: one column, for a phone."""
    if tall:
        return n, 1, 0.32 + 0.4 * n
    return (1, n, 0.36) if n <= 2 else (2, 2, 0.62) if n <= 4 else (2, 3, 0.55)


def plume(sid: str, k: int, runs: list[dict], ind: dict, cal: dict, obs, anl, b: dict, name: str, path: Path,
          tall: bool = False):  # fmt: skip
    """Every member's index (thin) and the ensemble mean, one panel per model, after ERA5's last weeks and the IFS
    analysis' days since; the blend's mean and 10-90 % range in a panel of its own; with MASK the leads without
    demonstrated skill hatched."""
    plt, VF = _plt()
    import house
    from matplotlib.patches import Patch

    t_last = max(ind[r["key"]][0][-1] for r in runs)
    t0 = min(r["init"] for r in runs).normalize()
    vals = [ind[r["key"]][1][..., k] for r in runs]
    tail = pd.Series(dtype=float)
    if obs is not None:
        tail = obs[obs["valid"] >= t0 - pd.Timedelta(days=TAIL_DAYS)].set_index("valid")[sid].dropna()
        vals.append(tail.to_numpy())
    gap = anl.set_index("valid")[sid].dropna() if anl is not None and len(anl) else pd.Series(dtype=float)
    vals.append(gap.to_numpy())
    if len(tail) and len(gap):  # the analysis' line starts from ERA5's last day
        gap = pd.concat([tail.iloc[-1:], gap])
    t_first = t0 - pd.Timedelta(days=TAIL_DAYS) if len(tail) or len(gap) else t0

    def start(t0: pd.Timestamp, t, *ys):
        """The lines from the analysis at the run's start t0, when there is one."""
        if t0 not in gap.index:
            return (t, *ys)
        a = gap[t0]
        return (t.insert(0, t0), *(np.insert(y, 0, a, axis=-1) for y in ys))

    def observed(ax) -> None:
        if len(tail):
            ax.plot(tail.index, tail.to_numpy(), color=house.INK, lw=2.0, marker="o", ms=3.5, zorder=5)
        if len(gap):
            ax.plot(gap.index, gap.to_numpy(), color=house.INK, lw=1.6, ls=(0, (3, 2)), marker="o", ms=3.5,
                    mfc="white", zorder=5, markevery=slice(1 if len(tail) else 0, None))  # fmt: skip

    with_blend = bool(b.get("init") is not None and np.isfinite(b["mean"]).any())
    if with_blend:
        vals += [b["lo"], b["hi"]]
    top = max(2.5, 1.08 * _absmax(*vals))
    n = len(runs) + with_blend
    nr, nc, ratio = grid(n, tall)
    fig, axes = plt.subplots(nr, nc, figsize=house.size(TALL_W if tall else 15, ratio), sharex=True, sharey=True, constrained_layout=True,
                             squeeze=False)  # fmt: skip
    for ax, r in zip(axes.ravel(), runs, strict=False):
        t, v, mean = ind[r["key"]]
        v, mean = v[..., k], mean[:, k]
        col = COLORS[r["key"]]
        ax.axhspan(-THR, THR, color=NEUTRAL, alpha=0.55, lw=0, zorder=0)
        ax.axhline(0, color=house.EDGE, lw=1.0, zorder=1)
        bad = np.array([masked(cal[r["key"]][sid, int(h)]) for h in r["lead_h"]])
        for a0, a1 in spans(t, bad):
            ax.axvspan(a0, a1, facecolor="none", edgecolor=house.EDGE, hatch="//", lw=0, zorder=0)
        tl, vl, ml = start(r["init"], t, v, mean)
        ax.plot(tl, vl.T, color=col, lw=0.7, alpha=0.38, zorder=2)
        ax.plot(tl, ml, color=col, lw=3.0, zorder=4)
        observed(ax)
        ax.axvline(r["init"], color=house.MUTED, lw=1.0, ls=":", zorder=3)
        ax.set_title(panel_title(run_label(r), nc, tall), color=house.INK)
        ax.grid(True, color=house.GRID, lw=0.8)
        ax.set_ylim(-top, top)
    if with_blend:
        ax = axes.flat[len(runs)]
        ax.axhspan(-THR, THR, color=NEUTRAL, alpha=0.55, lw=0, zorder=0)
        ax.axhline(0, color=house.EDGE, lw=1.0, zorder=1)
        ax.fill_between(b["valid"], b["lo"], b["hi"], color=BLEND_INK, alpha=0.14, lw=0, zorder=2)
        ax.plot(*start(b["init"], pd.DatetimeIndex(b["valid"]), np.asarray(b["mean"])), color=BLEND_INK, lw=3.0,
                zorder=4)  # fmt: skip
        observed(ax)
        ax.axvline(b["init"], color=house.MUTED, lw=1.0, ls=":", zorder=3)
        ax.set_title(panel_title(blend_label(b), nc, tall), color=house.INK)
        ax.grid(True, color=house.GRID, lw=0.8)
        ax.set_ylim(-top, top)
    for j in range(n, nr * nc):  # the panel above an empty one carries the dates
        axes.flat[j].set_axis_off()
        axes.flat[j - nc].tick_params(labelbottom=True)
    for ax in axes[:, 0]:
        ax.set_ylabel("Seasonal sd")
    date_ticks(axes[0, 0], t_first, t_last, 2.4 if tall else nc)
    axes[0, 0].set_xlim(t_first, t_last + pd.Timedelta(hours=12))
    analysis_key = plt.Line2D([], [], color=house.INK, lw=1.6, ls=(0, (3, 2)), marker="o", ms=3.5, mfc="white",
                              label=ANALYSIS)  # fmt: skip
    handles = [
        plt.Line2D([], [], color=house.INK2, lw=0.9, alpha=0.6, label="each member"),
        plt.Line2D([], [], color=house.INK2, lw=3.0, label="ensemble mean"),
        *[Patch(color=BLEND_INK, alpha=0.14, label="blend's 10–90 %")] * with_blend,
        *[plt.Line2D([], [], color=house.INK, lw=2.0, marker="o", ms=3.5, label="ERA5, 00Z")] * bool(len(tail)),
        *[analysis_key] * bool(len(gap)),
        Patch(facecolor=NEUTRAL, alpha=0.55, label=f"neutral, within ±{THR:g} sd"),
        *[Patch(facecolor="white", edgecolor=house.EDGE, hatch="//", label="no demonstrated skill")] * MASK,
    ]
    fig.legend(handles=handles, loc="outside lower center", ncols=2 if tall else min(len(handles), 4), frameon=False)
    heading(fig, f"{name}: each member's index every day and the ensemble mean, days 1–15", tall)
    return VF.save(fig, path)


def prob(sid: str, k: int, runs: list[dict], ind: dict, probs: dict, cal: dict, b: dict, name: str, path: Path,
          tall: bool = False):  # fmt: skip
    """The chance of each phase by lead, one row per model (calibrated: blank at a lead with too few archived runs for
    a fit) and one for the blend; with MASK the leads without demonstrated skill hatched. A lead the run does not
    reach, a 12Z ECMWF run's day 15, is blank too."""
    plt, VF = _plt()
    import house
    from matplotlib.patches import Patch

    days = np.arange(1, len(T.LEADS) + 1)
    # (key, the leads its forecast reaches, its probabilities, label)
    rows = [(r["key"], np.isfinite(ind[r["key"]][2][:, k]), probs[r["key"]], f"{MODELS[r['key']]}\n{r['init']:%-d %b %HZ}")
            for r in runs]  # fmt: skip
    if b.get("init") is not None and np.isfinite(b["mean"]).any():
        pr = {(sid, h): v[1:] for h, v in b["prob"].items()}
        rows.append(("blend", b["reach"], pr, f"Blend\n{b['init']:%-d %b %HZ}"))
    size = (TALL_W, 0.4 + 0.24 * len(rows)) if tall else (15, 0.13 + 0.115 * len(rows))
    fig, axes = plt.subplots(len(rows), 1, figsize=house.size(*size), sharex=True,
                             constrained_layout=True, squeeze=False)  # fmt: skip
    for ax, (key, reach, pr, label) in zip(axes[:, 0], rows, strict=True):
        for d, h in zip(days, T.LEADS, strict=True):
            pp = pr.get((sid, h))
            if not reach[d - 1] or (pp is None and not MASK):
                continue
            if pp is None or (key in cal and masked(cal[key][sid, h])):
                ax.bar(d, 1.0, width=0.86, facecolor="none", edgecolor=house.EDGE, hatch="//", lw=0)
                continue
            pn, pq = pp
            for y0, y1, col in ((0.0, pn, NEG), (pn, 1.0 - pq, NEUTRAL), (1.0 - pq, 1.0, POS)):
                ax.bar(d, y1 - y0, bottom=y0, width=0.86, color=col, edgecolor="white", lw=1.5)
            for y, p in ((pn / 2, pn), (1.0 - pq / 2, pq)):
                if p >= 0.12:
                    ax.text(d, y, f"{100 * p:.0f}", ha="center", va="center", color="white", fontweight="semibold",
                            fontsize=11.5 if tall else None)  # fmt: skip
        ax.set(ylim=(0, 1), yticks=[0, 0.5, 1], yticklabels=["0", "50", "100 %"], xlim=(0.4, len(days) + 0.6))
        ax.set_ylabel(label, rotation=0, ha="right", va="center", labelpad=12)
        ax.spines[["top", "right"]].set_visible(False)
    axes[-1, 0].set_xticks(days)
    axes[-1, 0].set_xlabel("Lead (days)")
    handles = [
        Patch(color=POS, label=f"positive, ≥ +{THR:g} sd"),
        Patch(color=NEUTRAL, label="neutral"),
        Patch(color=NEG, label=f"negative, ≤ −{THR:g} sd"),
        Patch(facecolor="white", edgecolor=house.EDGE, hatch="//", label="no demonstrated skill: no probability")
        if MASK
        else Patch(
            facecolor="white", edgecolor=house.EDGE, label=f"blank: fewer than {MIN_RUNS} past runs to calibrate on"
        ),
    ]
    fig.legend(handles=handles, loc="outside lower center", ncols=1 if tall else 4, frameon=False)
    heading(fig, f"{name}: calibrated chance of each phase by lead (%)", tall)
    return VF.save(fig, path)


def skill(sid: str, runs: list[dict], cal: dict, name: str, t0: pd.Timestamp, path: Path, tall: bool = False):
    """The hindcast correlation of each model's ensemble-mean index with ERA5's by lead, and each cell's sample (runs):
    coloured where skilful, grey where tested and not, blank below MIN_RUNS runs."""
    plt, VF = _plt()
    import house
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.patches import Patch

    cmap = LinearSegmentedColormap.from_list("r", ["#e3eaf3", house.ACCENT])
    days = np.arange(1, len(T.LEADS) + 1)
    rows = [(r["key"], MODELS[r["key"]]) for r in runs]
    size = (TALL_W, 1.75) if tall else (15, 0.1 + 0.075 * len(rows))
    fig, ax = plt.subplots(figsize=house.size(*size), constrained_layout=True)
    for i, (key, _) in enumerate(rows):
        for d, h in zip(days, T.LEADS, strict=True):
            c = cal[key][sid, h]
            if c is None:
                face, text, ink = "white", "–", house.MUTED
            else:
                strength = min(max((c["r"] - SKILL_MIN) / (1 - SKILL_MIN), 0.0), 1.0)
                face = cmap(strength) if skilful(c) else NOT_SIG
                ink = ink_on(face, house.INK)
                text = f"{c['r']:.2f}{'   ' if tall else chr(10)}n {c['n']}"
            x, y = (i, d) if tall else (d, i)
            ax.add_patch(plt.Rectangle((x - 0.5, y - 0.5), 1, 1, facecolor=face, edgecolor="white", lw=2))
            ax.text(x, y, text, ha="center", va="center", color=ink, fontsize=12.5, linespacing=1.25)
    labels = [lab for _, lab in rows]
    if tall:  # a model a column, the leads down the page
        ax.set(xlim=(-0.5, len(labels) - 0.5), ylim=(len(days) + 0.5, 0.5), yticks=days, ylabel="Lead (days)")
        ax.set_xticks(range(len(labels)), labels)
        ax.xaxis.tick_top()
    else:
        ax.set(xlim=(0.5, len(days) + 0.5), ylim=(len(labels) - 0.5, -0.5), xticks=days, xlabel="Lead (days)")
        ax.set_yticks(range(len(labels)), labels)
    ax.tick_params(length=0)
    ax.spines[:].set_visible(False)
    handles = [
        Patch(color=cmap(0.6), label=f"skilful: r ≥ {SKILL_MIN:g}, significant at {P_MAX:g} and in the FDR test"),
        Patch(color=NOT_SIG, label="tested: no demonstrated skill"),
        Patch(facecolor="white", edgecolor=house.EDGE, label=f"–  fewer than {MIN_RUNS} runs"),
    ]
    fig.legend(handles=handles, loc="outside lower center", ncols=1 if tall else 3, frameon=False)
    heading(
        fig, f"{name}: hindcast correlation with ERA5 and runs (n) started within {WINDOW} days of {t0:%-d %B}", tall
    )
    return VF.save(fig, path)


# ── run to run ────────────────────────────────────────────────────────────────────────────────────────────────────────
def _list(a: np.ndarray, nd: int = 2) -> list:
    return [round(float(x), nd) if np.isfinite(x) else None for x in a]


def _pct(m: np.ndarray, q: float) -> np.ndarray:
    """The q-th percentile of the members (member, lead) at each lead, NaN where none has a value."""
    out = np.full(m.shape[1], np.nan)
    ok = np.isfinite(m).any(0)
    out[ok] = np.nanpercentile(m[:, ok], q, 0)
    return out


def _absmax(*a: np.ndarray) -> float:
    v = np.abs(np.concatenate([np.ravel(x) for x in a]))
    v = v[np.isfinite(v)]
    return float(v.max()) if v.size else 0.0


def record(site: Path, ref: T.Ref, r: dict, ind: tuple) -> bool:
    """Add a run to its model's record unless the record holds it: per index, at each valid time where the run has an
    ensemble mean, the mean and the members' 10th and 90th percentiles, and for the newest run every member as well
    (null where incomplete, or where CPC does not define the pattern; an index undefined at every lead left out); runs
    more than KEEP_DAYS older than the newest dropped. True when the record changed."""
    t, v, mean = ind
    p = site / RECORD.format(r["key"])
    doc = json.loads(p.read_text()) if p.exists() else {"product": "telecon15", "model": r["key"], "runs": []}
    init = f"{r['init']:%Y-%m-%dT%H}"
    if any(x["init"] == init for x in doc["runs"]):
        return False
    have = np.isfinite(mean).any(1)
    rec = {"init": init, "members": int(v.shape[0]), "valid": [f"{x:%Y-%m-%dT%H}" for x in t[have]]}
    for k, s in enumerate(ref.ids):
        if not np.isfinite(mean[have, k]).any():
            continue
        m = np.where(np.isfinite(mean[None, have, k]), v[:, have, k], np.nan)
        rec[s] = {"mean": _list(mean[have, k]), "p10": _list(_pct(m, 10)), "p90": _list(_pct(m, 90)),
                  "members": [_list(m[:, j]) for j in range(m.shape[1])]}  # fmt: skip
    runs = sorted([*doc["runs"], rec], key=lambda x: x["init"])
    cut = pd.Timestamp(runs[-1]["init"]) - pd.Timedelta(days=KEEP_DAYS)
    doc["runs"] = [x for x in runs if pd.Timestamp(x["init"]) >= cut]
    for x in doc["runs"][:-1]:  # every member of the newest run only: the older ones keep their mean and 10-90 %
        for v in x.values():
            if isinstance(v, dict):
                v.pop("members", None)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(doc, separators=(",", ":"), allow_nan=False))
    log(f"  run record {p.name}: {len(doc['runs'])} runs, {init} added")
    return True


def recorded(site: Path) -> dict:
    """{model: its recorded runs, oldest first}."""
    out = {}
    for key in MODELS:
        p = site / RECORD.format(key)
        if p.exists():
            out[key] = json.loads(p.read_text())["runs"]
    return out


def tint(colour, white: float) -> tuple:
    """The colour mixed with white (0: itself, 1: white)."""
    from matplotlib.colors import to_rgb

    c = np.array(to_rgb(colour))
    return tuple(c + (1.0 - c) * white)


def _arr(x: list) -> np.ndarray:
    return np.array([np.nan if y is None else y for y in x], np.float64)


def evolution(sid: str, runs: list[dict], rec: dict, cal: dict, name: str, path: Path, tall: bool = False):
    """The last SHOW runs' ensemble means against valid date, one panel per model: one shade per run start, the oldest
    lightest, the newest darkest with its members' 10-90 % band; with MASK the newest run's leads without demonstrated
    skill hatched."""
    plt, VF = _plt()
    import house
    from matplotlib.patches import Patch

    have = {r["key"]: [x for x in rec.get(r["key"], []) if sid in x] for r in runs}  # runs recorded with the index
    keys = [k for k, x in have.items() if x]
    if not keys:
        return note(
            name, "No run has been recorded with this index yet: the runs appear here as they arrive.", path, tall
        )
    starts = sorted({x["init"] for k in keys for x in have[k][-SHOW:]})[-SHOW:]  # one shade per start, every panel
    white = {i: 0.85 * (len(starts) - 1 - j) / max(len(starts) - 1, 1) for j, i in enumerate(starts)}  # newest: 0
    nr, nc, ratio = grid(len(keys), tall)
    fig, axes = plt.subplots(nr, nc, figsize=house.size(TALL_W if tall else 15, ratio), sharex=True, sharey=True,
                             constrained_layout=True, squeeze=False)  # fmt: skip
    top, t_lo, t_hi = 2.5, [], []
    for ax, key in zip(axes.ravel(), keys, strict=False):
        r = next(x for x in runs if x["key"] == key)
        shown = [x for x in have[key] if x["init"] in white]
        col = COLORS[key]
        ax.axhspan(-THR, THR, color=NEUTRAL, alpha=0.55, lw=0, zorder=0)
        ax.axhline(0, color=house.EDGE, lw=1.0, zorder=1)
        t = pd.DatetimeIndex(r["init"] + pd.to_timedelta(r["lead_h"].astype(int), unit="h"))
        for a0, a1 in spans(t, np.array([masked(cal[key][sid, int(h)]) for h in r["lead_h"]])):
            ax.axvspan(a0, a1, facecolor="none", edgecolor=house.EDGE, hatch="//", lw=0, zorder=0)
        for j, x in enumerate(shown):
            tv, m = pd.DatetimeIndex(x["valid"]), _arr(x[sid]["mean"])
            new = j == len(shown) - 1
            if new:
                lo, hi = _arr(x[sid]["p10"]), _arr(x[sid]["p90"])
                ax.fill_between(tv, lo, hi, color=col, alpha=0.16, lw=0, zorder=2)
                top = max(top, 1.08 * _absmax(lo, hi))
            ax.plot(tv, m, color=tint(col, white[x["init"]]), lw=3.0 if new else 1.6, zorder=3 + j)
            t_lo.append(tv[0])
            t_hi.append(tv[-1])
        few = len(have[key]) < SHOW
        since = f" · recorded since {pd.Timestamp(have[key][0]['init']):%-d %b %HZ}" if few else ""
        ax.set_title(f"{MODELS[key]} · {len(shown)} run{'s' * (len(shown) != 1)}{since}", color=house.INK)
        ax.grid(True, color=house.GRID, lw=0.8)
    for ax in axes.ravel():
        ax.set_ylim(-top, top)
    for j in range(len(keys), nr * nc):
        axes.flat[j].set_axis_off()
        axes.flat[j - nc].tick_params(labelbottom=True)
    for ax in axes[:, 0]:
        ax.set_ylabel("Seasonal sd")
    date_ticks(axes[0, 0], min(t_lo).normalize(), max(t_hi), 2.4 if tall else nc)
    axes[0, 0].set_xlim(min(t_lo) - pd.Timedelta(hours=12), max(t_hi) + pd.Timedelta(hours=12))
    lines = [
        plt.Line2D(
            [],
            [],
            color=tint(house.INK, white[i]),
            lw=3.0 if i == starts[-1] else 1.6,
            label=f"{pd.Timestamp(i):%-d %b %HZ}",
        )
        for i in starts
    ]
    handles = [
        *lines,
        Patch(color=house.INK2, alpha=0.16, label="newest run's members, 10–90 %"),
        *[Patch(facecolor="white", edgecolor=house.EDGE, hatch="//", label="no demonstrated skill")] * MASK,
    ]
    fig.legend(handles=handles, loc="outside lower center", ncols=2 if tall else min(len(handles), 6), frameon=False)
    heading(fig, f"{name}: each run's ensemble mean by valid date, the oldest run lightest, the newest darkest", tall)
    return VF.save(fig, path)


def note(name: str, text: str, path: Path, tall: bool = False):
    """A figure that only says why there is nothing to draw (never a stale figure under the same name)."""
    plt, VF = _plt()
    import house

    fig = plt.figure(figsize=house.size(*((TALL_W, 0.62) if tall else (15, 0.16))))
    fig.text(
        0.015,
        0.86 if tall else 0.7,
        textwrap.fill(name, 44) if tall else name,
        fontsize=19,
        fontweight="semibold",
        color=house.INK,
        va="center",
    )
    fig.text(
        0.015, 0.36, "\n".join(textwrap.wrap(text, 58 if tall else 130)), fontsize=15, color=house.INK2, va="center"
    )
    return VF.save(fig, path)


def undefined(k: int, ref: T.Ref, runs: list[dict]) -> str:
    """Why an index has no forecast: no run has its field yet, or the months CPC defines its pattern in, none of them
    the forecast's."""
    months = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")
    t0 = min(r["init"] for r in runs) + pd.Timedelta(hours=min(T.LEADS))
    t1 = max(r["init"] for r in runs) + pd.Timedelta(hours=max(T.LEADS))
    ok = ref.defined[k]
    key = SAVED[ref.field[k]][0]
    if ok[pd.date_range(t0, t1, freq="D").month - 1].any() and not any(key in r for r in runs):
        what = {"z500": "500 hPa height", "msl": "sea-level pressure"}[ref.field[k]]
        return (f"None of the newest runs kept its members' {what}, which this index is made from: it starts with the "
                "next runs.")  # fmt: skip
    first = next((i for i in range(12) if ok[i] and not ok[i - 1]), 0)  # the season in order: Dec, Jan, Feb
    have = ", ".join(months[(first + i) % 12] for i in range(12) if ok[(first + i) % 12])
    return (f"CPC defines this pattern only in {have}: none of this forecast's valid days ({t0:%-d %b} to {t1:%-d %b}) "
            "falls in them, so there is no index to draw.")  # fmt: skip


# ── the update ────────────────────────────────────────────────────────────────────────────────────────────────────────
def _r(x, nd=3):
    return None if x is None or not np.isfinite(x) else round(float(x), nd)


def summary(ref: T.Ref, runs, ind, cal, probs, bl, fc, obs, figs) -> dict:
    sample = {}
    for key, model in MODELS.items():
        f = fc[fc["model"] == model] if fc is not None else None
        if f is not None and len(f):
            sample[key] = {"runs": int(f["init"].nunique()), "first": f"{f['init'].min():%Y-%m-%d}",
                           "last": f"{f['init'].max():%Y-%m-%d}"}  # fmt: skip
    out = {
        "made": dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%MZ"),
        "window_days": WINDOW,
        "mask": MASK,
        "gate": {"r_min": SKILL_MIN, "p_max": P_MAX, "fdr_q": FDR_Q, "min_runs": MIN_RUNS, "threshold_sd": THR},
        "era5_last": None if obs is None or obs.empty else f"{obs['valid'].max():%Y-%m-%d}",
        "hindcast": sample,
        "runs": {},
        "figures": figs,
    }
    for r in runs:
        _, v, mean = ind[r["key"]]
        e = {"cycle": r["cycle"], "init": f"{r['init']:%Y-%m-%dT%H}:00Z", "members": int(r["ok"].shape[0]),
             "lead_h": [int(h) for h in r["lead_h"]], "indices": {}}  # fmt: skip
        for k, s in enumerate(ref.ids):
            rows = []
            for j, h in enumerate(r["lead_h"]):
                c, pp = cal[r["key"]][s, int(h)], probs[r["key"]].get((s, int(h)))
                m = v[:, j, k][np.isfinite(v[:, j, k])]
                row = {"mean": _r(mean[j, k], 2)} | ({"p10": _r(np.percentile(m, 10), 2),
                                                     "p90": _r(np.percentile(m, 90), 2)} if m.size else {})  # fmt: skip
                if c:
                    row |= {"n": c["n"], "n_eff": _r(c["n_eff"], 1), "r": _r(c["r"], 2), "p": _r(c["p"], 4),
                            "fdr_ok": c["fdr_ok"], "skilful": c["skilful"]}  # fmt: skip
                if c and pp is not None:
                    row |= {"p_neg": _r(pp[0]), "p_pos": _r(pp[1]), "cal_mean": _r(c["a"] * mean[j, k] + c["b"], 2)}
                rows.append(row)
            e["indices"][s] = rows
        out["runs"][r["key"]] = e
    out["blend"] = {}
    for s, b in bl.items():
        rows = []
        for j, lead in enumerate(T.LEADS):
            row = {}
            if b.get("init") is not None and np.isfinite(b["mean"][j]):
                row = {
                    "mean": _r(b["mean"][j], 2),
                    "p10": _r(b["lo"][j], 2),
                    "p90": _r(b["hi"][j], 2),
                    "p_neg": _r(b["prob"][lead][1]),
                    "p_pos": _r(b["prob"][lead][2]),
                    "calibrated": b["fitted"][lead],
                }
            rows.append(row)
        out["blend"][s] = {"models": b["models"], "init": None if b.get("init") is None else f"{b['init']:%Y-%m-%dT%H}:00Z",
                           "leads": rows}  # fmt: skip
    return out


def cmd_run(a) -> int:
    runs = load(a.fields)
    if not runs:
        log("no teleconnection fields: nothing to draw")
        return 0
    ref = T.Ref(a.ref)
    fc, obs = T.tables(a.table)
    if fc is None or obs is None:
        log("::notice::no hindcast table yet: nothing is calibrated")
    ind = {r["key"]: member_indices(ref, r) for r in runs}
    for r in runs:
        record(a.site, ref, r, ind[r["key"]])
    rec = recorded(a.site)
    cal = {r["key"]: calibrate(fc, obs, MODELS[r["key"]], r["init"]) for r in runs}
    gate(cal)
    bl = blend(ref, runs, rec, cal)
    probs = {}
    for r in runs:
        mean = ind[r["key"]][2]
        probs[r["key"]] = {
            (s, int(h)): (float(cal_cdf(-THR, c, mean[j, k])), float(1.0 - cal_cdf(THR, c, mean[j, k])))
            for k, s in enumerate(ref.ids)
            for j, h in enumerate(r["lead_h"])
            if (c := cal[r["key"]][s, int(h)]) and not masked(c) and np.isfinite(mean[j, k])
        }
    out = a.site / FIG
    out.mkdir(parents=True, exist_ok=True)
    t0 = max(r["init"] for r in runs)
    anl = analysis(ref, obs, t0)
    figs = []
    for k, s in enumerate(ref.ids):
        long = ref.meta["patterns"][s]["name"]
        name = long if s.startswith("nao_") else f"{SHORT[s]} ({long})"  # a flavour's own name says NAO
        if not any(np.isfinite(ind[r["key"]][1][..., k]).any() for r in runs):
            why = undefined(k, ref, runs)
            for v in ("plume", "prob", "runs", "skill"):
                figs.append(note(name, why, out / f"{s}_{v}.webp"))
                note(name, why, out / f"{s}_{v}_tall.webp", tall=True)
            continue
        for tall in (False, True):  # the page shows a phone the one-column files
            end = "_tall.webp" if tall else ".webp"
            made = [
                plume(s, k, runs, ind, cal, obs, anl, bl[s], name, out / f"{s}_plume{end}", tall),
                prob(s, k, runs, ind, probs, cal, bl[s], name, out / f"{s}_prob{end}", tall),
                evolution(s, runs, rec, cal, name, out / f"{s}_runs{end}", tall),
                skill(s, runs, cal, name, t0, out / f"{s}_skill{end}", tall),
            ]
            figs += [] if tall else made
    js = a.site / JSON_OUT
    js.parent.mkdir(parents=True, exist_ok=True)
    js.write_text(json.dumps(summary(ref, runs, ind, cal, probs, bl, fc, obs, figs), separators=(",", ":")) + "\n")
    passing = {
        f"{key} {s}": [lead // 24 for lead in T.LEADS if skilful(cal[key][s, lead])]
        for key in (r["key"] for r in runs)
        for s in ref.ids
    }
    log(f"teleconnections: {', '.join(r['key'] + ' ' + r['cycle'] for r in runs)}; skilful leads (days) {passing}")
    return 0


def cmd_skill(a) -> int:
    """What the gate passes on a date from the hindcast table alone, every model: the
    skilful leads (days) per index, and the samples. Printed for the hindcast pass's log (telecon15.yml)."""
    fc, obs = T.tables(a.table)
    t0 = pd.Timestamp(a.date) if a.date else pd.Timestamp.now(tz="UTC").tz_localize(None).normalize()
    cal = {k: calibrate(fc, obs, m, t0) for k, m in MODELS.items()}
    gate(cal)
    plain = {k: raw(fc, obs, m, t0) for k, m in MODELS.items()}
    print(f"hindcast skill for starts within {WINDOW} days of {t0:%-d %B}: at each lead day 1-15 the correlation of "
          "the ensemble-mean index with ERA5's and the number of starts (r/n), then * "
          f"skilful, x tested and not, - fewer than {MIN_RUNS} starts")  # fmt: skip
    for key, per in cal.items():
        print(MODELS[key])
        for sid in T.IDS:
            cells = []
            for lead in T.LEADS:
                c = per[sid, lead]
                r, n = (c["r"], c["n"]) if c else plain.get(key, {}).get((sid, lead), (np.nan, 0))
                cells.append(f"{r:+.2f}/{n:<3d}{'*' if skilful(c) else 'x' if c else '-'}")
            print(f"  {SHORT[sid]:6s} {' '.join(cells)}")
    return 0


def cmd_qc(a) -> int:
    """A few runs' database files checked against ERA5, for IFS-ENS, AIFS-ENS and GEFS on the same starts: the leads
    and members each file holds, the valid time each lead is read at, the members' mean on the patterns' grid against
    the database's ensemble mean, the NH anomaly correlation of the ensemble mean with ERA5 (z500_acc.scores, as the
    verification page scores it) and the index of the forecast against ERA5's. --list prints the files, for the
    newest QC_RUNS starts all three hold with ERA5 on days 1, 5 and 10."""
    sys.path.insert(0, str(HERE.parents[0] / "verify"))
    import z500_acc as Z

    keys = ("ifs", "aifs", "gefs")
    days = (1, 5, 10)
    if a.list:
        have = set(a.have.read_text().split())
        inits = sorted({n.split("_")[1][:10] for n in have if n.startswith("ens-z500m-ifs_")}, reverse=True)
        picked = []
        for init in inits:
            t0 = pd.to_datetime(init, format="%Y%m%d%H")
            want = [Z.file_of(MODELS[k], init, members) for k in keys for members in (False, True)]
            want += [Z.truth_file(t0 + pd.Timedelta(days=d)) for d in days]
            if all(n in have for n in want):
                picked += want + [n for n in (f"acc_{init}.parquet",) if n in have]
            if len(picked) and len({x.split("_")[1][:10] for x in picked if x.startswith("ens-")}) >= QC_RUNS:
                break
        print(" ".join(dict.fromkeys(picked)))
        return 0
    from latlon import G15

    ref = T.Ref(a.ref)
    normal = np.load(a.clim)["z500"]
    for f in sorted(a.derived.glob("ens-z500m-ifs_*.npz")):
        init = f.stem.split("_")[1]
        t0 = pd.to_datetime(init, format="%Y%m%d%H")
        acc = pd.read_parquet(p) if (p := a.derived / f"acc_{init}.parquet").exists() else None
        print(f"start {t0:%Y-%m-%d %HZ}")
        for k in keys:
            m, e = (
                np.load(a.derived / Z.file_of(MODELS[k], init, True)),
                np.load(a.derived / Z.file_of(MODELS[k], init)),
            )
            z = m["z"].astype(np.float64)
            print(f"  {MODELS[k]:8s} members file: leads {m['lead_h'][0]}..{m['lead_h'][-1]} h ({len(m['lead_h'])}, as "
                  f"LEADS: {list(m['lead_h']) == list(T.LEADS)}), {z.shape[1]} members {m['member'].min()}-"
                  f"{m['member'].max()}, NaN {int(np.isnan(z).sum())}, {z.min():.0f}-{z.max():.0f} m; mean file: leads as "
                  f"members' {list(e['lead_h']) == list(m['lead_h'])}, n_members {int(e['n_members'])}")  # fmt: skip
            for d in days:
                j = list(m["lead_h"]).index(24 * d)
                valid = t0 + pd.Timedelta(hours=int(m["lead_h"][j]))
                era = np.load(a.derived / Z.truth_file(valid))["z"]
                sc = Z.scores(e["z"][j], era, normal[slot366(pd.DatetimeIndex([valid]))[0]])["NH"]
                mean25 = z[j].mean(0)
                diff = mean25 - remap(e["z"][j], G15.lat, G15.lon, G25N)
                t = pd.DatetimeIndex([valid, valid])
                fi, oi = ref.index({"z500": ref.anomaly(np.stack([mean25, remap(era, G15.lat, G15.lon, G25N)]), t)}, t)
                db = ""
                if acc is not None:
                    row = acc[(acc["model"] == MODELS[k]) & (acc["lead_h"] == 24 * d) & (acc["region"] == "NH")]
                    db = f", database {float(row['acc'].iloc[0]):.3f}" if len(row) else ""
                idx = " ".join(
                    f"{SHORT[s]} {fi[i]:+.2f}/{oi[i]:+.2f}" for i, s in enumerate(ref.ids) if s in ("nao", "pna", "epo")
                )
                print(f"    day {d:2d} valid {valid:%Y-%m-%d %HZ}: NH ACC {sc['acc']:.3f}{db}; members' mean less the "
                      f"mean file {np.abs(diff).mean():.1f} m; index fc/ERA5 {idx}")  # fmt: skip
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--fields", type=Path, nargs="+", required=True, help="the models' telecon/<model>.npz (Capture)")
    r.add_argument("--ref", type=Path, required=True, help=f"{T.REF_NAME} (release {T.REF_TAG})")
    r.add_argument("--table", type=Path, help="the hindcast table's directory (telecon15.py hindcast)")
    r.add_argument("--site", type=Path, default=HERE.parents[1])
    k = sub.add_parser("skill", help="print what the gate passes on a date from the hindcast table alone")
    k.add_argument("--table", type=Path, required=True)
    k.add_argument("--date", help="YYYY-MM-DD (default today)")
    q = sub.add_parser("qc", help="check a few runs' database files against ERA5")
    q.add_argument("--list", action="store_true", help="print the files to download (--have)")
    q.add_argument("--have", type=Path, help="names of the files the database holds")
    q.add_argument("--derived", type=Path, help="the files, downloaded")
    q.add_argument("--clim", type=Path, help="clim_z500_1p5.npz (release verify-clim-z500-v1)")
    q.add_argument("--ref", type=Path, help=f"{T.REF_NAME}")
    a = ap.parse_args()
    return {"run": cmd_run, "skill": cmd_skill, "qc": cmd_qc}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
