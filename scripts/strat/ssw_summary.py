#!/usr/bin/env python3
"""Sudden-warming outlook, days 1-15 and weeks 3-5: one summary of every ensemble on the stratosphere page, for ssw.html.

    python ssw_summary.py      # reads the published JSON and the committed references -> assets/sst/data/ssw_summary.json

It downloads nothing: every number comes from what the other stratosphere products publish (assets/sst/data) or from
the committed references (reference/). Five questions, each answered per model and then across the ensembles, the
checklist, the coupling clock and the warming under way:

  SSW      the share of members with u(60N, 10 hPa) easterly on some day 1-15 (each ensemble's newest recorded run,
           run_record.py vortex_<model>.json from nh_vortex.py, and the kept runs before it), raw
           member counts, not calibrated; the share easterly with the 10 hPa temperature rising from 60N to the pole on
           the same day as well (the full WMO definition, McInturff 1978; null for a run recorded without the
           temperature); and how often a MERRA-2 sudden warming began in the same 15 calendar days.
           Charlton and Polvani (2007) count November-March onsets only.
  STRENGTH every member's mean u(60N, 10 hPa) over days 11-15 of the same runs against that calendar window's mean in
           each MERRA-2 winter since 1980 (reference/m2_strat_daily.nc; no trend removed, the wind's is under
           0.3 m/s a decade): the members' mean less the normal (the MERRA-2 median), the share above the normal with
           a two-sided sign test, and the shares past MERRA-2's 90th and 10th percentiles. Stronger or weaker than
           normal when most ensembles' tests pass the same way.
  WAVES    the wave-1 and wave-2 shares of the ensemble-mean 100 hPa [v'T'] (45-75N) over days 1-15 and the peak of
           the total against its ERA5 day-of-year sd. A description of the forcing, not a split or displacement
           forecast: in ERA5 the wave-2 share over the 10 days before an onset does not separate MERRA-2's splits from
           its displacements (SPLIT_TEST).
  DESCENT  the CMIP6 coupling test's rule (cmip6_coupling.py wk100_td / wk100_bu) on the polar-cap height of the
           dripping paint (forecast_drip.py, ensemble mean, sd of the day-of-year normal): the first day the 100 hPa
           cap reaches +1 sd, in the analysis tail or the forecast, is top-down when 10 hPa was at +1 sd 3-20 days
           before, bottom-up when not. The headline is the kind most ensembles show; a tie goes to no weakening,
           then to bottom-up. The weakening is under way (now) while most ensembles' forecast cap is still at +1 sd
           at 100 hPa on some day 1-15; a crossing before that is the last weakening, not this one.
  REFLECT  a reflecting configuration is u(60N) weaker at 1 hPa than at 10 hPa (Perlwitz and Harnik 2003; GEFS, the
           one ensemble here with winds to 1 hPa, refractive_gefs.json) with waves coming back down: the zonal-mean
           100 hPa flux below zero, or the Canadian box of the regional reflection index (Messori et al. 2022) below
           -1 sd. Upward flux at least 1 sd above normal into a vortex without that configuration is absorption.
  SURFACE  the members with the 100 hPa cap at +1 sd or more on day 15 (forecast_drip), and the SSW imprint outlook
           (ssw_imprint.py): the chance the surface pattern that follows sudden warmings is positive over the 30 days
           after day 15, against its 50 % base rate, with the skill of the regime it is in (|cap| >= 1 sd or not).
  WATCH    the descent watch (descent_watch.py) over days 11-15 of each ensemble's newest run: the mean share of members
           whose polar-cap anomaly runs unbroken from 100 hPa down to 500 hPa, the share MERRA-2 shows on those dates,
           on how many of the days the run holds more than that (descent_watch's test), and the member-to-member links
           with the days 6-10 cap at 100 hPa that passed (dwatch.json). November-April, and only for the ensembles whose
           drift is measured through the column.
  CLOCK    the coupling clock (reference/coupling_clock.json, build_coupling_clock.py): each ensemble's onset, the first
           day its ensemble-mean u(60N, 10 hPa) turns easterly (its recorded runs' first days, then its newest run),
           its mean u(60N, 100 hPa) over days 0-10 after it on the MERRA-2 scale (reference/u100_std.json), the third
           of the past warmings that puts it in and when a lasting surface signal began after those, and its own
           1000 hPa cap over days 6-15 (its dripping paint).
  EVENT    a sudden warming under way: the first day the mean of the ensembles' analysed u(60N, 10 hPa) (their recorded
           runs' first days; a day counts with EVENT_MIN of them) turned easterly, for as long as that day is in the
           analyses the clock searches. With it the analysed wind now and at its lowest, the day from which the mean
           of the analyses and then of the newest runs stays westerly, when a lasting surface signal began after the
           past warmings of the third most ensembles' clocks put this one in, and each ensemble's daily wind.
  CHECKLIST what the MERRA-2 sudden warmings had over the 15 days before their onset that quiet winter windows mostly
           did not (reference/ssw_checklist.json, build_ssw_checklist.py: the ingredients, thresholds and tests), each
           ensemble over the same days before its own reversal (the clock's onset) or over its days 1-15 when it has
           none: its 500 hPa wave-1 size and the wave-1 tilt from 500 to 100 hPa (its newest wave compass run,
           wave_compass_<model>.json), the 100 hPa flux (the analyses, then its forecast) and the largest fall of
           its 10 hPa wind within 10 days (its recorded runs). Every ingredient is scored MEMBER BY MEMBER and the
           summary gives the share of members that have it (met: most of them) with the median member's value: the
           levels come from single winters, and an ensemble mean is smoother than any of them. A window the run
           covers only partly is read against the past warmings over the same number of days.
           THE INDEX: the five median-member values, each in standard deviations of the record's quiet windows of
           the month, averaged (index_of); only for a run covering the whole window.
  WEEKS 3-5 GEPS and GEFS, the two ensembles that run to day 35, over days 15-35: per week the members whose drift-
           corrected u(60N, 10 hPa) first turns easterly then (ssw35_<model>.json, written with their vortex figures,
           scripts/lib/vortex_members.py), and the members with a heat-flux week, the 100 hPa [v'T'] (45-75N) averaged
           over the week at the checklist's flux threshold or more against the ERA5 day-of-year normal, the rule the
           checklist tests on 7-day windows before the past warmings (shown only while that test passes). Member
           counts, with how often a MERRA-2 sudden warming began in the same calendar days; for GEFS also the chance of
           a heat-flux week from its share of members, by the GEFSv12 reforecast's logistic fit, in the weeks where
           that calibrated chance has significant skill there (EXT_SKILL, ssw35_skill.py). Reversals stay counts.
           Large pulses: the members whose weekly flux reaches the skill file's large-pulse level (about the top tenth
           of November-March weeks), shown while its ERA5 test before past warmings passes; GEFS's calibrated chance
           where that has skill. The vortex: every member's weekly mean 10 hPa wind anomaly (the figures' corrected
           members less the normal), the members' sign test, a lean only for GEFS in weeks whose reforecast weekly mean
           has significant skill, and the members in a weak-vortex week (the lowest third for the time of year).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from quantmet.degdays import doy366

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "lib"))
import build_ssw_checklist as CK
import vortex_members as VM
import heatflux100 as HF

sys.path.insert(0, str(HERE.parent / "mjo" / "src"))
from doycal import noleap_doy
import reflection_index as RX
import run_record as RR
from build_drip_ref import Ref

DATA = REPO / "assets" / "sst" / "data"
REF = HERE / "reference"
M2 = REF / "m2_strat_daily.nc"  # MERRA-2 daily u(60N, 10 hPa) since 1980 (build_m2_reference.py)
OUT = DATA / "ssw_summary.json"
INDEX_RUNS = 120  # runs of each ensemble's precursor index kept in the summary
NAMES = {
    "aifs": "AIFS-ENS",
    "aifsc": "AIFS-ENS control",
    "aifs1": "AIFS single",
    "ifs": "IFS-ENS",
    "hres": "IFS control",
    "gefs": "GEFS",
    "geps": "GEPS",
}
ENSEMBLES = ("aifs", "ifs", "gefs", "geps")
HEATFLUX = {"aifs": "heatflux100.json", "ifs": "ifs_heatflux100.json", "gefs": "gefs_heatflux100.json",
            "geps": "geps_heatflux100.json"}  # fmt: skip
WINDOW = 15
STRENGTH_DAYS = (11, 15)  # the forecast days the vortex strength is averaged over
ONE_SD = 1.0
LAG = (3, 20)  # days before the 100 hPa crossing that a 10 hPa crossing makes the event top-down (cmip6_coupling.py)
DESCENT_KINDS = ("none", "bottom-up", "top-down")  # the headline is the commonest; a tie goes to the earlier one
WAVE_SHARE = 0.6  # a wavenumber carrying this share of the wave-1 + wave-2 flux names the forcing
ACTIVE_Z = 1.0  # upward flux this many sd above normal on some day is an active wave event
CLOCK_LOOKBACK = 30  # days of analyses before the newest run searched for the onset
CLOCK_MIN_DAYS = 6  # days of the clock's wind window a placement needs
WATCH_DEPTH = 500  # hPa: the level the descent watch's headline column must reach
WATCH_DAYS = (11, 15)
WATCH_AGE = 2  # days behind the newest run at which a recorded descent watch is no longer shown
WEST_GAP = 20  # westerly days after which a reversal is a new event (Charlton and Polvani 2007)
EVENT_MIN = 2  # ensembles a day needs for the mean wind the warming under way is dated from
EXTENDED = ("geps", "gefs")  # the ensembles that run to day 35
EXT_FIRST = 15  # weeks 3-5 = forecast days 15-35
EXT_WEEK = 7  # the checklist window length a heat-flux week is tested on
EXT_AGE = 8  # days after its start a day-35 run is no longer shown (GEPS runs Mondays and Thursdays)
EXT_SKILL = HERE / "reference" / "ssw35_skill.json"  # the weeks 3-5 counts scored in the GEFSv12 reforecast
EXT_CHANCE = ("gefs",)  # the ensembles whose heat-flux share has a reforecast calibration (the share alone elsewhere)
# ERA5 100 hPa wave-2 share of the wave-1 + wave-2 flux over days -10..-1 before the MERRA-2 sudden warmings since
# 1990, splits against displacements (one-sided Mann-Whitney): why WAVES does not forecast the vortex's geometry
SPLIT_TEST = {
    "splits": 6,
    "displacements": 17,
    "split_median": 0.29,
    "displacement_median": 0.23,
    "auc": 0.55,
    "p": 0.38,
}


def _read(name: str):
    try:
        return json.loads((DATA / name).read_text())
    except (OSError, ValueError):
        return None


def _r(x, n=2):
    return None if x is None or not np.isfinite(x) else round(float(x), n)


def ssw_part() -> dict:
    """{model: {init, members, share, wmo, u10_min_mean, u10_min_p10, runs}} from each ensemble's newest recorded run
    (run_record.py: vortex_<model>.json), with every kept run's chances by start (runs: [[start, chance, WMO chance]])."""
    out = {}
    for m in ENSEMBLES:
        rs = RR.runs("vortex", m)
        if not rs:
            continue
        d, u = rs[-1], rs[-1]["u10"]
        out[m] = {
            "init": d["init"].replace("T", " ") + "Z",
            "members": int(d["members"]),
            "share": _r(d["ssw"]),
            "wmo": _r(d.get("wmo")),
            "u10_min_mean": _r(min(x for x in u["mean"][1:] if x is not None), 1),
            "u10_min_p10": _r(min(x for x in u["p10"][1:] if x is not None), 1),
            "runs": [[r["init"], _r(r.get("ssw")), _r(r.get("wmo"))] for r in rs],
        }
    return out


def strength_part() -> dict:
    """How strong the vortex is over days 11-15 of each ensemble's newest recorded run, against MERRA-2 (see STRENGTH):
    {models: {model: {init, members, days, mean, normal, anom, above, p, top10, bottom10, winters}}, verdict}."""
    from scipy import stats

    a, b = STRENGTH_DAYS
    with xr.open_dataset(M2) as f:
        m2 = pd.Series(f["u10"].values.astype(float), pd.DatetimeIndex(f["time"].values))
    out = {}
    for m in ENSEMBLES:
        rs = RR.runs("vortex", m)
        if not rs or len(rs[-1].get("u10_members", [[]])[0]) <= b:
            continue
        d = rs[-1]
        x = np.nanmean(np.array(d["u10_members"], float)[:, a : b + 1], 1)
        x = x[np.isfinite(x)]
        days = pd.DatetimeIndex([t[:10] for t in d["valid"][a : b + 1]])
        past = []
        for y in range(m2.index[0].year, days[0].year):  # the same calendar days in every earlier winter
            back = pd.DateOffset(years=days[0].year - y)
            v = m2.reindex([t - back for t in days])
            if v.notna().all():
                past.append(float(v.mean()))
        if not len(x) or not past:
            continue
        normal = float(np.median(past))
        lo, hi = int((x < normal).sum()), int((x > normal).sum())
        out[m] = {
            "init": d["init"].replace("T", " ") + "Z",
            "members": len(x),
            "days": [f"{days[0]:%Y-%m-%d}", f"{days[-1]:%Y-%m-%d}"],
            "mean": _r(float(x.mean()), 1),
            "normal": _r(normal, 1),
            "anom": _r(float(x.mean()) - normal, 1),
            "above": _r(hi / len(x)),
            "p": float(f"{stats.binomtest(hi, lo + hi, 0.5).pvalue:.3g}") if lo + hi else 1.0,
            "top10": _r(float((x >= np.percentile(past, 90)).mean())),
            "bottom10": _r(float((x <= np.percentile(past, 10)).mean())),
            "winters": len(past),
        }
    passed = [v["anom"] for v in out.values() if v["p"] < CK.ALPHA]
    up, down = sum(x > 0 for x in passed), sum(x < 0 for x in passed)
    verdict = "stronger" if up > len(out) / 2 else "weaker" if down > len(out) / 2 else "normal"
    anoms = [v["anom"] for v in out.values()]
    return {"models": out, "verdict": verdict, "anom_mean": _r(np.mean(anoms), 1) if anoms else None}


def base_rate(init: pd.Timestamp, first: int = 1, last: int = WINDOW) -> dict:
    """The share of MERRA-2 winters with a sudden warming beginning on calendar days first..last after `init`."""
    ev = json.loads((REF / "strat_history_events.json").read_text())
    hits = 0
    for w in ev["winters"]:
        y = w["y"] if init.month >= 7 else w["y"] + 1  # the winter's July-June year holding init's calendar day
        day = min(init.day, 28) if (init.month, init.day) == (2, 29) and y % 4 else init.day
        d0 = pd.Timestamp(year=y, month=init.month, day=day)
        on = pd.DatetimeIndex(w["ssw"])
        hits += bool(((on >= d0 + pd.Timedelta(days=first)) & (on <= d0 + pd.Timedelta(days=last))).any())
    n = len(ev["winters"])
    return {"winters": n, "with_onset": hits, "share": _r(hits / n, 3), "period": ev["period"]}


def extended_part(clim, now: pd.Timestamp) -> dict:
    """Weeks 3-5 of GEPS and GEFS: first reversals, the 10 hPa wind and the 100 hPa heat flux per week, member by member
    (see WEEKS 3-5)."""
    weeks = [w for w in VM.WEEKS if w[0] >= EXT_FIRST]
    fl = json.loads(CK.OUT.read_text())["items"]["flux"]
    test = fl["by_days"].get(str(EXT_WEEK))
    rule = {"threshold": fl["threshold"], "days": EXT_WEEK, **(test or {}),
            "passes": bool(test and test["p"] < CK.ALPHA)}  # fmt: skip
    try:
        sk = json.loads(EXT_SKILL.read_text())
    except (OSError, ValueError):
        sk = {}
    hs, vs = sk.get("heat_flux", {}), sk.get("vortex", {})
    pulse = {"threshold": hs.get("large_sd"), **hs.get("pulse", {})}
    pulse["passes"] = bool(pulse.get("passes"))
    out = {}
    for m in EXTENDED:
        try:
            rv = json.loads((REPO / "assets" / m / f"ssw35_{m}.json").read_text())
        except (OSError, ValueError):
            continue
        init = pd.Timestamp(rv["init"].rstrip("Z"))
        if now - init > pd.Timedelta(days=EXT_AGE):
            continue
        by = {w["days"][0]: w for w in rv["weeks"]}  # a model's last week can end a day short (GEFS: day 34)
        n = rv["members"]
        row = {
            "init": f"{init:%Y-%m-%d %HZ}",
            "members": n,
            "first": [by[a]["first"] if a in by else None for a, _ in weeks],
            "ends": [by[a]["days"][1] if a in by else None for a, _ in weeks],
            "base_rate": base_rate(init, EXT_FIRST, weeks[-1][1]),
            "window": [
                f"{init + pd.Timedelta(days=EXT_FIRST):%Y-%m-%d}",
                f"{init + pd.Timedelta(days=weeks[-1][1]):%Y-%m-%d}",
            ],
        }
        if all(a in by and "anom" in by[a] for a, _ in weeks):
            row.update(vortex_weeks(by, weeks, init, n, vs, m in EXT_CHANCE))
        hf = _read_asset(m, f"data/{m}_heatflux100.json")
        if hf:
            v = pd.DatetimeIndex([x[:10] for x in hf["valid"]])
            mem = np.array(hf["hemispheres"]["nh"]["tot"]["members"], float)  # member x day 1..35
            z = (mem - HF.clim_at(clim, "nh", "tot", "mean", v)) / HF.clim_at(clim, "nh", "tot", "sd", v)
            wz = [np.nanmean(z[:, a - 1 : b], 1) if z.shape[1] >= b else None for a, b in weeks]
            h0, k = pd.Timestamp(hf["init"]), int(mem.shape[0])
            row["heat_init"], row["heat_members"] = f"{h0:%Y-%m-%d %HZ}", k
            row["flux_z"] = [None if x is None else [_r(float(y)) for y in x] for x in wz]
            if rule["passes"]:
                row["heat"] = [None if x is None else int((x >= rule["threshold"]).sum()) for x in wz]
                if m in EXT_CHANCE:
                    row["heat_chance"], row["heat_normal"] = calibrated(hs, "raw", row["heat"], k, weeks)
            if pulse["passes"]:
                row["large"] = [None if x is None else int((x >= pulse["threshold"]).sum()) for x in wz]
                if m in EXT_CHANCE:
                    row["large_chance"], row["large_normal"] = calibrated(hs, "large", row["large"], k, weeks)
        out[m] = row
    return {"weeks": [list(w) for w in weeks], "models": out, "flux_rule": rule, "pulse": pulse,
            "weak_quantile": vs.get("weak_quantile")}  # fmt: skip


def vortex_weeks(by: dict, weeks: list, init: pd.Timestamp, n: int, vs: dict, tested: bool) -> dict:
    """The week's mean 10 hPa wind anomaly of every member, their mean with a sign test (a lean where the members agree
    and, for a reforecast-tested model, the reforecast's weekly mean has significant skill), and the members with a
    weak-vortex week (the reforecast's MERRA-2 threshold for the week's middle day), with the calibrated chance of one
    where that has skill."""
    from scipy import stats

    thr = vs.get("threshold")
    out = {"tested": tested, "anom": [], "anom_mean": [], "anom_p": [], "lean": [], "weak": [], "weak_thr": []}
    for a, _b in weeks:
        x = np.array(by[a]["anom"], float)
        lo, hi = int((x < 0).sum()), int((x > 0).sum())
        p = float(stats.binomtest(lo, lo + hi, 0.5).pvalue) if lo + hi else 1.0
        w = _skill_week(vs, a)
        lean = 0
        if tested and w and w.get("passes") and p < CK.ALPHA:
            lean = -1 if lo > hi else 1
        out["anom"].append([_r(float(y), 1) for y in x])
        out["anom_mean"].append(_r(float(x.mean()), 1))
        out["anom_p"].append(float(f"{p:.3g}"))
        out["lean"].append(lean)
        if thr:
            mid = init + pd.Timedelta(days=(a + by[a]["days"][1]) / 2)
            t = float(thr[int(np.floor(noleap_doy(np.array([mid.to_datetime64()]))[0])) - 1])
            out["weak_thr"].append(_r(t, 1))
            out["weak"].append(int((x <= t).sum()))
    if not thr:
        del out["weak"], out["weak_thr"]
    elif tested:
        out["weak_chance"], out["weak_normal"] = calibrated(vs, "weak", out["weak"], n, weeks)
    return out


def _skill_week(part: dict, a: int):
    return next((v for k, v in part.get("weeks", {}).items() if k.startswith(f"{a}-")), None)


def calibrated(part: dict, key: str, counts: list, members: int, weeks: list) -> tuple[list, float | None]:
    """The chance of an event from the share of members with it, by the reforecast's logistic fit (`key` of the skill
    file's week), for the weeks whose calibrated chance has significant skill (None elsewhere); and the reforecast's
    rate of the event."""
    out, rate = [], None
    for (a, _b), n in zip(weeks, counts):
        w = _skill_week(part, a)
        r = w and w.get(key)
        flag = r and (r.get("chance") if key == "large" else w.get("chance"))  # the week's flag for raw and weak
        fit = flag and r["recalibrated"].get("fit")
        if not fit or n is None:
            out.append(None)
            continue
        out.append(_r(1 / (1 + np.exp(-(fit[0] + fit[1] * n / members)))))
        rate = _r(r["events"] / r["starts"])
    return out, rate


def _read_asset(model: str, name: str):
    try:
        return json.loads((REPO / "assets" / model / name).read_text())
    except (OSError, ValueError):
        return None


def waves_part(hf: dict, clim) -> dict:
    """Per model: wave shares, the peak standardised total flux, the regional boxes."""
    out = {}
    reg = RX.model_series(clim)
    for m, f in HEATFLUX.items():
        d = _read(f)
        if not d:
            continue
        nh = d["hemispheres"]["nh"]
        k1, k2 = (np.clip(np.array(nh[k]["mean"][1:], float), 0, None).sum() for k in ("k1", "k2"))
        v = pd.DatetimeIndex([x[:10] for x in d["valid"]])[1:]
        tot = np.array(nh["tot"]["mean"][1:], float)
        # every model on one scale: the ensemble-mean total against the ERA5 day-of-year normal
        z = (tot - HF.clim_at(clim, "nh", "tot", "mean", v)) / HF.clim_at(clim, "nh", "tot", "sd", v)
        r = reg.get(m)
        out[m] = {
            "init": pd.Timestamp(d["init"]).strftime("%Y-%m-%d %HZ"),
            "members": d["members"],
            "wave2_share": _r(k2 / (k1 + k2)) if k1 + k2 > 0 else None,
            "z_peak": _r(np.nanmax(z), 1),
            "z_peak_day": int(np.nanargmax(z)) + 1,
            "flux_min": _r(np.nanmin(tot), 1),
            "ri_event_share": _r(nh.get("regional", {}).get("event_share")),
            "z_can_min": _r(np.nanmin(r["z_can"][1:]), 1) if r else None,
            "z_sib_max": _r(np.nanmax(r["z_sib"][1:]), 1) if r else None,
        }
    hf.update(out)
    return out


def drip_series(d: dict, level: float) -> pd.Series:
    """One level of a dripping paint (forecast_drip.py) as a daily series in sd: the analyses, then the forecast's
    ensemble mean."""
    i = d["levels"].index(level)
    init = pd.Timestamp(d["init"].replace("Z", ""))
    fc_t = pd.DatetimeIndex([init + pd.Timedelta(hours=h) for h in d["lead_h"]]).normalize()
    s = pd.concat([
        pd.Series(np.array(d["tail_sd"], float)[:, i], pd.DatetimeIndex(d["tail_days"])),
        pd.Series(np.array(d["forecast_mean_sd"], float)[:, i], fc_t),
    ])  # fmt: skip
    return s[~s.index.duplicated(keep="last")]


def descent_part() -> dict:
    """Per model (ensemble-mean dripping paint): the first +1 sd crossing at 100 hPa and whether 10 hPa led it, and
    whether the 100 hPa cap is still at +1 sd on some forecast day (now: the weakening is under way, not past)."""
    out = {}
    for m in NAMES:
        d = _read(f"{m}_drip.json")
        if not d:
            continue
        s100, s10 = drip_series(d, 100.0), drip_series(d, 10.0)
        up = s100[(s100 >= ONE_SD) & (s100.shift(1) < ONE_SD)]
        fc100 = np.array(d["forecast_mean_sd"], float)[:, d["levels"].index(100.0)]
        row = {
            "init": d["init"],
            "members": d["members"],
            "now": bool((fc100 >= ONE_SD).any()),
            "cap100_day15": _r(s100.iloc[-1], 1),
            "cap10_day15": _r(s10.iloc[-1], 1),
            "frac100_day15": _r(d["frac100_ge1"][-1]) if d.get("frac100_ge1") else None,
            "cross100": None,
            "cross10": None,
            "kind": "none",
        }
        if len(up):
            t = up.index[-1]
            led = s10[(s10.index >= t - pd.Timedelta(days=LAG[1])) & (s10.index <= t - pd.Timedelta(days=LAG[0]))]
            row["cross100"] = f"{t:%Y-%m-%d}"
            row["kind"] = "top-down" if (led >= ONE_SD).any() else "bottom-up"
        at10 = s10[(s10 >= ONE_SD) & (s10.shift(1) < ONE_SD)]
        if len(at10):
            row["cross10"] = f"{at10.index[-1]:%Y-%m-%d}"
        out[m] = row
    return out


def reflect_part(waves: dict) -> dict:
    sh = _read("refractive_gefs.json") or {}
    days = sh.get("u60_1_minus_10_hpa") or {}
    us = _read("upperstrat.json") or {}
    try:
        u = us["models"]["gefs"]["hemis"]["nh"]["u60"]
        last = sorted(u["1"], key=lambda k: int(k[1:]))[-1]
        normal = u["1"][last]["clim_mean"] - u["10"][last]["clim_mean"]
    except (KeyError, IndexError, TypeError):
        normal = None
    shear_min = min(days.values()) if days else None
    zm_down = [m for m, w in waves.items() if w["flux_min"] is not None and w["flux_min"] < 0]
    can_down = [m for m, w in waves.items() if w["z_can_min"] is not None and w["z_can_min"] <= -ONE_SD]
    active = [m for m, w in waves.items() if w["z_peak"] is not None and w["z_peak"] >= ACTIVE_Z]
    ri = [w["ri_event_share"] for w in waves.values() if w["ri_event_share"] is not None]
    if shear_min is not None and shear_min < 0 and (zm_down or can_down):
        verdict = "reflecting"
    elif active:
        verdict = "absorbing"
    else:
        verdict = "quiet"
    return {
        "verdict": verdict,
        "shear_init": sh.get("init"),
        "shear_min": _r(shear_min, 1),
        "shear_max": _r(max(days.values()), 1) if days else None,
        "shear_normal": _r(normal, 1),
        "zonal_mean_downward": zm_down,
        "canada_downward": can_down,
        "active": active,
        "ri_event_share_mean": _r(np.mean(ri)) if ri else None,
    }


def surface_part(descent: dict) -> dict:
    imp = (_read("ssw_imprint.json") or {}).get("models", {})
    with xr.open_dataset(REF / "ssw_imprint.nc") as f:
        skill = json.loads(f.attrs["outlook_skill"])
        tests = json.loads(f.attrs["imprint_tests"])
    out = {"models": {}, "skill": skill, "era5_after_ssw": tests}
    for m, d in imp.items():
        o = d.get("outlook")
        if not o:
            continue
        out["models"][m] = {
            "init": d["init"],
            "p_positive": _r(o["p_positive"]),
            "base_rate": _r(o["base_rate"]),
            "window": o["window"],
            "cap100_day15": _r(o["z100_day15"], 1),
            "frac100_day15": descent.get(m, {}).get("frac100_day15"),
        }
    ps = [v["p_positive"] for v in out["models"].values()]
    caps = [v["cap100_day15"] for v in out["models"].values()]
    out["p_positive_mean"] = _r(np.mean(ps)) if ps else None
    out["cap100_day15_mean"] = _r(np.mean(caps), 1) if caps else None
    out["regime"] = "cap_1sd" if caps and abs(np.mean(caps)) >= ONE_SD else "all_days"
    return out


def watch_part(newest: pd.Timestamp) -> dict:
    """The descent watch over days 11-15 (module docstring, WATCH): per ensemble with a recorded reach, and the links
    of the combined figure that passed its test. Runs within WATCH_AGE days of the newest run of any ensemble only."""
    fresh = newest - pd.Timedelta(days=WATCH_AGE)
    out = {"depth": WATCH_DEPTH, "days": list(WATCH_DAYS), "models": {}, "link": {}}
    key = f"r{WATCH_DEPTH}"
    for m in ENSEMBLES:
        rs = RR.runs("reach", m)
        if not rs or key not in rs[-1] or pd.Timestamp(rs[-1]["init"]) < fresh:
            continue
        r = rs[-1]
        lead = (pd.DatetimeIndex(r["valid"]) - pd.Timestamp(r["init"])).days
        late = (lead >= WATCH_DAYS[0]) & (lead <= WATCH_DAYS[1])
        share = np.array(r[key]["mean"], dtype=float)[late]
        if not late.any() or not np.isfinite(share).all():
            continue
        out["models"][m] = {
            "init": r["init"].replace("T", " ") + "Z",
            "share": _r(share.mean() / 100),
            "usual": _r(np.array(r["base"][key], dtype=float)[late].mean() / 100),
            "days_more": int(np.array(r["more"][key])[late].sum()),
            "days": int(late.sum()),
            "any_day": _r(r.get("late")),
        }
    link = _read("dwatch.json") or {}
    runs = {m: i for m, i in link.get("runs", {}).items() if pd.Timestamp(i) >= fresh}
    for y, tests in link.get("link", {}).items():
        passed = {
            m: {"r": t["r"], "ci": t["ci"], "n": t["n"]}
            for m, t in tests.items()
            if t["pass"] and (m in runs or (m == "all" and runs))
        }
        if passed:
            out["link"][y] = passed
    out["link_runs"] = {m: i.replace("T", " ") + "Z" for m, i in runs.items()}
    return out


def onset_of(u10: pd.Series) -> pd.Timestamp | None:
    """The first easterly day of the newest event in a daily u(60N, 10 hPa) series: a reversal after WEST_GAP or more
    westerly days starts a new event. A series that opens easterly opens inside an event whose onset it does not hold."""
    onset, west = None, WEST_GAP
    for i, (day, u) in enumerate(u10.items()):
        if u < 0:
            if west >= WEST_GAP and i:
                onset = day
            west = 0
        else:
            west += 1
    return onset


def vortex_daily(rs: list) -> pd.DataFrame:
    """An ensemble's daily ensemble-mean u(60N) at 10 and 100 hPa from its recorded runs (run_record.py): each earlier
    run's first day, then the newest run's days, from CLOCK_LOOKBACK days before the newest run."""
    days = {r["valid"][0][:10]: (r["u10"]["mean"][0], r["u100"]["mean"][0]) for r in rs[:-1]}  # the analyses
    days.update({v[:10]: uu for v, *uu in zip(rs[-1]["valid"], rs[-1]["u10"]["mean"], rs[-1]["u100"]["mean"])})
    s = pd.DataFrame.from_dict(days, orient="index", columns=["u10", "u100"]).dropna()
    s.index = pd.DatetimeIndex(s.index)
    return s.sort_index().loc[pd.Timestamp(rs[-1]["valid"][0][:10]) - pd.Timedelta(days=CLOCK_LOOKBACK) :]


def clock_part() -> dict:
    """Each ensemble on the coupling clock (module docstring, CLOCK), with the reference the page draws it against."""
    ref = json.loads((REF / "coupling_clock.json").read_text())
    dfn, norm = ref["definitions"], Ref(REF / "u100_std.json")
    out = {}
    for m in ENSEMBLES:
        rs = [r for r in RR.runs("vortex", m) if "u100" in r]
        if not rs:
            continue
        s = vortex_daily(rs)
        row = {"init": rs[-1]["init"].replace("T", " ") + "Z", "onset": None}
        onset = onset_of(s["u10"])
        out[m] = row
        if onset is None:
            continue
        w0, w1 = (onset + pd.Timedelta(days=k) for k in dfn["wind_days"])
        win = s.loc[w0:w1, "u100"]
        row.update(onset=f"{onset:%Y-%m-%d}", wind_days=len(win), wind=None, third=None, start_dates=None, sea=None)
        if len(win) < CLOCK_MIN_DAYS:
            continue
        z = float(np.mean(norm.z(win.index, 100, win.values)))
        third = next(k for k, g in enumerate(ref["thirds"]) if g["wind"][1] is None or z <= g["wind"][1])
        g = ref["thirds"][third]
        row.update(wind=_r(z), third=third, start_dates=[
            None if q > dfn["start_max"] else f"{onset + pd.Timedelta(days=q):%Y-%m-%d}" for q in g["start_quartiles"]])  # fmt: skip
        d = _read(f"{m}_drip.json")
        if not d:
            continue
        # its own 1000 hPa cap over the days 6-15 it reaches, beside the same days after that third's warmings
        sea = drip_series(d, 1000.0)
        sea = sea.loc[onset + pd.Timedelta(days=dfn["sea_days"][0]) : onset + pd.Timedelta(days=dfn["sea_days"][1])]
        if len(sea):
            lags = [(t - onset).days for t in sea.index]
            past = [
                float(np.mean([e["sea_daily"][k] for k in lags])) for e in ref["events"] if e["onset"] in g["onsets"]
            ]
            row.update(sea=_r(sea.mean()), sea_days=[lags[0], lags[-1]], sea_past=[_r(min(past)), _r(max(past))],
                       sea_drift_removed=1000.0 in d.get("corrected_levels", []))  # fmt: skip
    return {"models": out, "reference": ref}


def event_part(clock: dict) -> dict | None:
    """The sudden warming under way (module docstring, EVENT); None when the analyses hold no onset."""
    daily = {}
    for m in ENSEMBLES:
        rs = [r for r in RR.runs("vortex", m) if "u100" in r]
        if rs:
            daily[m] = (vortex_daily(rs)["u10"], pd.Timestamp(rs[-1]["valid"][0][:10]))
    if not daily:
        return None

    def mean(parts: list) -> pd.Series:
        both = pd.concat(parts, axis=1)
        return both[both.notna().sum(axis=1) >= EVENT_MIN].mean(axis=1)

    obs = mean([u.loc[:t0] for u, t0 in daily.values()])
    onset = onset_of(obs)
    if onset is None:
        return None
    last = obs.index[-1]
    # the analyses, then the newest runs beyond them
    since = pd.concat([obs, mean([u.loc[last + pd.Timedelta(days=1) :] for u, _ in daily.values()])]).loc[onset:]
    west = since.index[since.index > since.index[since < 0][-1]]
    low = obs.loc[onset:]
    ref = clock["reference"]
    thirds = [v["third"] for v in clock["models"].values() if v.get("third") is not None]
    third = min(set(thirds), key=lambda k: (-thirds.count(k), k)) if thirds else None
    return {
        "onset": f"{onset:%Y-%m-%d}",
        "analysed_to": f"{last:%Y-%m-%d}",
        "wind": _r(obs.iloc[-1], 1),
        "lowest": _r(low.min(), 1),
        "lowest_date": f"{low.idxmin():%Y-%m-%d}",
        "westerly_from": f"{west[0]:%Y-%m-%d}" if len(west) else None,
        "third": third,
        "surface_start": None
        if third is None
        else [
            None if q > ref["definitions"]["start_max"] else f"{onset + pd.Timedelta(days=q):%Y-%m-%d}"
            for q in ref["thirds"][third]["start_quartiles"]
        ],
        "models": {
            m: {
                "days": [f"{t:%Y-%m-%d}" for t in u.index],
                "u10": [_r(v, 1) for v in u],
                "analysed": int((u.index <= t0).sum()),
            }
            for m, (u, t0) in daily.items()
        },
    }


def compass_daily(m: str, norm: dict) -> dict:
    """An ensemble's newest wave compass run (wave_compass_<model>.json), {"source", "tilt"}: frames of day x member,
    the 500 hPa wave-1 size against the ERA5 normal (sd) and how far west the wave-1 ridge at 100 hPa sits of the one
    at 500 hPa (degrees longitude; none from a run written before the compass kept the 100 hPa members)."""
    d = _read(f"wave_compass_{m}.json")
    if not d:
        return {}
    w = d["waves"]["1"]
    t = pd.DatetimeIndex([v[:10] for v in d["valid"]])
    c500 = np.array([[complex(*p) for p in day] for day in w["members"]])  # (day, member)
    i = doy366(t)
    size = (np.abs(c500) ** 2 - np.array(norm["mean"])[i, None]) / np.array(norm["sd"])[i, None]
    out = {"source": pd.DataFrame(size, index=t)}
    if "members_100" in w:
        c100 = np.array([[complex(*p) for p in day] for day in w["members_100"]])
        out["tilt"] = pd.DataFrame(np.angle(c100 * np.conj(c500), deg=True), index=t)  # wave-1: phase = longitude
    return out


def _after(obs: pd.Series | None, fc: pd.DataFrame) -> pd.DataFrame:
    """Day x member: the analysed days before the run (the same for every member), then each member's forecast."""
    if obs is None or not len(obs):
        return fc
    before = obs[obs.index < fc.index[0]]
    head = pd.DataFrame(
        np.repeat(before.to_numpy(float)[:, None], fc.shape[1], 1), index=before.index, columns=fc.columns
    )
    return pd.concat([head, fc])


def flux_daily(m: str, clim) -> dict:
    """The 100 hPa [v'T'] (45-75N), {"vt", "flux"}: frames of day x member in K m/s and against its ERA5 normal (sd):
    the analyses (heatflux100.json's record: the AIFS-ENS control at step 0), then each member's forecast (the
    ensemble's own heatflux JSON; none from a run written before it kept the members)."""
    d = _read(HEATFLUX[m])
    mem = ((d or {}).get("hemispheres", {}).get("nh", {}).get("tot") or {}).get("members")
    if not mem:
        return {}
    fc = pd.DataFrame(np.array(mem, float).T, index=pd.DatetimeIndex([v[:10] for v in d["valid"]]))
    obs = (_read(HEATFLUX["aifs"]) or {}).get("hemispheres", {}).get("nh", {}).get("observed")
    vt = _after(pd.Series(obs["tot"], pd.DatetimeIndex(obs["dates"]), dtype=float) if obs else None, fc)
    vt = vt[~vt.index.duplicated(keep="last")].sort_index()
    mu, sd = (HF.clim_at(clim, "nh", "tot", k, vt.index) for k in ("mean", "sd"))
    return {"vt": vt, "flux": vt.sub(np.asarray(mu), axis=0).div(np.asarray(sd), axis=0)}


def vortex_members(rs: list) -> pd.DataFrame | None:
    """Day x member u(60N, 10 hPa): each earlier run's analysed first day, then every member of the newest run (None
    from a run recorded before the record kept the members)."""
    mem = rs[-1].get("u10_members")
    if not mem:
        return None
    fc = pd.DataFrame(np.array(mem, float).T, index=pd.DatetimeIndex([v[:10] for v in rs[-1]["valid"]]))
    days = {r["valid"][0][:10]: r["u10"]["mean"][0] for r in rs[:-1]}
    obs = pd.Series(days, dtype=float).dropna()
    obs.index = pd.DatetimeIndex(obs.index)
    return _after(obs.sort_index(), fc)


def index_of(items: dict, ref: dict, end: pd.Timestamp) -> dict:
    """The precursor index of one ensemble (build_ssw_checklist.py, THE INDEX): each ingredient's median-member value in
    standard deviations of the quiet windows of the window's month, {"parts"}, and their mean, {"index"}, with the
    share of the record's winter windows below it, {"pct"}. None unless every ingredient covers the whole window in a
    month the reference has."""
    quiet = ref["quiet"].get(str(end.month))
    if (
        not ref["passes"]
        or quiet is None
        or any(x["value"] is None or x["days"] < ref["window"] for x in items.values())
    ):
        return {"index": None}
    parts = {k: (x["value"] - quiet[k][0]) / quiet[k][1] for k, x in items.items()}
    index = float(np.mean(list(parts.values())))
    return {"index": _r(index, 2), "parts": {k: _r(v, 2) for k, v in parts.items()},
            "pct": _r(float(np.mean(np.array(ref["percentiles"]) < index)), 2)}  # fmt: skip


def checklist_part(clock: dict, clim) -> dict:
    """Each ensemble against the checklist (module docstring, CHECKLIST), with the reference the page reads it against."""
    ref = json.loads(CK.OUT.read_text())
    norm, dfn = ref.pop("normal_source"), ref["definitions"]
    last = ((_read(OUT.name) or {}).get("checklist") or {}).get("models")
    out = {}
    for m in ENSEMBLES:
        rs = [r for r in RR.runs("vortex", m) if "u100" in r]
        if not rs:
            continue
        onset = clock["models"].get(m, {}).get("onset")
        init = pd.Timestamp(rs[-1]["valid"][0][:10])
        end = pd.Timestamp(onset) if onset else init + pd.Timedelta(days=dfn["window"] + 1)
        # every ingredient member by member: the record's levels come from single winters, and an ensemble mean is
        # smoother than any of them (its daily flux hardly ever turns downward, its wind never falls as fast)
        series = {**compass_daily(m, norm), **flux_daily(m, clim), "u10": vortex_members(rs)}
        items = {}
        for key, (src, f) in CK.VALUE.items():
            # the WINDOW days before the reversal (the slowing through it), or days 1-15 (the slowing from day 0)
            through = key == "slowing"
            stop = end if through and onset else end - pd.Timedelta(days=1)
            frame = series.get(src)
            x = None if frame is None else frame.loc[stop - pd.Timedelta(days=dfn["window"] - 1 + through) : stop]
            x = None if x is None else x.dropna(axis=1, how="any")
            days = (len(x) if x is not None and x.shape[1] else 0) - through
            if days < dfn["min_days"]:
                items[key] = {"days": max(days, 0), "value": None, "met": None, "share": None, "tested": False}
                continue
            v = np.array([f(x[c]) for c in x])
            share = float(np.mean([CK.meets(key, y) for y in v]))
            p = ref["items"][key]["by_days"][str(days)]["p"]
            # value: the median member's; met: most members have it; share: how many of them
            items[key] = {"days": days, "value": _r(np.median(v), 2 if key in ("source", "flux") else 1),
                          "met": share >= 0.5, "share": _r(share), "members": len(v),
                          "tested": p < dfn["alpha"]}  # fmt: skip
        first = end - pd.Timedelta(days=dfn["window"])
        out[m] = {"onset": onset, "window": [f"{first:%Y-%m-%d}", f"{end - pd.Timedelta(days=1):%Y-%m-%d}"],
                  "items": items, **index_of(items, ref["index"], end)}  # fmt: skip
        # the index run by run: the published summary's list, with this run's value added
        runs = dict(((last or {}).get(m) or {}).get("runs") or [])
        if out[m]["index"] is not None:
            runs[rs[-1]["init"]] = out[m]["index"]
        out[m]["runs"] = [[k, runs[k]] for k in sorted(runs)][-INDEX_RUNS:]
    return {"models": out, "reference": ref}


def references() -> dict:
    """The committed results the page's method section quotes."""
    c = json.loads((REF / "cmip6_coupling_tests.json").read_text())
    keep = {("ssw", o) for o in ("ssi_d1_30", "ssi_d31_60", "tna_d1_30", "teu_d31_60")}
    keep |= {(g, o) for g in ("wk100_bu", "wk100_td", "ssw_absorbing", "ssw_reflecting", "shear_neg")
             for o in ("ssi_d1_30", "ssi_d31_60")}  # fmt: skip
    cmip6 = {f"{t['group']}/{t['outcome']}": {k: t[k] for k in ("mean", "p", "robust")} for t in c["tests"]
             if (t["group"], t["outcome"]) in keep}  # fmt: skip
    rx = json.loads((REF / "reflection_index.json").read_text())
    return {
        "cmip6_models": len(c["model_years"]),
        "cmip6_model_years": int(sum(c["model_years"].values())),
        "cmip6": cmip6,
        "messori_era5": {
            "events": len(rx["events"]),
            "period": rx["period"],
            "epo_after": rx["epo_after"],
            "tna_after": rx["tna_after"],
        },
        "split_test": SPLIT_TEST,
    }


def main() -> int:
    ssw = ssw_part()
    if not ssw:
        raise SystemExit("no recorded vortex runs (assets/sst/data/runs/vortex_<model>.json)")
    clim = xr.open_dataset(HF.CLIM).load()
    waves = waves_part({}, clim)
    descent = descent_part()
    reflect = reflect_part(waves)
    surface = surface_part(descent)
    clock = clock_part()
    inits = [v["init"] for part in (ssw, waves, descent) for v in part.values()]
    newest = max(pd.Timestamp(i.replace("Z", "")) for i in inits)
    shares = [v["share"] for v in ssw.values() if v["share"] is not None]
    wmo = [v["wmo"] for v in ssw.values() if v["wmo"] is not None]
    w2 = [w["wave2_share"] for w in waves.values() if w["wave2_share"] is not None]
    w2m = float(np.mean(w2)) if w2 else None
    kinds = [v["kind"] for m, v in descent.items() if m in ENSEMBLES]
    now = [v["now"] for m, v in descent.items() if m in ENSEMBLES]
    doc = {
        "built": pd.Timestamp.now("UTC").strftime("%Y-%m-%d %H:%MZ"),
        "newest_init": f"{newest:%Y-%m-%d %HZ}",
        "window": [f"{newest + pd.Timedelta(days=1):%Y-%m-%d}", f"{newest + pd.Timedelta(days=WINDOW):%Y-%m-%d}"],
        "ssw_season": bool(any(m in (11, 12, 1, 2, 3) for m in pd.date_range(newest, periods=WINDOW + 1).month)),
        "names": NAMES,
        "ssw": {
            "models": ssw,
            "share_mean": _r(np.mean(shares)) if shares else None,
            "wmo_mean": _r(np.mean(wmo)) if wmo else None,
            "wmo_models": len(wmo),
            "base_rate": base_rate(newest),
        },
        "strength": strength_part(),
        "extended": extended_part(clim, newest),
        "waves": {
            "models": waves,
            "wave2_share_mean": _r(w2m),
            "kind": None
            if w2m is None
            else "wave-2"
            if w2m >= WAVE_SHARE
            else "wave-1"
            if w2m <= 1 - WAVE_SHARE
            else "mixed",
        },
        "descent": {
            "models": descent,
            "kind": max(DESCENT_KINDS, key=kinds.count) if kinds else None,
            "now": sum(now) > len(now) / 2,  # most ensembles still have the 100 hPa cap at +1 sd in the forecast
        },
        "reflect": reflect,
        "surface": surface,
        "clock": clock,
        "event": event_part(clock),
        "watch": watch_part(newest),
        "checklist": checklist_part(clock, clim),
        "reference": references(),
        "thresholds": {
            "one_sd": ONE_SD,
            "lag_days": list(LAG),
            "wave_share": WAVE_SHARE,
            "active_z": ACTIVE_Z,
            "event_min": EVENT_MIN,
        },
    }
    OUT.write_text(json.dumps(doc, indent=1, default=str))
    print(
        f"wrote {OUT.relative_to(REPO)}: SSW share {doc['ssw']['share_mean']}, vortex {doc['strength']['verdict']} "
        f"({doc['strength']['anom_mean']} m/s), {doc['waves']['kind']}, "
        f"{doc['descent']['kind']}, {reflect['verdict']}, P(imprint > 0) {surface['p_positive_mean']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
