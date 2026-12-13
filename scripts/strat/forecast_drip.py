#!/usr/bin/env python3
"""FORECAST dripping paint: standardised polar-cap (65-90N) geopotential height from 1000 to 10 hPa against time - the
observed record of the last ~60 days, then the ensemble-mean forecast - for GEPS and GEFS (day 35, and with --days 15
the days 1-15 product from any cycle, read from the shared strat_ens.py fetch), AIFS-ENS and IFS-ENS (day 15) - and the
single runs of the AIFS-ENS control, AIFS single and the IFS control (day 15).

Same scale as the MERRA-2 history drips (strat_history.py): every value is (cap height - the MERRA-2 harmonics+trend
mean) / the MERRA-2 seasonal sd, from reference/drip_std.json (build_drip_ref.py, which reproduces the history
standardisation exactly).

Observed tail: GEOS FP analyses (geosfp_cap.py; same system as MERRA-2, daily mean of 00/06/12/18Z, the measured
GEOS FP - MERRA-2 offset removed per level, reference/geosfp_cap_offset.json).

Model drift - never shown as signal:
  GEPS     measured per level and lead on the ECMWF S2S GEPS reforecasts (geps_s2s_hindcast.py capdrift: 2001-2020,
           control + 3 members, start dates within 8 days of the init's day of year), as (reforecast cap - MERRA-2
           reference) - so it includes GEPS's analysis offset. Levels whose reforecast part has not arrived are drawn
           but MARKED as uncorrected.
  GEFS     from the GEFSv12 reforecast daily climatology (gefs-clim-v3, 2000-2019): (model climate cap at that lead -
           MERRA-2 reference at the reforecast epoch). It holds 10, 100 and 500 hPa; the other levels are marked.
  AIFS-ENS no reforecast exists, so the control's cap forecasts from recent 00Z cycles are verified against the GEOS FP
           analyses (plus the GEOS FP - MERRA-2 offset) and the mean error per level and lead is removed
           (--measure-aifs-drift -> reference/aifs_capdrift.json).
  IFS-ENS  no open reforecast either (ECMWF's are not open data), and no control in the ensemble files at pressure
           levels, so the same verification is made with the mean of all 50 perturbed members over the same cycles
           (--measure-drift ifs -> reference/ifs_capdrift.json, in Actions: strat-drift.yml, on the most recent
           cycles, as the drift changes with the season). 50 members, 0.25 deg, day 15, from the shared IFS-ENS gh
           files (ifs_ens.py, Google Cloud mirror only).
  AIFS-ENS control (--model aifsc) member 0 alone, from the same file as the AIFS-ENS drip's control, day 15, with the
           AIFS-ENS drift (which was measured on the control). One run.
  IFS control (--model hres) the unperturbed run from its own open-data stream (ifs_ens.py ctrl_gh), day 15, with the
           IFS-ENS drift above: the same model at the same resolution, whose mean error over many cycles is the
           ensemble's. One run, so the lower panel has no spread and no member share.
  AIFS single (--model aifs1) ECMWF's deterministic AIFS run, day 15: 500, 100 and 10 hPa from the whole fields its maps
           read (aifs_single.py), the other levels from the 90-65N rows of each message. A different model from
           AIFS-ENS, so AIFS-ENS's drift is never applied to it: its own cap forecasts from recent 00Z cycles are
           verified against GEOS FP the same way (--measure-drift aifs1 -> reference/aifs1_capdrift.json). One run.
  At any level without a measured drift, only the model's offset from GEOS FP at the analysis and day 1 is removed and
  the level is MARKED (a grey triangle on the chart's right edge). The 1000 hPa cap needs that offset most: models extrapolate heights below ground where GEOS FP
  and MERRA-2 leave those points out (in summer whole rows near the pole are underground and the observed 1000 hPa cap
  is undefined), so a model's 1000 hPa cap reads ~30-40 m (about 1 sd) low at analysis time.
  <model>_drip_raw.webp is the same run with no drift removed at any level, only that offset (the page's "Model drift:
  Left in" switch): what the correction does to a forecast is the difference between the two charts.
Ensemble mean of the members' standardised anomalies; the lower panels are the 1000 hPa cap (an AO proxy: high cap =
negative AO) and the share of members with the 100 hPa cap >= +1 sd. A days 1-15 ensemble's members also go to the
descent watch (descent_watch.reach: how far down each member's anomaly runs unbroken from 100 hPa, at the levels whose
drift is measured -> dwatch_reach_{model}.webp and the reach record).

    python forecast_drip.py --model geps --date 20260924 --out-dir assets/geps
    python forecast_drip.py --model gefs --date 20260926 --out-dir assets/gefs
    python forecast_drip.py --model aifs --date 20260927 --time 00 --out-dir assets/sst
    python forecast_drip.py --model ifs --date 20260927 --time 00 --out-dir assets/sst
    python forecast_drip.py --model hres --date 20261021 --time 12 --out-dir assets/sst
    python forecast_drip.py --model aifsc --date 20261024 --time 06 --out-dir assets/sst
    python forecast_drip.py --model aifs1 --date 20261025 --time 06 --out-dir assets/sst
    python forecast_drip.py --model gefs --days 15 --date 20261020 --time 12 --out-dir assets/sst
    python forecast_drip.py --measure-drift ifs --cycles 20 --every 2   # strat-drift.yml: -> reference/ifs_capdrift.json
    python forecast_drip.py --measure-drift aifs1        # once: -> reference/aifs1_capdrift.json
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pyproj  # noqa: F401  (load pyproj's libproj before xarray/eccodes)
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
from build_drip_ref import Ref
import geosfp_cap as FP

LEVELS = FP.LEVELS  # 1000 ... 1 hPa (16): GEFS
LEVELS_10 = [L for L in LEVELS if L >= 10.0]  # 1000 ... 10 hPa (11): what ECMWF open data and GEPS carry
NAME = {
    "geps": "GEPS",
    "gefs": "GEFS",
    "aifs": "AIFS-ENS",
    "aifsc": "AIFS-ENS control",
    "aifs1": "AIFS single",
    "ifs": "IFS-ENS",
    "hres": "IFS control",
}
SOURCES = {
    "geps": "ECCC GEPS (MSC Datamart); drift: ECMWF S2S GEPS reforecasts (non-commercial research licence)",
    "gefs": "NOAA GEFS (AWS Open Data); drift: GEFSv12 reforecast climatology",
    "aifs": "ECMWF AIFS-ENS open data (CC BY 4.0)",
    "aifsc": "ECMWF AIFS-ENS open data (CC BY 4.0), the control (member 0)",
    "aifs1": "ECMWF AIFS single open data (CC BY 4.0), 0.25°, Google Cloud mirror",
    "ifs": "ECMWF IFS-ENS open data (CC BY 4.0), 50 perturbed members, 0.25°, Google Cloud mirror",
    "hres": "ECMWF open data (CC BY 4.0), the IFS control (ECMWF's unperturbed 9 km run, called HRES until May "
    "2026), 0.25°, Google Cloud mirror",
}
G = 9.80665
CAP_ROWS = tuple(range(101))  # 90-65N on the 0.25 deg grid: the rows an ECMWF cap mean needs
TAIL = 60
INK, MUTED = "#1f2328", "#6f6b64"


def levels_of(model: str) -> list:
    """The model's drip levels: GEFS to 1 hPa (its pgrb2b files), the others to 10 hPa."""
    return LEVELS if model == "gefs" else LEVELS_10


def cap_of(field: np.ndarray, lat: np.ndarray) -> float:
    m = lat >= 65.0
    w = np.cos(np.deg2rad(lat[m]))
    zm = np.nanmean(field[m], axis=-1)
    return float((zm * w).sum() / w.sum())


# ----------------------------------------------------------------------------------------------------------- fetch
def geps(date: str):
    """(member, lead, level) cap heights, m; leads 0..840 h by 24. 10/100 hPa reuse strat_maps' cache."""
    import eccodes
    import strat_maps as sm

    leads = list(range(0, 841, 24))
    tmp = Path(tempfile.mkdtemp(prefix="geps_drip_"))

    def one(job):
        li, ki, L, lev = job
        # 10/100 hPa are the vortex products' own files; 500 hPa at the 24-h steps is already in the same cache because
        # scripts/geps/forecast.py keeps it there - either way nothing is downloaded twice in a GEPS run
        cached = sm.DL / f"geps_{date}00_HGT{int(lev)}_{L:03d}.grib2"
        keep = lev in (10.0, 100.0) or (cached.exists() and cached.stat().st_size > 0)
        if keep:
            f = sm.fetch(date, "00", "HGT", int(lev), L)
        else:
            f = tmp / f"HGT{int(lev)}_{L:03d}.grib2"
            if sm.datamart.download(sm.GEPS.format(d=date, c="00", v="HGT", lev=int(lev), L=L), f, timeout=300) is None:
                print(f"    miss HGT{int(lev)} +{L}h", flush=True)
                return li, ki, None
        if f is None:
            return li, ki, None
        caps = {}
        with open(f, "rb") as fh:
            while True:
                gid = eccodes.codes_grib_new_from_file(fh)
                if gid is None:
                    break
                try:
                    nj, ni = eccodes.codes_get(gid, "Nj"), eccodes.codes_get(gid, "Ni")
                    la0, la1 = (
                        eccodes.codes_get(gid, "latitudeOfFirstGridPointInDegrees"),
                        eccodes.codes_get(gid, "latitudeOfLastGridPointInDegrees"),
                    )
                    v = eccodes.codes_get_values(gid).reshape(nj, ni)
                    try:
                        num = int(eccodes.codes_get(gid, "perturbationNumber"))
                    except Exception:  # noqa: BLE001
                        num = 0
                    caps[num] = cap_of(v, np.linspace(la0, la1, nj))
                finally:
                    eccodes.codes_release(gid)
        if not keep:
            f.unlink(missing_ok=True)
        return li, ki, caps

    jobs = [(li, ki, L, lev) for li, L in enumerate(leads) for ki, lev in enumerate(LEVELS_10)]
    C = None
    with ThreadPoolExecutor(sm.datamart.WORKERS) as ex:  # polite: the Datamart is a shared service
        for li, ki, caps in ex.map(one, jobs):
            if not caps:
                continue
            if C is None:
                C = np.full((max(caps) + 1, len(leads), len(LEVELS_10)), np.nan)
            for n, v in caps.items():
                if n < C.shape[0]:
                    C[n, li, ki] = v
    tmp.rmdir() if not any(tmp.iterdir()) else None
    return C, leads


def gefs(date: str, workers: int = 32):
    sys.path.insert(0, str(REPO / "scripts" / "gefs"))
    import gefs_reforecast as R

    S3 = "https://noaa-gefs-pds.s3.amazonaws.com"
    mems = ["gec00"] + [f"gep{i:02d}" for i in range(1, 31)]
    leads = list(range(0, 841, 24))
    lat = np.arange(90.0, -90.0 - 1e-6, -0.5)

    def one(job):
        mi, li, L = job
        tag = "anl" if L == 0 else f"{L} hour fcst"
        out = {}
        for ab, levs in (("a", LEVELS_10), ("b", LEVELS[len(LEVELS_10) :])):  # above 10 hPa: the pgrb2b files
            url = f"{S3}/gefs.{date}/00/atmos/pgrb2{ab}p5/{mems[mi]}.t00z.pgrb2{ab}.0p50.f{L:03d}"
            try:
                idx = R.index(url)
            except Exception:  # noqa: BLE001
                return mi, li, None
            for lev in levs:
                hit = [e for e in idx if e[4] == "HGT" and e[2] == f"{int(lev)} mb" and e[3] == tag]
                if not hit:
                    return mi, li, None
                out[lev] = cap_of(R.decode(R.get(url, (hit[0][0], hit[0][1]))), lat)
        return mi, li, out

    C = np.full((len(mems), len(leads), len(LEVELS)), np.nan)
    with ThreadPoolExecutor(workers) as ex:
        for mi, li, o in ex.map(one, [(mi, li, L) for mi in range(len(mems)) for li, L in enumerate(leads)]):
            if o:
                C[mi, li] = [o[lev] for lev in LEVELS]
    ok = np.isfinite(C[:, 1:]).all(axis=(1, 2))
    if ok.sum() < 16:
        raise SystemExit(f"only {int(ok.sum())} complete GEFS members")
    return C[ok], leads


def caps_rows(cyc, spec) -> np.ndarray:
    """(member, step, level) 65-90N cap heights of an ECMWF height spec - AIFS-ENS z of the control ("cf") or the 50
    perturbed members ("pf"), AIFS single gh ("fc") - from the leading rows of each message (90-65N: ~12 % of its
    bytes, store.ensure_rows)."""
    import store as E

    per = 1 / G if spec.params == ("z",) else 1.0  # z is geopotential, gh already metres
    p = E.ensure_rows(cyc, spec, CAP_ROWS, reduce=lambda v, la, lo: cap_of(v.astype(float), la) * per, tag="cap")
    C, _, _, got = E.load_rows(p)
    return C[:, :, [got.index(L) for L in spec.levelist]].astype(float)


def aifs(date: str, time: str, members: bool = True):
    """(member, lead, level) cap heights: the control and the 50 perturbed members, or the control alone."""
    sys.path.insert(0, str(REPO / "scripts" / "ecmwf"))
    import store as E

    cyc, steps, levs = E.Cycle(date, time), tuple(range(0, 361, 24)), tuple(int(x) for x in LEVELS_10)
    kinds = ("cf", "pf") if members else ("cf",)
    return np.concatenate([caps_rows(cyc, E.Spec("aifs-ens", k, "z", "pl", levs, steps)) for k in kinds]), list(steps)


def aifs1(date: str, time: str):
    """(1, lead, level) cap heights of AIFS single, daily 0..360 h: 500, 100 and 10 hPa from the whole fields its maps
    read (aifs_single.py), the other levels from the 90-65N rows of each message, so nothing is fetched twice."""
    import aifs_single as A1
    import store as E

    cyc, levs = E.Cycle(date, time), [int(x) for x in LEVELS_10]
    rows = tuple(L for L in levs if L not in A1.HEIGHTS)
    R = caps_rows(cyc, E.Spec("aifs-single", "fc", "gh", "pl", rows, A1.STEPS))
    C = np.full((1, len(A1.STEPS), len(levs)), np.nan)
    for k, L in enumerate(levs):
        if L in rows:
            C[:, :, k] = R[:, :, rows.index(L)]
        else:
            c, steps = _caps_members(A1.height(cyc, L), "gh", [L])
            C[:, :, k] = c[:, np.isin(steps, A1.STEPS), 0]
    return C, list(A1.STEPS)


def _caps_members(path, short: str, levs):
    """(member, step, level) 65-90N cap heights from one multi-member, multi-level GRIB, one level at a time."""
    import xarray as xr

    arr = None
    steps = None
    for ki, lev in enumerate(levs):
        ds = xr.open_dataset(
            path,
            engine="cfgrib",
            backend_kwargs=dict(filter_by_keys={"shortName": short, "level": int(lev)}, indexpath=""),
        )
        z = ds[short] if short in ds else ds[next(iter(ds.data_vars))]
        z = z.expand_dims("number") if "number" not in z.dims else z
        z = z.expand_dims("step") if "step" not in z.dims else z
        z = z.sel(latitude=z.latitude[z.latitude >= 65])
        lat = z.latitude.values
        w = np.cos(np.deg2rad(lat))
        cap = (
            (
                (z.mean("longitude") * xr.DataArray(w, dims="latitude", coords={"latitude": lat})).sum("latitude")
                / w.sum()
            )
            .transpose("number", "step")
            .values
        )
        if arr is None:
            steps = (z.step.values / np.timedelta64(1, "h")).astype(int)
            arr = np.full((cap.shape[0], cap.shape[1], len(levs)), np.nan)
        arr[:, :, ki] = cap
        ds.close()
    return arr, steps


def ifs(date: str, time: str):
    """(member, lead, level) cap heights for all 50 IFS-ENS perturbed members (no control exists at pressure levels
    on open data), daily 0..360 h, from the shared IFS-ENS gh files (ifs_ens.py gh_wind at 10 and 100 hPa, gh at the
    other levels; gh is already geopotential metres)."""
    import ifs_ens as IE

    if not IE.published(date, time):
        raise SystemExit(f"IFS-ENS {date} {time}Z is not on the Google mirror yet")
    cyc = IE.E.Cycle(date, time)
    per = [_caps_members(IE.ensure(cyc, IE.gh_spec(L)), "gh", [L]) for L in (int(x) for x in LEVELS_10)]
    return np.concatenate([c for c, _ in per], axis=2), [int(s) for s in per[0][1]]


def hres(date: str, time: str):
    """(1, lead, level) cap heights of the IFS control, daily 0..360 h, from the shared control gh file (ifs_ens.py)."""
    import ifs_ens as IE

    if not IE.ctrl_published(date, time):
        raise SystemExit(f"IFS control {date} {time}Z is not on the Google mirror yet")
    path = IE.ensure(IE.E.Cycle(date, time), IE.spec_ctrl_gh())
    C, steps = _caps_members(path, "gh", [int(x) for x in LEVELS_10])
    return C, [int(s) for s in steps]


# ----------------------------------------------------------------------------------------------------------- drift
def _doy365(t) -> float:
    """Day of year on a 365-day calendar: 1 March is 60 in every year, 29 Feb halfway (59.5); as strat_maps.doy365."""
    t = pd.Timestamp(t)
    return 59.5 if (t.month == 2 and t.day == 29) else float(t.dayofyear - (t.is_leap_year and t.month > 2))


def drift_geps(init: pd.Timestamp, leads, halfwin=8):
    """{level: drift array over leads} and the list of levels corrected; lead 0 takes the day-1 value."""
    f = HERE / "data" / "geps_s2s" / "capdrift_nh.json"
    if not f.exists():
        return {}, "no GEPS reforecast drift table"
    st = json.loads(f.read_text())["starts"]
    doy = _doy365(init)  # the same calendar day in leap and common years
    out, used = {}, set()
    for L in LEVELS:
        acc, ws, steps = 0.0, 0.0, None
        for d, e in st.items():
            gap = abs(_doy365(d) - doy)
            gap = min(gap, 365 - gap)
            if gap > halfwin or str(L) not in e["levels"]:
                continue
            w = 1.0 - gap / (halfwin + 1.0)
            acc = acc + w * np.asarray(e["levels"][str(L)]["drift"], float)
            ws += w
            steps = np.asarray(e["step_h"], float)
            used.add(d)
        if ws:
            b = acc / ws
            pad = np.r_[b[:1], b, b[-1:]]
            b = (pad[:-2] + pad[1:-1] + pad[2:]) / 3
            out[L] = np.array([np.interp(max(h, steps[0]), steps, b) for h in leads])
    return (
        out,
        f"S2S GEPS reforecasts, start dates {', '.join(sorted(used))}"
        if used
        else "no reforecast start date within 8 days",
    )


def drift_gefs(init: pd.Timestamp, leads, ref: Ref):
    sys.path.insert(0, str(REPO / "scripts" / "gefs"))
    import gefs_live as GL
    import os

    cache = Path(
        os.environ.get("GEFS_CLIM_CACHE", str(Path(tempfile.gettempdir()) / "gefs_clim2"))
    )  # gefs.yml: /tmp/gefs_work/clim
    C2 = GL.clim2_at(init.date(), cache)
    if C2 is None:
        return {}, "GEFS reforecast climatology unavailable"
    out = {}
    for L, tag in ((10.0, "d_zg10"), (100.0, "d_zg100"), (500.0, "d_zg500")):
        if tag not in C2:
            continue
        f = np.asarray(C2[tag], float)  # (35, 121, 240): day 1..35 means
        la = np.linspace(90, -90, f.shape[1])
        caps = np.array([cap_of(f[d], la) for d in range(f.shape[0])])
        dr = []
        for h in leads:
            d = int(h // 24)  # valid UTC day init+d -> clim day d+1
            k = min(max(d, 0), len(caps) - 1)
            vd = init + pd.Timedelta(days=d)
            vref = vd - pd.DateOffset(years=vd.year - 2009)  # the 2000-2019 reforecast epoch
            dr.append(caps[k] - float(ref.mean(pd.DatetimeIndex([vref]), L)[0]))
        out[L] = np.array(dr)
    return out, "GEFSv12 reforecast daily climatology (2000-2019)"


AIFS_DRIFT = HERE / "reference" / "aifs_capdrift.json"
IFS_DRIFT = HERE / "reference" / "ifs_capdrift.json"
DRIFT_FILE = {"aifs": AIFS_DRIFT, "ifs": IFS_DRIFT, "aifs1": HERE / "reference" / "aifs1_capdrift.json"}


def measured_levels(model: str) -> set:
    """The levels whose drift measure_drift measured at every lead, whether drift_aifs applies it or, not significant,
    leaves the level uncorrected: measured all the same, which is what the descent watch's reach asks of a level."""
    f = DRIFT_FILE.get(model)
    if f is None or not f.exists():
        return set()
    return {float(L) for L, e in json.loads(f.read_text())["levels"].items() if None not in e["drift"]}


def measure_aifs_drift(history: Path, cycles: int = 25, every: int = 3, steps=(0, 72, 168, 240, 360)) -> int:
    return measure_drift("aifs", history, cycles, every, steps)


def measure_drift(model: str, history: Path, cycles: int = 25, every: int = 3, steps=(0, 72, 168, 240, 360)) -> int:
    """No reforecast exists for AIFS-ENS or AIFS single, nor an open one for IFS-ENS, so measure the drift on recent
    cycles: the cap forecast at each step minus the GEOS FP analysis cap at the valid date (both raw), averaged over
    past 00Z cycles whose day 15 has verified. Adding the GEOS FP - MERRA-2 offset puts it on the MERRA-2 scale like the
    other models' drifts.
      aifs   the CONTROL                                  -> reference/aifs_capdrift.json
      ifs    the mean of all 50 perturbed members (open data has no IFS control at pressure levels; the member mean's
             error has the same expectation as any member's)  -> reference/ifs_capdrift.json
      aifs1  AIFS single, its own runs  -> reference/aifs1_capdrift.json
    Every model from the 90-65N rows of each message (caps_rows: ~12 % of its bytes; ~150 MB an IFS-ENS cycle).
    cycles x every days ending at the newest start whose day 15 has verified: a drift measured in summer is not the
    winter one, so re-measure on recent cycles as the season turns (strat-drift.yml)."""
    sys.path.insert(0, str(REPO / "scripts" / "ecmwf"))
    import store as E

    H = FP.load_history(history)
    last = H.index.max() - pd.Timedelta(days=15)
    inits = list(pd.date_range(H.index.min(), last, freq=f"{every}D"))[-cycles:]
    rows = {s: [] for s in steps}
    levs = tuple(int(x) for x in LEVELS_10)
    for d in inits:
        cyc = E.Cycle(f"{d:%Y%m%d}", "00")
        try:
            run = {"ifs": ("ifs", "pf", "gh"), "aifs1": ("aifs-single", "fc", "gh"), "aifs": ("aifs-ens", "cf", "z")}
            # (level, step): the mean of IFS-ENS's 50 members, or the one run
            cap_ls = np.nanmean(caps_rows(cyc, E.Spec(*run[model], "pl", levs, tuple(steps))), axis=0).T
        except Exception as e:  # noqa: BLE001
            print(f"  {d:%Y-%m-%d}: {str(e)[:60]}")
            continue
        for ki, lev in enumerate(LEVELS_10):
            for si, s_ in enumerate(steps):
                v = d + pd.Timedelta(hours=s_)
                if v in H.index and np.isfinite(H.loc[v, lev]):
                    rows[s_].append(
                        (
                            lev,
                            float(
                                cap_ls[ki, si]
                                - H.loc[v, lev]
                                + FP.offset_at(pd.DatetimeIndex([v]))[0, LEVELS.index(lev)]
                            ),
                        )
                    )
        print(f"  {d:%Y-%m-%d} done", flush=True)
    what = {
        "aifs": "AIFS-ENS control",
        "aifs1": "AIFS single",
        "ifs": "IFS-ENS mean of the 50 perturbed members (open data has no IFS control at pressure levels)",
    }[model]
    out = {
        "method": f"{what}: cap height minus GEOS FP analysis cap at the valid date, plus the GEOS FP - MERRA-2 "
        "offset (so on the MERRA-2 scale); mean over past 00Z cycles",
        "cycles": [f"{d:%Y-%m-%d}" for d in inits],
        "step_h": list(steps),
        "levels": {},
    }
    for lev in LEVELS_10:
        m, se, rho = [], [], []
        for s_ in steps:
            v = np.array([x for L, x in rows[s_] if L == lev])  # noqa: SIM300  variable L (maths notation), not a constant
            m.append(round(float(v.mean()), 1) if len(v) else None)
            # starts `every` days apart verify in overlapping weather, so their errors are not independent: the
            # cycles count as n (1 - r) / (1 + r), r the errors' lag-1 autocorrelation in start order (0 to 0.9)
            a = v - v.mean() if len(v) else v
            r = (
                float(np.clip((a[1:] * a[:-1]).sum() / (a * a).sum(), 0.0, 0.9))
                if len(v) > 3 and (a * a).sum() > 0
                else 0.0
            )
            rho.append(round(r, 2) if len(v) > 2 else None)
            se.append(round(float(v.std(ddof=1) / np.sqrt(len(v) * (1 - r) / (1 + r))), 1) if len(v) > 2 else None)
        n = len([x for L, x in rows[steps[-1]] if L == lev])  # noqa: SIM300  variable L (maths notation), not a constant
        out["levels"][str(lev)] = {"drift": m, "se": se, "rho": rho, "n": n}
        print(
            f"  {lev:6.0f} hPa: "
            + "  ".join(
                f"+{s_ // 24}d {mm:+.0f}±{ss:.0f}"
                for s_, mm, ss in zip(steps, m, se)
                if mm is not None and ss is not None
            )
        )
    DRIFT_FILE[model].write_text(json.dumps(out, indent=1))
    return 0


DRIFT_Z = 2.58  # two-sided 5 % over the five measured leads: 1 % each


def drift_aifs(init, leads, ref, tail_z_raw, model: str = "aifs"):
    """Measured drift (measure_drift): applied at a level only where it is significant at some lead: |mean| >
    DRIFT_Z se, the two-sided 5 % level shared over the measured leads (Bonferroni), the standard error allowing for
    the cycles' serial correlation. Interpolated linearly in lead between the measured steps. Levels where it is not
    significant are left uncorrected and marked."""
    f = DRIFT_FILE[model]
    name = {"aifs": "AIFS", "ifs": "IFS-ENS", "aifs1": "AIFS single"}[model]
    if not f.exists():
        return {}, f"no {name} drift measurement (uncorrected)"
    j = json.loads(f.read_text())
    st = np.array(j["step_h"], float)
    out = {}
    for lev in LEVELS:
        e = j["levels"].get(str(lev))
        if not e or any(v is None for v in e["drift"]):
            continue
        m, se = np.array(e["drift"], float), np.array([v or np.inf for v in e["se"]], float)
        if not (np.abs(m) > DRIFT_Z * se).any():
            continue
        out[lev] = np.interp(np.array(leads, float), st, m)
    who = {"aifs": "AIFS control", "ifs": "IFS-ENS 50-member mean", "aifs1": "AIFS single"}[model]
    return out, f"{who} vs GEOS FP analyses, {len(j['cycles'])} cycles {j['cycles'][0]}..{j['cycles'][-1]}"


# ---------------------------------------------------------------------------------------------------------- figure
PTICKS = (1000, 700, 500, 300, 200, 100, 50, 30, 10, 5, 2, 1)


def _paxis(ax, levels) -> None:
    """Log-pressure axis from 1000 hPa to the model's top level."""
    ax.set_yscale("log")
    ax.set_ylim(1000, min(levels))
    t = [x for x in PTICKS if x >= min(levels)]
    ax.set_yticks(t)
    ax.set_yticklabels([str(x) for x in t])
    ax.minorticks_off()
    ax.set_ylabel("pressure, hPa", fontsize=10, color=INK)


def render(
    model,
    init,
    leads,
    Zf,
    corrected,
    tail_days,
    Zt,
    frac100,
    out: Path,
    note: str,
    nmem: int,
    levels,
    hour: str = "00",
    raw: bool = False,
):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import house

    house.apply()

    X = np.r_[(tail_days - init).days.values, np.array(leads) / 24.0]
    Z = np.vstack([Zt, np.nanmean(Zf, 0)])  # (time, level)
    p = np.array(levels)
    single = nmem == 1  # a control or AIFS single: one run, no spread and no member share
    fig = plt.figure(figsize=(13.4, 8.9), dpi=120)
    name = NAME[model]
    fig.text(
        0.07,
        0.975,
        f"{name} · dripping paint{', raw' if raw else ''}: polar-cap height, observed and forecast, init "
        f"{init:%d %b %Y} {hour}Z",
        ha="left",
        va="top",
        fontsize=15,
        fontweight="bold",
        color=INK,
    )
    fig.text(
        0.07,
        0.935,
        "Standardised 65–90°N geopotential height (MERRA-2 1980–2026 scale, as the history drips). Left of "
        "the line: GEOS FP analyses (offset to MERRA-2 removed). Right: "
        + (f"{name}, one run" if single else f"ensemble mean of {nmem} members")
        + (
            ", RAW: the model's drift is NOT removed (only each level's offset from GEOS FP at the analysis and day 1), "
            "so a change with lead can be the model sliding towards its own climate."
            if raw
            else f", model drift removed where measured ({note}); a grey triangle on the right edge = drift not measured "
            f"at that level (only the analysis-time offset from GEOS FP removed), read with caution."
        ),
        ha="left",
        va="top",
        fontsize=9.4,
        color=MUTED,
        wrap=True,
    )
    ax = fig.add_axes([0.07, 0.40, 0.84, 0.47])
    lv = np.arange(-2.4, 2.41, 0.3)
    cf = ax.contourf(X, p, Z.T, levels=lv, cmap="RdBu_r", extend="both")
    ax.contour(X, p, Z.T, levels=[x for x in lv if abs(x) > 1e-6], colors="#333", linewidths=0.3)
    unc = [] if raw else [L for L in levels if L not in corrected]  # marked beside the chart, not drawn over it
    ax.plot(np.full(len(unc), 1.003), unc, ls="none", marker="<", ms=6, color=MUTED, clip_on=False,
            transform=ax.get_yaxis_transform())  # fmt: skip
    ax.axvline(0, color=INK, lw=1.4)
    box = dict(boxstyle="round,pad=0.15", fc="white", ec="none")  # (readable over the darkest shading)
    ax.text(-0.5, 1.2 * min(levels), "observed", ha="right", va="top", fontsize=9, color=INK, bbox=box)
    ax.text(0.5, 1.2 * min(levels), "forecast", ha="left", va="top", fontsize=9, color=INK, bbox=box)
    _paxis(ax, levels)
    ax.set_xlim(X[0], X[-1])
    ticks = list(range(int(np.ceil(X[0] / 7)) * 7, int(X[-1]) + 1, 7))  # inside the data: no blank margin
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{init + pd.Timedelta(days=t):%d %b}" for t in ticks], fontsize=8.5)
    ax.set_xlim(X[0], X[-1])
    cax = fig.add_axes([0.925, 0.40, 0.012, 0.47])
    cb = fig.colorbar(cf, cax=cax)
    cb.set_label("standard deviations (red = high cap = weak vortex)", fontsize=9)
    cb.ax.tick_params(labelsize=8)
    # 1000 hPa strip and the member share at 100 hPa
    ax2 = fig.add_axes([0.07, 0.07, 0.84, 0.26])
    k1000 = levels.index(1000.0)
    xf = np.array(leads) / 24.0
    ax2.plot((tail_days - init).days.values, Zt[:, k1000], color=INK, lw=1.4, label="1000 hPa cap, observed (GEOS FP)")
    if not single:
        q10, q90 = np.nanpercentile(Zf[:, :, k1000], [10, 90], axis=0)
        ax2.fill_between(xf, q10, q90, color="#b3122b", alpha=0.15, lw=0, label="members 10–90 %")
    ax2.plot(
        xf,
        np.nanmean(Zf[:, :, k1000], 0),
        color="#b3122b",
        lw=1.6,
        label=(name if single else "ensemble mean")
        + ("" if 1000.0 in corrected else " (analysis offset removed; drift not measured)" if not raw else " (raw)"),
    )
    ax2.axhline(0, color="#555", lw=0.8)
    ax2.axvline(0, color=INK, lw=1.0)
    ax2.set_xticks(ticks)
    ax2.set_xticklabels([f"{init + pd.Timedelta(days=t):%d %b}" for t in ticks], fontsize=8.5)
    ax2.set_xlim(X[0], X[-1])
    ax2.set_ylabel("sd (high = −AO)", fontsize=10, color=INK)
    # headroom for the key, so it does not sit on the observed line or under the bars; the key goes on the twin,
    # the top-most axes, so nothing draws over it
    lo, hi = ax2.get_ylim()
    ax2.set_ylim(lo, hi + 0.3 * (hi - lo))
    h1, l1 = ax2.get_legend_handles_labels()
    top = ax2
    if not single:
        top = ax2.twinx()
        top.bar(xf, frac100 * 100, width=0.8, color="#8c6d31", alpha=0.35, label="members with 100 hPa cap ≥ +1 sd (%)")
        top.set_ylim(0, 130)
        top.set_yticks([0, 20, 40, 60, 80, 100])
        top.set_ylabel("% of members, 100 hPa ≥ +1 sd", fontsize=9, color="#8c6d31")
    h2, l2 = top.get_legend_handles_labels() if top is not ax2 else ([], [])
    top.legend(h1 + h2, l1 + l2, fontsize=8.3, frameon=True, framealpha=0.9, edgecolor="none", ncol=4, loc="upper left")
    ax2.set_title(
        "Near the surface: the 1000 hPa polar cap (an Arctic Oscillation proxy)"
        + ("" if single else " and the lower stratosphere's weak-vortex share"),
        loc="left",
        fontsize=10.2,
        fontweight="bold",
        color=INK,
    )
    for a in (ax, ax2):
        for s in ("top", "right"):
            a.spines[s].set_visible(False)
    fig.text(
        0.07,
        0.012,
        f"Sources: {SOURCES[model]} · GEOS FP (NASA GMAO) · MERRA-2 scale (NASA GMAO)",
        fontsize=8.2,
        color=MUTED,
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=120, facecolor="white", pil_kwargs={"quality": 88, "method": 6})
    plt.close(fig)


def change(model: str, init_t: pd.Timestamp, levels, days_f, mean, nmem: int, out: Path) -> Path | None:
    """The newest run against the run a day earlier (12 h earlier when that one is not recorded), at the valid dates and
    levels both have: the run-to-run change of the dripping paint, from the earlier run's drip record (run_record.py
    capture drip keeps its whole field)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    import run_record as RR

    by = {pd.Timestamp(r["init"]): r for r in RR.runs("drip", model) if r.get("field")}
    t0 = next((t for t in (init_t - pd.Timedelta(hours=24), init_t - pd.Timedelta(hours=12)) if t in by), None)
    if t0 is None:
        print(f"  no {NAME[model]} run 12 or 24 h before {init_t:%Y-%m-%d %HZ} in the drip record: no change figure")
        return None
    f = by[t0]["field"]
    old = pd.DataFrame(
        np.array(f["mean"], float),
        index=(t0.normalize() + pd.to_timedelta(f["lead_h"], unit="h")).normalize(),
        columns=[float(x) for x in f["levels"]],
    )
    new = pd.DataFrame(np.asarray(mean, float), index=days_f, columns=levels)
    days = new.index.intersection(old.index)
    levs = [L for L in levels if L in old.columns]
    if len(days) < 3:
        return None
    D = (new.loc[days, levs] - old.loc[days, levs]).to_numpy()
    x = np.asarray((days - init_t.normalize()).days, float)
    p = np.array(levs)
    hours = int((init_t - t0) / pd.Timedelta(hours=1))
    name, run = NAME[model], "the run" if nmem == 1 else "the ensemble mean"
    fig = plt.figure(figsize=(13.4, 8.4), dpi=120)
    fig.text(0.07, 0.975, f"{name} · dripping paint, run to run: {init_t:%d %b %HZ} against {t0:%d %b %HZ}", ha="left",
             va="top", fontsize=15, fontweight="bold", color=INK)  # fmt: skip
    fig.text(0.07, 0.935, f"Shaded: the change in the standardised 65–90°N height since the run {hours} h earlier, at the "
             f"same valid dates ({run}, drift removed as on the forecast figure); red = the polar cap now higher, the "
             f"vortex weaker, than the earlier run said. Black: the newest run, every 0.6 sd.", ha="left", va="top",
             fontsize=9.4, color=MUTED, wrap=True)  # fmt: skip
    ax = fig.add_axes([0.07, 0.42, 0.84, 0.45])
    lv = np.arange(-1.6, 1.61, 0.2)
    cf = ax.contourf(x, p, D.T, levels=lv, cmap="RdBu_r", extend="both")
    cs = ax.contour(x, p, new.loc[days, levs].to_numpy().T, levels=np.arange(-3.0, 3.01, 0.6), colors=INK,
                    linewidths=0.7)  # fmt: skip
    ax.clabel(cs, fmt=lambda v: f"{v:+.1f}".replace("-", "−"), fontsize=7)
    _paxis(ax, levs)
    ticks = [int(v) for v in x if int(v) % 2 == 0]
    labels = [f"{init_t.normalize() + pd.Timedelta(days=t):%d %b}" for t in ticks]
    ax.set_xlim(x[0], x[-1])
    ax.set_xticks(ticks)
    ax.set_xticklabels(labels, fontsize=8.5)
    cax = fig.add_axes([0.925, 0.42, 0.012, 0.45])
    cb = fig.colorbar(cf, cax=cax, ticks=lv[::2])
    cb.set_label(f"change since {t0:%d %b %HZ}, sd (red = weaker vortex)", fontsize=9)
    cb.ax.tick_params(labelsize=8)
    ax2 = fig.add_axes([0.07, 0.08, 0.84, 0.25])
    for L, c in ((1.0, "#6b4c9a"), (10.0, "#b3122b"), (100.0, "#1f4b6e"), (1000.0, INK)):
        if L in levs:
            ax2.plot(x, D[:, levs.index(L)], color=c, lw=1.8, label=f"{L:g} hPa")
    ax2.axhline(0, color="#555", lw=0.8)
    ax2.set_xlim(x[0], x[-1])
    ax2.set_xticks(ticks)
    ax2.set_xticklabels(labels, fontsize=8.5)
    ax2.set_ylabel("change, sd", fontsize=10, color=INK)
    ax2.legend(fontsize=8.5, frameon=False, ncol=4, loc="upper left")
    ax2.set_title("The change at single levels", loc="left", fontsize=10.2, fontweight="bold", color=INK)
    for a in (ax, ax2):
        for sp in ("top", "right"):
            a.spines[sp].set_visible(False)
    path = out / f"{model}_drip_change.webp"
    fig.savefig(path, dpi=120, facecolor="white", pil_kwargs={"quality": 88, "method": 6})
    plt.close(fig)
    print(f"  change against {t0:%Y-%m-%d %HZ}: {np.nanmean(D[-5:, levs.index(10.0)]):+.2f} sd at 10 hPa over the last "
          f"five shared days -> {path.name}")  # fmt: skip
    return path


def _js(a, nd):
    """Rounded nested list with NaN -> null (the observed 1000 hPa cap is undefined on days the surface is underground
    across a whole latitude row, as in MERRA-2)."""
    a = np.asarray(a, float)
    return np.where(np.isfinite(a), np.round(a, nd), None).tolist()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=tuple(NAME))
    ap.add_argument("--date")
    ap.add_argument("--time", default="00")
    ap.add_argument("--out-dir")
    ap.add_argument("--history", default=str(REPO / "assets" / "sst" / "data" / "geosfp_cap_history.json"))
    ap.add_argument(
        "--days",
        type=int,
        choices=(15, 35),
        help="GEPS/GEFS: 35 (default, the 00Z extended run) or 15 (any cycle, from the shared strat_ens.py fetch)",
    )
    ap.add_argument("--cache", help="npz of the reduced member caps (reused if present)")
    ap.add_argument("--fetch-only", action="store_true")
    ap.add_argument("--measure-aifs-drift", action="store_true")
    ap.add_argument("--measure-drift", choices=tuple(DRIFT_FILE))
    ap.add_argument("--cycles", type=int, default=25, help="--measure-drift: how many 00Z cycles")
    ap.add_argument("--every", type=int, default=3, help="--measure-drift: days between them")
    a = ap.parse_args()
    if a.measure_aifs_drift or a.measure_drift:
        return measure_drift(a.measure_drift or "aifs", Path(a.history), a.cycles, a.every)
    if not a.model or not a.date or not a.out_dir:
        ap.error("--model, --date and --out-dir are required")
    init = pd.Timestamp(f"{a.date[:4]}-{a.date[4:6]}-{a.date[6:8]}")
    ref = Ref()
    cache = Path(a.cache) if a.cache else None
    if a.days == 15 and a.model in ("geps", "gefs"):
        import strat_ens as SE

        d = SE.load(a.model, a.date, f"{int(a.time):02d}", ("drip",))
        C, leads = d["caps"][SE.complete_members(d, "caps")].astype(float), list(SE.LEADS_DAILY)
        lv = [float(x) for x in d["lev_drip"]]
    elif cache and cache.exists():
        z = np.load(cache)
        C, leads = z["C"], [int(x) for x in z["leads"]]
        lv = levels_of(a.model)
    else:
        lv = levels_of(a.model)
        C, leads = {
            "geps": lambda: geps(a.date),
            "gefs": lambda: gefs(a.date),
            "aifs": lambda: aifs(a.date, a.time),
            "aifsc": lambda: aifs(a.date, a.time, members=False),
            "aifs1": lambda: aifs1(a.date, a.time),
            "ifs": lambda: ifs(a.date, a.time),
            "hres": lambda: hres(a.date, a.time),
        }[a.model]()
        if cache:
            np.savez_compressed(cache, C=C, leads=np.array(leads))
    if a.fetch_only:
        print(f"  fetched {C.shape} -> {cache}")
        return 0
    dr, note = {
        "geps": lambda: drift_geps(init, leads),
        "gefs": lambda: drift_gefs(init, leads, ref),
        "aifs": lambda: drift_aifs(init, leads, ref, None),
        "aifsc": lambda: drift_aifs(init, leads, ref, None),  # measured on the control itself
        "aifs1": lambda: drift_aifs(init, leads, ref, None, "aifs1"),  # its own, never AIFS-ENS's
        "ifs": lambda: drift_aifs(init, leads, ref, None, "ifs"),
        "hres": lambda: drift_aifs(init, leads, ref, None, "ifs"),  # the IFS-ENS drift (module docstring)
    }[a.model]()
    C = C[np.isfinite(C[:, 1:, :]).all(axis=(1, 2))]
    # observed tail first: it also measures each model's ANALYSIS offset from GEOS FP (hence from MERRA-2), which is
    # removed at the levels whose drift has not been measured. The 1000 hPa cap is the case that needs it: models
    # extrapolate heights below ground (Greenland) where GEOS FP and MERRA-2 leave the points out of the zonal mean, so
    # a model's 1000 hPa cap reads ~40 m (about 1 sd) low at analysis time - a definition, not a forecast.
    H = FP.load_history(Path(a.history))
    Hraw = H.copy()
    offsets, every_off = {}, {}  # the levels without a measured drift; every level (the raw figure's)
    for L in lv:
        diffs = []
        for li, h in enumerate(leads[:2]):  # the analysis and day 1
            v = init + pd.Timedelta(hours=h)
            if v in Hraw.index and np.isfinite(Hraw.loc[v, L]):
                o = FP.offset_at(pd.DatetimeIndex([v]))[0, LEVELS.index(L)]
                diffs.append(np.nanmean(C[:, li, lv.index(L)]) - (Hraw.loc[v, L] - o))
        if diffs:
            every_off[L] = float(np.mean(diffs))
            if L not in dr:
                offsets[L] = every_off[L]
                dr[L] = np.full(len(leads), offsets[L])
    days_f = pd.DatetimeIndex([init + pd.Timedelta(hours=h) for h in leads]).normalize()
    # forecast: drop lead 0 (the analysis is the observed tail), standardise per member after removing drift
    keep = np.array(leads) > 0
    leads_f = [h for h, k in zip(leads, keep) if k]
    days_f = days_f[keep]
    Zf = np.full((C.shape[0], len(leads_f), len(lv)), np.nan)
    Zraw = Zf.copy()  # the same with no drift removed, only each level's analysis offset (the page's drift switch)
    for k, L in enumerate(lv):
        d = dr.get(L)
        dd = d[keep] if d is not None else 0.0
        Zf[:, :, k] = (C[:, keep, k] - dd - ref.mean(days_f, L)) / ref.sd(days_f, L)
        Zraw[:, :, k] = (C[:, keep, k] - every_off.get(L, 0.0) - ref.mean(days_f, L)) / ref.sd(days_f, L)
    # observed tail
    H = H[(H.index < init) & (H.index >= init - pd.Timedelta(days=TAIL))]
    if len(H) < 20:
        raise SystemExit(f"GEOS FP tail too short ({len(H)} days)")
    H = H.asfreq("D").interpolate(limit=3)
    raw = H[lv].values - FP.offset_at(H.index)[:, [LEVELS.index(L) for L in lv]]
    Zt = np.column_stack([(raw[:, k] - ref.mean(H.index, L)) / ref.sd(H.index, L) for k, L in enumerate(lv)])
    frac100 = np.nanmean(Zf[:, :, lv.index(100.0)] >= 1.0, 0)
    corrected = set(dr) - set(offsets)
    name = NAME[a.model]
    out = Path(a.out_dir)
    out = out if out.is_absolute() else REPO / out
    for Z, tag in ((Zf, ""), (Zraw, "_raw")):
        render(
            a.model,
            init,
            leads_f,
            Z,
            corrected,
            H.index,
            Zt,
            np.nanmean(Z[:, :, lv.index(100.0)] >= 1.0, 0),
            out / f"{a.model}_drip{tag}.webp",
            note,
            C.shape[0],
            lv,
            hour=f"{int(a.time):02d}",
            raw=bool(tag),
        )
    mean = np.nanmean(Zf, 0)
    doc = {
        "model": name,
        "init": f"{init:%Y-%m-%d} {a.time}Z",
        "members": int(C.shape[0]),
        "levels": lv,
        "corrected_levels": sorted(corrected),
        "drift_source": note,
        "analysis_offset_only_m": {str(L): round(v, 1) for L, v in offsets.items()},
        "drift_m": {str(L): np.round(dr[L][keep], 1).tolist() for L in dr},
        "lead_h": leads_f,
        "forecast_mean_sd": _js(mean, 2),
        "member_sd": None if C.shape[0] == 1 else _js(np.nanstd(Zf, 0), 2),  # the spread (ssw_imprint's outlook)
        "frac100_ge1": None if C.shape[0] == 1 else _js(frac100, 3),
        "tail_days": [f"{d:%Y-%m-%d}" for d in H.index],
        "tail_sd": _js(Zt, 2),
    }
    (out / "data").mkdir(parents=True, exist_ok=True)
    (out / "data" / f"{a.model}_drip.json").write_text(json.dumps(doc, separators=(",", ":")))
    if a.days == 15 or a.model not in ("geps", "gefs"):  # the days 1-15 drips: the ones the drip record holds
        run = init + pd.Timedelta(hours=int(a.time))
        change(a.model, run, lv, days_f, mean, C.shape[0], out)
        if C.shape[0] > 1:  # an ensemble: how far down each member's anomaly reaches (the descent watch)
            import descent_watch as DW

            valid = [run + pd.Timedelta(hours=h) for h in leads_f]
            try:  # the drip above stands whatever becomes of the watch
                measured = corrected | measured_levels(a.model)
                DW.reach(a.model, run, lv, Zf, valid, measured, SOURCES[a.model], out / f"dwatch_reach_{a.model}.webp")
            except Exception as e:  # noqa: BLE001
                print(f"::warning::{name}: the descent watch's reach failed ({e!r})", flush=True)
    k10, k100, k1000 = lv.index(10.0), lv.index(100.0), lv.index(1000.0)
    for d0, d1 in ((1, 7), (8, 14), (15, 21), (22, 35)):
        m = (np.array(leads_f) / 24 >= d0) & (np.array(leads_f) / 24 <= d1)
        if m.any():
            print(
                f"  {name} days {d0}-{d1}: cap 10/100/1000 hPa {np.nanmean(mean[m, k10]):+.2f}/{np.nanmean(mean[m, k100]):+.2f}/"
                f"{np.nanmean(mean[m, k1000]):+.2f} sd"
                + ("" if C.shape[0] == 1 else f"; 100 hPa >= +1 sd in {100 * np.nanmean(frac100[m]):.0f} % of members")
            )
    print(
        f"  drift ({note}): "
        + ", ".join(f"{L:.0f} hPa d{leads[-1] // 24} {dr[L][-1]:+.0f} m" for L in sorted(corrected))
    )
    if offsets:
        print("  analysis offset only: " + ", ".join(f"{L:.0f} hPa {v:+.0f} m" for L, v in sorted(offsets.items())))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
