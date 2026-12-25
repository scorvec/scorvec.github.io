#!/usr/bin/env python3
"""The regional reflection index (Messori et al. 2022) in the ensembles that outlast an event, AIFS-SUBS to day 46,
GEFS and GEPS to day 35: skill on their past forecasts, and the figure.

The index and the event are reflection_index.py's: RI = z(Siberia) - z(Canada) of v*T* at 100 hPa, and an event is RI
above 1 for ten days or more with the Siberian flux upward and the Canadian downward on average over it. The 15-day
ensembles are too short to hold most events.

    python reflection_ext.py archive --year 2005 --out rf_2005.npz        reflection-rf.yml: the GEFS reforecast's boxes
    python reflection_ext.py s2s --month 12 --out s2s_12.npz              reflection-s2s.yml: the GEPS reforecast's
    python reflection_ext.py test --model aifssubs                        -> reference/reflection_aifssubs_skill.json
    python reflection_ext.py test --model gefs --parts rf_*.npz           -> reference/reflection_gefs_skill.json
    python reflection_ext.py live --model gefs --date 20261225 --npz boxes.npz --out-dir assets/gefs

archive the GEFSv12 reforecast's Wednesday starts of December to February (control and three members), 00 UTC of every
        lead day at 0.5 deg, byte-ranged from NOAA's bucket.
s2s     the GEPS reforecast's weekly starts of a month, twenty years, four members, at 1.5 deg.
test    those, or AIFS-SUBS's hindcast (release aifs-subs-hindcast-v1: ten weekly starts, 22 December to 23 February,
        twenty years, two members), against ERA5's 00 UTC boxes (reference/vt100_era5.nc). The drift is one number per
        box and week, the mean error over the other winters scaled down by what sampling explains of it. Weekly means
        are scored against the climatology, bootstrap over winters, false-discovery rate over the weeks
        (pacjet_subs.py's rules); the events by how often ERA5 had one when a member did and when it did not.
live    every member less the drift, in the weeks that passed: -> <model>_reflection.webp, data/<model>_reflection.json.
        Outside the test's start dates nothing is written.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), *(str(HERE.parent / d) for d in ("aifssubs", "gefs", "lib"))]
import heatflux100 as HF
import hindcast as HI

SERIES = HERE / "reference" / "vt100_era5.nc"
BOXES = ("sib", "can")
MODELS = {"aifssubs": ("AIFS-SUBS", 101), "gefs": ("GEFS", 31), "geps": ("GEPS", 21)}  # name, live members
RF_DAYS = range(1, 36)


def skill_file(model: str) -> Path:
    return HERE / "reference" / f"reflection_{model}_skill.json"


def in_season(model: str, init: pd.Timestamp) -> bool:
    """A start among the dates the model was tested on."""
    return init.month in (12, 1, 2) if model in ("gefs", "geps") else HI.start_weights(init, HI.STARTS) is not None


def days_of(init: pd.Timestamp, n: int) -> pd.DatetimeIndex:
    return pd.date_range(init + pd.Timedelta(days=1), periods=n)


def scale(clim, valid) -> tuple[np.ndarray, np.ndarray]:
    """ERA5's (day, box) mean and sd on the valid days."""
    return tuple(np.stack([HF.clim_at(clim, "nh", k, s, valid) for k in BOXES], -1) for s in ("mean", "sd"))


def weekly(x: np.ndarray) -> np.ndarray:
    """(..., day, box) -> (..., whole week, box)."""
    n = x.shape[-2] // 7
    return x[..., : 7 * n, :].reshape(*x.shape[:-2], n, 7, x.shape[-1]).mean(-2)


def daily_drift(d: np.ndarray, n: int) -> np.ndarray:
    """(week, box) -> (day, box), linear between the weeks' middles."""
    at = 4 + 7 * np.arange(len(d))
    return np.stack([np.interp(np.arange(1, n + 1), at, d[:, k]) for k in range(d.shape[1])], -1)


def event_onset(z: np.ndarray, mean: np.ndarray, sd: np.ndarray) -> int:
    """The day (from 0) the first event of a (day, box) standardised series starts, or -1."""
    ri, flux, run = z[:, 0] - z[:, 1], z * sd + mean, 0
    for j in range(len(ri) + 1):
        if j < len(ri) and ri[j] > HF.RI_THRESHOLD:
            run += 1
            continue
        if run >= HF.RI_DAYS and flux[j - run : j, 0].mean() > 0 > flux[j - run : j, 1].mean():
            return j - run
        run = 0
    return -1


def era5(clim) -> pd.DataFrame:
    """ERA5's 00 UTC boxes."""
    with xr.open_dataset(SERIES) as e:
        return pd.DataFrame({k: e[f"nh_{k}"].sel(hour=0).to_series() for k in BOXES})


def reforecast_member(start: str, mem: str) -> np.ndarray | None:
    """(day, box) v*T* of one GEFSv12 reforecast member, or None where a file or a day is missing."""
    import gefs_reforecast as RF

    where = {}
    for var in ("VGRD", "TMP"):
        for part, name in (("1-10", "pres_abv700mb"), ("10-35", "pres")):
            url = f"{RF.S3}/{start[:4]}/{start}00/{mem}/Days%3A{part}/{var.lower()}_{name}_{start}00_{mem}.grib2"
            try:
                rows = RF.index(url)
            except OSError:
                return None
            where |= {(var, fcst): (url, a, z) for a, z, level, fcst, v in rows if (v, level) == (var, "100 mb")}
    out = []
    for d in RF_DAYS:
        got = {}
        for var in ("VGRD", "TMP"):
            at = where.get((var, f"{24 * d} hour fcst"))
            if at is None:
                return None
            x = RF.decode(RF.get(at[0], at[1:]))
            got[var] = x[:: (len(x) - 1) // 360, :: x.shape[1] // 720]  # 0.25 deg to day 10
        lat, lon = np.linspace(90, -90, 361), np.arange(0, 360, 0.5)
        reg = HF.regional(lat, lon, got["VGRD"], got["TMP"])
        out.append([reg[k] for k in BOXES])
    return np.array(out)


def archive(a) -> int:
    import gefs_reforecast as RF

    starts = [s for s in RF.wednesdays(a.year) if int(s[4:6]) in (12, 1, 2)][: a.limit]
    jobs = [(s, m) for s in starts for m in RF.MEMBERS]
    with ThreadPoolExecutor(8) as pool:
        got = dict(zip(jobs, pool.map(lambda j: reforecast_member(*j), jobs), strict=True))
    keep = [s for s in starts if all(got[s, m] is not None for m in RF.MEMBERS)]
    print(f"{a.year}: {len(keep)} of {len(starts)} starts complete")
    np.savez_compressed(a.out, start=keep, x=np.array([[got[s, m] for m in RF.MEMBERS] for s in keep], "float32"))
    return 0


def s2s_month(a) -> int:
    """One month of GEPS reforecasts from the S2S archive (ECMWF Data Store): the winter of 2025/26's weekly issue dates,
    each with 2001-2020, the control and three members, days 1-35 -> the same file as archive()'s."""
    import os

    import cdsapi

    year = 2025 if a.month == 12 else 2026
    dates = [
        d for d in pd.date_range(f"{year}-{a.month:02d}-01", periods=31) if d.month == a.month and d.dayofweek == 3
    ]
    days = [f"{d:%d}" for d in dates]
    grib = Path(a.out).with_suffix(".grib")
    cdsapi.Client(url="https://ecds.ecmwf.int/api", key=os.environ["CDSAPI_KEY"]).retrieve(
        "s2s-reforecasts",
        {
            "origin": "eccc",
            "year": str(year),
            "month": f"{a.month:02d}",
            "day": days,
            "time": "00:00",
            "hyear": [str(y) for y in range(2001, 2021)],
            "hmonth": f"{a.month:02d}",
            "hday": days,
            "level_type": "pressure",
            "level_value": ["100_hpa"],
            "variable": ["v_component_of_wind", "temperature"],
            "forecast_type": ["control_forecast", "perturbed_forecast"],
            "leadtime_hour": [str(24 * d) for d in RF_DAYS],
            "area": [75, -180, 45, 180],
            "data_format": "grib",
        },
        str(grib),
    )
    start, x = s2s_boxes(grib)
    print(f"month {a.month}: {len(start)} starts of {20 * len(days)} complete")
    np.savez_compressed(a.out, start=start, x=x)
    return 0


def s2s_boxes(path: Path, v: str = "v") -> tuple[list[str], np.ndarray]:
    """(starts, (start, member, day, box) v*T*) of an S2S file, the starts with every member and day."""
    import eccodes as ec

    half, got = {}, {}
    with open(path, "rb") as f:
        while (g := ec.codes_grib_new_from_file(f)) is not None:
            name, day = ec.codes_get(g, "shortName"), int(ec.codes_get(g, "endStep")) // 24
            key = str(ec.codes_get(g, "dataDate")), int(ec.codes_get(g, "number")), day
            if int(ec.codes_get(g, "level")) == 100 and name in (v, "t"):
                shape = ec.codes_get(g, "Nj"), ec.codes_get(g, "Ni")
                lat, lon = (np.unique(ec.codes_get_array(g, k)) for k in ("distinctLatitudes", "distinctLongitudes"))
                if len(lon) * (lon[1] - lon[0]) < 359.9 or ec.codes_get(g, "jScansPositively"):
                    raise ValueError("not whole circles from north to south")
                x = ec.codes_get_values(g).reshape(shape)
                first = ec.codes_get(g, "longitudeOfFirstGridPointInDegrees")
                half.setdefault(key, {})[name] = x
                if len(half[key]) == 2:
                    pair = half.pop(key)
                    lons = first + (lon[1] - lon[0]) * np.arange(shape[1])
                    once = slice(0, round(360 / (lon[1] - lon[0])))  # a request to 180 may repeat 180 W
                    reg = HF.regional(lat[::-1], lons[once], pair[v][:, once], pair["t"][:, once])
                    got[key] = [reg[k] for k in BOXES]
            ec.codes_release(g)
    members = sorted({k[1] for k in got})
    days = range(1, 36)
    keep = [s for s in sorted({k[0] for k in got}) if all((s, m, d) in got for m in members for d in days)]
    return keep, np.array([[[got[s, m, d] for d in days] for m in members] for s in keep], "float32")


def past(a) -> tuple[list[pd.Timestamp], np.ndarray]:
    """(starts, (start, member, day, box) v*T*) of the model's past forecasts."""
    if a.parts:
        parts = [np.load(p) for p in sorted(a.parts)]
        parts = [p for p in parts if len(p["start"])]
        return [pd.Timestamp(str(s)) for p in parts for s in p["start"]], np.concatenate([p["x"] for p in parts])
    import drift_test as DT
    import tail_test as TT

    inits = [pd.Timestamp(f"{y}-{md[:2]}-{md[2:]}") for md in HI.STARTS for y in HI.YEARS]

    def one(init):
        z = TT.arrays(f"{DT.RELEASE}hc_{init:%m%d}_{init.year}.npz", [f"s_hfr_{k}" for k in BOXES])
        return np.stack([z[f"s_hfr_{k}"] for k in BOXES], -1)

    with ThreadPoolExecutor(8) as pool:
        return inits, np.stack(list(pool.map(one, inits)))


def test(a) -> int:
    sys.path.insert(0, str(HERE.parent / "mjo" / "src"))
    import hadley_slp_ref as R
    from pacjet_subs import shrunk

    clim = xr.open_dataset(HF.CLIM).load()
    obs = era5(clim)
    inits, raw = past(a)
    raw, days, live_members = raw.astype("float64"), raw.shape[2], MODELS[a.model][1]
    norm = [scale(clim, days_of(i, days)) for i in inits]
    m, s = (np.stack([n[k] for n in norm]) for k in (0, 1))
    f = (raw - m[:, None]) / s[:, None]
    o = (np.stack([obs.reindex(days_of(i, days)).values for i in inits]) - m) / s
    starts = pd.DatetimeIndex(inits)
    winter = (starts.year + (starts.month >= 7)).to_numpy()
    err = weekly(f.mean(1)) - weekly(o)
    cv = np.stack([shrunk(err[winter != y], winter[winter != y]) for y in winter])
    names, block = np.unique(winter, return_inverse=True)
    rng = np.random.default_rng(1)
    counts = np.stack([np.bincount(x, minlength=names.size) for x in rng.integers(0, names.size, (R.BOOT, names.size))])
    doc = {
        "starts": len(inits),
        "winters": int(names.size),
        "members": int(f.shape[1]),
        "live_members": live_members,
        "score": "MSSS of the weekly mean against ERA5's climatology, made fair for the live ensemble",
        "cross_validation": "drift refitted without the start's winter",
        "drift": dict(zip(BOXES, np.round(shrunk(err, winter).T, 3).tolist(), strict=True)),
        "targets": {},
    }
    ri = lambda x: x[..., 0] - x[..., 1]  # noqa: E731
    parts = {"ri": ri, "sib": lambda x: x[..., 0], "can": lambda x: x[..., 1]}
    score = {}
    for k, pick in parts.items():
        fair = (1 / f.shape[1] - 1 / live_members) * pick(weekly(f)).var(1, ddof=1)
        score[k] = R.skill_test(pick(err - cv) ** 2 - fair, pick(weekly(o)) ** 2, block, names.size, counts)
    passed = R.bh(np.concatenate([score[k][3] for k in parts])).reshape(len(parts), -1)
    for n, (k, pick) in enumerate(parts.items()):
        ok = passed[n] & (score[k][0] >= R.MIN_SKILL)
        x, y = pick(err - cv + weekly(o)), pick(weekly(o))
        doc["targets"][k] = {
            "show": int(np.argmin(np.r_[ok, False])),
            "msss": np.round(score[k][0], 3).tolist(),
            "ci": np.round([score[k][1], score[k][2]], 3).tolist(),
            "p": np.round(score[k][3], 4).tolist(),
            "correlation": [round(float(np.corrcoef(x[:, w], y[:, w])[0, 1]), 3) for w in range(x.shape[1])],
        }
        print(k, json.dumps(doc["targets"][k]))
    had = np.array([event_onset(o[i], m[i], s[i]) >= 0 for i in range(len(o))])
    said = np.array([[event_onset(q - daily_drift(cv[i], days), m[i], s[i]) >= 0 for q in f[i]] for i in range(len(f))])

    def gap(i):
        h = np.repeat(had[i][:, None], said.shape[1], 1)
        return h[said[i]].mean() - h[~said[i]].mean()

    everyone = np.arange(len(had))
    draws = [
        gap(np.concatenate([everyone[block == b] for b in rng.integers(0, names.size, names.size)]))
        for _ in range(2000)
    ]
    h = np.repeat(had[:, None], said.shape[1], 1)
    doc["events"] = {
        "era5": round(float(had.mean()), 3),
        "model": round(float(said.mean()), 3),
        "era5_when_member_has": round(float(h[said].mean()), 3),
        "era5_when_member_has_not": round(float(h[~said].mean()), 3),
        "difference_ci": np.round(np.nanpercentile(draws, [2.5, 97.5]), 3).tolist(),
    }
    print(json.dumps(doc["events"]), json.dumps(doc["drift"]))
    skill_file(a.model).write_text(json.dumps(doc, indent=1) + "\n")
    return 0


def usual(obs: pd.DataFrame, clim, init: pd.Timestamp, days: int) -> dict:
    """ERA5's winters over the `days` after the start's date, starts up to 10 days either side of it counted too: the share
    with an event, and the share whose first event starts in each week."""
    first = []
    for y in range(obs.index[0].year, obs.index[-1].year + 1):
        for off in range(-10, 11, 5):
            v = days_of(pd.Timestamp(y, init.month, min(init.day, 28)) + pd.Timedelta(days=off), days)
            x = obs.reindex(v).values
            if np.isfinite(x).all():
                m, s = scale(clim, v)
                first.append(event_onset((x - m) / s, m, s))
    first = np.array(first)
    return {"share": float((first >= 0).mean()), "weeks": by_week(first, days)}


def by_week(first: np.ndarray, days: int) -> list[float]:
    return [round(float(((first >= 7 * w) & (first < 7 * w + 7)).mean()), 3) for w in range(days // 7)]


def members(path: Path, init: pd.Timestamp, clim, skill: dict) -> tuple[np.ndarray, np.ndarray]:
    """(the run's standardised (member, day, box) less the drift, the day each member's first event starts or -1)."""
    with np.load(path) as f:
        raw = np.stack([f[f"hfr_{k}"] for k in BOXES], -1).astype("float64")
    m, s = scale(clim, days_of(init, raw.shape[1]))
    z = (raw - m) / s - daily_drift(np.array([skill["drift"][k] for k in BOXES]).T, raw.shape[1])
    return z, np.array([event_onset(q, m, s) for q in z])


def live(a) -> int:
    """The run of --date, and its events beside those of the earlier runs whose reductions lie in the same folder or
    whose shares the last figure's data kept."""
    import reflection_index as RX

    init, skill = pd.Timestamp(a.date), json.loads(skill_file(a.model).read_text())
    if not in_season(a.model, init):
        print(f"{init:%Y-%m-%d} is outside the start dates tested: nothing drawn")
        return 0
    clim = xr.open_dataset(HF.CLIM).load()
    z, first = members(a.npz, init, clim, skill)
    out = Path(a.out_dir)
    data = out / "data" / f"{a.model}_reflection.json"
    runs = json.loads(data.read_text())["runs"] if data.exists() else {}
    for p in a.npz.parent.glob(f"{a.npz.stem[:-8]}*.npz"):
        day = pd.Timestamp(p.stem[-8:])
        if day < init and f"{day:%Y-%m-%d}" not in runs and in_season(a.model, day):
            runs[f"{day:%Y-%m-%d}"] = round(float((members(p, day, clim, skill)[1] >= 0).mean()), 3)
    runs[f"{init:%Y-%m-%d}"] = round(float((first >= 0).mean()), 3)
    since = f"{init - pd.Timedelta(days=9):%Y-%m-%d}"
    doc = {
        "model": a.model,
        "init": f"{init:%Y-%m-%d}",
        "members": len(z),
        "to": f"{days_of(init, z.shape[1])[-1]:%Y-%m-%d}",
        "events": int((first >= 0).sum()),
        "weeks": by_week(first, z.shape[1]),
        "usual": usual(era5(clim), clim, init, z.shape[1]),
        "runs": {k: v for k, v in sorted(runs.items()) if since <= k <= f"{init:%Y-%m-%d}"},
        "generated": f"{dt.datetime.now(dt.UTC):%Y-%m-%dT%H:%MZ}",
    }
    data.parent.mkdir(parents=True, exist_ok=True)
    figure(doc, z, RX.analysis(clim), skill, out / f"{a.model}_reflection.webp")
    data.write_text(json.dumps(doc, separators=(",", ":")) + "\n")
    print(json.dumps(doc))
    return 0


def figure(doc: dict, z: np.ndarray, obs: pd.DataFrame, skill: dict, out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import house
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt
    from palette import MODEL

    house.apply()
    colour, init = MODEL[doc["model"]], pd.Timestamp(doc["init"])
    fig = plt.figure(figsize=(14.2, 9.4), dpi=112)
    left = fig.add_gridspec(
        3, 1, left=0.06, right=0.655, top=0.84, bottom=0.07, hspace=0.42, height_ratios=[1.35, 1, 1]
    )
    right = fig.add_gridspec(2, 1, left=0.735, right=0.985, top=0.84, bottom=0.07, hspace=0.42)
    x0 = init - pd.Timedelta(days=21)
    seen = obs[(obs.index >= x0) & (obs.index <= init)]
    valid = days_of(init, z.shape[1])
    rows = (
        ("ri", z[..., 0] - z[..., 1], "ri", "Reflection index: Siberia minus Canada"),
        ("sib", z[..., 0], "z_sib", "Siberia: above zero, more wave energy going up than normal"),
        ("can", z[..., 1], "z_can", "Canada: below zero, less going up than normal, or waves coming back down"),
    )
    d = min(skill["targets"][k]["show"] for k, *_ in rows) * 7  # the weeks in which all three passed
    for n, (k, x, col, title) in enumerate(rows):
        ax = fig.add_subplot(left[n])
        ax.axhline(0, color=house.MUTED, lw=1.0)
        if k == "ri":
            ax.axhline(HF.RI_THRESHOLD, color="#b3122b", lw=1.4, ls="--")
            ax.text(x0, HF.RI_THRESHOLD, " event level", color="#b3122b", fontsize=10, va="bottom")
        for lo, hi, alpha in ((10, 90, 0.16), (25, 75, 0.24)):
            ax.fill_between(valid[:d], *np.percentile(x[:, :d], (lo, hi), axis=0), color=colour, alpha=alpha, lw=0)
        ax.plot(valid[:d], x[:, :d].mean(0), color=colour, lw=2.8)
        ax.plot(seen.index, seen[col], color=house.INK, lw=2.4)
        ax.axvline(init, color=house.MUTED, lw=1)
        ax.set_xlim(x0, valid[d - 1])
        ax.xaxis.set_major_locator(mdates.WeekdayLocator(byweekday=mdates.MO, interval=1))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%-d %b"))
        ax.set_ylabel("sd")
        ax.set_title(title, loc="left", fontsize=11.5, fontweight="bold")
    wk = d // 7
    ax = fig.add_subplot(right[0])
    at = np.arange(wk)
    ax.bar(at, 100 * np.array(doc["weeks"][:wk]), width=0.62, color=colour)
    ax.axhline(100 * np.mean(doc["usual"]["weeks"][:wk]), color=house.INK, lw=2.6)
    ax.set_xticks(at, [f"from\n{valid[7 * w]:%-d %b}" for w in at], fontsize=9.5)
    ax.set_ylabel("% of members")
    ax.set_ylim(0, 1.2 * max(5, 100 * max(doc["weeks"][:wk] + doc["usual"]["weeks"][:wk])))
    ax.set_title("When the event starts\n(black: past winters)", loc="left", fontsize=11.5, fontweight="bold")
    ax = fig.add_subplot(right[1])
    days, share = list(doc["runs"]), 100 * np.array(list(doc["runs"].values()))
    at = np.arange(len(days))
    ax.bar(at, share, width=0.62, color=[colour if d == doc["init"] else house.MUTED for d in days])
    for i, v in zip(at, share, strict=True):
        ax.text(i, 1.5, f"{v:.0f}%", ha="center", va="bottom", fontsize=12, fontweight="bold", color="white")
    ax.axhline(100 * doc["usual"]["share"], color=house.INK, lw=2.6)
    ax.set_xticks(at, [f"{pd.Timestamp(d):%-d %b}" for d in days])
    ax.set_xlim(-0.6, max(len(days), 4) - 0.4)
    ax.set_ylim(0, max(60, 1.2 * share.max()))
    ax.set_ylabel("% of members")
    ax.set_title("With an event, by run\n(black: past winters)", loc="left", fontsize=11.5, fontweight="bold")
    fig.text(
        0.06,
        0.965,
        f"Wave reflection over North America: {MODELS[doc['model']][0]}, {init:%-d %b %Y}",
        fontsize=17,
        fontweight="bold",
        va="top",
    )
    fig.text(
        0.06, 0.92, f"{doc['events']} of {doc['members']} members have a reflection event by {pd.Timestamp(doc['to']):%-d %b}; "
        f"about {100 * doc['usual']['share']:.0f} % of past winters had one in these weeks.", fontsize=12, color=house.INK2, va="top",
    )  # fmt: skip
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=112, facecolor="white", pil_kwargs={"quality": 88, "method": 6})
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("archive")
    s.add_argument("--year", type=int, required=True)
    s.add_argument("--limit", type=int)
    s.add_argument("--out", required=True)
    s = sub.add_parser("s2s")
    s.add_argument("--month", type=int, choices=(12, 1, 2), required=True)
    s.add_argument("--out", required=True)
    s = sub.add_parser("test")
    s.add_argument("--model", choices=MODELS, required=True)
    s.add_argument("--parts", nargs="+")
    s = sub.add_parser("live")
    s.add_argument("--model", choices=MODELS, required=True)
    s.add_argument("--date", required=True)
    s.add_argument("--npz", type=Path, required=True)
    s.add_argument("--out-dir", required=True)
    a = ap.parse_args()
    return {"archive": archive, "s2s": s2s_month, "test": test, "live": live}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
