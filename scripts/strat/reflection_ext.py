#!/usr/bin/env python3
"""The regional reflection index (Messori et al. 2022) in the ensembles that outlast an event, AIFS-SUBS to day 46 and
GEFS to day 35: skill on their past forecasts, and the figure.

The index and the event are reflection.py's: 15-day means of the two boxes' v*T* at 100 hPa, so each forecast is joined to
the analysed days before its start and its index stops a week before its last day. The 15-day ensembles are too short to
hold most events. An event is Messori et al.'s; whether the vortex stays strong and whole in it is judged member by member, from each one's own 10 hPa map
every day, its winds less their drift.

    python reflection_ext.py archive --year 2005 --out rf_2005.npz        reflection-rf.yml: the GEFS reforecast's boxes
    python reflection_ext.py test --model aifssubs                        -> reference/reflection_aifssubs_skill.json
    python reflection_ext.py test --model gefs --parts rf_*.npz           -> reference/reflection_gefs_skill.json
    python reflection_ext.py live --model gefs --date 20261225 --npz boxes.npz --out-dir assets/gefs

archive the GEFSv12 reforecast's Wednesday starts of December to February (control and three members), 00 UTC of every
        lead day at 0.5 deg, and the 10 hPa wind at 60N and height, byte-ranged from NOAA's bucket.
test    those, or AIFS-SUBS's hindcast (release aifs-subs-hindcast-v1: ten weekly starts, 22 December to 23 February,
        twenty years, two members), against ERA5's boxes. The drift is one number per box (and vortex wind) and week, the mean error over
        the other winters scaled down by what sampling explains of it. Weekly means of the index are scored against
        the climatology of the day, bootstrap over winters, false-discovery rate over the weeks (pacjet_subs.py's
        rules); the events by how often ERA5 had one when a member did and when it did not.
live    every member less the drift, in the weeks that passed: -> <model>_reflection.webp, data/<model>_reflection.json,
        <model>_reflection_daily.webp, the days the index is made of, each by itself on the index's scale,
        and <model>_reflection_vortex.webp, the vortex of every member with an event, and what it does.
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
import gefs_daily as GD
import reflection as RI
import vortex_shape as VS

BOXES = RI.BOXES
VORTEX_FILES = {"aifssubs": ("aifssubs2", "aifssubs_z10"), "gefs": ("gefs2", "gefs2")}  # members' scalars, 10 hPa maps
PALE = 0.38  # the bars of every event, behind those with a strong vortex
DRIFTS = 2  # the drift is taken off the first two of RI.MEASURED, the two winds
VERDICTS = {  # RI.VERDICTS: label, colour
    "event": ("vortex stays strong, at most stretched", "#1b7f4b"),
    "weak": ("vortex weakens", "#8a8378"),
    "moved": ("vortex shifts off the pole", "#e39b3c"),
    "split": ("vortex splits", "#a3262a"),
    "near": ("close to a sudden warming", "#8d6cab"),
    "warming": ("sudden warming", "#4b3b66"),
}
MODELS = {"aifssubs": ("AIFS-SUBS", 101), "gefs": ("GEFS", 31)}  # name, live members
RF_DAYS = range(1, 36)
RULE = [
    "published, strong",
    RI.SMOOTH,
    RI.EDGE,
    RI.CALM,
    RI.FLOOR,
]  # earlier runs' shares are kept only while they mean the same


def skill_file(model: str) -> Path:
    return HERE / "reference" / f"reflection_{model}_skill.json"


def in_season(model: str, init: pd.Timestamp) -> bool:
    """A start among the dates the model was tested on."""
    return init.month in (12, 1, 2) if model == "gefs" else HI.start_weights(init, HI.STARTS) is not None


def days_of(init: pd.Timestamp, n: int) -> pd.DatetimeIndex:
    return pd.date_range(init + pd.Timedelta(days=1), periods=n)


def weekly(x: np.ndarray) -> np.ndarray:
    """(..., day, box) -> (..., whole week, box)."""
    n = x.shape[-2] // 7
    return x[..., : 7 * n, :].reshape(*x.shape[:-2], n, 7, x.shape[-1]).mean(-2)


def daily_drift(d: np.ndarray, n: int) -> np.ndarray:
    """(week, box) -> (day, box), linear between the weeks' middles."""
    at = 4 + 7 * np.arange(len(d))
    return np.stack([np.interp(np.arange(1, n + 1), at, d[:, k]) for k in range(d.shape[1])], -1)


def less_drift(v: np.ndarray, drift: np.ndarray) -> np.ndarray:
    """(member, day, RI.MEASURED) with the drift (week, DRIFTS) taken off its first DRIFTS."""
    v = v.copy()
    v[..., :DRIFTS] -= daily_drift(drift, v.shape[1])
    return v


def vortex_of(f, z10: np.ndarray) -> np.ndarray:
    """(member, day, RI.MEASURED) of a reduction's scalars and its members' 10 hPa maps (member, day, VS.LAT, VS.LON)."""
    wind = f["s"][:, [str(x) for x in f["scalars"]].index("u6010N")]
    shape = VS.numbers(z10.reshape(-1, *z10.shape[2:]).astype("float64")).reshape(*z10.shape[:2], -1)
    return np.concatenate([wind[..., None], shape], -1)


def usual_boxes(clim, valid, scale) -> np.ndarray:
    """ERA5's 1991-2020 mean of each box on the valid days, standardised as the index is."""
    return (np.stack([HF.clim_at(clim, "nh", k, "mean", valid) for k in BOXES], -1) - scale[0]) / scale[1]


def reforecast_member(start: str, mem: str) -> np.ndarray | None:
    """(day, BOXES and RI.MEASURED) of one GEFSv12 reforecast member, or None where a file or a day is missing."""
    import gefs_reforecast as RF

    where = {}
    for var, height in (("VGRD", "100 mb"), ("TMP", "100 mb"), ("UGRD", "10 mb"), ("HGT", "10 mb")):
        for part, name in (("1-10", "pres_abv700mb"), ("10-35", "pres")):
            url = f"{RF.S3}/{start[:4]}/{start}00/{mem}/Days%3A{part}/{var.lower()}_{name}_{start}00_{mem}.grib2"
            try:
                rows = RF.index(url)
            except OSError:
                return None
            where |= {(var, fcst): (url, a, z) for a, z, level, fcst, v in rows if (v, level) == (var, height)}
    out = []
    for d in RF_DAYS:
        got = {}
        for var in ("VGRD", "TMP", "UGRD", "HGT"):
            at = where.get((var, f"{24 * d} hour fcst"))
            if at is None:
                return None
            x = RF.decode(RF.get(at[0], at[1:]))
            got[var] = x[:: (len(x) - 1) // 360, :: x.shape[1] // 720]  # 0.25 deg to day 10
        lat, lon = np.linspace(90, -90, 361), np.arange(0, 360, 0.5)
        reg = HF.regional(lat, lon, got["VGRD"], got["TMP"])
        shape = VS.numbers(got["HGT"][None, : 3 * len(VS.LAT) : 3, ::3])[0]
        out.append([*(reg[k] for k in BOXES), got["UGRD"][60].mean(), *shape])  # row 60: 60N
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


def past(a) -> tuple[list[pd.Timestamp], np.ndarray]:
    """(starts, (start, member, day, BOXES and RI.MEASURED)) of the model's past forecasts."""
    if a.model == "gefs":
        parts = [np.load(p) for p in sorted(a.parts)]
        parts = [p for p in parts if len(p["start"])]
        return [pd.Timestamp(str(s)) for p in parts for s in p["start"]], np.concatenate([p["x"] for p in parts])
    import drift_test as DT
    import tail_test as TT

    inits = [pd.Timestamp(f"{y}-{md[:2]}-{md[2:]}") for md in HI.STARTS for y in HI.YEARS]

    def one(init):
        want = ["s", "scalars", "n_zg10", *(f"s_hfr_{k}" for k in BOXES)]
        z = TT.arrays(f"{DT.RELEASE}hc_{init:%m%d}_{init.year}.npz", want)
        flux = np.stack([z[f"s_hfr_{k}"] for k in BOXES], -1)
        return np.concatenate([flux, vortex_of(z, GD.unpack("zg10", z["n_zg10"]))], -1)

    with ThreadPoolExecutor(8) as pool:
        return inits, np.stack(list(pool.map(one, inits)))


def test(a) -> int:
    sys.path.insert(0, str(HERE.parent / "mjo" / "src"))
    import hadley_slp_ref as R
    from pacjet_subs import shrunk

    clim = xr.open_dataset(HF.CLIM).load()
    obs, vortex = RI.era5_boxes(), RI.vortex()
    scale = RI.norm(obs)
    inits, raw = past(a)
    raw, days, live_members = raw.astype("float64"), raw.shape[2], MODELS[a.model][1]
    raw, vort = raw[..., :2], raw[..., 2:]
    true_vort = np.stack([vortex[list(RI.MEASURED)].reindex(days_of(i, days)).values for i in inits])
    true = np.stack([obs.reindex(days_of(i, days)).values for i in inits])
    starts = pd.DatetimeIndex(inits)
    winter = (starts.year + (starts.month >= 7)).to_numpy()
    err = weekly(raw.mean(1) - true) / scale[1]
    cv = np.stack([shrunk(err[winter != y], winter[winter != y]) for y in winter])
    err_vort = weekly((vort.mean(1) - true_vort)[..., :DRIFTS])
    cv_vort = np.stack([shrunk(err_vort[winter != y], winter[winter != y]) for y in winter])
    # the index of each start, member by member and in ERA5, from RI.BEFORE days before day 1
    f = np.stack([RI.joined(obs, days_of(i, 1)[0], x - daily_drift(d, days) * scale[1], scale)
                  for i, x, d in zip(inits, raw, cv, strict=True)])  # fmt: skip
    o = np.stack([RI.joined(obs, days_of(i, 1)[0], x, scale) for i, x in zip(inits, true, strict=True)])
    fw = np.stack([RI.joined_vortex(vortex, days_of(i, 1)[0], less_drift(x, d))
                   for i, x, d in zip(inits, vort, cv_vort, strict=True)])  # fmt: skip
    ow = np.stack(
        [RI.joined_vortex(vortex, days_of(i, 1)[0], x[None])[0] for i, x in zip(inits, true_vort, strict=True)]
    )
    clm = np.stack([usual_boxes(clim, days_of(i, days - RI.HALF), scale) for i in inits])
    wf, wo = weekly(f[:, :, RI.BEFORE :]), weekly(o[:, RI.BEFORE :])
    wc = weekly(clm)
    names, block = np.unique(winter, return_inverse=True)
    rng = np.random.default_rng(1)
    counts = np.stack([np.bincount(x, minlength=names.size) for x in rng.integers(0, names.size, (R.BOOT, names.size))])
    doc = {
        "starts": len(inits),
        "winters": int(names.size),
        "members": int(f.shape[1]),
        "live_members": live_members,
        "score": "MSSS of the index's weekly mean against ERA5's climatology of the day, made fair for the live ensemble",
        "cross_validation": "drift refitted without the start's winter",
        "drift": dict(zip(BOXES, np.round(shrunk(err, winter).T, 3).tolist(), strict=True))
        | {"vortex": np.round(shrunk(err_vort, winter), 2).tolist()},
        "targets": {},
    }
    parts = {"ri": RI.index, "sib": lambda x: x[..., 0], "can": lambda x: x[..., 1]}
    score = {}
    for k, pick in parts.items():
        fair = (1 / f.shape[1] - 1 / live_members) * pick(wf).var(1, ddof=1)
        score[k] = R.skill_test(pick(wf.mean(1) - wo) ** 2 - fair, pick(wo - wc) ** 2, block, names.size, counts)
    passed = R.bh(np.concatenate([score[k][3] for k in parts])).reshape(len(parts), -1)
    for n, (k, pick) in enumerate(parts.items()):
        ok = passed[n] & (score[k][0] >= R.MIN_SKILL)
        x, y = pick(wf.mean(1) - wc), pick(wo - wc)
        doc["targets"][k] = {
            "show": int(np.argmin(np.r_[ok, False])),
            "msss": np.round(score[k][0], 3).tolist(),
            "ci": np.round([score[k][1], score[k][2]], 3).tolist(),
            "p": np.round(score[k][3], 4).tolist(),
            "correlation": [round(float(np.corrcoef(x[:, w], y[:, w])[0, 1]), 3) for w in range(x.shape[1])],
        }
        print(k, json.dumps(doc["targets"][k]))
    first = np.array([firsts(x, w) for x, w in zip(RI.index(o), ow, strict=True)])  # (start, any or strong)
    told = np.array([[firsts(x, w) for x, w in zip(q, v, strict=True)] for q, v in zip(RI.index(f), fw, strict=True)])
    for n, k in enumerate(("events", "events_strong")):
        doc[k] = hits(first[:, n], told[..., n] != RI.NO_EVENT, block, rng)
        print(k, json.dumps(doc[k]))
    print(json.dumps(doc["drift"]))
    skill_file(a.model).write_text(json.dumps(doc, indent=1) + "\n")
    return 0


def firsts(ri: np.ndarray, v: np.ndarray) -> tuple[int, int]:
    """RI.first_of the reflection events, and of those with a strong vortex."""
    return RI.first_of(RI.published(ri), RI.BEFORE), RI.first_of(RI.spells(ri, v), RI.BEFORE)


def hits(first: np.ndarray, said: np.ndarray, block: np.ndarray, rng) -> dict:
    """How often ERA5 had an event (its first by start, RI.first_of) when a member did (start, member) and when it did
    not, the difference resampled over the winters `block`."""
    had, new = first != RI.NO_EVENT, first != RI.UNDER_WAY  # new: none under way at the start
    h = np.repeat(had[:, None], said.shape[1], 1)

    def gap(i):
        return h[i][said[i]].mean() - h[i][~said[i]].mean()

    everyone, winters = np.arange(len(had)), block.max() + 1
    draws = [
        gap(np.concatenate([everyone[block == b] for b in rng.integers(0, winters, winters)])) for _ in range(2000)
    ]
    return {
        "era5": round(float(had.mean()), 3),
        "model": round(float(said.mean()), 3),
        "era5_when_member_has": round(float(h[said].mean()), 3),
        "era5_when_member_has_not": round(float(h[~said].mean()), 3),
        "starts_without_one_under_way": [round(float(h[new][k[new]].mean()), 3) for k in (said, ~said)],
        "difference_ci": np.round(np.nanpercentile(draws, [2.5, 97.5]), 3).tolist(),
    }


def usual(obs: pd.DataFrame, vortex: pd.DataFrame, scale, init: pd.Timestamp, days: int) -> dict:
    """ERA5's winters over the `days` after the start's date, starts up to 10 days either side of it counted too: the share
    with an event, with one already under way and with one while the vortex stays strong, and the share whose first event
    starts in each week."""
    first = []
    for y in range(obs.index[0].year + 1, obs.index[-1].year + 1):
        for off in range(-10, 11, 5):
            v = days_of(pd.Timestamp(y, init.month, min(init.day, 28)) + pd.Timedelta(days=off), days)
            x = obs.reindex(v).values
            w = vortex[list(RI.MEASURED)].reindex(v).values
            if np.isfinite(x).all() and np.isfinite(w).all():
                ri = RI.index(RI.joined(obs, v[0], x, scale))
                first.append(firsts(ri, RI.joined_vortex(vortex, v[0], w[None])[0]))
    return shares(np.array(first), days)


def shares(first: np.ndarray, days: int) -> dict:
    """The shares of the (case, 2) `firsts` with an event, by when it starts; `strong`, with one while the vortex stays
    strong, and `strong_weeks`, under way and by week, how many of each bar those are."""
    onset, strong = first[:, 0], first[:, 1] != RI.NO_EVENT
    at = [onset == RI.UNDER_WAY, *((onset >= 7 * w) & (onset < 7 * w + 7) for w in range((days - RI.HALF) // 7))]
    return {
        "share": round(float((onset != RI.NO_EVENT).mean()), 3),
        "strong": round(float(strong.mean()), 3),
        "under_way": round(float(at[0].mean()), 3),
        "weeks": [round(float(x.mean()), 3) for x in at[1:]],
        "strong_weeks": [round(float((x & strong).mean()), 3) for x in at],
    }


def fluxes(path: Path, scale, skill: dict) -> np.ndarray:
    """The run's (member, day, box) less the drift, K m/s."""
    with np.load(path) as f:
        raw = np.stack([f[f"hfr_{k}"] for k in BOXES], -1).astype("float64")
    return raw - daily_drift(np.array([skill["drift"][k] for k in BOXES]).T, raw.shape[1]) * scale[1]


def members(path: Path, init: pd.Timestamp, seen: pd.DataFrame, scale, skill: dict) -> np.ndarray:
    """The run's standardised (member, day, box) less the drift, from RI.BEFORE days before day 1."""
    return RI.joined(seen[seen.index <= init], days_of(init, 1)[0], fluxes(path, scale, skill), scale)


def member_vortex(model: str, folder: Path, day: pd.Timestamp) -> tuple[np.ndarray, np.ndarray] | None:
    """Every member's (member, day, RI.MEASURED) and 10 hPa maps, or None where the folder lacks the run's files."""
    scalars, maps = (folder / f"{name}_{day:%Y%m%d}.npz" for name in VORTEX_FILES[model])
    if not (scalars.exists() and maps.exists()):
        return None
    with np.load(scalars) as f, np.load(maps) as g:
        z10 = g["q"] + float(g["offset"]) if "q" in g.files else g["n_zg10"]
        return vortex_of(f, z10), z10


def live(a) -> int:
    """The run of --date member by member, and its events beside those of the earlier runs whose reductions lie in the same folder or
    whose shares the last figure's data kept."""
    import reflection_index as RX

    init, skill = pd.Timestamp(a.date), json.loads(skill_file(a.model).read_text())
    if not in_season(a.model, init):
        print(f"{init:%Y-%m-%d} is outside the start dates tested: nothing drawn")
        return 0
    era5 = RI.era5_boxes()
    scale, seen, vortex = RI.norm(era5), RX.analysis(era5), RI.vortex()

    def run(day: pd.Timestamp, path: Path, raw: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, list]:
        """(boxes, vortex, firsts and RI.verdict of each member) from RI.BEFORE days before day 1, less the drift."""
        z = members(path, day, seen, scale, skill)
        v = less_drift(raw, np.array(skill["drift"]["vortex"]))
        v = RI.joined_vortex(vortex[vortex.index <= day], days_of(day, 1)[0], v)
        each = list(zip(RI.index(z), v, strict=True))
        return z, v, np.array([firsts(x, y) for x, y in each]), [RI.verdict(x, y, RI.BEFORE) for x, y in each]

    held = member_vortex(a.model, a.npz.parent, init)
    if held is None:
        raise SystemExit(f"{a.model} {init:%Y-%m-%d}: no 10 hPa maps of the members")
    raw, z10 = held
    z, v, first, found = run(init, a.npz, raw)
    days = z.shape[1] - RI.BEFORE + RI.HALF
    out = Path(a.out_dir)
    data = out / "data" / f"{a.model}_reflection.json"
    old = json.loads(data.read_text()) if data.exists() else {}
    runs = old["runs"] if old.get("rule") == RULE else {}
    shape = old.get("shape", {}) | {f"{days_of(init, 1)[0]:%Y-%m-%d}": np.round(raw[:, 0, 1:].mean(0), 2).tolist()}
    for p in a.npz.parent.glob(f"{a.npz.stem[:-8]}*.npz"):
        day = pd.Timestamp(p.stem[-8:])
        if day >= init or f"{day:%Y-%m-%d}" in runs or not in_season(a.model, day):
            continue
        if (held := member_vortex(a.model, a.npz.parent, day)) is not None:
            then = shares(run(day, p, held[0])[2], days)
            runs[f"{day:%Y-%m-%d}"] = [then["share"], then["strong"]]
    now = shares(first, days)
    runs[f"{init:%Y-%m-%d}"] = [now["share"], now["strong"]]
    since = f"{init - pd.Timedelta(days=9):%Y-%m-%d}"
    doc = {
        "model": a.model,
        "init": f"{init:%Y-%m-%d}",
        "members": len(z),
        "rule": RULE,
        "to": f"{days_of(init, days - RI.HALF)[-1]:%Y-%m-%d}",
        "events": int((first[:, 0] != RI.NO_EVENT).sum()),
        "strong": int((first[:, 1] != RI.NO_EVENT).sum()),
        "verdicts": {k: sum(f is not None and f[0] == k for f in found) for k in RI.VERDICTS},
        **{k: now[k] for k in ("under_way", "weeks", "strong_weeks")},
        "usual": usual(era5, vortex, scale, init, days),
        "runs": {k: v for k, v in sorted(runs.items()) if since <= k <= f"{init:%Y-%m-%d}"},
        "shape": dict(sorted(shape.items())),
        "generated": f"{dt.datetime.now(dt.UTC):%Y-%m-%dT%H:%MZ}",
    }
    data.parent.mkdir(parents=True, exist_ok=True)
    figure(doc, z, v[..., 1], RX.standardised(seen, scale), vortex.edge, skill, out / f"{a.model}_reflection.webp")
    each = (fluxes(a.npz, scale, skill) - scale[0]) / scale[1]
    figure_daily(doc, each, RX.standardised(seen, scale, daily=True), skill, out / f"{a.model}_reflection_daily.webp")
    sheet(doc, z10, v, found, out / f"{a.model}_reflection_vortex.webp")
    data.write_text(json.dumps(doc, separators=(",", ":")) + "\n")
    print(json.dumps(doc))
    if a.model == "aifssubs":
        import reflection_response

        reflection_response.draw(doc, first[:, 1], a.npz.parent, out)
    return 0


def panel(ax, days, x: np.ndarray, past: pd.Series, colour: str, init: pd.Timestamp, title: str, unit: str = "sd"):
    """The members' mean over their 10-90 and 25-75 %, and the analysed days before."""
    import house
    import matplotlib.dates as mdates

    ax.axhline(0, color=house.MUTED, lw=1.0)
    for lo, hi, alpha in ((10, 90, 0.16), (25, 75, 0.24)):
        ax.fill_between(days, *np.percentile(x, (lo, hi), axis=0), color=colour, alpha=alpha, lw=0)
    ax.plot(days, x.mean(0), color=colour, lw=2.8)
    ax.plot(past.index, past, color=house.INK, lw=2.4)
    ax.axvline(init, color=house.MUTED, lw=1)
    ax.xaxis.set_major_locator(mdates.WeekdayLocator(byweekday=mdates.MO, interval=1))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%-d %b"))
    ax.set_ylabel(unit)
    ax.set_title(title, loc="left", fontsize=11.5, fontweight="bold")


def figure(
    doc: dict, z: np.ndarray, edge: np.ndarray, obs: pd.DataFrame, vortex: pd.Series, skill: dict, out: Path
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import house
    import matplotlib.pyplot as plt
    from palette import MODEL

    house.apply()
    colour, init = MODEL[doc["model"]], pd.Timestamp(doc["init"])
    fig = plt.figure(figsize=(14.2, 11.4), dpi=112)
    left = fig.add_gridspec(
        4, 1, left=0.06, right=0.655, top=0.86, bottom=0.05, hspace=0.45, height_ratios=[1.3, 1.1, 1, 1]
    )
    right = fig.add_gridspec(2, 1, left=0.735, right=0.985, top=0.86, bottom=0.05, hspace=0.35)
    x0 = init - pd.Timedelta(days=21)
    seen = obs[(obs.index >= x0) & (obs.index <= init - pd.Timedelta(days=RI.HALF))]
    z = z[:, RI.BEFORE - RI.HALF :]  # the week before the start leans on the forecast already
    edge = edge[:, RI.BEFORE - RI.HALF :]
    valid = pd.date_range(init - pd.Timedelta(days=RI.HALF - 1), periods=z.shape[1])
    rows = (
        ("ri", RI.index(z), "ri", "Reflection index: Siberia minus Canada, 15-day means"),
        ("edge", edge, "edge", "The polar vortex: wind around its edge, 10 hPa"),
        ("sib", z[..., 0], "z_sib", "Siberia: above zero, more wave energy going up than the winter mean"),
        ("can", z[..., 1], "z_can", "Canada: below zero, more coming back down than the winter mean"),
    )
    d = (
        min(skill["targets"][k]["show"] for k in ("ri", *BOXES)) * 7 + RI.HALF
    )  # to the end of the weeks in which the index and both boxes passed
    for n, (k, x, col, title) in enumerate(rows):
        ax = fig.add_subplot(left[n])
        at = slice(RI.HALF if k == "edge" else 0, d)  # a day's wind leans on no other day
        past_ = vortex[x0:init] if k == "edge" else seen[col]
        panel(ax, valid[at], x[:, at], past_, colour, init, title, "m/s" if k == "edge" else "sd")
        ax.set_xlim(x0, valid[d - 1])
        if k == "ri":
            ax.axhline(RI.THRESHOLD, color="#b3122b", lw=1.4, ls="--")
            ax.text(x0, RI.THRESHOLD, " event level", color="#b3122b", fontsize=10, va="bottom")
        if k == "edge":
            dates = pd.date_range(x0, valid[d - 1])
            ax.plot(dates, RI.bars(dates)[:, 0], color="#b3122b", lw=1.4, ls="--")
            ax.text(x0, RI.EDGE - 1.5, " usual winter strength (ERA5 median)", color="#b3122b", fontsize=10, va="top")
    wk = d // 7 - 1
    now, past_ = ([q["under_way"], *q["weeks"][:wk]] for q in (doc, doc["usual"]))
    ax = fig.add_subplot(right[0])
    at = np.arange(wk + 1)
    ax.bar(at, 100 * np.array(now), width=0.62, color=colour, alpha=PALE)
    ax.bar(at, 100 * np.array(doc["strong_weeks"][: wk + 1]), width=0.62, color=colour)
    ax.hlines(100 * np.array(past_), at - 0.36, at + 0.36, color=house.INK, lw=2.6)
    weeks = [f"{init + pd.Timedelta(days=7 * w + 1):%-d\n%b}" for w in range(wk)]
    ax.set_xticks(at, ["under\nway", *weeks], fontsize=9.5)
    ax.set_ylabel("% of members")
    ax.set_ylim(0, 1.2 * max(5, 100 * max(now + past_)))
    ax.set_title(
        "When the event starts, week from\n(black: past winters; dark: strong vortex)",
        loc="left",
        fontsize=11.5,
        fontweight="bold",
    )
    ax = fig.add_subplot(right[1])
    days, (share, strong) = list(doc["runs"]), 100 * np.array(list(doc["runs"].values())).T
    at = np.arange(len(days))
    tone = [colour if d == doc["init"] else house.MUTED for d in days]
    ax.bar(at, share, width=0.62, color=tone, alpha=PALE)
    ax.bar(at, strong, width=0.62, color=tone)
    for i, v in zip(at, share, strict=True):
        ax.text(i, v + 1, f"{v:.0f}%", ha="center", va="bottom", fontsize=12, fontweight="bold", color=house.INK)
    ax.axhline(100 * doc["usual"]["share"], color=house.INK, lw=2.6)
    ax.set_xticks(at, [f"{pd.Timestamp(d):%-d %b}" for d in days])
    ax.set_xlim(-0.6, max(len(days), 4) - 0.4)
    ax.set_ylim(0, max(60, 1.15 * share.max(), 115 * doc["usual"]["share"]))
    ax.set_ylabel("% of members")
    ax.set_title(
        "With an event, by run\n(black: past winters; dark: strong vortex)",
        loc="left",
        fontsize=11.5,
        fontweight="bold",
    )
    lost = {
        "warming": "with a sudden warming",
        "near": "close to one",
        "split": "with a split vortex",
        "moved": "with a vortex off the pole",
        "weak": "with a weak vortex",
    }
    why = ", ".join(f"{doc['verdicts'][k]} {t}" for k, t in lost.items() if doc["verdicts"][k])
    fig.text(0.06, 0.972, f"Wave reflection over North America: {MODELS[doc['model']][0]}, {init:%-d %b %Y}", fontsize=17, fontweight="bold", va="top")  # fmt: skip
    fig.text(
        0.06, 0.938, f"{doc['events']} of {doc['members']} members have a reflection event by {pd.Timestamp(doc['to']):%-d %b}; "
        f"about {100 * doc['usual']['share']:.0f} % of past winters had one in these weeks.\n"
        f"The vortex stays strong in {doc['strong']} of them (past winters: {100 * doc['usual']['strong']:.0f} %)"
        f"{f'. The others: {why}' if why else ''}.",
        fontsize=12, color=house.INK2, va="top", linespacing=1.4,
    )  # fmt: skip
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=112, facecolor="white", pil_kwargs={"quality": 88, "method": 6})
    plt.close(fig)


def figure_daily(doc: dict, z: np.ndarray, obs: pd.DataFrame, skill: dict, out: Path) -> None:
    """The days the index is made of: the members' (member, day, box) from day 1, each day by itself on the index's scale."""
    import matplotlib

    matplotlib.use("Agg")
    import house
    import matplotlib.pyplot as plt
    from palette import MODEL

    house.apply()
    colour, init = MODEL[doc["model"]], pd.Timestamp(doc["init"])
    d = (
        min(skill["targets"][k]["show"] for k in ("ri", *BOXES)) * 7
    )  # the weeks in which the index and both boxes passed
    x0, days = init - pd.Timedelta(days=21), days_of(init, d)
    seen = obs[(obs.index >= x0) & (obs.index <= init)]
    fig = plt.figure(figsize=(14.2, 9.8), dpi=112)
    grid = fig.add_gridspec(
        3, 1, left=0.06, right=0.985, top=0.865, bottom=0.05, hspace=0.42, height_ratios=[1.3, 1, 1]
    )
    rows = (
        (RI.index(z), "ri", "Reflection index: Siberia minus Canada"),
        (z[..., 0], "z_sib", "Siberia: above zero, more wave energy going up than the winter mean"),
        (z[..., 1], "z_can", "Canada: below zero, more coming back down than the winter mean"),
    )
    for n, (x, col, title) in enumerate(rows):
        ax = fig.add_subplot(grid[n])
        panel(ax, days, x[:, :d], seen[col], colour, init, title)
        ax.set_xlim(x0, days[-1])
    fig.text(0.06, 0.972, f"Wave reflection over North America, day by day: {MODELS[doc['model']][0]}, {init:%-d %b %Y}", fontsize=17, fontweight="bold", va="top")  # fmt: skip
    fig.text(
        0.06, 0.932, "100 hPa eddy heat flux, each day by itself on the index’s scale. Black: analysed. "
        "Line: the members’ mean; shading: 10–90 and 25–75 % of them.", fontsize=12, color=house.INK2, va="top",
    )  # fmt: skip
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=112, facecolor="white", pil_kwargs={"quality": 88, "method": 6})
    plt.close(fig)


def sheet(doc: dict, z10: np.ndarray, v: np.ndarray, found: list, out: Path) -> None:
    """The vortex of every member with a reflection event, on the day of it when the vortex is weakest."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    import house

    house.apply()
    init = pd.Timestamp(doc["init"])
    cases = []
    for m, f in enumerate(found):
        if f is None:
            continue
        kind, a, n = f
        span = slice(max(a, RI.BEFORE), a + (RI.CALM + 1 if kind in ("near", "warming") else n))
        worst = np.nanargmin(v[m, span, {"warming": 0, "near": -1}.get(kind, -2)]) + span.start
        cases.append((RI.VERDICTS.index(kind), -v[m, worst, 1], m, worst))
    cases.sort()
    cols = 12
    rows = max(1, -(-len(cases) // cols))
    top, foot, cell = 1.75, 0.35, 1.42
    high = top + foot + rows * cell
    fig = plt.figure(figsize=(14.2, high), dpi=112)
    theta, r = np.deg2rad(np.r_[VS.LON, 360.0]), 90 - VS.LAT
    for i, (k, edge, m, day) in enumerate(cases):
        row, col = divmod(i, cols)
        box = [0.03 + col * 0.94 / cols, 1 - (top + (row + 1) * cell - 0.05) / high, 0.94 / cols, (cell - 0.3) / high]
        ax = fig.add_axes(box, projection="polar")
        ax.set_theta_zero_location("S")
        g = z10[m, day - RI.BEFORE]
        g = np.c_[g, g[:, :1]]
        colour = VERDICTS[RI.VERDICTS[k]][1]
        ax.contourf(theta, r, g, levels=[-1e6, VS.EDGE], colors=[colour], alpha=0.28)
        ax.contour(theta, r, g, levels=[VS.EDGE], colors=[colour], linewidths=2.2)
        ax.set_rlim(0, 60)
        ax.set_xticks(np.deg2rad([0, 90, 180, 270]), [])
        ax.set_yticks([30], [])
        ax.grid(color=house.RULE, lw=0.7)
        ax.spines["polar"].set_color(house.RULE)
        when = init + pd.Timedelta(days=int(day - RI.BEFORE + 1))
        ax.set_title(f"{when:%-d %b}, {-edge:.0f} m/s", fontsize=9.5, pad=2)
    fig.text(0.03, 1 - 0.22 / high, f"Each member's polar vortex: {MODELS[doc['model']][0]}, {init:%-d %b %Y}", fontsize=17, fontweight="bold", va="top")  # fmt: skip
    fig.text(
        0.03, 1 - 0.65 / high, f"The {len(cases)} of {doc['members']} members with a reflection event, "
        "on the day their vortex is weakest. The number is the wind around its edge at 10 hPa.",
        fontsize=12, color=house.INK2, va="top",
    )  # fmt: skip
    keys = [k for k in RI.VERDICTS if doc["verdicts"][k]]
    fig.legend(
        [Line2D([], [], color=VERDICTS[k][1], lw=6) for k in keys],
        [f"{VERDICTS[k][0]}: {doc['verdicts'][k]}" for k in keys],
        loc="upper left", bbox_to_anchor=(0.02, 1 - 0.98 / high), ncol=len(keys), fontsize=11, frameon=False,
        columnspacing=1.4, handlelength=1.0,
    )  # fmt: skip
    fig.savefig(out, dpi=112, facecolor="white", pil_kwargs={"quality": 88, "method": 6})
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("archive")
    s.add_argument("--year", type=int, required=True)
    s.add_argument("--limit", type=int)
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
    return {"archive": archive, "test": test, "live": live}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
