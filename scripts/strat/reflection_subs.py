#!/usr/bin/env python3
"""The regional reflection index (Messori et al. 2022) in AIFS-SUBS to day 46: skill on its hindcast, and the figure.

The index and the event are reflection_index.py's: RI = z(Siberia) - z(Canada) of v*T* at 100 hPa, and an event is RI
above 1 for ten days or more with the Siberian flux upward and the Canadian downward on average over it. The 15-day
ensembles are too short to hold most events; this run holds the whole of one.

    python reflection_subs.py test                                     -> SKILL
    python reflection_subs.py live --date 20261225 --npz aifssubs_strat_20261225.npz --out-dir assets/aifssubs

test    the hindcast (release aifs-subs-hindcast-v1: ten weekly starts, 22 December to 23 February, twenty years, two
        members) against ERA5's 00 UTC boxes (reference/vt100_era5.nc). The drift is one number per box and week, the
        mean error over the other winters scaled down by what sampling explains of it. Weekly means are scored against
        the climatology, bootstrap over winters, false-discovery rate over the weeks (pacjet_subs.py's rules); the
        events by how often ERA5 had one when a member did and when it did not.
live    every member less the drift, in the weeks that passed: -> aifssubs_reflection.webp, data/aifssubs_reflection.json.
        Outside the hindcast's start dates nothing is written.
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

SKILL = HERE / "reference" / "reflection_subs_skill.json"
SERIES = HERE / "reference" / "vt100_era5.nc"
BOXES = ("sib", "can")
DAYS, WEEKS = 46, 6
LIVE = 101


def days_of(init: pd.Timestamp) -> pd.DatetimeIndex:
    return pd.date_range(init + pd.Timedelta(days=1), periods=DAYS)


def scale(clim, valid) -> tuple[np.ndarray, np.ndarray]:
    """ERA5's (day, box) mean and sd on the valid days."""
    return tuple(np.stack([HF.clim_at(clim, "nh", k, s, valid) for k in BOXES], -1) for s in ("mean", "sd"))


def weekly(x: np.ndarray) -> np.ndarray:
    """(..., day, box) -> (..., week, box)."""
    return x[..., : 7 * WEEKS, :].reshape(*x.shape[:-2], WEEKS, 7, x.shape[-1]).mean(-2)


def daily_drift(d: np.ndarray) -> np.ndarray:
    """(week, box) -> (day, box), linear between the weeks' middles."""
    at = 4 + 7 * np.arange(WEEKS)
    return np.stack([np.interp(np.arange(1, DAYS + 1), at, d[:, k]) for k in range(d.shape[1])], -1)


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


def test(a) -> int:
    sys.path.insert(0, str(HERE.parent / "mjo" / "src"))
    import drift_test as DT
    import hadley_slp_ref as R
    import tail_test as TT
    from pacjet_subs import shrunk

    clim = xr.open_dataset(HF.CLIM).load()
    obs = era5(clim)
    inits = [pd.Timestamp(f"{y}-{md[:2]}-{md[2:]}") for md in HI.STARTS for y in HI.YEARS]

    def one(init):
        z = TT.arrays(f"{DT.RELEASE}hc_{init:%m%d}_{init.year}.npz", [f"s_hfr_{k}" for k in BOXES])
        return np.stack([z[f"s_hfr_{k}"] for k in BOXES], -1)

    with ThreadPoolExecutor(8) as pool:
        raw = np.stack(list(pool.map(one, inits))).astype("float64")  # (start, member, day, box)
    norm = [scale(clim, days_of(i)) for i in inits]
    m, s = (np.stack([n[k] for n in norm]) for k in (0, 1))
    f = (raw - m[:, None]) / s[:, None]
    o = (np.stack([obs.reindex(days_of(i)).values for i in inits]) - m) / s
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
        "live_members": LIVE,
        "score": "MSSS of the weekly mean against ERA5's climatology, made fair for the live ensemble",
        "cross_validation": "drift refitted without the start's winter",
        "drift": dict(zip(BOXES, np.round(shrunk(err, winter).T, 3).tolist(), strict=True)),
        "targets": {},
    }
    ri = lambda x: x[..., 0] - x[..., 1]  # noqa: E731
    parts = {"ri": ri, "sib": lambda x: x[..., 0], "can": lambda x: x[..., 1]}
    score = {}
    for k, pick in parts.items():
        fair = (1 / f.shape[1] - 1 / LIVE) * pick(weekly(f)).var(1, ddof=1)
        score[k] = R.skill_test(pick(err - cv) ** 2 - fair, pick(weekly(o)) ** 2, block, names.size, counts)
    passed = R.bh(np.concatenate([score[k][3] for k in parts])).reshape(len(parts), WEEKS)
    for n, (k, pick) in enumerate(parts.items()):
        ok = passed[n] & (score[k][0] >= R.MIN_SKILL)
        x, y = pick(err - cv + weekly(o)), pick(weekly(o))
        doc["targets"][k] = {
            "show": int(np.argmin(np.r_[ok, False])),
            "msss": np.round(score[k][0], 3).tolist(),
            "ci": np.round([score[k][1], score[k][2]], 3).tolist(),
            "p": np.round(score[k][3], 4).tolist(),
            "correlation": [round(float(np.corrcoef(x[:, w], y[:, w])[0, 1]), 3) for w in range(WEEKS)],
        }
        print(k, json.dumps(doc["targets"][k]))
    had = np.array([event_onset(o[i], m[i], s[i]) >= 0 for i in range(len(o))])
    said = np.array([[event_onset(q - daily_drift(cv[i]), m[i], s[i]) >= 0 for q in f[i]] for i in range(len(f))])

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
    a.out.write_text(json.dumps(doc, indent=1) + "\n")
    return 0


def usual(obs: pd.DataFrame, clim, init: pd.Timestamp) -> dict:
    """ERA5's winters over the DAYS after the start's date, starts up to 10 days either side of it counted too: the share
    with an event, and the share whose first event starts in each week."""
    first = []
    for y in range(obs.index[0].year, obs.index[-1].year + 1):
        for off in range(-10, 11, 5):
            v = days_of(pd.Timestamp(y, init.month, min(init.day, 28)) + pd.Timedelta(days=off))
            x = obs.reindex(v).values
            if np.isfinite(x).all():
                m, s = scale(clim, v)
                first.append(event_onset((x - m) / s, m, s))
    first = np.array(first)
    return {"share": float((first >= 0).mean()), "weeks": by_week(first)}


def by_week(first: np.ndarray) -> list[float]:
    return [round(float(((first >= 7 * w) & (first < 7 * w + 7)).mean()), 3) for w in range(WEEKS)]


def members(path: Path, init: pd.Timestamp, clim, skill: dict) -> tuple[np.ndarray, np.ndarray]:
    """(the run's standardised (member, day, box) less the drift, the day each member's first event starts or -1)."""
    with np.load(path) as f:
        raw = np.stack([f[f"hfr_{k}"] for k in BOXES], -1).astype("float64")
    m, s = scale(clim, days_of(init))
    z = (raw - m) / s - daily_drift(np.array([skill["drift"][k] for k in BOXES]).T)
    return z, np.array([event_onset(q, m, s) for q in z])


def live(a) -> int:
    """The run of --date, and its events beside those of the earlier runs whose reductions lie in the same folder or
    whose shares the last figure's data kept."""
    import reflection_index as RX

    init, skill = pd.Timestamp(a.date), json.loads(SKILL.read_text())
    if HI.start_weights(init, HI.STARTS) is None:
        print(f"{init:%Y-%m-%d} is outside the hindcast's start dates: nothing drawn")
        return 0
    clim = xr.open_dataset(HF.CLIM).load()
    z, first = members(a.npz, init, clim, skill)
    out = Path(a.out_dir)
    data = out / "data" / "aifssubs_reflection.json"
    runs = json.loads(data.read_text())["runs"] if data.exists() else {}
    for p in a.npz.parent.glob("aifssubs_strat_*.npz"):
        day = pd.Timestamp(p.stem[-8:])
        if day < init and f"{day:%Y-%m-%d}" not in runs and HI.start_weights(day, HI.STARTS) is not None:
            runs[f"{day:%Y-%m-%d}"] = round(float((members(p, day, clim, skill)[1] >= 0).mean()), 3)
    runs[f"{init:%Y-%m-%d}"] = round(float((first >= 0).mean()), 3)
    since = f"{init - pd.Timedelta(days=9):%Y-%m-%d}"
    doc = {
        "init": f"{init:%Y-%m-%d}",
        "members": len(z),
        "to": f"{days_of(init)[-1]:%Y-%m-%d}",
        "events": int((first >= 0).sum()),
        "weeks": by_week(first),
        "usual": usual(era5(clim), clim, init),
        "runs": {k: v for k, v in sorted(runs.items()) if since <= k <= f"{init:%Y-%m-%d}"},
        "generated": f"{dt.datetime.now(dt.UTC):%Y-%m-%dT%H:%MZ}",
    }
    data.parent.mkdir(parents=True, exist_ok=True)
    figure(doc, z, RX.analysis(clim), skill, out / "aifssubs_reflection.webp")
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
    colour, init = MODEL["aifssubs"], pd.Timestamp(doc["init"])
    fig = plt.figure(figsize=(14.2, 9.4), dpi=112)
    left = fig.add_gridspec(
        3, 1, left=0.06, right=0.655, top=0.84, bottom=0.07, hspace=0.42, height_ratios=[1.35, 1, 1]
    )
    right = fig.add_gridspec(2, 1, left=0.735, right=0.985, top=0.84, bottom=0.07, hspace=0.42)
    x0 = init - pd.Timedelta(days=21)
    seen = obs[(obs.index >= x0) & (obs.index <= init)]
    valid = days_of(init)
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
        f"Wave reflection over North America: AIFS-SUBS, {init:%-d %b %Y}",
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
    sub.add_parser("test").add_argument("--out", type=Path, default=SKILL)
    s = sub.add_parser("live")
    s.add_argument("--date", required=True)
    s.add_argument("--npz", type=Path, required=True)
    s.add_argument("--out-dir", required=True)
    a = ap.parse_args()
    return test(a) if a.cmd == "test" else live(a)


if __name__ == "__main__":
    raise SystemExit(main())
