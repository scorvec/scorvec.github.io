#!/usr/bin/env python3
"""The polar vortex for the season ahead, from every member of the C3S seasonal systems, day by day (stratosphere.html#season).

DATA. Zonal-mean zonal wind at 60N, 10 hPa: SEAS5 from its own files (seas5_ssw.py; daily means, hindcast 1981-2016), the
other systems from the release's tables (c3s_vortex.py; 00 UTC, hindcast 1993-2016). A system is used once its whole
forecast and HC_MIN winters or more of its hindcast are here. Observed: MERRA-2 since 1980, GEOS FP this season.

SUDDEN WARMING. A major one by Charlton and Polvani (2007): the wind turns easterly between November and March, after
20 westerly days if another came before, and returns to westerly for 10 days before 30 April. A record that ends before
the return is seen keeps a reversal dated before March. The same rule and the same start month for the forecast, the
hindcasts and MERRA-2.

NUMBERS. A centre's chance is the share of its members (the two Canadian systems average to one centre) and is read
against the share in its own hindcast, so a model that warms too often is not taken at its word. "All centres" is the
equal-weight mean. It is called above or below normal only where the difference passes a two-sided 5 % test, whose
variance is the members' sampling plus the hindcast winters' own spread.

SKILL, fixed on 2026-12-25 before any hindcast of a start month other than October was read: over the winters 1993-2016,
with every centre, two one-sided permutation tests, Holm-corrected at 5 %:
  T1  a sudden warming between the start and 31 March: ROC area of the all-centres share against MERRA-2;
  T2  the mean wind of the second month: correlation of the all-centres anomaly with MERRA-2's.
Until T1 passes for a start month, the figures call the chances the models' view.

    python season_ahead.py --issue 202612        # figures + assets/sst/data/season_ahead.json
"""

from __future__ import annotations

import argparse
import calendar
import datetime as dt
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "lib"))
import c3s_vortex as V

REPO = HERE.parents[1]
ASSETS = Path(os.environ.get("SST_SITE_ROOT", REPO)) / "assets" / "sst"
OUT_JSON = ASSETS / "data" / "season_ahead.json"
STRAT_REF = REPO / "scripts" / "strat" / "reference"

# name, systems, colour
CENTRES = [
    ("ECMWF", ["seas5"], "#1f4b6e"),
    ("Météo-France", ["mf_9"], "#b0306a"),
    ("DWD", ["dwd_22"], "#af9000"),
    ("CMCC", ["cmcc_4"], "#b4541f"),
    ("ECCC", ["eccc_4", "eccc_5"], "#2f7d4f"),
    ("UK Met Office", ["ukmo_610"], "#6b4c9a"),
    ("JMA", ["jma_4"], "#3b88c4"),
]
YEARS = range(V.WINTERS[0], V.WINTERS[1] + 1)
HC_MIN = 12  # hindcast winters a system needs before it is used
I60 = int(np.argmin(np.abs(V.LATS - 60)))
WINTER = (11, 12, 1, 2, 3)
NPERM = 20000


# ── data ─────────────────────────────────────────────────────────────────────
def seas5(issue: str) -> tuple[np.ndarray, dict[int, np.ndarray]] | None:
    import seas5_ref as R
    import seas5_ssw as S

    ref = R.load(R.hc_ref("ssw", issue[4:]))
    if ref is None or not S.fc_path(issue).exists():
        return None
    i = int(np.argmin(np.abs(ref["lats"] - 60)))
    fc, _ = S.forecast_daily(issue)
    m = int(issue[4:])
    n = {int(y): V.ndays(V.first(int(y), m)) for y in ref["years"]}
    hc = {int(y): ref["sec"][k, :, : n[int(y)], i] for k, y in enumerate(ref["years"])}
    return fc[:, : V.ndays(V.first(int(issue[:4]), m)), i], hc


def system(key: str, issue: str) -> tuple[np.ndarray, dict[int, np.ndarray]] | None:
    """(forecast [member, day], {start year: hindcast [member, day]}), days from the nominal start; None if not whole."""
    if key == "seas5":
        return seas5(issue)

    def table(unit: dict):
        p = V.TABLES / f"{unit['name']}.npz"
        return np.load(p) if p.exists() else None

    month = int(issue[4:])
    fc = [table(u) for u in V.issue_units(issue) if u["name"].startswith(f"fc_{key}_")]
    if any(t is None for t in fc):
        return None
    parts: dict[str, list] = {}
    for u in V.hindcast_units(month):
        if u["name"].startswith(f"hc_{key}_"):
            parts.setdefault(u["name"].rsplit("_p", 1)[0], []).append(table(u))
    hc: dict[int, list] = {}
    for tabs in parts.values():
        if any(t is None for t in tabs):  # a lagged system's winters need both of its start months
            continue
        for t in tabs:
            for y in np.unique(t["start"]):
                n = V.ndays(V.first(int(y) // 100, month))
                hc.setdefault(int(y) // 100, []).append(t["u"][t["start"] == y][:, :n, I60])
    if len(hc) < HC_MIN:
        return None
    n = max(t["u"].shape[1] for t in fc)
    return np.concatenate([pad(t["u"][:, :, I60], n) for t in fc]), {y: np.concatenate(v) for y, v in hc.items()}


def pad(u: np.ndarray, n: int) -> np.ndarray:
    return np.pad(u, ((0, 0), (0, n - u.shape[1])), constant_values=np.nan)


def days(start: dt.date, n: int) -> pd.DatetimeIndex:
    return pd.date_range(start, periods=n, freq="D")


def merra2(month: int) -> dict[int, np.ndarray]:
    """{start year: daily wind from the start to 30 April}, whole winters only."""
    import xarray as xr

    with xr.open_dataset(STRAT_REF / "strat_history.nc") as ds:
        s = pd.Series(ds["u10"].values.astype(float), index=pd.to_datetime(ds["time"].values))
    out = {}
    for y in range(s.index[0].year, s.index[-1].year + 1):
        start = V.first(y, month)
        w = s.reindex(days(start, V.ndays(start))).values
        if np.isfinite(w).mean() > 0.97:
            out[y] = w
    return out


def this_season(start: dt.date) -> pd.Series:
    """GEOS FP analyses from a month before the start."""
    rows = {}
    for p in (STRAT_REF / "upperstrat_tail_seed.json", ASSETS / "data" / "upperstrat_tail.json"):
        if p.exists():
            d = json.loads(p.read_text())
            k = d["levels"].index(10.0)
            rows |= {day: v["nh"]["u60"][k] for day, v in d["days"].items()}
    s = pd.Series(rows, dtype=float)
    s.index = pd.to_datetime(s.index)
    return s.sort_index()[pd.Timestamp(start) - pd.Timedelta(days=30) :]


# ── a day of the winter, whatever the year ───────────────────────────────────
def slots(start: dt.date) -> tuple[pd.DatetimeIndex, np.ndarray]:
    """The days from the start month to 30 April of a leap winter, and where this winter's days fall on them."""
    y = next(y for y in range(2003, 2008) if V.ndays(V.first(y, start.month)) == max_days(start.month))
    ref = days(V.first(y, start.month), max_days(start.month))
    at = {(d.month, d.day): i for i, d in enumerate(ref)}
    return ref, np.array([at[(d.month, d.day)] for d in days(start, V.ndays(start))])


def max_days(month: int) -> int:
    return max(V.ndays(V.first(y, month)) for y in range(2003, 2008))


def normal(winters: dict[int, np.ndarray], month: int, skip: int | None = None) -> np.ndarray:
    """Mean of all member-winters on each day of the calendar (slots), 11-day running mean."""
    tot, cnt = np.zeros(max_days(month)), np.zeros(max_days(month))
    for y, members in winters.items():
        if y == skip:
            continue
        u = np.atleast_2d(members)
        at = slots(V.first(y, month))[1][: u.shape[1]]
        tot[at] += np.nansum(u, 0)
        cnt[at] += np.isfinite(u).sum(0)
    m = pd.Series(np.where(cnt > 0, tot / np.maximum(cnt, 1), np.nan))
    return m.rolling(11, center=True, min_periods=1).mean().values


# ── sudden warmings ──────────────────────────────────────────────────────────
def warmings(u: np.ndarray, start: dt.date) -> list[pd.Timestamp]:
    from quantmet.strat import ssw_cp07

    fin = np.flatnonzero(np.isfinite(u))
    if not fin.size:
        return []
    end = int(fin[-1]) + 1
    r = ssw_cp07(np.asarray(u[:end], float), days(start, end).values, truncated="keep")
    on = [pd.Timestamp(d) for d, cut in zip(r.onsets, r.truncated) if not cut or pd.Timestamp(d).month != 3]
    return [d for d in on if d.month in WINTER]


def flags(members: np.ndarray, start: dt.date, months: list[int]) -> np.ndarray:
    """[member, month and, last, any month]: a sudden warming begins in it."""
    out = np.zeros((len(members), len(months) + 1), bool)
    for i, u in enumerate(members):
        got = {d.month for d in warmings(u, start)}
        out[i, :-1] = [m in got for m in months]
    out[:, -1] = out[:, :-1].any(1)
    return out


def covered(systems: dict, start: dt.date) -> list[int]:
    """The winter months from the start that every system reaches the 28th of."""
    out = []
    for m in WINTER:
        y = start.year + (m < start.month)
        if (y, m) < (start.year, start.month) or (y, m) > (start.year + (start.month > 4), 3):
            continue
        k = (dt.date(y, m, 28) - start).days
        if all(f.shape[1] > k and np.isfinite(f[:, k]).all() for f, _ in systems.values()):
            out.append(m)
    return out


# ── skill ────────────────────────────────────────────────────────────────────
def skill(systems: dict, obs: dict, month: int, months: list[int]) -> dict | None:
    """The two tests of the docstring, or None until every centre has every winter."""
    from scipy.stats import rankdata

    keys = [k for _, ks, _ in CENTRES for k in ks]
    if any(k not in systems or not set(YEARS) <= set(systems[k][1]) for k in keys) or months[-1] != 3:
        return None
    rng = np.random.default_rng(20261225)
    ys = list(YEARS)
    second = month % 12 + 1

    def mean2(u, y, norm):
        start = V.first(y, month)
        d = days(start, np.shape(u)[-1])
        return float(np.nanmean((np.atleast_2d(u) - norm[slots(start)[1]][None, : len(d)])[:, d.month == second]))

    share, wind = {}, {}
    for k in keys:
        hc = {y: systems[k][1][y] for y in ys}
        share[k] = np.array([flags(hc[y], V.first(y, month), months)[:, -1].mean() for y in ys])
        wind[k] = np.array([mean2(hc[y], y, normal(hc, month, y)) for y in ys])
    p, f = (np.mean([np.mean([d[k] for k in ks], 0) for _, ks, _ in CENTRES], 0) for d in (share, wind))
    o = np.array([bool(flags(obs[y][None], V.first(y, month), months)[0, -1]) for y in ys])
    ow = np.array([mean2(obs[y], y, normal({q: obs[q] for q in ys}, month, y)) for y in ys])
    n1, n = int(o.sum()), len(ys)
    rank = rankdata(p)
    area = lambda ev: (rank[ev].sum() - n1 * (n1 + 1) / 2) / (n1 * (n - n1))  # noqa: E731
    a0, r0 = area(o), float(np.corrcoef(f, ow)[0, 1])
    perm = [rng.permutation(n) for _ in range(NPERM)]
    p1 = (sum(area(o[q]) >= a0 - 1e-12 for q in perm) + 1) / (NPERM + 1)
    p2 = (sum(np.corrcoef(f, ow[q])[0, 1] >= r0 for q in perm) + 1) / (NPERM + 1)
    lo, hi = sorted((p1, p2))
    holm = {lo: min(1.0, 2 * lo), hi: max(min(1.0, 2 * lo), hi)}
    return {
        "winters": n,
        "observed": n1,
        "warming": {"auc": round(float(a0), 3), "p_holm": round(holm[p1], 4), "passes": bool(holm[p1] < 0.05)},
        "second_month_wind": {"r": round(r0, 3), "p_holm": round(holm[p2], 4), "passes": bool(holm[p2] < 0.05)},
    }


# ── the issue ────────────────────────────────────────────────────────────────
def analyse(issue: str) -> dict:
    month = int(issue[4:])
    start = V.first(int(issue[:4]), month)
    systems = {k: s for _, ks, _ in CENTRES for k in ks if (s := system(k, issue)) is not None}
    if not systems:
        raise SystemExit(f"{issue}: no system has both its forecast and its hindcast yet")
    months = covered(systems, start)
    at = slots(start)[1]
    centres = []
    for name, keys, colour in CENTRES:
        if any(k not in systems for k in keys):
            continue
        fl = [flags(systems[k][0], start, months) for k in keys]
        yearly = [
            np.array([flags(u, V.first(y, month), months).mean(0) for y, u in sorted(systems[k][1].items())])
            for k in keys
        ]
        base = np.mean([y.mean(0) for y in yearly], 0)
        w = 1 / len(keys) ** 2
        var = w * sum(b.mean(0) * (1 - b.mean(0)) / len(f) + b.var(0, ddof=1) / len(b) for f, b in zip(fl, yearly))
        norms = [normal(systems[k][1], month)[at] for k in keys]
        u = [pad(systems[k][0], len(at)) for k in keys]
        weight = np.concatenate([np.full(len(x), 1 / len(x) / len(keys)) for x in u])
        first = [min((d for d in warmings(m, start) if d.month in months), default=None) for x in u for m in x]
        gone = [
            ((d - pd.Timestamp(V.first(y, month))).days, 1 / len(keys) / sum(len(q) for q in systems[k][1].values()))
            for k in keys
            for y, q in systems[k][1].items()
            for m in q
            if (d := min((d for d in warmings(m, V.first(y, month)) if d.month in months), default=None)) is not None
        ]
        centres.append(
            {
                "name": name,
                "colour": colour,
                "u": np.concatenate(u),
                "weight": weight,
                "normal": np.mean(norms, 0),
                "anomaly": np.mean([np.nanmean(x, 0) - n for x, n in zip(u, norms)], 0),
                "mean": np.mean([np.nanmean(x, 0) for x in u], 0),
                "p": np.mean([f.mean(0) for f in fl], 0),
                "base": base,
                "var": var,
                "first": first,
                "hindcast_first": gone,
                "winters": [min(systems[keys[0]][1]), max(systems[keys[0]][1])],
            }
        )
    p, b = np.mean([c["p"] for c in centres], 0), np.mean([c["base"] for c in centres], 0)
    se = np.sqrt(np.sum([c["var"] for c in centres], 0)) / len(centres)
    z = np.divide(p - b, se, out=np.zeros_like(p), where=se > 0)
    obs = merra2(month)
    of = np.array([flags(u[None], V.first(y, month), months)[0] for y, u in sorted(obs.items())])
    return {
        "issue": issue,
        "start": start,
        "months": months,
        "centres": centres,
        "p": p,
        "base": b,
        "differs": np.where(np.abs(z) > 1.96, np.sign(z), 0).astype(int),
        "observed": of.mean(0),
        "observed_winters": [min(obs), max(obs)],
        "observed_normal": normal(obs, month)[at],
        "skill": skill(systems, obs, month, months),
        "season": this_season(start),
    }


# ── figures ──────────────────────────────────────────────────────────────────
def pct(x: float) -> str:
    return f"{100 * x:.0f}%"


def words(a: dict) -> tuple[str, str]:
    """The chance in one sentence, and what it rests on."""
    last = calendar.month_name[a["months"][-1]]
    d = int(a["differs"][-1])
    of = "this model" if len(a["centres"]) == 1 else "these models"
    versus = {1: f"more than usual for {of}", -1: f"less than usual for {of}", 0: f"about usual for {of}"}
    head = (
        f"{pct(a['p'][-1])} of members have a sudden warming by the end of {last}, {versus[d]} ({pct(a['base'][-1])})"
    )
    n = len(a["centres"])
    who = "ECMWF only so far" if n == 1 else f"{n} of {len(CENTRES)} centres" if n < len(CENTRES) else "all 7 centres"
    k = a["skill"]
    trust = "" if k and k["warming"]["passes"] else " · the models' view, with no proven skill for this start month"
    return head, f"{calendar.month_name[a['start'].month]} {a['start'].year} forecasts, {who}{trust}"


def titled(fig, title: str, sub: str) -> None:
    import house

    fig.text(0.012, 0.985, title, fontsize=14, fontweight="semibold", color=house.INK, va="top")
    fig.text(0.012, 0.985 - 0.36 / fig.get_figheight(), sub, fontsize=10.5, color=house.INK2, va="top")


def save(fig, name: str) -> str:
    import matplotlib.pyplot as plt

    fig.savefig(ASSETS / name, dpi=130, pil_kwargs={"quality": 88, "method": 6})
    plt.close(fig)
    return name


def chance(a: dict) -> str:
    """Every centre and all of them, month by month and for the winter: bar, own normal, observed rate."""
    import house
    import matplotlib.pyplot as plt

    rows = (
        [{"name": "All centres", "colour": "#7d8791", "p": a["p"], "base": a["base"]}] if len(a["centres"]) > 1 else []
    )
    rows += a["centres"]
    nm = len(a["months"])
    top = max(
        0.35, 1.25 * max(max(r["p"][:-1].max(), r["base"][:-1].max()) for r in rows), 1.1 * a["observed"][:-1].max()
    )
    fig, axs = plt.subplots(
        1, nm + 1, figsize=(12.5, 2.35 + 0.62 * len(rows)), sharey=True, gridspec_kw={"width_ratios": [1] * nm + [1.7]}
    )
    y = np.arange(len(rows))
    for j, ax in enumerate(axs):
        hi = 1.0 if j == nm else min(1.0, top)
        ax.barh(y, [r["p"][j] for r in rows], 0.58, color=[r["colour"] for r in rows], alpha=0.85, zorder=2)
        for i, r in enumerate(rows):
            ax.plot(
                [r["base"][j]] * 2,
                [i - 0.4, i + 0.4],
                color=house.INK,
                lw=2.4,
                zorder=3,
            )
            x = max(r["p"][j], r["base"][j]) + 0.025 * hi
            ax.text(x, i, pct(r["p"][j]), va="center", fontsize=11, fontweight="semibold", color=house.INK, zorder=4)
        ax.axvline(a["observed"][j], color=house.MUTED, lw=1.6, ls=(0, (4, 3)), zorder=1)
        ax.set_xlim(0, hi * 1.16)
        ax.set_xticks(np.arange(0, hi + 0.001, 0.25 if j == nm else 0.2 if hi > 0.45 else 0.1))
        ax.xaxis.set_major_formatter(lambda v, _: pct(v))
        ax.grid(axis="x", color=house.GRID, lw=0.7)
        ax.set_axisbelow(True)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.set_title(
            "Any time by the end of " + calendar.month_name[a["months"][-1]]
            if j == nm
            else calendar.month_name[a["months"][j]]
        )
    axs[0].set_yticks(y, [r["name"] for r in rows], fontsize=11, color=house.INK)
    axs[0].set_ylim(len(rows) - 0.4, -0.6)
    titled(fig, *words(a))
    from matplotlib.lines import Line2D

    o = a["observed_winters"]
    fig.legend(
        handles=[
            Line2D([], [], color=house.INK, lw=2.4, label="each model's own normal"),
            Line2D([], [], color=house.MUTED, lw=1.6, ls=(0, (4, 3)), label=f"observed, {o[0]}–{o[1] + 1}"),
        ],
        loc="lower center",
        ncol=2,
        frameon=False,
    )
    h = fig.get_figheight()
    fig.subplots_adjust(left=0.115, right=0.985, top=1 - 1.25 / h, bottom=0.85 / h, wspace=0.09)
    return save(fig, "season_chance.webp")


def month_axis(ax, start: dt.date, end) -> None:
    import matplotlib.dates as mdates

    ax.set_xlim(start, end)
    ax.xaxis.set_major_locator(mdates.MonthLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    ax.spines[["top", "right"]].set_visible(False)


def daily(a: dict) -> str:
    """Every member, each centre's mean, the analyses so far; below, each centre against its own normal."""
    import house
    import matplotlib.pyplot as plt

    d = days(a["start"], len(a["observed_normal"]))
    fig, (ax, bx) = plt.subplots(
        2, 1, figsize=(12.5, 9), sharex=True, gridspec_kw={"height_ratios": [2, 1], "hspace": 0.12}
    )
    n = sum(len(c["u"]) for c in a["centres"])
    for c in a["centres"]:
        ax.plot(d, c["u"].T, color="#8d99a6", lw=0.5, alpha=min(0.5, 40 / n + 0.1), zorder=1)
    for c in a["centres"]:
        ax.plot(d, c["mean"], color=c["colour"], lw=2.6, zorder=3, label=c["name"])
        bx.plot(d, c["anomaly"], color=c["colour"], lw=2.2, zorder=3)
    ax.plot(d, a["observed_normal"], color=house.ROLE["normal"], lw=2, ls="--", zorder=4, label="observed normal")
    s = a["season"]
    ax.plot(s.index, s.values, color=house.ROLE["observed"], lw=2.8, zorder=5, label="analyses so far")
    if len(a["centres"]) > 1:
        bx.plot(
            d, np.mean([c["anomaly"] for c in a["centres"]], 0), color=house.INK, lw=3.2, zorder=4, label="all centres"
        )
        bx.legend(loc="lower left")
    for q in (ax, bx):
        q.axhline(0, color=house.ROLE["zero"], lw=1.2, zorder=2)
        q.grid(axis="y", color=house.GRID, lw=0.7)
        month_axis(q, s.index[0] if len(s) else a["start"], d[-1])
    ax.set_ylabel("zonal-mean zonal wind at 60°N, 10 hPa (m/s)")
    bx.set_ylabel("against own normal (m/s)")
    ax.legend(ncol=3, loc="upper right")
    titled(
        fig,
        f"The vortex day by day: {n} members and each centre's average",
        words(a)[1].split(" · ")[0] + " · below zero, the vortex has reversed",
    )
    fig.subplots_adjust(left=0.07, right=0.985, top=0.905, bottom=0.05)
    house.legend_room(ax)
    return save(fig, "season_daily.webp")


def panels(a: dict) -> str:
    """A panel a centre: its members, those with a sudden warming in red, its mean and its own normal."""
    import house
    import matplotlib.pyplot as plt

    cs = a["centres"]
    ncol = min(len(cs), 3)
    nrow = -(-len(cs) // ncol)
    d = days(a["start"], len(a["observed_normal"]))
    fig, axs = plt.subplots(nrow, ncol, figsize=(15, 1.3 + 3.2 * nrow), sharex=True, sharey=True, squeeze=False)
    for ax, c in zip(axs.flat, cs):
        thin = 0.45 if len(c["u"]) < 80 else 0.25
        for u, f in zip(c["u"], c["first"]):
            ax.plot(
                d, u, color="#8d99a6" if f is None else house.WARM, lw=0.7, alpha=thin, zorder=1 if f is None else 2
            )
        ax.plot(d, c["normal"], color=house.ROLE["normal"], lw=2, ls="--", zorder=4)
        ax.plot(d, c["mean"], color=house.INK, lw=2.6, zorder=5)
        ax.axhline(0, color=house.ROLE["zero"], lw=1.2, zorder=3)
        ax.grid(axis="y", color=house.GRID, lw=0.7)
        ax.set_title(
            f"{c['name']}: {pct(c['p'][-1])} of {len(c['u'])} members, normally {pct(c['base'][-1])}", fontsize=12
        )
        month_axis(ax, a["start"], d[-1])
        ax.xaxis.set_tick_params(labelbottom=True)
    for ax in axs.flat[len(cs) :]:
        ax.remove()
    for ax in axs[:, 0]:
        ax.set_ylabel("m/s")
    from matplotlib.lines import Line2D

    fig.legend(
        handles=[
            Line2D([], [], color=house.WARM, lw=1.6, label="member with a sudden warming"),
            Line2D([], [], color="#8d99a6", lw=1.6, label="member without"),
            Line2D([], [], color=house.INK, lw=2.6, label="average"),
            Line2D([], [], color=house.ROLE["normal"], lw=2, ls="--", label="the model's own normal"),
        ],
        loc="lower center",
        ncol=4,
        frameon=False,
    )
    h = fig.get_figheight()
    titled(fig, "Each centre's members: zonal-mean zonal wind at 60°N, 10 hPa", words(a)[1].split(" · ")[0])
    fig.subplots_adjust(left=0.07, right=0.985, top=1 - 1.05 / h, bottom=0.8 / h, wspace=0.05, hspace=0.32)
    return save(fig, "season_centres.webp")


def when(a: dict) -> str:
    """The date of each member's first sudden warming: share a 10-day spell against the models' normal, then the dates."""
    import house
    import matplotlib.pyplot as plt

    start, cs = pd.Timestamp(a["start"]), a["centres"]
    y = a["start"].year + (a["months"][-1] < a["start"].month)
    end = pd.Timestamp(y, a["months"][-1], calendar.monthrange(y, a["months"][-1])[1])
    n = (end - start).days + 1
    edges = np.append(np.arange(0, n - 5, 10), n)
    fc, hc = np.zeros(len(edges) - 1), np.zeros(len(edges) - 1)
    for c in cs:
        k = [(f - start).days for f in c["first"] if f is not None]
        fc += np.histogram(k, edges, weights=[w for w, f in zip(c["weight"], c["first"]) if f is not None])[0] / len(cs)
        if c["hindcast_first"]:
            k, w = zip(*c["hindcast_first"])
            hc += np.histogram(k, edges, weights=w)[0] / len(cs)
    at = start + pd.to_timedelta(edges, "D")
    fig, (ax, bx) = plt.subplots(
        2,
        1,
        figsize=(12.5, 5.2 + 0.5 * len(cs)),
        sharex=True,
        gridspec_kw={"height_ratios": [3.2, 0.6 + 0.5 * len(cs)], "hspace": 0.1},
    )
    ax.bar(
        at[:-1], fc, np.diff(edges) - 0.6, align="edge", color=house.WARM, alpha=0.85, label="this forecast", zorder=2
    )
    ax.stairs(hc, at, color=house.INK, lw=2.2, baseline=None, label="the models' normal", zorder=3)
    ax.yaxis.set_major_formatter(lambda v, _: pct(v))
    ax.set_ylabel("share of members")
    ax.legend(loc="upper left")
    for i, c in enumerate(cs):
        on = [f for f in c["first"] if f is not None]
        step = min(0.26, 0.8 / max(map(on.count, on), default=1))  # the tallest stack stays in its row
        seen: dict = {}
        for f in sorted(on):
            k = seen[f] = seen.get(f, -1) + 1
            bx.plot(f, i + 0.5 * step * ((k + 1) // 2) * (-1) ** k, "o", ms=5.5, color=c["colour"], alpha=0.8, mew=0)
    bx.set_yticks(range(len(cs)), [c["name"] for c in cs], fontsize=11, color=house.INK)
    bx.set_ylim(len(cs) - 0.4, -0.6)
    bx.tick_params(axis="y", length=0)
    for q in (ax, bx):
        month_axis(q, start, end)
        q.grid(axis="x" if q is bx else "y", color=house.GRID, lw=0.7)
        q.set_axisbelow(True)
    k = np.concatenate([[(f - start).days for f in c["first"] if f is not None] for c in cs])
    w = np.concatenate([[w for w, f in zip(c["weight"], c["first"]) if f is not None] for c in cs])
    o = np.argsort(k)
    q = [start + pd.Timedelta(days=int(k[o][np.searchsorted(np.cumsum(w[o]) / w.sum(), t)])) for t in (0.25, 0.75)]
    title = f"When the first warming comes: half fall between {q[0].day} {q[0]:%B} and {q[1].day} {q[1]:%B}"
    titled(fig, title, words(a)[1].split(" · ")[0] + " · each dot a member's first sudden warming")
    h = fig.get_figheight()
    fig.subplots_adjust(left=0.115, right=0.985, top=1 - 0.95 / h, bottom=0.4 / h)
    house.legend_room(ax)
    return save(fig, "season_when.webp")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--issue", required=True, help="YYYYMM")
    issue = ap.parse_args().issue
    if int(issue[4:]) not in V.ISSUES:
        print(f"{issue}: no winter ahead; {OUT_JSON.name} keeps the last issue")
        return 0
    a = analyse(issue)
    import matplotlib

    matplotlib.use("Agg")
    import house

    house.apply()
    figures = [f(a) for f in (chance, daily, panels, when)]
    r = lambda v: [round(float(x), 3) for x in v]  # noqa: E731
    doc = {
        "generated": time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()),
        "issue": issue,
        "summary": ". ".join(words(a)),
        "windows": [calendar.month_name[m] for m in a["months"]] + ["any"],
        "all": {"chance": r(a["p"]), "normal": r(a["base"]), "differs": a["differs"].tolist()},
        "observed": {"rate": r(a["observed"]), "winters": a["observed_winters"]},
        "centres": [
            {
                "name": c["name"],
                "members": len(c["u"]),
                "chance": r(c["p"]),
                "normal": r(c["base"]),
                "hindcast": c["winters"],
            }
            for c in a["centres"]
        ],
        "waiting": [n for n, _, _ in CENTRES if n not in {c["name"] for c in a["centres"]}],
        "skill": a["skill"],
        "figures": figures,
    }
    OUT_JSON.write_text(json.dumps(doc, ensure_ascii=False, separators=(",", ":")) + "\n")
    print(
        json.dumps(
            {k: doc[k] for k in ("summary", "all", "observed", "centres", "waiting", "skill")}, ensure_ascii=False
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
