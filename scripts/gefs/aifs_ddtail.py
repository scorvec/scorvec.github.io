#!/usr/bin/env python3
"""The tail risk in AIFS-SUBS's national gas-weighted heating degree days, the cold tail first: how cold the coldest day of
the coming weeks is, against normal and against the runs before.

  departure  every member's daily GWHDD as aifs_degdays.py makes them, the model's drift removed, less CPC's normal, over
             the standard deviation of CPC's own daily values about it (winters 1991/92-2020/21, within +-WINDOW days of
             the date); to each is added the scatter MISS that the step from 00 UTC to CPC's daily mean leaves out,
             averaged over DRAWS draws of it
  coldest    the measure: each member's highest departure over days 1-SPAN, averaged over the members
  normal     twice: the same in the model's hindcast from start dates near the run's (hindcast.start_weights), at the
             same leads, and in CPC's record over the same dates moved up to +-SHIFT days either way
  verdict    below or above average where the run differs in the same direction from both, each by more than the 95 %
             range of the difference, resampling the run's members, the hindcast's years and the record's winters
  change     the measure against the newest earlier run's over the days they share: a permutation test that deals whole
             members out between the two runs
  trend      the straight line through the measure of up to TREND runs over the days they all share, tested alike
  chance     beside it, the share of the members with a day past SIGMAS, SEVERE and RARE, and the record's own ("usual")

The weekly chances are not tested. scripts/aifssubs/tail_test.py finds such days in the model's hindcast about as often
as in the record. The measure is kept run by run in the data file so that its history builds up.

    python aifs_ddtail.py --date 20261223 --work DIR --site SITE     (after aifs_degdays.py, with its files, and
                                                                      aifssubs_tail_series.npz of tail_test.py)
    -> assets/aifssubs/aifssubs_ddtail.webp, assets/aifssubs/data/aifssubs_ddtail.json
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "lib"), str(HERE.parent / "aifssubs")]
import aifs_degdays as DD
import house
import palette
from hindcast import start_weights

SIGMAS, SEVERE, RARE, WINDOW, SHIFT = 2.0, 2.5, 3.0, 15, 10
SPAN = 44  # days of the measure: a run's first 44, all of which the run a day later shares but one
KEEP = 60  # runs of history
TREND = 5  # runs, the newest included
MISS = 1.0  # GWHDD: the standard deviation of that step's daily miss on winters left out of its fit (degdays_fit.py)
DRAWS = 100
RESAMPLES = 4000
SURE = 0.05
SIDES = {"cold": (1, "#2f6690"), "warm": (-1, "#b4541f")}  # the sign of the departure in heating degree days


def season_day(days) -> np.ndarray:
    """Days since 1 December on the common-year calendar (29 February counts as the 28th)."""
    d = pd.DatetimeIndex(days)
    day = np.where((d.month == 2) & (d.day == 29), 28, d.day)
    return np.array(
        [
            (dt.date(2001 if m < 7 else 2000, m, k) - dt.date(2000, 12, 1)).days
            for m, k in zip(d.month.tolist(), day.tolist())
        ]
    )


class Record:
    """CPC's departures from normal in the base winters, in standard deviations of the date."""

    def __init__(self, fit):
        d = pd.to_datetime(fit["days"])
        ok = (d >= "1991-07-01") & (d < "2021-07-01")
        self.days, self.fit = d[ok], fit
        self.gone = fit["national"][ok, 0] - DD.normal(fit, self.days)[:, 0]
        self.when = season_day(self.days)
        self.z = pd.Series(self.gone / self.sigma(self.days), self.days)

    def sigma(self, days) -> np.ndarray:
        near = np.abs(self.when - season_day(days)[:, None]) <= WINDOW
        return np.sqrt((near * self.gone**2).sum(1) / near.sum(1))

    def peaks(self, days, sign: int = 1) -> list:
        """Each winter's highest departure over the dates, one value for every shift the record covers."""
        out = []
        winter = days[0].year - (days[0].month < 7)  # a run whose first day is in January belongs to the year before's
        for y in range(1991, 2021):
            row = []
            for shift in range(-SHIFT, SHIFT + 1):
                moved = [d + pd.DateOffset(years=y - winter) + pd.Timedelta(days=shift) for d in days]
                z = self.z.reindex(moved)
                if z.notna().all():
                    row.append((sign * z).max())
            out.append(np.array(row))
        return out

    def usual(self, days, sign: int, level: float = SIGMAS) -> float:
        """The share of the winters with such a day over the dates."""
        return float((np.concatenate(self.peaks(days, sign)) >= level).mean())


def scattered(gwhdd, days, record: Record, seed: int) -> np.ndarray:
    """(draw, ...): GWHDD (..., day) with the scatter added, as departures in standard deviations."""
    miss = np.random.default_rng(seed).normal(0, MISS, (DRAWS, *gwhdd.shape))
    shape = np.shape(days)
    flat = pd.DatetimeIndex(np.ravel(days))
    normal = DD.normal(record.fit, flat)[:, 0].reshape(shape)
    return (gwhdd + miss - normal) / record.sigma(flat).reshape(shape)


def standard(date: str, work: Path, record: Record, table) -> tuple | None:
    """(days, (draw, member, day)): a run's departures from normal in standard deviations."""
    run = DD.forecast(date, work, record.fit, table)
    if run is None:
        return None
    return run[0], scattered(run[1][0], run[0], record, int(date))


def hindcast_peaks(init, series, record: Record) -> tuple:
    """((draw, member, start), the starts' weights, their years): the coldest days of the hindcast near a start date."""
    starts = np.unique(series["start"])
    weight = dict(zip(starts, start_weights(init, starts)))
    w = np.array([weight[s] for s in series["start"]])
    near = w > 0
    days = pd.to_datetime(series["days"][near].ravel()).to_numpy().reshape(near.sum(), -1)
    z = scattered(np.moveaxis(series["model"][near], 1, 0), days, record, 0)
    return z[..., :SPAN].max(-1), w[near], series["year"][near]


def chance(z, sign: int, level: float = SIGMAS) -> float:
    """The share of the members with a day past the threshold."""
    return round(float((sign * z >= level).any(-1).mean()), 4)


def coldest(z) -> np.ndarray:
    """Each member's highest departure, averaged over the draws of the scatter."""
    return z.max(-1).mean(0)


def resampled(x, rng) -> np.ndarray:
    """The means of RESAMPLES samples of x drawn from it."""
    return x[rng.integers(0, len(x), (RESAMPLES, len(x)))].mean(1)


def ranged(mean: float, draws) -> list:
    return [round(float(v), 3) for v in (mean, *np.percentile(draws, (2.5, 97.5)))]


def against_normal(init, days, z, series, record: Record) -> dict:
    """The measure of a run beside the hindcast's and the record's: means with 95 % ranges, the middle 80 %, verdict."""
    rng = np.random.default_rng(0)
    days, z = days[:SPAN], z[..., :SPAN]
    now = coldest(z)
    ours = resampled(now, rng)
    model, w, years = hindcast_peaks(init, series, record)
    each = model.mean((0, 1))
    names, at = np.unique(years, return_inverse=True)
    top, bottom = np.bincount(at, w * each), np.bincount(at, w)
    pick = rng.integers(0, len(names), (RESAMPLES, len(names)))
    theirs = top[pick].sum(1) / bottom[pick].sum(1)
    winters = record.peaks(days)
    mean = np.array([x.mean() for x in winters])
    past = resampled(mean, rng)

    def middle(x, weight=None):
        order = np.argsort(x)
        share = np.cumsum(np.ones(len(x)) if weight is None else weight[order])
        return [round(float(np.interp(q * share[-1], share, x[order])), 3) for q in (0.1, 0.9)]

    out = {
        "run": {"mean": ranged(now.mean(), ours), "middle": middle(z.max(-1).ravel())},
        "hindcast": {
            "mean": ranged(top.sum() / bottom.sum(), theirs),
            "middle": middle(model.ravel(), np.broadcast_to(w, model.shape).ravel()),
        },
        "record": {
            "mean": ranged(mean.mean(), past),
            "middle": middle(np.concatenate(winters), np.concatenate([np.full(len(x), 1 / len(x)) for x in winters])),
        },
    }
    side = []
    for name, draws in (("hindcast", theirs), ("record", past)):
        gap = out[name]["less"] = ranged(now.mean() - out[name]["mean"][0], ours - draws)
        side.append(-1 if gap[2] < 0 else 1 if gap[1] > 0 else 0)
    out["verdict"] = {-2: "lower", 2: "higher"}.get(sum(side), "near")
    return out


def shuffled(groups, measure) -> tuple:
    """(measure of the groups, its p value): how often members dealt out at random to the groups give as much."""
    rng = np.random.default_rng(0)
    pool, cut = np.concatenate(groups), np.cumsum([len(g) for g in groups])[:-1]
    value = measure(groups)
    dealt = [abs(measure(np.split(rng.permutation(pool), cut))) for _ in range(RESAMPLES)]
    return float(value), (1 + sum(bool(d >= abs(value)) for d in dealt)) / (RESAMPLES + 1)


def shared(runs) -> list:
    """Every run's members' coldest days over the days that all the runs hold."""
    both = runs[0][0]
    for days, _ in runs[1:]:
        both = both.intersection(days)
    return [coldest(z[..., days.get_indexer(both)]) for days, z in runs]


def change(run, old) -> dict:
    """The measure against an earlier run's."""
    now, was = shared([run, old])
    _, p = shuffled([now, was], lambda g: g[0].mean() - g[1].mean())
    return {
        "now": round(float(now.mean()), 3),
        "was": round(float(was.mean()), 3),
        "p": round(p, 4),
        "sure": bool(p < SURE),
    }


def trend(runs: dict) -> dict | None:
    """The line through the measure of the runs, {date: (days, z)}, per day; None with fewer than three."""
    if len(runs) < 3:
        return None
    x = np.array([(pd.Timestamp(d) - pd.Timestamp(min(runs))).days for d in sorted(runs)], float)
    x -= x.mean()
    slope, p = shuffled(
        shared([runs[d] for d in sorted(runs)]), lambda g: (x * [v.mean() for v in g]).sum() / (x**2).sum()
    )
    return {"runs": len(runs), "per_day": round(slope, 4), "p": round(p, 4), "sure": bool(p < SURE)}


def headline(verdict: str) -> str:
    """The cold tail's verdict in words."""
    said = {"lower": "below average", "higher": "above average", "near": "near average"}
    return f"Cold tail risk {said[verdict]} for this time of year"


def periods(days, z, before, record: Record) -> list:
    """The chance by week, and the run before's where it holds the whole week."""
    rows = []
    for i in range(0, len(days) - 6, 7):
        d, now = days[i : i + 7], z[..., i : i + 7]
        row = {"from": f"{d[0]:%Y-%m-%d}", "to": f"{d[-1]:%Y-%m-%d}"}
        for side, (sign, _) in SIDES.items():
            row[side] = {"chance": chance(now, sign), "usual": round(record.usual(d, sign), 4)}
            if before and d[-1] <= before[0][-1]:
                row[side]["was"] = chance(before[1][..., before[0].get_indexer(d)], sign)
        row["cold"]["severe"] = chance(now, 1, SEVERE)
        rows.append(row)
    return rows


def percent(x: float) -> str:
    return f"{100 * x:.0f}%"


def figure(init, days, z, before, was, result, weeks, history, out: Path):
    house.apply()
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator, PercentFormatter

    colour, ink, cold = palette.MODEL["aifssubs"], house.INK, SIDES["cold"][1]
    normal, moved, line, total = (result[k] for k in ("normal", "change", "trend", "all"))
    fig, axes = plt.subplots(
        2, 2, figsize=(16, 11), gridspec_kw={"height_ratios": [1.15, 1], "hspace": 0.5, "wspace": 0.14}
    )
    axes = axes.ravel()
    fig.subplots_adjust(left=0.055, right=0.985, top=0.81, bottom=0.115)

    ax = axes[0]
    ax.fill_between(
        days, *np.percentile(z, (5, 95), axis=(0, 1)), color=colour, alpha=0.2, lw=0, label="5th–95th percentile"
    )
    edge = np.percentile(z, (1, 99), axis=(0, 1))
    ax.plot(days, edge[1], color=colour, lw=1.4, label="1st and 99th")
    ax.plot(days, edge[0], color=colour, lw=1.4)
    ax.plot(days, z.mean((0, 1)), color=colour, lw=2.6, label="mean")
    if before:
        for q, label in ((5, None), (95, f"5th and 95th, {was:%-d %b} run")):
            ax.plot(before[0], np.percentile(before[1], q, (0, 1)), color=ink, ls=":", lw=2, label=label)
    ax.axhline(0, color=palette.ROLE["zero"], lw=1)
    top = max(RARE, np.abs(edge).max()) + 0.4
    ax.set_ylim(-top, top)
    for sign, side_colour in SIDES.values():
        ax.axhline(sign * SIGMAS, color=side_colour, lw=1.8, ls="--")
        ax.axhspan(sign * SIGMAS, sign * top, color=side_colour, alpha=0.07, lw=0)
    ax.axhline(SEVERE, color=cold, lw=1.8, ls=":")
    across = dict(transform=ax.get_yaxis_transform(), fontsize=12, color=ink)
    ax.text(0.2, SEVERE, f"severe, {SEVERE}σ", va="bottom", **across)
    ax.text(0.008, (SEVERE + top) / 2, "cold tail", va="center", fontweight="semibold", **across)
    ax.text(0.008, -(SIGMAS + top) / 2, "warm tail", va="center", fontweight="semibold", **across)
    ax.set_ylabel("standard deviations")
    ax.set_title("Daily GWHDD against normal, in σ of the date", loc="left")
    ax.xaxis.set_major_locator(mdates.WeekdayLocator(byweekday=days[0].weekday()))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%-d %b"))
    ax.set_xlim(days[0], days[-1])
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.09), ncol=2, frameon=False)

    ax = axes[1]
    rows = (("run", "This run", colour), ("hindcast", "Model's hindcast", ink), ("record", "Record, 1991–2020", ink))
    for y, (name, _, c) in enumerate(rows):
        (mean, lo, hi), (a, b) = normal[name]["mean"], normal[name]["middle"]
        ax.barh(y, b - a, 0.4, a, color=c, alpha=0.22, label="8 in 10 members or winters" if y == 1 else None)
        ax.errorbar(
            mean,
            y,
            xerr=[[mean - lo], [hi - mean]],
            color=c,
            marker="o",
            ms=9,
            lw=2.6,
            capsize=5,
            label="average, with its 95% range" if y == 1 else None,
        )
        ax.annotate(
            f"{mean:.1f}σ", (mean, y - 0.2), (0, 4), textcoords="offset points", ha="center", fontsize=12, color=ink
        )
    ax.set_yticks([])
    low = min(0, min(normal[r[0]]["middle"][0] for r in rows) - 0.5)
    ax.set_xlim(low, max(normal[r[0]]["middle"][1] for r in rows) + 0.2)
    for y, (_, label, _) in enumerate(rows):
        ax.text(0.008, y, label, transform=ax.get_yaxis_transform(), va="center", fontsize=12, color=ink)
    ax.set_ylim(len(rows) - 0.4, -0.7)
    ax.set_xlabel("standard deviations above normal")
    ax.set_title(f"The coldest day in days 1–{SPAN}, against normal", loc="left")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2, frameon=False)

    ax = axes[2]
    x, wide = np.arange(len(weeks)), 0.5
    rows = [w["cold"] for w in weeks]
    ax.bar(x, [r["chance"] for r in rows], wide, color=cold, label="this run")
    ax.bar(x, [r["severe"] for r in rows], wide, color="#12304a", label=f"of which {SEVERE}σ or more")
    ax.hlines([r["usual"] for r in rows], x - wide / 2, x + wide / 2, color=ink, lw=2.2, label="usual, 1991–2020")
    held = [(a, r["was"]) for a, r in zip(x, rows) if "was" in r]
    if held:
        style = dict(s=70, facecolor="white", edgecolor=ink, lw=1.8, zorder=4, clip_on=False)
        ax.scatter(*zip(*held), **style, label=f"{was:%-d %b} run")
    for a, r in zip(x, rows):
        y = max(r["chance"], r.get("was", 0))
        y = r["usual"] if y < r["usual"] < y + 0.02 else y  # clear of the usual's mark
        ax.annotate(
            percent(r["chance"]), (a, y), (0, 9), textcoords="offset points", ha="center", fontsize=12, color=ink
        )
    ax.set_ylim(0, max(0.1, 1.25 * max(max(r["chance"], r["usual"], r.get("was", 0)) for r in rows)))
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.yaxis.set_major_locator(MaxNLocator(5, steps=[1, 2, 5, 10]))  # whole per cents
    ax.set_xticks(x, [f"{pd.Timestamp(w['from']):%-d %b} –\n{pd.Timestamp(w['to']):%-d %b}" for w in weeks])
    ax.set_title("Chance of a cold day of 2σ or more, by week", loc="left")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, frameon=False)

    ax = axes[3]
    kept = [h for h in history if "coldest" in h]
    when = pd.to_datetime([h["run"] for h in kept])
    mean, lo, hi = np.array([h["coldest"] for h in kept]).T
    ax.errorbar(
        when,
        mean,
        [mean - lo, hi - mean],
        color=colour,
        lw=2.4,
        elinewidth=1.6,
        capsize=4,
        marker="o",
        ms=8,
        label="average coldest day, with its 95% range",
    )
    style = dict(color=ink, lw=1.8)
    ax.plot(when, [h["coldest_hindcast"] for h in kept], ls="--", **style, label="normal, hindcast")
    ax.plot(when, [h["coldest_record"] for h in kept], ls=":", **style, label="normal, record")
    ax.set_ylim(0, None)
    ax.set_ylabel("standard deviations")
    ax.xaxis.set_major_locator(mdates.DayLocator(interval=max(1, len(kept) // 10)))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%-d %b"))
    ax.set_xlim(
        when[0] - pd.Timedelta(hours=14), max(when[-1], when[0] + pd.Timedelta(days=6)) + pd.Timedelta(hours=14)
    )
    ax.set_title(f"The coldest day in days 1–{SPAN}, run by run", loc="left")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, frameon=False)

    said = f"Run of {init:%-d %b %Y} 00Z, {z.shape[1]} members."
    if moved:
        verdict = "a real change" if moved["sure"] else "no real change"
        said += f" Since the {was:%-d %b} run, over the days both cover: {moved['was']:.2f}σ to {moved['now']:.2f}σ, {verdict} (p = {moved['p']:.2f})."
    if line:
        way = ("rising" if line["per_day"] > 0 else "falling") if line["sure"] else "no trend"
        said += f" Last {line['runs']} runs: {way}."
    means = {k: normal[k]["mean"][0] for k in ("run", "hindcast", "record")}
    c = total["cold"]
    fig.text(0.055, 0.962, "AIFS-SUBS: tail risk in US gas-weighted heating demand", fontsize=17, fontweight="semibold")
    fig.text(0.055, 0.93, headline(normal["verdict"]), fontsize=15, fontweight="semibold", color=ink)
    fig.text(
        0.055,
        0.862,
        f"Heating demand on the coldest day by {days[SPAN - 1]:%-d %b}, average of the members: {means['run']:.1f}σ above normal, against {means['hindcast']:.1f}σ "
        f"in the model's hindcast and {means['record']:.1f}σ in the record.\n"
        f"Chance of a cold day of 2σ or more: {percent(c['chance'])} (usual {percent(c['usual'])}); severe, {SEVERE}σ or more: "
        f"{percent(c['severe'])} (usual {percent(c['severe_usual'])}); {RARE:.0f}σ or more: {percent(c['rare'])}. "
        f"Warm day of 2σ: {percent(total['warm']['chance'])} (usual {percent(total['warm']['usual'])}).\n{said}",
        fontsize=11,
        color=house.INK2,
    )
    house.source(
        fig,
        "ECMWF AIFS-SUBS v0.1 (beta), run for this site, drift removed. GWHDD by CPC's method; normal, standard deviation (σ) and record: NOAA CPC, winters 1991/92–2020/21.",
    )
    fig.savefig(out, dpi=125)
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", required=True)
    ap.add_argument("--work", required=True, help="the directory aifs_degdays.py reads")
    ap.add_argument("--site", default=str(HERE.parents[1]))
    a = ap.parse_args()
    init, work = pd.Timestamp(a.date), Path(a.work)
    out = Path(a.site) / "assets" / "aifssubs"
    page, store = out / "data" / "aifssubs.json", out / "data" / "aifssubs_ddtail.json"
    record = Record(np.load(work / "aifssubs_degdays_fit.npz"))
    table, series = (np.load(work / f"aifssubs_{n}.npz") for n in ("drift_t2m", "tail_series"))
    meta = json.loads(page.read_text()) if page.exists() else {}
    run = standard(a.date, work, record, table)
    if run is None:  # out of the hindcast's season
        page.write_text(json.dumps(meta | {"ddtail": False}, indent=1))
        return 0
    days, z = run

    history = {h["run"]: h for h in json.loads(store.read_text())["history"]} if store.exists() else {}
    runs = {a.date: run}
    for back in range(1, TREND):
        date = f"{init - pd.Timedelta(days=back):%Y%m%d}"
        old = standard(date, work, record, table) if (work / f"aifssubs_t2m_{date}.npz").exists() else None
        if old is not None:
            runs[date] = old
    for date, (d, v) in runs.items():
        if date == a.date or "coldest" not in history.get(date, {}):
            normal = against_normal(pd.Timestamp(date), d, v, series, record)
            history[date] = {
                "run": date,
                "members": v.shape[1],
                "coldest": normal["run"]["mean"],
                "coldest_hindcast": normal["hindcast"]["mean"][0],
                "coldest_record": normal["record"]["mean"][0],
                "cold": chance(v[..., :SPAN], 1),
                "cold_severe": chance(v[..., :SPAN], 1, SEVERE),
                "warm": chance(v[..., :SPAN], -1),
            }
        if date == a.date:
            ours = normal
    history = [history[k] for k in sorted(history) if k <= a.date][-KEEP:]

    last = max((d for d in runs if d != a.date), default=None)
    was = last and pd.Timestamp(last)
    before = runs[last] if last and (init - was).days <= DD.PREVIOUS else None
    total = {
        side: {"chance": chance(z[..., :SPAN], sign), "usual": round(record.usual(days[:SPAN], sign), 4)}
        for side, (sign, _) in SIDES.items()
    }
    total["cold"] |= {
        "severe": chance(z[..., :SPAN], 1, SEVERE),
        "severe_usual": round(record.usual(days[:SPAN], 1, SEVERE), 4),
        "rare": chance(z[..., :SPAN], 1, RARE),
    }
    result = {"normal": ours, "change": before and change(run, before), "trend": trend(runs), "all": total}
    weeks = periods(days, z, before, record)
    figure(init, days, z, before, was, result, weeks, history, out / "aifssubs_ddtail.webp")
    store.write_text(
        json.dumps(
            {
                "init": f"{init:%Y-%m-%d} 00Z",
                "previous": f"{was:%Y-%m-%d} 00Z" if before else None,
                "sigmas": SIGMAS,
                **result,
                "weeks": weeks,
                "history": history,
                "generated": dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%MZ"),
            }
        )
    )
    page.write_text(json.dumps(meta | {"ddtail": headline(ours["verdict"])}, indent=1))
    print(result)
    return 0


if __name__ == "__main__":
    sys.exit(main())
