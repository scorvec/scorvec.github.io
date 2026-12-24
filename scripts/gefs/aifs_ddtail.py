#!/usr/bin/env python3
"""The tail risk in AIFS-SUBS's national gas-weighted heating degree days: the chance of a day at least 2 standard
deviations from normal, cold or warm, and how it moved since the run before.

  sigma    the spread of CPC's own daily GWHDD about its normal, winters 1991/92-2020/21, within +-WINDOW days of the date
  chance   the share of the members with at least one such day in the period (a week, or all the days): every member's
           degree days as aifs_degdays.py makes them, the model's drift removed, plus the scatter MISS that the step from
           00 UTC to CPC's daily mean leaves out (without it days swing about 8 % too little in the hindcast, whose
           weekly totals spread as CPC's record does), averaged over DRAWS draws of it
  usual    the same share of those winters in CPC's record, over the same dates moved up to +-SHIFT days either way
  change   against the newest earlier run, both over the days they share; beyond chance where Fisher's exact test on the
           two member counts gives p < 0.05

  verdict  each tail over all the days against the usual: lower or higher where the number of members with such a day
           would be that far from the usual share by chance less than 5 % of the time (binomial test), otherwise near

The index is the chance over all the days, kept run by run in the data file so that its history builds up.

    python aifs_ddtail.py --date 20261223 --work DIR --site SITE     (after aifs_degdays.py, with its files)
    -> assets/aifssubs/aifssubs_ddtail.webp, assets/aifssubs/data/aifssubs_ddtail.json

--record-only adds the run to the data file without the figure: the page goes without the product until the model's
daily extremes have been tested member by member in its hindcast (hindcast.py daily).
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import beta, binomtest, fisher_exact

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "lib")]
import aifs_degdays as DD
import house
import palette

SIGMAS, WINDOW, SHIFT = 2.0, 15, 10
SPAN = 44  # days of the index: a run's first 44, all of which the run a day later shares but one
KEEP = 60  # runs of history
MISS = 1.0  # GWHDD: the standard deviation of that step's daily miss on winters left out of its fit (degdays_fit.py)
DRAWS = 100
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

    def usual(self, days, sign: int) -> float:
        """The share of the winters with such a day over the dates."""
        hits = []
        for y in range(1991, 2021):
            for shift in range(-SHIFT, SHIFT + 1):
                moved = [d + pd.DateOffset(years=y - days[0].year) + pd.Timedelta(days=shift) for d in days]
                z = self.z.reindex(moved)
                if z.notna().all():
                    hits.append((sign * z >= SIGMAS).any())
        return float(np.mean(hits))


def standard(date: str, work: Path, record: Record, table) -> tuple | None:
    """(days, (draw, member, day)): a run's departures from normal in standard deviations."""
    run = DD.forecast(date, work, record.fit, table)
    if run is None:
        return None
    days, (gwhdd, _) = run
    miss = np.random.default_rng(int(date)).normal(0, MISS, (DRAWS, *gwhdd.shape))
    return days, (gwhdd + miss - DD.normal(record.fit, days)[:, 0]) / record.sigma(days)


def chance(z, sign: int) -> float:
    """The share of the members with a day past the threshold."""
    return round(float((sign * z >= SIGMAS).any(-1).mean()), 4)


def index_of(date: str, days, z, record: Record) -> dict:
    """A run's row of the history."""
    row = {"run": date, "members": z.shape[1]}
    for side, (sign, _) in SIDES.items():
        row[side] = chance(z[..., :SPAN], sign)
        row[f"{side}_usual"] = round(record.usual(days[:SPAN], sign), 4)
    return row


def compare(new, old, sign: int) -> dict:
    (a, n), (b, m) = ((chance(z, sign), z.shape[1]) for z in (new, old))
    i, j = round(a * n), round(b * m)
    p = float(fisher_exact([[i, n - i], [j, m - j]])[1])
    return {"now": a, "was": b, "p": round(p, 4), "sure": p < 0.05}


def against(share: float, usual: float, n: int) -> str:
    """Where a share of n members stands against the usual one."""
    if binomtest(round(share * n), n, usual).pvalue >= 0.05:
        return "near"
    return "lower" if share < usual else "higher"


def headline(total) -> str:
    """The verdict in words, in one clause where both tails say the same."""
    said = {"lower": "lower than normal", "higher": "higher than normal", "near": "near normal"}
    cold, warm = (said[total[side]["verdict"]] for side in SIDES)
    return f"Cold and warm tail risk both {cold}" if cold == warm else f"Cold tail risk {cold}, warm tail risk {warm}"


def periods(days, z, before, record: Record) -> list:
    """The chance by week, and against the run before over the days of the week that both hold."""
    rows = []
    for i in range(0, len(days) - 6, 7):
        d = days[i : i + 7]
        row = {"from": f"{d[0]:%Y-%m-%d}", "to": f"{d[-1]:%Y-%m-%d}"}
        for side, (sign, _) in SIDES.items():
            row[side] = {
                "chance": chance(z[..., i : i + 7], sign),
                "usual": round(record.usual(d, sign), 4),
            }
            if before and d[-1] <= before[0][-1]:
                row[side] |= compare(z[..., i : i + 7], before[1][..., before[0].get_indexer(d)], sign)
        rows.append(row)
    return rows


def percent(x: float) -> str:
    return f"{100 * x:.0f}%"


def figure(init, days, z, before, was, weeks, total, history, out: Path):
    house.apply()
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator, PercentFormatter

    colour, ink = palette.MODEL["aifssubs"], house.INK
    fig, axes = plt.subplots(3, 1, figsize=(13.4, 14.0), gridspec_kw={"height_ratios": [1.35, 1, 0.9], "hspace": 0.5})
    fig.subplots_adjust(left=0.065, right=0.985, top=0.868, bottom=0.06)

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
    top = max(3.0, np.abs(edge).max() + 0.3)
    ax.set_ylim(-top, top)
    for sign, side_colour in SIDES.values():
        ax.axhline(sign * SIGMAS, color=side_colour, lw=1.8, ls="--")
        ax.axhspan(sign * SIGMAS, sign * top, color=side_colour, alpha=0.07, lw=0)
    ax.text(0.008, 0.965, "cold tail", transform=ax.transAxes, va="top", fontsize=12, color=ink, fontweight="semibold")
    ax.text(
        0.008, 0.035, "warm tail", transform=ax.transAxes, va="bottom", fontsize=12, color=ink, fontweight="semibold"
    )
    ax.set_ylabel("standard deviations")
    ax.set_title("Daily GWHDD against normal", loc="left")
    ax.xaxis.set_major_locator(mdates.WeekdayLocator(byweekday=days[0].weekday()))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%-d %b"))
    ax.set_xlim(days[0], days[-1])
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.09), ncol=4, frameon=False)

    ax = axes[1]
    x, wide = np.arange(len(weeks)), 0.32
    for k, (side, (_, side_colour)) in enumerate(SIDES.items()):
        at = x + (k - 0.5) * (wide + 0.04)
        ax.bar(at, [w[side]["chance"] for w in weeks], wide, color=side_colour, label=f"{side} day, this run")
        ax.hlines(
            [w[side]["usual"] for w in weeks],
            at - wide / 2,
            at + wide / 2,
            color=ink,
            lw=2.2,
            label="usual, 1991–2020" if k else None,
        )
        held = [(a, w[side]["was"]) for a, w in zip(at, weeks) if "was" in w[side]]
        if held:
            ax.scatter(
                *zip(*held),
                s=70,
                facecolor="white",
                edgecolor=ink,
                lw=1.8,
                zorder=4,
                clip_on=False,
                label=f"{was:%-d %b} run" if k else None,
            )
        for a, w in zip(at, weeks):
            r = w[side]
            y = max(r["chance"], r.get("was", 0))
            y = r["usual"] if y < r["usual"] < y + 0.02 else y  # clear of the usual's mark
            ax.annotate(
                percent(r["chance"]),
                (a, y),
                (0, 9),
                textcoords="offset points",
                ha="center",
                fontsize=12,
                fontweight="bold" if r.get("sure") else "normal",
                color=ink,
            )
    most = max(max(w[s]["chance"], w[s]["usual"], w[s].get("was", 0)) for w in weeks for s in SIDES)
    ax.set_ylim(0, max(0.1, most * 1.25))
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.yaxis.set_major_locator(MaxNLocator(6, steps=[1, 2, 5, 10]))  # whole per cents
    ax.set_xticks(x, [f"{pd.Timestamp(w['from']):%-d %b} – {pd.Timestamp(w['to']):%-d %b}" for w in weeks])
    ax.set_title("Chance of at least one 2σ day, by week (bold: changed beyond chance)", loc="left")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=4, frameon=False)

    ax = axes[2]
    when = pd.to_datetime([h["run"] for h in history])
    for side, (_, side_colour) in SIDES.items():
        n, share = np.array([h["members"] for h in history]), np.array([h[side] for h in history])
        k = np.rint(share * n)
        lo, hi = np.nan_to_num(beta.ppf(0.025, k, n - k + 1)), np.nan_to_num(beta.ppf(0.975, k + 1, n - k), nan=1.0)
        nudge = pd.Timedelta(hours=1.5 if side == "warm" else -1.5)
        ax.errorbar(
            when + nudge,
            share,
            [share - lo, hi - share],
            color=side_colour,
            lw=2.4,
            elinewidth=1.4,
            capsize=4,
            marker="o",
            ms=8,
            label=f"{side}, with its 95% range",
        )
        ax.plot(when, [h[f"{side}_usual"] for h in history], color=side_colour, ls="--", lw=1.8, label=f"usual, {side}")
    ax.set_ylim(0, None)
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.xaxis.set_major_locator(mdates.DayLocator(interval=max(1, len(history) // 10)))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%-d %b"))
    ax.set_xlim(
        when[0] - pd.Timedelta(hours=14), max(when[-1], when[0] + pd.Timedelta(days=6)) + pd.Timedelta(hours=14)
    )
    ax.set_title(f"Tail risk index run by run: chance of at least one 2σ day in days 1–{SPAN}", loc="left")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=4, frameon=False)

    def words(side):
        return f"{side} {percent(total[side]['chance'])} (usual {percent(total[side]['usual'])})"

    def moved(side):
        r = total[side]
        return f"{side} {percent(r['was'])} to {percent(r['now'])}" + ("" if r["sure"] else " (within chance)")

    title = "AIFS-SUBS: tail risk in US gas-weighted heating demand"
    fig.text(0.065, 0.971, title, fontsize=17, fontweight="semibold", color=ink)
    fig.text(0.065, 0.945, headline(total), fontsize=15, fontweight="semibold", color=ink)
    since = f" Since the {was:%-d %b} run: {moved('cold')}, {moved('warm')}." if before else ""
    fig.text(
        0.065,
        0.908,
        f"Chance of a day at least 2 standard deviations (2σ) from normal by {days[-1]:%-d %b}: {words('cold')}, {words('warm')}.\n"
        f"Run of {init:%-d %b %Y} 00Z, {z.shape[1]} members.{since}",
        fontsize=10.5,
        color=house.INK2,
    )
    house.source(
        fig,
        "ECMWF AIFS-SUBS v0.1 (beta), run for this site, drift removed. GWHDD by CPC's method; normal and standard deviation: NOAA CPC, winters 1991/92–2020/21.",
    )
    fig.savefig(out, dpi=125)
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", required=True)
    ap.add_argument("--work", required=True, help="the directory aifs_degdays.py reads")
    ap.add_argument("--site", default=str(HERE.parents[1]))
    ap.add_argument("--record-only", action="store_true", help="the data file only, no figure")
    a = ap.parse_args()
    init, work = pd.Timestamp(a.date), Path(a.work)
    out = Path(a.site) / "assets" / "aifssubs"
    page, store = out / "data" / "aifssubs.json", out / "data" / "aifssubs_ddtail.json"
    record = Record(np.load(work / "aifssubs_degdays_fit.npz"))
    table = np.load(work / "aifssubs_drift_t2m.npz")
    meta = json.loads(page.read_text()) if page.exists() else {}
    run = standard(a.date, work, record, table)
    if run is None:  # out of the hindcast's season
        page.write_text(json.dumps(meta | {"ddtail": False}, indent=1))
        return 0
    days, z = run

    history = {h["run"]: h for h in json.loads(store.read_text())["history"]} if store.exists() else {}
    before, was = None, None
    for p in sorted(work.glob("aifssubs_t2m_*.npz"), reverse=True):
        date = p.stem.split("_")[-1]
        back = (init - pd.Timestamp(date)).days
        if back <= 0 or (before and date in history):
            continue
        old = standard(date, work, record, table)
        if old is None:
            continue
        history[date] = index_of(date, *old, record)
        if before is None and back <= DD.PREVIOUS:
            before, was = old, pd.Timestamp(date)
    history[a.date] = index_of(a.date, days, z, record)
    history = [history[k] for k in sorted(history) if k <= a.date][-KEEP:]

    weeks = periods(days, z, before, record)
    total = {}
    for side, (sign, _) in SIDES.items():
        total[side] = {"chance": chance(z, sign), "usual": round(record.usual(days, sign), 4)}
        total[side]["verdict"] = against(total[side]["chance"], total[side]["usual"], z.shape[1])
        if before:
            both = days.intersection(before[0])
            total[side] |= compare(z[..., days.get_indexer(both)], before[1][..., before[0].get_indexer(both)], sign)
    if a.record_only:
        (out / "aifssubs_ddtail.webp").unlink(missing_ok=True)
    else:
        figure(init, days, z, before, was, weeks, total, history, out / "aifssubs_ddtail.webp")
    store.write_text(
        json.dumps(
            {
                "init": f"{init:%Y-%m-%d} 00Z",
                "previous": was and f"{was:%Y-%m-%d} 00Z",
                "sigmas": SIGMAS,
                "all": total,
                "weeks": weeks,
                "history": history,
                "generated": dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%MZ"),
            }
        )
    )
    page.write_text(json.dumps(meta | {"ddtail": not a.record_only}, indent=1))
    print(total)
    return 0


if __name__ == "__main__":
    sys.exit(main())
