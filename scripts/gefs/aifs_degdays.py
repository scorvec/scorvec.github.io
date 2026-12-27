#!/usr/bin/env python3
"""National degree days of an AIFS-SUBS run by CPC's method: gas-weighted heating (GWHDD) and population-weighted
cooling (PWCDD) of the contiguous US, days 1-45, every member.

  temperature  each member's 00 UTC 2 m temperature less the model's drift at that lead, measured in its hindcast
               (scripts/aifssubs/drift_test.py), start dates near the run's, nearer ones weighing more
               (hindcast.start_weights)
  daily mean   CPC's mean of the day's extremes in each of its 344 climate divisions, by regression on the 00 UTC
               temperatures that open and close the day (scripts/aifssubs/degdays_fit.py)
  degree days  base 65 F per division and member, allowing for the regression's own scatter, weighted to the nation with CPC's 2010 weights, then averaged
  normal       CPC's own national values of the winters 1991/92-2020/21 by calendar day, smoothed over 15 days
  change       this run's mean less that of the run a day earlier (PREVIOUS days at most), both with the same drift taken
               off, added up from the first day they share; the band about zero is what two sets of members of this
               spread differ by from sampling alone (95 %)

The hindcast starts from 22 December to 23 February: a run further than a week outside that has no drift to take off,
and its figure is not drawn.

    python aifs_degdays.py --date 20261222 --work DIR --site SITE
    -> assets/aifssubs/aifssubs_degdays.webp, assets/aifssubs/data/aifssubs_degdays.json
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
import degdays_fit as F
import gefs_daily as GD
import house
import palette
from hindcast import drift_at
from reduce import US_BOX

PREVIOUS = 3  # days back the run compared with may have started
NAMES = (("GWHDD", "gas-weighted heating degree days"), ("PWCDD", "population-weighted cooling degree days"))
SURE = 0.75  # share of the members on one side of the normal for a week's departure to be printed in full ink


def normal(fit, days) -> np.ndarray:
    """CPC's national normal on the days: (day, 2)."""
    d = pd.to_datetime(fit["days"])
    t = pd.DataFrame(fit["national"], index=d)[(d >= "1991-07-01") & (d < "2021-07-01")]
    t = t[~((t.index.month == 2) & (t.index.day == 29))]
    t.index = [f"{x + pd.DateOffset(months=6):%m%d}" for x in t.index]  # July to June, so the winter is in one piece
    t = t.groupby(level=0).mean().rolling(15, center=True, min_periods=8).mean()
    return t.loc[
        [
            f"{(x if (x.month, x.day) != (2, 29) else x - pd.Timedelta(days=1)) + pd.DateOffset(months=6):%m%d}"
            for x in days
        ]
    ].to_numpy()


def signed(x: float, places: int) -> str:
    x = round(x, places)
    return f"{x:+.{places}f}".replace("-", "\u2212") if x else "0"


def forecast(date: str, work: Path, fit, table) -> tuple | None:
    """(days, [GWHDD, PWCDD] each (member, day)) of a run; None where the hindcast has no drift for its start date."""
    init = pd.Timestamp(date)
    drift = drift_at(init, table, "t2m")
    if drift is None:
        return None
    t = (GD.unpack("t2m", np.load(work / f"aifssubs_t2m_{date}.npz")["q"]) - drift[:, *US_BOX] - 273.15) * 1.8 + 32.0
    t = t.reshape(*t.shape[:2], -1)[..., fit["cell"]]  # (member, lead day, division)
    days = pd.date_range(init + pd.Timedelta(days=1), periods=t.shape[1] - 1)  # a day needs the 00 UTC that closes it
    return days, F.national(F.apply(fit["coef"], t[:, :-1], t[:, 1:], days), fit, fit["sd"])


def chance(a, b) -> np.ndarray:
    """How far the means of two sets of members with these spreads would differ from sampling alone (95 %)."""
    return 1.96 * np.sqrt(a.var(0, ddof=1) / len(a) + b.var(0, ddof=1) / len(b))


def compared(init, days, members, work: Path, fit, table) -> dict | None:
    """The newest earlier run held, against this one on the days they share; None without one."""
    for back in range(1, PREVIOUS + 1):
        date = f"{init - pd.Timedelta(days=back):%Y%m%d}"
        run = forecast(date, work, fit, table) if (work / f"aifssubs_t2m_{date}.npz").exists() else None
        if run is not None:
            break
    else:
        return None
    both = days.intersection(run[0])
    now, was = days.get_indexer(both), run[0].get_indexer(both)
    out = {"init": pd.Timestamp(date), "days": both, "mean": [], "change": [], "total": [], "noise": [], "runs": []}
    for new, old in zip(members, run[1]):
        a, b = new[:, now], old[:, was]
        ca, cb = a.cumsum(1), b.cumsum(1)
        out["runs"].append((a, b))
        out["mean"].append(b.mean(0))
        out["change"].append(a.mean(0) - b.mean(0))
        out["total"].append(ca.mean(0) - cb.mean(0))
        out["noise"].append(chance(ca, cb))
    return out


def change_panel(ax, prev, weeks, days):
    """GWHDD: each week's change since the previous run as a bar, and under it the change added up since the first day."""
    more, less = "#3f6f8f", "#b4541f"  # colder, warmer: the site's cool and warm
    shown = [w for w in weeks if "change" in w["GWHDD"]]
    size = max(abs(w["GWHDD"]["change"]) for w in shown)
    ax.set_ylim(-2.1 * size, 1.45 * size)
    ax.axhline(0, color=palette.ROLE["zero"], lw=1)
    for w in shown:
        r, a = w["GWHDD"], days[w["first"] - 1]
        b = min(days[w["last"] - 1], prev["days"][-1])
        x, up = a + (b - a) / 2, r["change"] > 0
        ax.bar(
            x,
            r["change"],
            width=(b - a).days + 0.6,
            color=more if up else less,
            alpha=0.85 if r["change_sure"] else 0.3,
        )
        ax.annotate(
            signed(r["change"], 1),
            (x, r["change"]),
            xytext=(0, 4 if up else -4),
            textcoords="offset points",
            ha="center",
            va="bottom" if up else "top",
            fontsize=13,
            fontweight="semibold",
            color=house.INK,
        )
        ax.text(
            x,
            0.04,
            ("total so far " if w is shown[0] else "") + signed(r["change_so_far"], 1),
            transform=ax.get_xaxis_transform(),
            ha="center",
            va="bottom",
            fontsize=11.5,
            color=house.INK2,
        )
    ax.set_ylabel("GWHDD per week")
    ax.set_title(
        f"GWHDD change since the {prev['init']:%-d %b} run: {signed(prev['total'][0][-1], 1)} in total by "
        f"{prev['days'][-1]:%-d %b}; bars: each week (pale: could be chance)",
        loc="left",
    )


def figure(init, days, members, norm, weeks, prev, out):
    house.apply()
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt

    colour = palette.MODEL["aifssubs"]
    tall = 13.2 if prev else 9.6
    fig, axes = plt.subplots(
        3 if prev else 2,
        1,
        figsize=(13.4, tall),
        sharex=True,
        gridspec_kw={"height_ratios": [1.5, 1, 1] if prev else [1.5, 1], "hspace": 0.36},
    )
    fig.subplots_adjust(left=0.065, right=0.985, top=1 - 1.34 / tall, bottom=0.82 / tall)
    if prev:
        change_panel(axes[1], prev, weeks, days)
        for w in weeks[:-1]:
            axes[1].axvline(days[w["last"] - 1] + pd.Timedelta(hours=12), color=house.RULE, lw=0.8, zorder=0)
    for k, (ax, (name, words)) in enumerate(zip((axes[0], axes[-1]), NAMES)):
        v = members[k]
        for lo, hi, alpha in ((10, 90, 0.16), (25, 75, 0.3)):
            ax.fill_between(
                days,
                *np.percentile(v, (lo, hi), axis=0),
                color=colour,
                alpha=alpha,
                lw=0,
                label=f"{lo}th–{hi}th percentile",
            )
        ax.plot(days, v.mean(0), color=colour, lw=2.4, label="mean of the members")
        if prev:
            ax.plot(prev["days"], prev["mean"][k], color=house.INK, ls=":", lw=2.2, label=f"{prev['init']:%-d %b} run")
        ax.plot(days, norm[:, k], color=palette.ROLE["normal"], ls="--", lw=1.8, label="1991–2020 normal (CPC)")
        ax.set_ylabel(f"{name} per day")
        ax.set_ylim(0 if k else None, None)
        lo, hi = ax.get_ylim()
        ax.set_ylim(lo, hi + 0.3 * (hi - lo))
        for w in weeks:
            a, b = w["first"], w["last"]
            x = days[a - 1] + (days[b - 1] - days[a - 1]) / 2
            if b < len(days):
                ax.axvline(days[b - 1] + pd.Timedelta(hours=12), color=house.RULE, lw=0.8, zorder=0)
            r = w[name]
            ax.text(
                x,
                0.965,
                f"{r['total']:.{k}f}",
                transform=ax.get_xaxis_transform(),
                ha="center",
                va="top",
                fontsize=13,
                fontweight="semibold",
                color=house.INK,
            )
            ax.text(
                x,
                0.875,
                signed(r["total"] - r["normal"], k),
                transform=ax.get_xaxis_transform(),
                ha="center",
                va="top",
                fontsize=11.5,
                color=house.INK if r["sure"] else house.MUTED,
            )
        ax.set_title(f"{name}: {words}", loc="left")
    axes[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.03), ncol=5, frameon=False)
    axes[-1].xaxis.set_major_locator(mdates.WeekdayLocator(interval=1, byweekday=days[0].weekday()))
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%-d %b"))
    axes[-1].set_xlim(days[0] - pd.Timedelta(hours=12), days[-1] + pd.Timedelta(hours=12))
    fig.text(
        0.065,
        1 - 0.43 / tall,
        f"AIFS-SUBS: US degree days, {days[0]:%-d %b %Y} to {days[-1]:%-d %b %Y}",
        fontsize=17,
        fontweight="semibold",
        color=house.INK,
    )
    fig.text(
        0.065,
        1 - 0.77 / tall,
        f"Run of {init:%-d %b %Y} 00Z, {members[0].shape[0]} members, drift removed. Over each week: its total, and the departure from normal "
        f"(grey: fewer than {SURE:.0%} of the members on that side)",
        fontsize=10.5,
        color=house.INK2,
    )
    house.source(
        fig,
        "ECMWF AIFS-SUBS v0.1 (beta), run for this site; drift from its own ERA5-started hindcast. CPC method: 344 climate divisions, base 65 °F, 2010 weights. Normal: NOAA CPC.",
    )
    fig.savefig(out, dpi=125)
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", required=True)
    ap.add_argument(
        "--work", required=True, help="directory holding aifssubs_t2m_<date>.npz, the fit and the drift table"
    )
    ap.add_argument("--site", default=str(HERE.parents[1]))
    a = ap.parse_args()
    init, work = pd.Timestamp(a.date), Path(a.work)
    out = Path(a.site) / "assets" / "aifssubs"
    (out / "data").mkdir(parents=True, exist_ok=True)
    page = (
        out / "data" / "aifssubs.json"
    )  # the page's own list of what the run drew: it offers the figure when there is one
    meta = json.loads(page.read_text()) if page.exists() else {}
    fit = np.load(work / "aifssubs_degdays_fit.npz")
    table = np.load(work / "aifssubs_drift_t2m.npz")
    run = forecast(a.date, work, fit, table)
    if run is None:
        for f in (out / "aifssubs_degdays.webp", out / "data" / "aifssubs_degdays.json"):
            f.unlink(missing_ok=True)
        page.write_text(json.dumps(meta | {"degdays": False}, indent=1))
        print("no hindcast start near this date: no degree days")
        return 0
    days, members = run
    prev = compared(init, days, members, work, fit, table)
    norm = normal(fit, days)
    weeks = []
    for first in range(1, len(days) + 1, 7):
        last = min(first + 6, len(days))
        row = {"first": first, "last": last, "from": f"{days[first - 1]:%Y-%m-%d}", "to": f"{days[last - 1]:%Y-%m-%d}"}
        for k, (name, _) in enumerate(NAMES):
            v, n = members[k][:, first - 1 : last].sum(1), norm[first - 1 : last, k].sum()
            above = float((v > n).mean())
            row[name] = {
                "total": round(float(v.mean()), 1),
                "normal": round(float(n), 1),
                "p10": round(float(np.percentile(v, 10)), 1),
                "p90": round(float(np.percentile(v, 90)), 1),
                "above": round(above, 2),
                "sure": max(above, 1 - above) >= SURE,
            }
            if prev and first <= len(prev["days"]):  # over the week's days that both runs cover
                a, b = (run[:, first - 1 : last].sum(1) for run in prev["runs"][k])
                change = float(a.mean() - b.mean())
                row[name] |= {
                    "change": round(change, 1),
                    "change_sure": bool(abs(change) > chance(a, b)),
                    "change_so_far": round(float(prev["total"][k][min(last, len(prev["days"])) - 1]), 1),
                }
        weeks.append(row)
    figure(init, days, members, norm, weeks, prev, out / "aifssubs_degdays.webp")
    daily = {
        name: {
            "mean": members[k].mean(0).round(2).tolist(),
            "p10": np.percentile(members[k], 10, 0).round(2).tolist(),
            "p90": np.percentile(members[k], 90, 0).round(2).tolist(),
            "normal": norm[:, k].round(2).tolist(),
        }
        for k, (name, _) in enumerate(NAMES)
    }
    (out / "data" / "aifssubs_degdays.json").write_text(
        json.dumps(
            {
                "init": f"{init:%Y-%m-%d} 00Z",
                "members": len(members[0]),
                "days": [f"{d:%Y-%m-%d}" for d in days],
                "daily": daily,
                "weeks": weeks,
                "previous": prev
                and {
                    "init": f"{prev['init']:%Y-%m-%d} 00Z",
                    "days": [f"{d:%Y-%m-%d}" for d in prev["days"]],
                    **{
                        name: {q: prev[q][k].round(2).tolist() for q in ("mean", "total", "noise")}
                        for k, (name, _) in enumerate(NAMES)
                    },
                },
                "generated": dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%MZ"),
            }
        )
    )
    meta["degdays"] = True
    page.write_text(json.dumps(meta, indent=1))
    for w in weeks:
        print(w["from"], w["to"], {n: (w[n]["total"], w[n]["normal"], w[n]["above"]) for n, _ in NAMES})
    return 0


if __name__ == "__main__":
    sys.exit(main())
