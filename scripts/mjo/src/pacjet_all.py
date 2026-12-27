#!/usr/bin/env python3
"""North Pacific jet: every model's newest forecast on one figure.

  assets/sst/pacjet_all.webp       the two jet indices (Winters et al. 2019) against the date: the analyses, AIFS-ENS and
                                   IFS-ENS day by day to day 15, then AIFS-SUBS and GEFS as weekly means from week 3, only
                                   the weeks whose forecasts had skill; under them each model's share of members by phase
  assets/sst/pacjet_all_axis.webp  AIFS-ENS and IFS-ENS on one map: the members' median jet axis and its middle 80 % on
                                   the days 3, 7, 10 and 14 of the newer run

Nothing is fetched: it reads what each model's own job published (assets/sst/data/pacjet_{aifs,ifs,ext}.json,
assets/aifssubs/data/pacjet_aifssubs.json and the analyses in pacjet_analysis.json). A run older than MAX_AGE days is left
out. Runs after every one of them lands (strat-combine.yml).

    python scripts/mjo/src/pacjet_all.py [--out-dir assets/sst]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pyproj  # noqa: F401  (before xarray and eccodes, see pacjet.py)
import pandas as pd
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pacjet as PJ
import pacjet_core as PC
import palette

DAILY = {"aifs": "AIFS-ENS", "ifs": "IFS-ENS"}
WEEKLY = {
    "aifssubs": ("AIFS-SUBS", PJ.REPO / "assets/aifssubs/data/pacjet_aifssubs.json"),
    "gefs": ("GEFS", PJ.SITE / "data/pacjet_ext.json"),
}
MAX_AGE = 4  # days behind the newest run
BACK = 14  # analysed days drawn
AXIS_DAYS = (3, 7, 10, 14)
DAY = pd.Timedelta(days=1)
INDEX = (
    ("pc1", "Extended or retracted", "extension", "retraction"),
    ("pc2", "Shifted poleward or equatorward", "poleward", "equatorward"),
)


def when(text: str) -> pd.Timestamp:
    return pd.Timestamp(text.replace("Z", "")).tz_localize(None)


def load() -> dict:
    """{model: its published forecast}, the runs within MAX_AGE days of the newest."""
    docs = {m: PJ.SITE / f"data/pacjet_{m}.json" for m in DAILY} | {m: p for m, (_, p) in WEEKLY.items()}
    docs = {m: json.loads(p.read_text()) for m, p in docs.items() if p.exists()}
    for d in docs.values():
        d["run"] = when(d["init"])
    newest = max(d["run"] for d in docs.values())
    return {m: d for m, d in docs.items() if newest - d["run"] <= MAX_AGE * DAY}


def label(m: str) -> str:
    return DAILY.get(m) or WEEKLY[m][0]


def runs_line(docs: dict) -> str:
    return " · ".join(f"{label(m)} {d['run']:%-d %b %HZ} ({d['members']} members)" for m, d in docs.items())


def day_span(a: pd.Timestamp, b: pd.Timestamp) -> str:
    if a == b:
        return f"{a:%-d %b}"
    return f"{a:%-d}–{b:%-d %b}" if a.month == b.month else f"{a:%-d %b} – {b:%-d %b}"


def headline(docs: dict) -> str:
    """The spells of two days or more in which most members of the daily ensembles, each counted alike, are in one phase;
    then what the weekly models lean to."""
    daily = [docs[m] for m in DAILY if m in docs]
    days = sorted(set.intersection(*(set(d["valid"][1:]) for d in daily)))
    top = []
    for day in days:
        share = {p: np.mean([d["phase"]["odds"][p][d["valid"].index(day)] for d in daily]) for p in PC.PHASES}
        p = max(share, key=share.get)
        top.append(p if share[p] >= 50 else None)
    spells, start = {}, 0
    for i in range(1, len(top) + 1):
        if i == len(top) or top[i] != top[start]:
            if top[start] and i - start > 1:
                spells.setdefault(top[start], []).append(day_span(when(days[start]), when(days[i - 1])))
            start = i
    text = "; ".join(f"{PC.PHASE_LABEL[p].lower()} {' and '.join(at)}" for p, at in spells.items())
    text = f"Most members: {text}." if text else "No jet phase holds most members for two days or more by day 15."
    leans = {}
    for m in WEEKLY:
        sure = [(w["week"], w["targets"]["pc1"]["mean"] > 0) for w in docs.get(m, {}).get("weeks", ())
                if w["targets"].get("pc1", {}).get("sig")]  # fmt: skip
        for way in (True, False):
            weeks = [w for w, up in sure if up == way]
            if weeks:
                span = f"week {weeks[0]}" if len(weeks) == 1 else f"weeks {weeks[0]}–{weeks[-1]}"
                leans.setdefault(way, []).append(f"{label(m)} in {span}")
    for way, who in leans.items():
        text += f" Leaning {'extended' if way else 'retracted'}: {', '.join(who)}."
    return text


def week_x(w: dict) -> tuple:
    return when(w["from"]) - DAY / 2, when(w["to"]) + DAY / 2


def draw_index(ax, k: int, name: str, docs: dict, seen: pd.DataFrame, lim: float) -> None:
    ax.axhspan(-1, 1, color="#f2f2f2", lw=0, zorder=0)
    ax.axhline(0, color="#bbb", lw=0.8, zorder=1)
    ax.plot(seen.index, seen[k], color=palette.ROLE["observed"], lw=2.6, zorder=6)
    for m, d in docs.items():
        col = palette.MODEL[m]
        if m in DAILY:
            t = pd.DatetimeIndex(d["valid"])
            mean, lo, hi = (np.array(d[f"pc_{q}"])[:, k] for q in ("mean", "p10", "p90"))
            ax.fill_between(t, lo, hi, color=col, alpha=0.16, lw=0, zorder=2)
            last = PJ.skilled_days(m).get(name, len(t) - 1)
            ax.plot(t[: last + 1], mean[: last + 1], color=col, lw=2.8, zorder=5)
            ax.plot(t[last:], mean[last:], color=col, lw=2.2, ls=(0, (2.2, 1.4)), zorder=5)
            continue
        place = {"aifssubs": 0.36, "gefs": 0.64}[m]
        for w in d["weeks"]:
            t = w["targets"].get(name)
            if t is None:
                continue
            a, b = week_x(w)
            x, half = a + (b - a) * place, (b - a) * 0.13
            faint = 1.0 if t["sig"] else 0.35  # no lean among the members
            ax.fill_between([x - half, x + half], t["p10"], t["p90"], color=col, alpha=0.22 * faint, lw=0, zorder=2)
            ax.plot([a, b], [t["mean"]] * 2, color=col, lw=3.0, alpha=faint, zorder=5,
                    solid_capstyle="butt")  # fmt: skip
    ax.set_ylim(-lim, lim)
    ax.set_yticks(np.arange(-int(lim), int(lim) + 1))
    ax.set_ylabel("standard deviations", fontsize=9.5)


def draw_phases(ax, docs: dict, seen: pd.DataFrame) -> None:
    """A row a model: each day's (or week's) bar split by the members' share in each phase."""
    rows = [m for m in docs if m in DAILY or any("phase" in w for w in docs[m]["weeks"])]
    names = ["neutral", *PC.PHASES]
    was = PC.phase_of(seen[0].values, seen[1].values)
    high = 0.78
    for r, m in enumerate(rows):
        base = len(rows) - 1 - r
        d = docs[m]
        if m in DAILY:
            bars = [(when(v), DAY * 0.88, {p: d["phase"]["odds"][p][i] / 100 for p in names}) for i, v in
                    enumerate(d["valid"])]  # fmt: skip
        else:
            bars = [
                (week_x(w)[0] + (week_x(w)[1] - week_x(w)[0]) / 2, (week_x(w)[1] - week_x(w)[0]) * 0.97,
                 {p: w["phase"][p]["share"] for p in names}) for w in d["weeks"] if "phase" in w
            ]  # fmt: skip
        for x, width, share in bars:
            y = base
            for p in names:
                ax.bar(x, share[p] * high, bottom=y, width=width, color=PJ.PH_COL[p], lw=0)
                y += share[p] * high
    for x, k in zip(seen.index[:-1], was[:-1], strict=True):  # what the analyses were in, down the left of every row
        ax.bar(x, len(rows) - 1 + high, width=DAY * 0.88, color=PJ.PH_COL[names[k + 1]], lw=0)
    ax.set_ylim(0, len(rows) - 1 + high)
    ax.set_yticks([])
    for r, m in enumerate(rows):
        ax.text(1.01, (len(rows) - 1 - r + high / 2) / (len(rows) - 1 + high), label(m), transform=ax.transAxes,
                va="center", fontsize=10.5, fontweight="bold", color=PJ.INK)  # fmt: skip


def render(docs: dict, out: Path) -> None:
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    import house

    plt = PJ._mpl()
    daily = [m for m in DAILY if m in docs]
    lead = max(daily, key=lambda m: docs[m]["run"])
    month, start = docs[lead]["basis_month"], docs[lead]["run"].normalize()
    fig = plt.figure(figsize=(13.0, 11.2))
    x0, width = 0.07, 0.80
    fig.text(x0, 0.985, "North Pacific jet: every model", fontsize=15, fontweight="bold", va="top", color=PJ.INK)
    if not docs[lead]["phase"]["in_season"]:
        season = PJ.season_label(xr.open_dataset(PJ.F_REF))
        fig.set_size_inches(13.0, 1.6)
        fig.texts[0].set_y(0.9)
        fig.text(x0, 0.4, f"The jet indices describe the cold-season jet: drawn for forecasts centred in {season}.",
                 fontsize=11, color=PJ.INK, va="top")  # fmt: skip
        fig.savefig(out, dpi=100, facecolor="white", pil_kwargs={"quality": 88, "method": 6})
        plt.close(fig)
        return
    days, pcs = PJ.tail_pcs(month, start, BACK)
    seen = pd.DataFrame(np.vstack([pcs, docs[lead]["pc_mean"][:1]]), index=days.append(pd.DatetimeIndex([start])))
    ends = [when(docs[m]["valid"][-1]) for m in daily]
    ends += [when(w["to"]) for m in WEEKLY if m in docs for w in docs[m]["weeks"] if w["targets"]]
    drawn = [np.abs(docs[m][f"pc_{q}"]).max() for m in daily for q in ("p10", "p90")] + [np.abs(seen.values).max()]
    lim = float(np.clip(np.ceil(2 * (max(drawn) + 0.2)) / 2, 2.0, 5.0))
    span = (seen.index[0] - DAY * 0.6, max(ends) + DAY * 0.6)
    ticks = pd.date_range(start - 14 * DAY, span[1], freq="7D")
    axes = []
    for (y, h), title in zip(
        ((0.655, 0.2), (0.4, 0.2), (0.115, 0.235)),
        (INDEX[0][1], INDEX[1][1], "Phase, share of each model's members"),
        strict=True,
    ):
        ax = fig.add_axes([x0, y, width, h])
        ax.set_xlim(*span)
        ax.set_xticks(ticks[ticks >= span[0]])
        ax.set_xticklabels([])
        ax.set_title(title, fontsize=11.5, loc="left", fontweight="bold", color=PJ.INK)
        ax.axvline(start, color=PJ.INK, lw=1.2, zorder=7)
        ax.spines[["top", "right"]].set_visible(False)
        axes.append(ax)
    for k, (name, _, up, down) in enumerate(INDEX):
        draw_index(axes[k], k, name, docs, seen, lim)
        for y, side in ((0.5 + 0.25 * (lim + 1) / lim, up), (0.5 - 0.25 * (lim + 1) / lim, down)):
            axes[k].text(1.01, y, PC.PHASE_LABEL[side].replace(" ", "\n"), transform=axes[k].transAxes, va="center",
                         fontsize=11, fontweight="bold", color=PJ.PH_COL[side])  # fmt: skip
        axes[k].text(1.01, 0.5, "Neutral", transform=axes[k].transAxes, va="center", fontsize=10.5, color=PJ.MUTED)
    for x, ha, word in ((-0.4, "right", "observed"), (0.4, "left", "forecast")):
        axes[0].text(start + x * DAY, lim * 0.97, word, ha=ha, va="top", fontsize=10.5, color=PJ.INK, zorder=8)
    draw_phases(axes[2], docs, seen)
    axes[2].set_xticks(ticks[ticks >= span[0]])
    axes[2].set_xticklabels([f"{t:%-d %b}" for t in ticks[ticks >= span[0]]])
    axes[2].legend(
        handles=[Patch(fc=PJ.PH_COL[n], label=PC.PHASE_LABEL[n]) for n in (*PC.PHASES, "neutral")],
        loc="upper left", bbox_to_anchor=(-0.008, -0.12), ncol=5, fontsize=9.6, frameon=False, handlelength=1.2,
    )  # fmt: skip
    keys = [Line2D([], [], color=palette.ROLE["observed"], lw=2.6, label="analyses")]
    keys += [
        Line2D([], [], color=palette.MODEL[m], lw=3, label=label(m) + (", weekly" if m in WEEKLY else "")) for m in docs
    ]
    keys += [
        Line2D([], [], color=PJ.MUTED, lw=2.2, ls=(0, (2.2, 1.4)), label="past the skilful days"),
        Patch(fc=PJ.MUTED, alpha=0.25, label="middle 80 % of members"),
    ]
    fig.legend(handles=keys, loc="upper left", bbox_to_anchor=(x0 - 0.008, 0.918), ncol=len(keys), fontsize=9.2,
               frameon=False, columnspacing=1.3, handlelength=1.5)  # fmt: skip
    fig.text(x0, 0.955, headline(docs), fontsize=10.8, va="top", color=PJ.INK)
    fig.text(x0, 0.012, "Newest runs: " + runs_line(docs), fontsize=8.6, color=PJ.MUTED, va="bottom")
    house.clear(fig, 100)
    fig.savefig(out, dpi=100, facecolor="white", pil_kwargs={"quality": 88, "method": 6})
    plt.close(fig)


def render_axis(docs: dict, out: Path) -> bool:
    """The two ensembles' jet axes on one map a day; False until both have published theirs."""
    import cartopy.crs as ccrs

    docs = {m: docs[m] for m in DAILY if m in docs and "lines" in docs[m].get("axis", {})}
    if len(docs) < 2:
        return False
    plt = PJ._mpl()
    lat = (15.0, 72.0)
    W, H, rects = PJ._geom(len(AXIS_DAYS), lat=lat, top=1.05, gap=0.68, bot=0.72)
    fig = plt.figure(figsize=(W, H))
    start = max(d["run"] for d in docs.values()).normalize()
    pc = ccrs.PlateCarree()
    with xr.open_dataset(PJ.F_REF) as ref:
        for k, n in enumerate(AXIS_DAYS):
            day = start + n * DAY
            ax = PJ._map(fig, rects[k])
            ax.set_extent((PC.MAP_EXTENT[0], PC.MAP_EXTENT[1], *lat), crs=pc)
            normal = PJ.sel_doy(ref.axis_clim, [day], dim="doy")[0]
            PJ._axis_line(ax, PC.EOF_LON, normal, color=palette.ROLE["normal"], lw=2.0, ls=(0, (5, 3)), zorder=6)
            for m, d in docs.items():
                if f"{day:%Y-%m-%d}" not in d["valid"]:
                    continue
                i, col = d["valid"].index(f"{day:%Y-%m-%d}"), palette.MODEL[m]
                L = d["axis"]["lines"]
                med, lo, hi = (np.array(L[q][i], float) for q in ("median", "p10", "p90"))
                ax.fill_between(
                    L["lon"], lo, hi, where=np.isfinite(med), color=col, alpha=0.2, lw=0, transform=pc, zorder=4
                )
                PJ._axis_line(ax, np.array(L["lon"]), med, smooth=False, color=col, lw=2.8, zorder=8)
            ax.set_title(f"Day {n} · {day:%a %-d %b}", fontsize=11.5, loc="left", fontweight="bold", color=PJ.INK)
            if k == 0:
                for m in docs:
                    ax.plot([], [], color=palette.MODEL[m], lw=2.8, label=f"{label(m)}: median and middle 80 %")
                ax.plot([], [], color=palette.ROLE["normal"], lw=2.0, ls=(0, (5, 3)), label="ERA5 normal axis")
                ax.legend(loc="lower left", fontsize=8.8, ncol=3, framealpha=0.92, edgecolor="none")
    PJ._head(fig, W, H, "North Pacific jet axis: AIFS-ENS and IFS-ENS", runs_line(docs))
    PJ._foot(
        fig,
        W,
        H,
        f"250 hPa. A line is drawn where at least half the members' fastest wind reaches {PC.AXIS_MIN:.0f} m/s.",
    )
    fig.savefig(out, dpi=100, facecolor="white", pil_kwargs={"quality": 85, "method": 6})
    plt.close(fig)
    return True


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=PJ.SITE)
    a = ap.parse_args()
    docs = load()
    if not any(m in docs for m in DAILY):
        print("::warning::no daily ensemble within reach: the every-model jet figure keeps its last state")
        return 0
    render(docs, a.out_dir / "pacjet_all.webp")
    print("  pacjet_all:", runs_line(docs))
    print("  ", headline(docs) if docs[next(m for m in DAILY if m in docs)]["phase"]["in_season"] else "out of season")
    print(
        "   axis map:",
        "drawn" if render_axis(docs, a.out_dir / "pacjet_all_axis.webp") else "waits for both models' axes",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
