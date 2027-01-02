#!/usr/bin/env python3
"""Does a weak vortex reach the troposphere? The polar cap's height from 10 hPa to 925 hPa, as the extended ensembles
forecast it, and what followed the sudden warmings on record: the figures of ssw.html#surface.

    python cap_response.py [--out DIR]

Nothing is downloaded. The forecast is every member's 65-90N height that forecast_drip.py published for the extended
runs (AIFS-SUBS to day 46, GEFS and GEPS to day 35), turned from its standard deviations back into metres against the same
MERRA-2 normal, which holds the long-term trend; no model's own drift is taken off. The analyses before it are GEOS FP's. The
record is reference/cap_response.json (build_cap_response.py).

  assets/sst/cap_forecast.webp     four levels, the members' means and AIFS-SUBS's middle 80 % of members
  assets/sst/cap_after.webp        ERA5 after the warmings, by day from the onset, with the 95 % range of the mean
  assets/sst/cap_members.webp      every AIFS-SUBS member's height aloft over PAIR[0] against its height at 500 and 925 hPa over
                                   PAIR[1], and the same for the warmings on record; a line only where the correlation's 95 %
                                   range, the members or warmings resampled, excludes zero
  assets/sst/cap_mass.webp         reference/cap_mass.json (build_cap_mass.py): after the warmings on record, the air over the pole
                                   split into stratosphere and troposphere, and the 500 hPa height into mass and temperature;
                                   dashed, the AIFS-SUBS members with a warming, each from its own, analyses before the run
  assets/sst/cap_odds.webp         reference/cap_odds.json (build_cap_odds.py): how often the Arctic's surface pressure ran high after
                                   CMIP6's warmings, by their height at 100 hPa, ERA5's own warmings beside them, and
                                   where the AIFS-SUBS members with a warming in this run fall
  assets/sst/data/cap_response.json  each run's mean over WINDOWS at 100, 500 and 925 hPa, the share of members above normal,
                                   and the record's own windows, with the members' odds; read by ssw_summary.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path[:0] = [str(HERE), str(HERE.parent / "lib")]
from build_drip_ref import Ref

ASSETS = REPO / "assets"
RECORD = HERE / "reference" / "cap_response.json"
ODDS = HERE / "reference" / "cap_odds.json"
MASS = HERE / "reference" / "cap_mass.json"
WIND = ASSETS / "aifssubs" / "data" / "aifssubs_vortex_members.json"
NAMES = {"aifssubs": "AIFS-SUBS", "gefs": "GEFS extended", "geps": "GEPS extended"}
LEVELS = (10, 100, 500, 925)
ALOFT = (300, 250, 200, 100, 50)  # hPa, for the pressure of a surface of potential temperature
G, R_DRY, KAPPA = 9.80665, 287.05, 0.2857
WINDOWS = ((8, 14), (15, 28), (29, 42))
MAX_AGE = pd.Timedelta(days=5)  # the extended GEPS runs on Mondays and Thursdays
PAIR = ((15, 28), (29, 42))  # days: the stratosphere first, the troposphere after it
DRAWS = 4000
AFTER = 14  # days after its own warming that a member must reach to be drawn beside the record
FEWEST = 20  # members
TAIL = 21  # days of analyses drawn before the newest run


def newest(model: str, ref: Ref) -> dict | None:
    """{init, z: {level: (members, days) m}, days, tail: {level: series}} of the model's extended run."""
    try:
        d = json.loads((ASSETS / model / "data" / f"{model}_drip_members.json").read_text())
    except (OSError, ValueError):
        return None
    days, before = (pd.DatetimeIndex(d[k]).normalize() for k in ("valid", "tail_valid"))
    sd, tail = np.array(d["sd"], float) / 100, np.array(d["tail"], float) / 100
    at = {lev: d["levels"].index(lev) for lev in {*LEVELS, *ALOFT, 850}}
    return {
        "init": pd.Timestamp(d["init"]),
        "days": days,
        "z": {lev: sd[:, :, i] * ref.sd(days, lev) for lev, i in at.items()},
        "tail": {lev: pd.Series(tail[:, i] * ref.sd(before, lev), before) for lev, i in at.items()},
    }


def windows(run: dict) -> list[dict]:
    out = []
    for first, last in WINDOWS:
        if last > len(run["days"]):
            continue
        w = {"days": [first, last], "dates": [f"{run['days'][k - 1]:%Y-%m-%d}" for k in (first, last)], "levels": {}}
        for lev in LEVELS[1:]:
            v = run["z"][lev][:, first - 1 : last].mean(1)
            w["levels"][str(lev)] = {"mean": round(float(v.mean())), "above": round(float((v > 0).mean()), 2)}
        out.append(w)
    return out


def panels(n: int, height: float, plt, house):
    fig = plt.figure(figsize=(13, height))
    top, foot, gap = house.MAST + 0.5, 0.55, 0.46
    each = (height - top - foot - gap * (n - 1)) / n
    return fig, [
        fig.add_axes([0.075, (foot + (n - 1 - i) * (each + gap)) / height, 0.745, each / height]) for i in range(n)
    ]


def dress(ax, name: str, zero) -> None:
    ax.axhline(0, color=zero, lw=1.2, zorder=2)
    ax.set_ylabel("m")
    ax.set_title(name, loc="left", fontsize=11.5, fontweight="semibold", pad=5)
    ax.tick_params(length=0, labelsize=10.5)
    ax.locator_params(axis="y", nbins=5)
    ax.grid(axis="y")


def forecast(runs: dict, out: Path, plt, house) -> None:
    import matplotlib.dates as mdates
    from palette import MODEL, ROLE

    fig, axes = panels(len(LEVELS), 13.4, plt, house)
    start = min(r["init"] for r in runs.values()).normalize()
    end = max(r["days"][-1] for r in runs.values())
    newest_run = max(runs.values(), key=lambda r: r["init"])
    for ax, lev in zip(axes, LEVELS):
        for m, r in runs.items():
            z = r["z"][lev]
            if m == "aifssubs":
                ax.fill_between(
                    r["days"], *np.percentile(z, (10, 90), axis=0), color=MODEL[m], alpha=0.16, lw=0, zorder=1
                )
            ax.plot(r["days"], z.mean(0), color=MODEL[m], lw=3.0 if m == "aifssubs" else 2.2, zorder=5)
        tail = newest_run["tail"][lev].iloc[-TAIL:]
        ax.plot(tail.index, tail, color=ROLE["observed"], lw=2.2, zorder=4)
        ax.axvline(start, color=ROLE["zero"], lw=1, ls=(0, (2, 3)), zorder=2)
        ax.set_xlim(tail.index[0], end)
        dress(ax, f"{lev} hPa", ROLE["zero"])
        ax.xaxis.set_major_locator(mdates.WeekdayLocator(byweekday=start.weekday()))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%-d %b"))
        if ax is not axes[-1]:
            ax.tick_params(labelbottom=False)
    axes[0].plot([], [], color=ROLE["observed"], lw=2.2, label="Analysed (GEOS FP)")
    for m, r in runs.items():
        label = f"{NAMES[m]}\n{r['init']:%-d %b %HZ}, {len(r['z'][10])} members"
        axes[0].plot([], [], color=MODEL[m], lw=3.0 if m == "aifssubs" else 2.2, label=label)
    axes[0].legend(loc="upper left", bbox_to_anchor=(1.015, 1.03), frameon=False, fontsize=10.5, labelspacing=0.9)
    house.masthead(
        fig,
        f"NEWEST EXTENDED RUNS TO {newest_run['init']:%-d %b}".upper(),
        "The polar cap from the stratosphere down",
        "Height averaged over 65–90°N, difference from normal in metres, trend removed. Shading: the middle 80% of AIFS-SUBS "
        "members.",
        MODEL["aifssubs"],
    )
    fig.savefig(out / "cap_forecast.webp", dpi=115)
    plt.close(fig)


def after(record: dict, out: Path, plt, house) -> None:
    from palette import ROLE

    levels = list(record["levels"])
    fig, axes = panels(len(levels), 10.6, plt, house)
    lag = np.array(record["lags"])
    for ax, lev in zip(axes, levels):
        c = {k: np.array(v) for k, v in record["levels"][lev]["curve"].items()}
        ax.fill_between(lag, c["low"], c["high"], color=house.ACCENT, alpha=0.16, lw=0, zorder=1)
        ax.plot(lag, c["mean"], color=house.ACCENT, lw=1.3, zorder=4)
        clear = np.where((c["low"] > 0) | (c["high"] < 0), c["mean"], np.nan)
        ax.plot(lag, clear, color=house.ACCENT, lw=3.4, zorder=5, solid_capstyle="round")
        ax.axvline(0, color=ROLE["zero"], lw=1, ls=(0, (2, 3)), zorder=2)
        ax.set_xlim(lag[0], lag[-1])
        ax.set_xticks(range(-14, 61, 7))
        dress(ax, f"{lev} hPa", ROLE["zero"])
        if ax is not axes[-1]:
            ax.tick_params(labelbottom=False)
    axes[-1].set_xlabel("days from the warming")
    years = [record["onsets"][k][:4] for k in (0, -1)]
    house.masthead(
        fig,
        f"ERA5  ·  {len(record['onsets'])} SUDDEN WARMINGS, {years[0]}–{years[1]}",
        "The polar cap after past sudden warmings",
        "Height averaged over 65–90°N, difference from normal in metres, trend removed. Thick: the 95% range excludes zero.",
    )
    fig.savefig(out / "cap_after.webp", dpi=115)
    plt.close(fig)


def mass(ref: dict, now: dict, name: str, out: Path, plt, house) -> None:
    from palette import ROLE

    warm, cool = "#b3541e", "#24508c"
    parts = (
        ("Air over the pole", "hPa", (("surface", "Surface pressure:\nall of it", ROLE["observed"]),
         ("stratosphere", f"Stratosphere\n(above {ref['theta']:.0f} K)", warm),
         ("troposphere", f"Troposphere\n(below {ref['theta']:.0f} K)", cool))),
        ("500 hPa height", "m", (("z500", "500 hPa height", ROLE["observed"]),
         ("z1000", "From the air's mass\n(1000 hPa height)", warm),
         ("thickness", "From its temperature\n(1000–500 hPa thickness)", cool))),
    )  # fmt: skip
    fig, axes = panels(2, 10.2, plt, house)
    lag = np.array(ref["lags"])
    for ax, (title, unit, series) in zip(axes, parts):
        for key, label, colour in series:
            c = {k: np.array(v) for k, v in ref["series"][key]["curve"].items()}
            ax.fill_between(lag, c["low"], c["high"], color=colour, alpha=0.12, lw=0, zorder=1)
            ax.plot(lag, c["mean"], color=colour, lw=1.3, zorder=4)
            clear = np.where((c["low"] > 0) | (c["high"] < 0), c["mean"], np.nan)
            ax.plot(lag, clear, color=colour, lw=3.4, zorder=5, solid_capstyle="round", label=label)
            if now and key in now["series"]:
                ax.plot(now["lags"], now["series"][key], color=colour, lw=2.4, ls=(0, (4, 1.6)), zorder=6)
        if now and ax is axes[0]:
            ax.plot(
                [],
                [],
                color=ROLE["normal"],
                lw=2.4,
                ls=(0, (4, 1.6)),
                label=f"{name}:\n{now['n']} members, each\nfrom its own warming",
            )
        ax.axvline(0, color=ROLE["zero"], lw=1, ls=(0, (2, 3)), zorder=2)
        ax.set_xlim(lag[0], lag[-1])
        ax.set_xticks(range(-28, 57, 7))
        dress(ax, title, ROLE["zero"])
        ax.set_ylabel(f"difference from normal ({unit})")
        if ax is not axes[-1]:
            ax.tick_params(labelbottom=False)
        ax.legend(loc="upper left", bbox_to_anchor=(1.015, 1.03), frameon=False, fontsize=10.5, labelspacing=0.9)
    axes[-1].set_xlabel("days from the warming")
    house.masthead(
        fig,
        f"ERA5  ·  {ref['warmings']} SUDDEN WARMINGS, {ref['years'][0]}–{ref['years'][1]}",
        "Air gathers over the pole in the stratosphere, and most of it is offset below",
        "Averages over 65–90°N, trend removed. Thick: the 95% range excludes zero.",
    )
    fig.savefig(out / "cap_mass.webp", dpi=115)
    plt.close(fig)


def scatter(ax, x, y, title: str, labels: tuple[str, str], colour: str, zero: str) -> None:
    pick = np.random.default_rng(0).integers(0, x.size, (DRAWS, x.size))
    a, b = (v[pick] - v[pick].mean(1, keepdims=True) for v in (x, y))
    low, high = np.percentile((a * b).sum(1) / np.sqrt((a**2).sum(1) * (b**2).sum(1)), (2.5, 97.5))
    r = np.corrcoef(x, y)[0, 1]
    ax.axhline(0, color=zero, lw=1.2, zorder=2)
    ax.scatter(x, y, s=38, color=colour, alpha=0.65, lw=0, zorder=4)
    if low > 0 or high < 0:
        ends = np.array([x.min(), x.max()])
        ax.plot(ends, np.polyval(np.polyfit(x, y, 1), ends), color=colour, lw=2.8, zorder=5)
    ax.set_xlabel(labels[0])
    ax.set_ylabel(labels[1])
    text = f"{title}\ncorrelation {r:+.2f} ({low:+.2f} to {high:+.2f})".replace("-", "−")
    ax.set_title(text, loc="left", fontsize=11, fontweight="semibold", pad=6)
    ax.tick_params(length=0, labelsize=10.5)
    ax.grid(axis="y")


def members(run: dict, record: dict, out: Path, plt, house) -> None:
    from palette import MODEL, ROLE

    def mean(lev: int, days) -> np.ndarray:
        return run["z"][lev][:, days[0] - 1 : days[1]].mean(1)

    fig, axes = plt.subplots(3, 2, figsize=(13, 16.4))
    fig.subplots_adjust(
        left=0.075, right=0.98, bottom=0.05, top=1 - (house.MAST + 0.75) / 16.4, hspace=0.45, wspace=0.2
    )
    first, then = (f"days {a}–{b}" for a, b in PAIR)
    for row, high in zip(axes, (10, 100)):
        for ax, low in zip(row, (500, 925)):
            labels = (f"{high} hPa, {first} (m)", f"{low} hPa, {then} (m)")
            scatter(ax, mean(high, PAIR[0]), mean(low, PAIR[1]), f"Members: {high} hPa, then {low} hPa", labels,
                    MODEL["aifssubs"], ROLE["zero"])  # fmt: skip
    past = record["events"]
    for ax, low in zip(axes[2], ("500", "1000")):
        labels = tuple("{} hPa, days {}–{} after onset (m)".format(k, *past[k]["days"]) for k in ("100", low))
        scatter(ax, *(np.array(past[k]["mean"]) for k in ("100", low)), f"Past warmings: 100 hPa, then {low} hPa", labels,
                house.ACCENT, ROLE["zero"])  # fmt: skip
    house.masthead(
        fig,
        f"AIFS-SUBS {run['init']:%-d %b %HZ}, {len(run['z'][10])} MEMBERS  ·  ERA5, {len(record['onsets'])} WARMINGS".upper(),
        "Does a stronger warming bring a stronger response below?",
        "Height averaged over 65–90°N, difference from normal. A dot is one member or one warming. A line: the link is significant.",
        MODEL["aifssubs"],
    )
    fig.savefig(out / "cap_members.webp", dpi=115)
    plt.close(fig)


def at_theta(z: np.ndarray, levels: tuple[int, ...], theta: float) -> np.ndarray:
    """The pressure (hPa) of a surface of potential temperature, from heights (m) with `levels` (hPa, falling) on the last axis:
    the layers' temperatures from their thickness, interpolated in the logarithm of pressure."""
    logp = np.log(np.array(levels, float))
    middle = (logp[:-1] + logp[1:]) / 2
    s = np.log(np.diff(z) * G / (R_DRY * (logp[:-1] - logp[1:]))) + KAPPA * (np.log(1000) - middle)
    k = np.clip((s < np.log(theta)).sum(-1) - 1, 0, len(middle) - 2)
    below, above = (np.take_along_axis(s, (k + i)[..., None], -1)[..., 0] for i in (0, 1))
    return np.exp(middle[k] + (np.log(theta) - below) / (above - below) * (middle[k + 1] - middle[k]))


def onset_index(run: dict) -> np.ndarray:
    """Each member's first day (index) with the 10 hPa wind at 60N turned easterly; the run's length where it never does."""
    d = json.loads(WIND.read_text())
    u = np.array(d["u6010"], float)
    if pd.Timestamp(d["init"]) != run["init"]:
        return np.full(u.shape[0], u.shape[1])
    turn = (u[:, 1:] < 0) & (u[:, :-1] >= 0)
    return np.where(turn.any(1), turn.argmax(1) + 1, u.shape[1])


def member_mass(run: dict, ref: Ref, table: dict) -> dict:
    """{n, series: the members' mean by TABLE's lags}: of those whose warming leaves AFTER days in the run, so every day drawn
    has the same members. The analyses stand before the run's first day."""
    onset = onset_index(run)
    keep = np.flatnonzero(onset + AFTER + 3 < len(run["days"]))
    if keep.size < FEWEST:
        return {}
    before = next(iter(run["tail"].values())).index
    before = before[before < run["days"][0]]
    days = before.append(run["days"])
    z = {lev: np.hstack([np.tile(run["tail"][lev][before], (keep.size, 1)), run["z"][lev][keep]]) for lev in run["z"]}
    normal = np.stack([ref.mean(days, lev) for lev in ALOFT], -1)
    high = at_theta(normal + np.stack([z[lev] for lev in ALOFT], -1), ALOFT, table["theta"])
    high -= at_theta(normal, ALOFT, table["theta"])
    surface = sum(w * z[int(lev)] for lev, w in table["surface_from"].items())
    lags = np.array(table["lags"])
    lags = lags[(lags <= AFTER) & (lags - 3 + onset[keep].min() + len(before) >= 0)]
    at = onset[keep][:, None, None] + len(before) + lags[:, None] + np.arange(-3, 4)
    parts = {"surface": surface, "stratosphere": high, "troposphere": surface - high}
    row = np.arange(keep.size)[:, None, None]
    return {"n": int(keep.size), "lags": lags, "series": {k: v[row, at].mean((0, 2)) for k, v in parts.items()}}


def warmed(run: dict, first: list[int]) -> np.ndarray:
    """The 100 hPa height over days `first` from the wind reversal, of the members whose 10 hPa wind at 60N turns easterly
    in the run with those days still inside it (m)."""
    z = run["z"][100]
    return np.array(
        [
            z[k, i + first[0] : i + first[1] + 1].mean()
            for k, i in enumerate(onset_index(run))
            if i + first[1] < z.shape[1]
        ]
    )


def chance(ref: dict, height: np.ndarray) -> np.ndarray:
    return np.interp(height, ref["cmip6"]["height"], ref["cmip6"]["share"])


def odds(ref: dict, run: dict | None, height: np.ndarray, out: Path, plt, house) -> None:
    from palette import MODEL, ROLE

    c, past = ref["cmip6"], ref["era5"]
    x = np.array(c["height"])
    line = {k: np.array(c[k], float) for k in ("share", "low", "high", "high500", "low500")}
    fig, (ax, strip) = plt.subplots(2, 1, figsize=(13, 9.6), sharex=True, height_ratios=(4.2, 1))
    fig.subplots_adjust(left=0.075, right=0.72, bottom=0.075, top=1 - (house.MAST + 0.4) / 9.6, hspace=0.2)
    ax.fill_between(x, line["low"], line["high"], color=house.ACCENT, alpha=0.16, lw=0, zorder=1)
    ax.plot(
        x,
        line["share"],
        color=house.ACCENT,
        lw=3.4,
        marker="o",
        ms=7,
        zorder=5,
        label=f"CMIP6 climate models:\n{c['warmings']:,} warmings",
    )
    for key, dash, name in (("high500", (0, (5, 2)), "highest"), ("low500", (0, (1, 1.6)), "lowest")):
        ax.plot(x, line[key], color=house.ACCENT, lw=2, ls=dash, zorder=4,
                label=f"CMIP6, 500 hPa height\nin its {name} third at first")  # fmt: skip
    ax.axhline(c["none"], color=ROLE["normal"], lw=2, ls="--", zorder=2, label="CMIP6, same time of year,\nno warming")
    t = past["thirds"]
    ax.scatter([k["height"] for k in t], [100 * k["high"] / k["of"] for k in t], s=120, marker="D",
               color=ROLE["observed"], zorder=6, label=f"Observed (ERA5):\n{past['warmings']} warmings, in thirds")  # fmt: skip
    for k in t:
        ax.annotate(f"{k['high']} of {k['of']}", (k["height"], 100 * k["high"] / k["of"]), xytext=(0, 13),
                    textcoords="offset points", ha="center", fontsize=10.5, color=ROLE["observed"], zorder=7)  # fmt: skip
    ax.set_ylim(20, 100)
    ax.set_ylabel("chance of above-normal Arctic sea-level pressure (%)")
    ax.legend(loc="upper left", bbox_to_anchor=(1.015, 1.02), frameon=False, fontsize=10.5, labelspacing=0.9)
    ax.grid(axis="y")
    ax.tick_params(length=0, labelsize=10.5)
    strip.set_ylabel("members")
    strip.set_xlabel(
        "100 hPa polar-cap height, days {}–{} after the wind reversal, difference from normal (m)".format(*ref["first"])
    )
    strip.tick_params(length=0, labelsize=10.5)
    strip.locator_params(axis="y", integer=True, nbins=4)
    strip.set_xlim(min(-120, *height), max(420, *height))
    if height.size:
        strip.hist(height, bins=np.arange(-600, 901, 25), color=MODEL["aifssubs"], alpha=0.85, rwidth=0.9)
        said = (
            f"AIFS-SUBS {run['init']:%-d %b %HZ}\n{height.size} of {len(run['z'][100])} members have\na warming by day "
            f"{len(run['days']) - ref['first'][1]}.\nMean of their CMIP6\nodds: {chance(ref, height).mean():.0f}%"
        )
        strip.text(1.03, 1, said, transform=strip.transAxes, va="top", fontsize=10.5, color=ROLE["observed"])
    house.masthead(
        fig,
        f"CMIP6, {c['runs']} RUNS OF {c['models']} CLIMATE MODELS  ·  ERA5, {past['years'][0]}–{past['years'][1]}",
        "The stronger a warming at 100 hPa, the likelier a high over the Arctic",
        "How often mean sea-level pressure over the Arctic was above normal on days {}–{} after a sudden warming.".format(
            *ref["then"]
        ),
    )
    fig.savefig(out / "cap_odds.webp", dpi=115)
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=ASSETS / "sst")
    a = ap.parse_args()
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    import house

    ref, record, table = Ref(), *(json.loads(p.read_text()) for p in (RECORD, ODDS))
    runs = {m: r for m in NAMES if (r := newest(m, ref))}
    if not runs:
        raise SystemExit("no extended run is published")
    last = max(r["init"] for r in runs.values())
    runs = {m: r for m, r in runs.items() if last - r["init"] <= MAX_AGE}
    house.apply()
    (a.out / "data").mkdir(parents=True, exist_ok=True)
    forecast(runs, a.out, plt, house)
    after(record, a.out, plt, house)
    subs, split = runs.get("aifssubs"), json.loads(MASS.read_text())
    now = member_mass(subs, ref, split) if subs else {}
    mass(split, now, f"AIFS-SUBS {subs['init']:%-d %b %HZ}" if subs else "", a.out, plt, house)
    if subs:
        members(subs, record, a.out, plt, house)
    height = warmed(subs, table["first"]) if subs else np.array([])
    odds(table, subs, height, a.out, plt, house)
    doc = {
        "models": {m: {"name": NAMES[m], "init": f"{r['init']:%Y-%m-%d %HZ}", "members": len(r["z"][LEVELS[0]]), "windows": windows(r)} for m, r in runs.items()},
        "record": {"warmings": len(record["onsets"]), "levels": {k: v["windows"] for k, v in record["levels"].items()}},
    }  # fmt: skip
    if height.size:
        doc["odds"] = {"warmed": height.size, "members": len(subs["z"][100]),
                       "height": round(float(height.mean())), "chance": round(float(chance(table, height).mean())),
                       "none": round(table["cmip6"]["none"])}  # fmt: skip
        print("odds", doc["odds"])
    (a.out / "data" / "cap_response.json").write_text(json.dumps(doc, indent=1) + "\n")
    for m, d in doc["models"].items():
        print(m, d["init"], [(w["days"], w["levels"]) for w in d["windows"]])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
