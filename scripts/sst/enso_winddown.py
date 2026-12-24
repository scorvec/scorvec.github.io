#!/usr/bin/env python3
"""El Niño wind-down clock: where the current event stands in the sequence every El Niño since 1979 has ended by.

The sequence (recharge-discharge, Jin 1997; Meinen and McPhaden 2000): the equatorial Pacific's upper-ocean heat
content peaks, the ONI peaks, the heat content drains to below normal, and the ONI falls under +0.5 (the event ends).
Each past event is laid on one axis, months counted from its heat-content peak, and the current event on the same
axis with the spans the strong events took to reach the steps still ahead.

History: NOAA CPC's monthly 0-300 m heat-content index (160E-80W, GODAS, from 1979) and CPC's ONI table. The current
event: the site's TAO heat-content index (subsurface_hc.json), daily OISST Niño-3.4 (enso_daily.json) and the same
ONI table. A peak counts as passed once the last 30 days average PEAK_DROP below the event's highest month: the
largest fall that was followed by a new high in the past events was 0.57 °C in both records, so the rule is fitted
to them.

The thermocline tilt (east less west of the same 0-300 m anomaly) peaks with the ONI and is marked where a record
of it exists: the GLORYS12 anomaly at the eight mooring sites, from 1993.

A second figure follows the atmosphere on the same axis, from CPC's monthly tables: the central Pacific 850 hPa
wind, outgoing longwave radiation at the date line and the equatorial SOI.

A third follows the westerly wind anomaly's move south of the equator, which ends the wind forcing on the equator
in the months after the peak (McGregor et al. 2012): ERA5's monthly 850 hPa wind over the central Pacific by
latitude, from the table wind_shift_fetch.py keeps.

Writes assets/sst/enso_winddown.webp, enso_winddown_atmos.webp and enso_winddown_winds.webp.
"""

from __future__ import annotations

import json
import os
import re
import sys
import urllib.request
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
import house
from palette import EVENT

house.apply()

HERE = Path(__file__).resolve().parent
SITE_ROOT = Path(os.environ["SST_SITE_ROOT"]).resolve() if os.environ.get("SST_SITE_ROOT") else HERE
ASSETS = SITE_ROOT / "assets" / "sst"
CPC_HC = "https://www.cpc.ncep.noaa.gov/products/analysis_monitoring/ocean/index/heat_content_index.txt"

WARM = 0.5  # ONI of an El Niño season
MIN_SEASONS = 5  # CPC: five overlapping seasons in a row
SHOWN = 1.0  # peak ONI of an event drawn
STRONG = 1.5  # peak ONI of the events the spans are taken from
PEAK_DROP = 0.6  # °C the 30-day mean must fall below the highest month for a peak to count as passed
RECENT = 6  # months after its end an event is still shown as the current one
STEPS = ("oni_peak", "hc_zero", "end")
NAMES = {"oni_peak": "ONI peaks", "hc_zero": "heat content below normal", "end": "ONI under +0.5: El Niño over"}
MARK = {"hc_peak": "o", "oni_peak": "^", "hc_zero": "D", "end": "s"}
COLOUR = {"hc_peak": house.WARM, "oni_peak": house.INK, "hc_zero": house.COOL, "end": house.ACCENT}
TILT = dict(marker="P", colour="#a67c00", label="thermocline tilt peaks (record from 1993)")
GLORYS = HERE / "reference" / "glorys_eq_moorings_anom.csv.gz"  # 0-300 m anomaly at the moorings, west to east
CPC_INDICES = "https://www.cpc.ncep.noaa.gov/data/indices/"
# the atmosphere's panels: CPC table, its block, sign, axis label
ATMOS = (
    ("cpac850", "ANOMALY", -1, "850 hPa westerly anomaly\n175–140°W, 5°S–5°N (m/s)"),
    ("olr", "ANOMALY", 1, "OLR anomaly\n160°E–160°W, 5°S–5°N (W/m²)"),
    ("reqsoi.for", None, 1, "equatorial SOI\n(standardised)"),
)
PROFILE = HERE / "reference" / "u850_cpac_profile.csv"  # month x latitude, 160°E-150°W mean u at 850 hPa
CLIM = ("1991-01", "2020-12")
SHIFT_LAT = 10  # the south and north boxes reach this far from the equator
ANALOG = {"1982–83": EVENT[1982], "1997–98": EVENT[1997], "2014–16": EVENT[2015], "2023–24": EVENT[2023]}


def _get(url: str) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": "scorvec.com data pipeline"})
    return urllib.request.urlopen(req, timeout=60).read().decode("latin-1")


def cpc_table(name: str, block: str | None) -> pd.Series:
    """A CPC monthly index table (a year and twelve values a line; 999.9 missing), from the block headed `block`
    where the file holds several."""
    rows, inside = {}, block is None
    for ln in _get(CPC_INDICES + name).splitlines():
        year = ln[:5].strip()[:4]
        if not year.isdigit():
            if any(k in ln for k in ("ORIGINAL", "ANOMALY", "STANDARDIZED")):
                inside = block is not None and block in ln
            continue
        v = re.findall(r"-?\d+\.\d", ln[ln.index(year) + 4 :])
        if inside and len(v) == 12:
            for k, x in enumerate(v, 1):
                rows[pd.Period(f"{year}-{k:02d}", "M")] = float(x)
    out = pd.Series(rows).sort_index()
    out = out[out.abs() < 900]
    if len(out) < 500:
        raise RuntimeError(f"CPC {name}: {len(out)} months read")
    return out


def reanalysis_tilt() -> pd.Series:
    """Monthly east-less-west difference of the 0-300 m anomaly at the mooring sites (three easternmost less the two
    westernmost), GLORYS12."""
    g = pd.read_csv(GLORYS, index_col=0, parse_dates=True)
    by = g.groupby(g.index.to_period("M"))
    m = by.mean()[by.count().min(axis=1) >= 20]
    return (m.iloc[:, -3:].mean(axis=1) - m.iloc[:, :2].mean(axis=1)).dropna()


def cpc_heat_content() -> pd.Series:
    txt = _get(CPC_HC)
    rows = {}
    for ln in txt.splitlines():
        p = ln.split()
        if len(p) == 5 and p[0].isdigit():
            rows[pd.Period(f"{p[0]}-{int(p[1]):02d}", "M")] = float(p[3])  # 160E-80W
    if len(rows) < 500:
        raise RuntimeError(f"CPC heat-content table: {len(rows)} months read")
    return pd.Series(rows).sort_index()


def official_oni() -> pd.Series:
    d = json.loads((ASSETS / "data" / "cpc_official.json").read_text())["oni"]
    return pd.Series({pd.Period(k, "M"): float(v) for k, v in d.items()}).sort_index()


def warm_runs(oni: pd.Series, least: int) -> list[tuple[pd.Period, pd.Period]]:
    """(first, last) season of every run of at least `least` seasons at or above WARM."""
    runs, start = [], None
    for m, v in oni.items():
        if v >= WARM and start is None:
            start = m
        if v < WARM and start is not None:
            runs.append((start, m - 1))
            start = None
    if start is not None:
        runs.append((start, oni.index[-1]))
    return [(a, b) for a, b in runs if (b - a).n + 1 >= least]


def past_events(oni: pd.Series, hc: pd.Series, tilt: pd.Series) -> list[dict]:
    """Each finished El Niño the heat-content record covers: its steps in months from the heat-content peak."""
    out = []
    for a, b in warm_runs(oni, MIN_SEASONS):
        if b == oni.index[-1] or a - 6 < hc.index[0] or oni[a:b].max() < SHOWN:
            continue
        peak = oni[a:b].idxmax()
        top = hc[a - 6 : peak + 3].idxmax()
        below = hc[top:][hc[top:] < 0]
        steps = {"oni_peak": peak, "hc_zero": below.index[0] if len(below) else None, "end": b + 1}
        out.append(
            dict(
                label=f"{a.year}–{str(b.year)[2:]}" if b.year > a.year else str(a.year),
                peak_oni=float(oni[a:b].max()),
                top=top,
                steps={k: (v - top).n for k, v in steps.items() if v is not None},
                tilt_peak=(tilt[a - 6 : b].idxmax() - top).n if a - 6 >= tilt.index[0] else None,
            )
        )
    return out


def _strong(event: dict) -> bool:
    """A strong event, on the one decimal CPC publishes the ONI to."""
    return round(event["peak_oni"], 1) >= STRONG


def spans(events: list[dict]) -> dict:
    """Shortest, median and longest wait from the heat-content peak to each step in the strong events."""
    strong = [e for e in events if _strong(e)]
    out = {}
    for k in STEPS:
        v = [e["steps"][k] for e in strong if k in e["steps"]]
        out[k] = (min(v), float(np.median(v)), max(v))
    return dict(n=len(strong), steps=out)


def current_event(oni: pd.Series) -> dict | None:
    """The El Niño in progress, or the one that ended within RECENT months, read from the site's own indices."""
    runs = warm_runs(oni, 3)
    if not runs or (oni.index[-1] - runs[-1][1]).n > RECENT:
        return None
    a, b = runs[-1]
    h = json.loads((ASSETS / "data" / "subsurface_hc.json").read_text())
    hm = pd.Series(
        np.mean(np.array(h["monthly"]["anom"], float), axis=1), index=pd.PeriodIndex(h["monthly"]["months"], freq="M")
    )
    full = np.array(h["monthly"]["days"]) >= 20
    months = pd.PeriodIndex(h["monthly"]["months"], freq="M")[full]
    by_mooring = np.array(h["monthly"]["anom"], float)[full]
    tilt = pd.Series(by_mooring[:, -3:].mean(1) - by_mooring[:, :2].mean(1), index=months).dropna()
    hm = hm[full][a - 6 :].dropna()
    raw = pd.Series({pd.Timestamp(r["date"]): r["raw"] for r in h["recent"]}, dtype=float).dropna()
    d = json.loads((ASSETS / "data" / "enso_daily.json").read_text())["daily"]
    n34 = pd.Series(d["nino34"], index=pd.to_datetime(d["dates"]), dtype=float).dropna()
    nm = n34.groupby(n34.index.to_period("M")).agg(["mean", "count"])
    nm = nm["mean"][nm["count"] >= 20][a - 2 :]
    if len(raw) < 30 or hm.empty or nm.empty:
        raise RuntimeError("the current event's heat content or Niño-3.4 is missing")
    today = min(raw.index[-1], n34.index[-1])
    top = hm.idxmax()
    hc_drop = float(hm.max() - raw[-30:].mean())
    sst_drop = float(nm.max() - n34[-30:].mean())
    steps = {}
    if sst_drop >= PEAK_DROP:
        steps["oni_peak"] = (nm.rolling(3, center=True).mean().idxmax() - top).n
    below = hm[top:][hm[top:] < 0]
    if len(below) or (hc_drop >= PEAK_DROP and raw[-30:].mean() < 0):
        steps["hc_zero"] = ((below.index[0] if len(below) else today.to_period("M")) - top).n
    if b < oni.index[-1]:
        steps["end"] = (b + 1 - top).n
    return dict(
        label=f"{a.year}–{str(a.year + 1)[2:]}",
        top=top,
        today=today,
        x_today=(today.to_period("M") - top).n + (today.day - 15) / 30,
        hc_high=float(hm.max()),
        tilt=tilt.iloc[-2:],
        tilt_peak=(tilt[a - 6 :].idxmax() - top).n if "oni_peak" in steps else None,  # once the ONI's peak counts
        hc_now=float(raw[-30:].mean()),
        hc_drop=hc_drop,
        hc_passed=hc_drop >= PEAK_DROP,
        sst_high=float(nm.max()),
        sst_high_month=nm.idxmax(),
        sst_drop=sst_drop,
        oni_latest=(oni.index[-1], float(oni.iloc[-1])),
        steps=steps,
    )


def plume() -> str:
    """One line on the seasonal models: the share of members with Niño-3.4 under WARM in the plume's last month."""
    try:
        f = json.loads((ASSETS / "data" / "enso_forecast.json").read_text())
        last = pd.Period(f["valid_months"][-1], "M")
        share = [float(np.mean(np.array(m["n34"][-1], float) < WARM)) for m in f["models"].values()]
        mid = [float(np.median(np.array(m["n34"][-1], float))) for m in f["models"].values()]
    except (OSError, KeyError, ValueError, IndexError) as e:
        print(f"plume line skipped: {e}")
        return ""
    return (
        f"Seasonal models ({_fmt(pd.Period(f['issue'], 'M'), '%b %Y')} issue, {len(share)} centres weighted equally): "
        f"{100 * np.mean(share):.0f} % of members have Niño-3.4 under +{WARM} °C in {_fmt(last, '%B %Y')}; "
        f"the centres' medians run {min(mid):+.1f} to {max(mid):+.1f} °C."
    )


def sea_level() -> str:
    """One line from the site's altimetry tracker: the upwelling Kelvin wave nearest the east, if one is tracked."""
    try:
        d = json.loads((ASSETS / "data" / "ocean_kelvin.json").read_text())
        cold = [w for w in d["waves"] if w["sign"] < 0]
        if not cold:
            return f"Sea level (altimetry to {d['sla_through']}): no upwelling Kelvin wave tracked on the equator."
        w = max(cold, key=lambda w: w["lon"])
        due = "; ".join(
            f"{pd.Timestamp(w[k]):%-d %b} at {360 - int(k[4:])}°W" for k in ("eta_240", "eta_270") if w.get(k)
        )
        return (
            f"Sea level (altimetry to {d['sla_through']}): an upwelling Kelvin wave at {360 - w['lon']:.0f}°W, "
            f"{w['amp_cm']:+.1f} cm, tracked {w['track_days']} days" + (f"; due {due}." if due else ".")
        )
    except (OSError, KeyError, ValueError, TypeError) as e:
        print(f"sea-level line skipped: {e}")
        return ""


def _fmt(month: pd.Period, how: str) -> str:
    return month.strftime(how)


def _months(top: pd.Period, lo: int, hi: int, today: pd.Timestamp | None = None) -> str:
    """The months from `lo` to `hi` after the peak; "by <the last>" when the first of them is already past."""
    a, b = top + lo, top + hi
    if today is not None and a < today.to_period("M") <= b:
        return f"by {_fmt(b, '%b %Y')}"
    if a == b:
        return f"{_fmt(a, '%b %Y')}"
    return f"{_fmt(a, '%b')}–{_fmt(b, '%b %Y')}" if a.year == b.year else f"{_fmt(a, '%b %Y')}–{_fmt(b, '%b %Y')}"


def headline(cur: dict | None, sp: dict) -> tuple[str, str]:
    if cur is None:
        return (
            "No El Niño in progress",
            "How the El Niños since 1979 ended, in months from each one's heat-content peak",
        )
    st, top = cur["steps"], cur["top"]
    if "end" in st:
        title = f"El Niño {cur['label']} is over: the ONI fell under +{WARM} in {_fmt(top + st['end'], '%B %Y')}"
    elif not cur["hc_passed"]:
        title = (
            f"Heat content is {cur['hc_drop']:.2f} °C off its {_fmt(top, '%B')} high; "
            f"the wind-down counts as begun at {PEAK_DROP} °C"
        )
    else:
        ahead = next(k for k in STEPS if k not in st)
        lo, _, hi = sp["steps"][ahead]
        title = f"Heat content peaked in {_fmt(top, '%B %Y')}; next, {NAMES[ahead].split(':')[0]}: {_months(top, lo, hi, cur['today'])}, going by past strong events"
    sub = (
        f"Heat content (0–300 m, eight TAO moorings): {cur['hc_now']:+.2f} °C over the 30 days to {cur['today']:%-d %b}, "
        f"high {cur['hc_high']:+.2f} in {_fmt(top, '%b %Y')}.  Niño-3.4: {cur['sst_high'] - cur['sst_drop']:+.2f} °C, "
        f"high {cur['sst_high']:+.2f} in {_fmt(cur['sst_high_month'], '%b')}.  Latest official ONI {cur['oni_latest'][1]:+.2f} "
        f"({''.join(_fmt(cur['oni_latest'][0] + k, '%b')[0] for k in (-1, 0, 1))})."
    )
    t = cur["tilt"]
    if len(t) == 2:
        sub += (
            f"\nThermocline tilt (east less west, 125–95°W less 165°E–180°): {t.iloc[1]:+.2f} °C in "
            f"{_fmt(t.index[1], '%b')}, {'up' if t.iloc[1] > t.iloc[0] else 'down'} from {t.iloc[0]:+.2f} in "
            f"{_fmt(t.index[0], '%b')}; in past events it peaked with the ONI or soon after."
        )
    return title, sub


def draw(events: list[dict], sp: dict, cur: dict | None, out: Path) -> None:
    rows = sorted(events, key=lambda e: e["label"], reverse=True)
    ahead = [k for k in STEPS if cur and k not in cur["steps"]][::-1]
    lo, hi = -3, 14
    n = len(rows) + (len(ahead) + 2 if cur else 0)
    fig, ax = plt.subplots(figsize=(10, 1.9 + 0.36 * n))
    ax.set_xlim(lo, hi)
    ax.set_ylim(-0.7, n - 0.3)
    ax.axvline(0, color=house.EDGE, lw=0.8, zorder=1)
    for y, e in enumerate(rows):
        strong = _strong(e)
        xs = [0, *e["steps"].values()]
        ax.plot([min(xs), max(xs)], [y, y], color=house.EDGE, lw=1.0, zorder=2)
        for k, x in {"hc_peak": 0, **e["steps"]}.items():
            ax.plot(x, y, MARK[k], ms=7.5 if strong else 6, color=COLOUR[k], alpha=1 if strong else 0.45, zorder=3)
        if e["tilt_peak"] is not None:
            ax.plot(
                e["tilt_peak"],
                y + 0.3,
                TILT["marker"],
                ms=6,
                color=TILT["colour"],
                alpha=1 if strong else 0.45,
                zorder=3,
            )
    labels = [f"{e['label']}  ({e['peak_oni']:.1f})" for e in rows]
    if cur:
        ax.axhline(len(rows), color=house.RULE, lw=0.8)
        labels.append("")
        for y, k in enumerate(ahead, len(rows) + 1):
            a, mid, b = sp["steps"][k]
            ax.barh(y, b - a, left=a, height=0.5, color=COLOUR[k], alpha=0.3 if cur["hc_passed"] else 0.14, zorder=2)
            ax.plot([mid, mid], [y - 0.25, y + 0.25], color=COLOUR[k], lw=1.6, zorder=3)
            ax.text(b + 0.2, y, _months(cur["top"], a, b, cur["today"]), va="center", fontsize=8.5, color=house.INK2)
            labels.append(NAMES[k].split(":")[-1].strip() if k == "end" else NAMES[k])
        y = n - 1
        for k, x in {"hc_peak": 0, **cur["steps"]}.items():
            hollow = k == "hc_peak" and not cur["hc_passed"]
            ax.plot(x, y, MARK[k], ms=9, color=COLOUR[k], mfc="white" if hollow else COLOUR[k], zorder=4)
        if cur["tilt_peak"] is not None:
            ax.plot(cur["tilt_peak"], y + 0.3, TILT["marker"], ms=7, color=TILT["colour"], zorder=4)
        ax.axvline(cur["x_today"], color=house.INK, lw=1.1, ls=(0, (3, 2)), zorder=3)
        ax.text(cur["x_today"] + 0.1, y, f"{cur['today']:%-d %b %Y}", va="center", fontsize=8.5, color=house.INK)
        labels.append(f"{cur['label']}  (now)")
        top = ax.secondary_xaxis("top")
        ticks = list(range(lo + 1, hi + 1, 2))
        months = [cur["top"] + t for t in ticks]
        top.set_xticks(ticks)
        top.set_xticklabels([_fmt(m, "%b") + (f"\n{m.year}" if m.month <= 2 or m == months[0] else "") for m in months])
        top.tick_params(length=3, labelsize=8.5)
    ax.set_yticks(range(n))
    ax.set_yticklabels(labels)
    for t, e in zip(ax.get_yticklabels(), rows):
        t.set_color(house.INK if _strong(e) else house.MUTED)
        t.set_fontweight("semibold" if _strong(e) else "normal")
    ax.tick_params(axis="y", length=0)
    ax.set_xticks(range(lo, hi + 1))
    ax.set_xlabel("months after the heat-content peak")
    ax.grid(axis="x", color=house.GRID, lw=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    key = [("hc_peak", "heat content peaks"), *[(k, NAMES[k]) for k in STEPS]]
    handles = [plt.Line2D([], [], marker=MARK[k], ls="", ms=7, color=COLOUR[k], label=v) for k, v in key]
    handles.append(plt.Line2D([], [], marker=TILT["marker"], ls="", ms=6.5, color=TILT["colour"], label=TILT["label"]))
    if ahead:
        what = f"bars: shortest to longest wait in the {sp['n']} strong events, line: median"
        handles.append(plt.Rectangle((0, 0), 1, 1, color=house.MUTED, alpha=0.3, label=what))
    title, sub = headline(cur, sp)
    live = cur and "end" not in cur["steps"]
    foot = [sub, sea_level() if live else "", plume() if live else ""]
    foot.append(
        f"El Niños with a peak ONI of {SHOWN:.0f} or more (peak in brackets); bold: {STRONG} or more. Past events: "
        "NOAA CPC heat-content index (GODAS, 160°E–80°W) and ONI."
    )
    fig.suptitle(title, x=0.012, ha="left", y=1.0)
    fig.tight_layout(rect=(0, 0.02, 1, 1.0))
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.005, 0.03), ncols=3, fontsize=8.5, frameon=False)
    fig.text(
        0.012,
        -0.055,
        "\n".join(x for x in foot if x),
        ha="left",
        va="top",
        fontsize=8.5,
        color=house.INK2,
        linespacing=1.45,
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=120, bbox_inches="tight")
    plt.close(fig)


def atmosphere(events: list[dict], cur: dict | None, out: Path) -> None:
    """The atmosphere's three indices through each strong event and the current one, months from the heat-content
    peak."""
    lo, hi = -6, 13
    x = np.arange(lo, hi + 1)
    strong = [e for e in events if _strong(e)]
    fig, axes = plt.subplots(len(ATMOS), 1, figsize=(10, 8.4), sharex=True)
    notes = []
    for ax, (name, block, sign, label) in zip(axes, ATMOS):
        s = sign * cpc_table(name, block)
        past = np.array([s.reindex([e["top"] + int(k) for k in x]).to_numpy() for e in strong])
        for e, row in zip(strong, past):
            c = ANALOG.get(e["label"])
            ax.plot(
                x,
                row,
                color=c or house.EDGE,
                lw=1.5 if c else 1.0,
                label=e["label"] if c else None,
                zorder=3 if c else 2,
            )
        ax.plot(
            x,
            np.nanmedian(past, axis=0),
            color=house.INK,
            lw=1.3,
            ls=(0, (4, 2)),
            label="median of the strong events",
            zorder=4,
        )
        if cur:
            now = s.reindex([cur["top"] + int(k) for k in x])
            ax.plot(x, now.to_numpy(), color=house.WARM, lw=2.6, label=f"{cur['label']}", zorder=5)
            last = now.dropna()
            if len(last):
                k = (last.index[-1] - cur["top"]).n
                at = past[:, list(x).index(k)]
                notes.append(
                    f"{label.split(chr(10))[0]} {last.iloc[-1]:+.1f} in {_fmt(last.index[-1], '%b %Y')} "
                    f"(strong events at that point: {np.nanmin(at):+.1f} to {np.nanmax(at):+.1f})"
                )
        ax.axhline(0, color=house.EDGE, lw=0.8, zorder=1)
        ax.axvline(0, color=house.EDGE, lw=0.8, zorder=1)
        ax.set_ylabel(label)
        ax.grid(color=house.GRID, lw=0.6)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0].legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncols=6, fontsize=8.5, frameon=False)
    axes[-1].set_xlim(lo, hi)
    axes[-1].set_xticks(x)
    axes[-1].set_xlabel("months after the heat-content peak")
    title = "The atmosphere through the wind-down, against the strong El Niños since 1979"
    fig.suptitle(title if cur else "The atmosphere through the strong El Niños since 1979", x=0.012, ha="left", y=1.0)
    fig.tight_layout(rect=(0, 0, 1, 1.0))
    foot = [f"Latest: {'; '.join(notes)}." if notes else ""]
    foot.append(
        f"Grey: the other strong events (peak ONI {STRONG} or more). Each event's months are counted from its own "
        "heat-content peak. NOAA CPC monthly indices."
    )
    fig.text(
        0.012,
        -0.005,
        "\n".join(v for v in foot if v),
        ha="left",
        va="top",
        fontsize=8.5,
        color=house.INK2,
        linespacing=1.45,
    )
    fig.savefig(out, dpi=120, bbox_inches="tight")
    plt.close(fig)


def wind_profile() -> pd.DataFrame | None:
    """month x latitude anomaly of the central Pacific 850 hPa zonal wind against its 1991-2020 months."""
    if not PROFILE.exists():
        return None
    u = pd.read_csv(PROFILE, index_col=0)
    u.index = pd.PeriodIndex(u.index, freq="M")
    u.columns = u.columns.astype(float)
    clim = u[CLIM[0] : CLIM[1]].groupby(u[CLIM[0] : CLIM[1]].index.month).mean()
    return u - clim.reindex(u.index.month).to_numpy()


def winds(events: list[dict], cur: dict | None, out: Path) -> None:
    """The westerly anomaly by latitude through the current event (the strong events' mean when there is none), and
    the south-less-north difference of every strong event on the clock's axis."""
    an = wind_profile()
    if an is None:
        print(f"wind-shift view skipped: no {PROFILE.name}")
        return
    lo, hi = -6, 13
    x = np.arange(lo, hi + 1)
    lat = an.columns.to_numpy()
    south, north = (lat < 0) & (lat >= -SHIFT_LAT), (lat > 0) & (lat <= SHIFT_LAT)
    shift = an.loc[:, south].mean(axis=1) - an.loc[:, north].mean(axis=1)
    strong = [e for e in events if _strong(e)]

    def window(top: pd.Period) -> list[pd.Period]:
        return [top + int(k) for k in x]

    mean = np.nanmean([an.reindex(window(e["top"])).to_numpy() for e in strong], axis=0)
    fig, (ax, bx) = plt.subplots(2, 1, figsize=(10, 7.6), sharex=True, height_ratios=[1.25, 1], layout="constrained")
    field = an.reindex(window(cur["top"])).to_numpy() if cur else mean
    levels = np.arange(-9, 9.1, 1.5)
    cf = ax.contourf(x, lat, field.T, levels=levels, cmap="RdBu_r", extend="both")
    if cur:
        cs = ax.contour(x, lat, mean.T, levels=[2, 4, 6], colors=house.INK, linewidths=0.9)
        ax.clabel(cs, fmt="%g", fontsize=7.5)
    ax.axhline(0, color=house.INK2, lw=0.8)
    ax.set_ylim(-20, 20)
    ax.set_yticks(range(-20, 21, 10))
    ax.set_yticklabels(["20°S", "10°S", "0°", "10°N", "20°N"])
    ax.set_ylabel("850 hPa zonal wind anomaly\n160°E–150°W (m/s)")
    fig.colorbar(cf, ax=[ax, bx], pad=0.015, aspect=40, ticks=levels[::2], label="m/s, westerly positive")
    notes = []
    for e in strong:
        c = ANALOG.get(e["label"])
        row = shift.reindex(window(e["top"])).to_numpy()
        bx.plot(
            x, row, color=c or house.EDGE, lw=1.5 if c else 1.0, label=e["label"] if c else None, zorder=3 if c else 2
        )
    past = np.array([shift.reindex(window(e["top"])).to_numpy() for e in strong])
    bx.plot(
        x,
        np.nanmedian(past, axis=0),
        color=house.INK,
        lw=1.3,
        ls=(0, (4, 2)),
        label="median of the strong events",
        zorder=4,
    )
    if cur:
        now = shift.reindex(window(cur["top"]))
        bx.plot(x, now.to_numpy(), color=house.WARM, lw=2.6, label=cur["label"], zorder=5)
        last = now.dropna()
        if len(last):
            at = past[:, list(x).index((last.index[-1] - cur["top"]).n)]
            notes.append(
                f"South less north {last.iloc[-1]:+.1f} m/s in {_fmt(last.index[-1], '%b %Y')} "
                f"(strong events at that point: {np.nanmin(at):+.1f} to {np.nanmax(at):+.1f})."
            )
    for a in (ax, bx):
        a.axvline(0, color=house.EDGE, lw=0.8, zorder=1)
        for side in ("top", "right"):
            a.spines[side].set_visible(False)
    bx.axhline(0, color=house.EDGE, lw=0.8, zorder=1)
    bx.grid(color=house.GRID, lw=0.6)
    bx.set_axisbelow(True)
    bx.set_ylabel(f"south less north\n{SHIFT_LAT}°S–0° less 0°–{SHIFT_LAT}°N (m/s)")
    bx.set_xlim(lo, hi)
    bx.set_xticks(x)
    bx.set_xlabel("months after the heat-content peak")
    bx.legend(loc="upper left", ncols=2, fontsize=8.5)
    what = (
        f"El Niño {cur['label']}, contours: the strong events' mean"
        if cur
        else "mean of the strong El Niños since 1979"
    )
    fig.suptitle(f"The westerlies' move south of the equator: {what}", x=0.012, ha="left")
    notes.append(
        "Above zero in the lower panel, the westerly anomaly is stronger south of the equator than north of it. "
        "ERA5 monthly means, anomaly against 1991–2020."
    )
    fig.text(0.012, -0.01, "\n".join(notes), ha="left", va="top", fontsize=8.5, color=house.INK2, linespacing=1.45)
    fig.savefig(out, dpi=120, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    oni = official_oni()
    events = past_events(oni, cpc_heat_content(), reanalysis_tilt())
    sp = spans(events)
    cur = current_event(oni)
    out = ASSETS / "enso_winddown.webp"
    draw(events, sp, cur, out)
    atmosphere(events, cur, out.with_name("enso_winddown_atmos.webp"))
    winds(events, cur, out.with_name("enso_winddown_winds.webp"))
    print(f"wrote {out}: {len(events)} past events, spans from {sp['n']}: {sp['steps']}")
    if cur:
        print({k: v for k, v in cur.items() if k != "steps"}, cur["steps"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
