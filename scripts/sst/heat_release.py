#!/usr/bin/env python3
"""How much heat the tropical Pacific is giving the atmosphere through this El Niño, against past events.

data      heat_release_data's three files: JRA-3Q monthly means from 1979, JRA-3Q by day for the last months, and the
          GDPS 00Z run's first 24 hours for the days JRA-3Q has not reached
measures  heat to the air: latent + sensible heat leaving the surface; ocean's net loss: that plus the net
          longwave leaving, less the solar absorbed; energy gained by the atmosphere: that plus the net
          radiation coming in at the top of the atmosphere (JRA-3Q days only: the GDPS gives no reflected sunlight).
          Anomalies are against each calendar month's straight
          line through 1979 to the year before the current event (between mid-months for a day): the reanalysis's
          fluxes rise through the record, and against a fixed normal every early event would sit below it
GDPS      its mean difference from JRA-3Q, cell by cell and part by part over the days both hold (at least
          MIN_OVERLAP), is taken off; with fewer shared days the GDPS days are left out
regions   ocean cells of the equatorial Pacific (5°S-5°N, 160°E-80°W), the tropical Pacific (20°S-20°N,
          120°E-80°W) and the whole Pacific (60°S-60°N, PACIFIC), area-weighted
events    the El Niños of nino_history.json since 1979 at moderate strength or more, by month from January of
          the onset year; the running total starts on 1 June of that year
maps      the last 30 days' mean and the anomaly added up since 1 June, over the tropical Pacific and the globe,
          coloured only where they lie outside the 10th-90th percentile of the same months in 1979 to last year
where     GODAS's 0-300 m heat (heat_release_ocean): the Pacific by latitude through the event, and what each band of
          latitudes gained after the equatorial heat's peak, against past events

model     until the JRA-3Q tables exist the GDPS days are drawn on their own, as the fluxes themselves and not as
          anomalies: the daily chart and the 30-day maps

balance   the equatorial Pacific's upper-ocean heat lost since its peak (CPC's 0-300 m index) against its surface's
          extra loss: the remainder is what the currents carried out of the box
world     the GDPS days' heat to the air from pole to pole, land and ice included, as the flux itself: where the
          surface gains heat from the air instead

outputs   assets/sst: heat_release_event_{air,net,atm}.webp, heat_release_parts.webp, heat_release_daily.webp,
          heat_release_parts_atm.webp, heat_release_map_{30d,sum}_{air,net,atm}_{pac,glob}.webp, heat_release_map_global_air.webp, heat_release_balance.webp,
          heat_release_where.webp, heat_release_where_map.webp

  python scripts/sst/heat_release.py
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
import house
import palette

import enso_winddown as WD
import heat_release_data as D
import mapstyle as MS

house.apply()

HERE = Path(__file__).resolve().parent
SITE_ROOT = Path(os.environ.get("SST_SITE_ROOT") or HERE.parents[1])
ASSETS = SITE_ROOT / "assets" / "sst"
MIN_OVERLAP = 20
FIXED = (1991, 2020)  # the usual normal, quoted beside the one that follows the trend
START_MONTH = 6  # the running total starts on the first of this month of the onset year
SPAN = 24  # months drawn, from January of the onset year
STRENGTHS = ("moderate", "strong", "very strong")
REGIONS = {  # name, then the latitudes and longitudes of a box; the whole Pacific is cut by PACIFIC
    "eq": ("Equatorial Pacific, 5°S–5°N, 160°E–80°W", (-5, 5), (160, 280)),
    "trop": ("Tropical Pacific, 20°S–20°N, 120°E–80°W", (-20, 20), (120, 280)),
    "pac": ("Whole Pacific, 60°S–60°N", None, None),
}
# the basin's edge, °E and °N: down the west through Indonesia and Australia, up the Americas along their divide
PACIFIC = [
    *[(116, 60), (116, 24), (106, 20), (104, 8), (105, -3), (116, -8), (130, -8.5), (142, -11), (146, -20), (147, -60)],
    *[(292, -60), (290, -54), (289, -40), (291, -20), (283, -5), (282, 3), (282.7, 8), (280.2, 9.2), (277.5, 8.8)],
    *[(275.5, 10.8), (273.5, 13), (270, 15), (265.5, 17), (260, 20), (254, 28), (247, 35), (240, 48), (230, 60)],
]
MEASURES = {
    "air": "Heat to the air (latent + sensible)",
    "net": "Ocean's net heat loss",
    "atm": "Energy gained by the atmosphere",
}
GOES = {"air": "leaving the ocean", "net": "leaving the ocean", "atm": "gained by the air column"}
PART_NAMES = {
    "latent": "latent heat",
    "sensible": "sensible heat",
    "longwave": "net longwave",
    "solar": "less sun absorbed",
}
ATM_NAMES = {"latent": "latent heat", "sensible": "sensible heat", "airrad": "less radiated away"}
PART_COLOURS = {
    "airrad": "#8a6bb0",
    "latent": house.COOL,
    "sensible": "#8fb3c7",
    "longwave": house.WARM,
    "solar": "#d9b25f",
}
LEVELS = [-80, -60, -40, -30, -20, -10, 10, 20, 30, 40, 60, 80]
AREAS = {
    "pac": [100, 300, -30, 30],
    "glob": [0, 360, -80, 80],
    "basin": [100, 300, -40, 40],
}  # what a map shows, °E and °N
SUM_LEVELS = [-1.5, -1, -0.75, -0.5, -0.3, -0.2, -0.1, 0.1, 0.2, 0.3, 0.5, 0.75, 1, 1.5]  # GJ/m²
EARTH = 6.371e6
ZJ = 1e21
COLUMN = 4.09e6 * 300  # J/m² that warm the top 300 m of sea water by 1 °C
AFTER = 12  # months past the heat-content peak the balance follows


def leaving(flux: np.ndarray) -> dict:
    """flux (..., part, lat, lon), positive downward -> what leaves the surface by part and by measure, W/m². Where
    the flux at the top of the atmosphere is there too, what the air column between the two gains (atm), and the
    radiation's share of it (airrad)."""
    out = {p: -flux[..., i, :, :] for i, p in enumerate(D.PARTS)}
    out["air"] = out["latent"] + out["sensible"]
    out["net"] = out["air"] + out["longwave"] + out["solar"]
    if flux.shape[-3] == len(D.WITH_TOP):
        out["atm"] = out["net"] + flux[..., len(D.PARTS), :, :]
        out["airrad"] = out["atm"] - out["air"]
    return out


def cell_area() -> np.ndarray:
    lat = np.deg2rad(D.LAT)
    return (EARTH**2 * np.cos(lat) * np.deg2rad(1.0) ** 2)[:, None] * np.ones(D.LON.size)


def region_weights(ocean: np.ndarray) -> dict:
    import shapely

    out = {}
    lat, lon = D.LAT, D.LON
    for key, (_, rows, columns) in REGIONS.items():
        if rows:
            (s, n), (w, e) = rows, columns
            # the share of each 1° cell within the box: half for the cells centred on its edges
            inside = np.outer(
                np.clip(np.minimum(lat - s, n - lat) + 0.5, 0, 1), np.clip(np.minimum(lon - w, e - lon) + 0.5, 0, 1)
            )
        else:
            inside = shapely.contains_xy(shapely.Polygon(PACIFIC), *np.meshgrid(lon, lat))
        out[key] = cell_area() * inside * ocean
    return out


def normals(months: pd.PeriodIndex, fields: np.ndarray, before: int) -> tuple:
    """Each calendar month's straight line through the years before `before` -> (mean year, level (12, lat,
    lon) in that year, change per year)."""
    past = months.year < before
    year = months.year.to_numpy().astype("float64")
    mid = year[past].mean()
    level, slope = [], []
    for m in range(1, 13):
        on = past & (months.month == m)
        t, f = year[on] - mid, fields[on]
        b = np.tensordot(t - t.mean(), f, 1) / ((t - t.mean()) ** 2).sum()
        slope.append(b)
        level.append(f.mean(0) - b * t.mean())
    return mid, np.stack(level), np.stack(slope)


def normal_of(month: pd.Period, line: tuple) -> np.ndarray:
    mid, level, slope = line
    return level[month.month - 1] + slope[month.month - 1] * (month.year - mid)


def normal_on(day: pd.Timestamp, line: tuple) -> np.ndarray:
    """The normal for a day: between the two nearest mid-months."""
    here = day.to_period("M")
    mid = here.start_time + pd.Timedelta(days=day.days_in_month / 2)
    other = here + (1 if day >= mid else -1)
    mid2 = other.start_time + pd.Timedelta(days=other.days_in_month / 2)
    w = abs((day - mid) / (mid2 - mid))
    return (1 - w) * normal_of(here, line) + w * normal_of(other, line)


def load() -> dict | None:
    md, mf, _ = D.read("jra3q_monthly")
    if md.size < 12 * 40:
        return None
    months = pd.PeriodIndex(md.astype("datetime64[M]"), freq="M")
    ocean = D.ocean()
    monthly = leaving(mf)
    del mf
    before = next((e["onset"] for e in events() if e.get("current")), months[-1].year)
    clim = {k: normals(months, v, before) for k, v in monthly.items()}
    base = (months.year >= FIXED[0]) & (months.year <= FIXED[1])
    weights = region_weights(ocean)
    for k in MEASURES:
        rise = {r: 10 * float(mean_over(clim[k][2], w).mean()) for r, w in weights.items()}
        print(f"trend removed, {k}: " + ", ".join(f"{r} {v:+.1f} W/m² a decade" for r, v in rise.items()))
    ed, ef, _ = D.read("jra3q_daily")
    gd, gf, _ = D.read("gdps_daily")
    gf = np.concatenate([gf, np.full_like(gf[:, :1], np.nan)], axis=1)  # no reflected sunlight there: no top flux
    both = np.intersect1d(ed, gd)
    days, fields, source = list(ed), list(ef), ["jra3q"] * ed.size
    drift = None
    if both.size >= MIN_OVERLAP:
        drift = gf[np.isin(gd, both)].mean(0) - ef[np.isin(ed, both)].mean(0)
        after = gd > (ed.max() if ed.size else gd.min() - 1)
        days += list(gd[after])
        fields += list(gf[after] - drift)
        source += ["gdps"] * int(after.sum())
    daily = leaving(np.array(fields)) if days else {}
    when = pd.DatetimeIndex(np.array(days, "datetime64[D]"))
    anom = {k: np.stack([v[i] - normal_on(t, clim[k]) for i, t in enumerate(when)]) for k, v in daily.items()}
    return dict(
        months=months,
        monthly={
            k: (v - np.stack([normal_of(p, clim[k]) for p in months])).astype("float32") for k, v in monthly.items()
        },
        days=when,
        daily=anom,
        source=np.array(source),
        overlap=int(both.size),
        ocean=ocean,
        weights=weights,
        lines=clim,
        fixed={k: np.stack([monthly[k][base & (months.month == m)].mean(0) for m in range(1, 13)]) for k in MEASURES},
    )


def events() -> list[dict]:
    hist = json.loads((ASSETS / "data" / "nino_history.json").read_text())
    keep = [e for e in hist["events"] if e["onset"] >= 1979 and (e.get("current") or e["strength"] in STRENGTHS)]
    return [dict(e, label=e["label"].replace(" (current)", "")) for e in keep]


def mean_over(field: np.ndarray, w: np.ndarray) -> np.ndarray:
    return (field * w).sum((-2, -1)) / w.sum()


def month_table(d: dict, key: str, w: np.ndarray) -> tuple[pd.Series, pd.Series]:
    """-> (the region's monthly anomaly, W/m²; the days behind each month): JRA-3Q's monthly means, then the months
    after them from the days held, kept when they run unbroken from the month's first day to its last or to the
    newest day."""
    s = pd.Series(mean_over(d["monthly"][key], w), index=d["months"])
    n = pd.Series(d["months"].days_in_month, index=d["months"])
    if len(d["days"]):
        by_day = pd.Series(mean_over(d["daily"][key], w), index=d["days"]).dropna()
        for month, g in by_day.groupby(by_day.index.to_period("M")):
            if month <= d["months"][-1]:
                continue
            end = min(month.end_time.normalize(), by_day.index[-1])
            if len(g) == (end - month.start_time).days + 1:
                s[month], n[month] = g.mean(), len(g)
    return s.sort_index(), n.sort_index()


def tracks(d: dict, key: str, region: str, evs: list[dict]) -> list[dict]:
    """Each event's monthly anomaly and running total (ZJ) by month from January of its onset year."""
    w = d["weights"][region]
    s, n = month_table(d, key, w)
    out = []
    for e in evs:
        idx = pd.period_range(f"{e['onset']}-01", periods=SPAN, freq="M")
        a = s.reindex(idx).to_numpy()
        energy = a * w.sum() * n.reindex(idx).to_numpy() * 86400.0 / ZJ
        total = np.full(SPAN, np.nan)
        total[START_MONTH - 1 :] = np.cumsum(energy[START_MONTH - 1 :])
        out.append(dict(e, anom=a, total=total, days=n.reindex(idx).to_numpy(), months=idx))
    return out


def fixed_shift(d: dict, key: str, region: str, months: pd.PeriodIndex) -> np.ndarray:
    """The region's normal in each of the months less its mean over FIXED in that calendar month, W/m²: what an
    anomaly gains when it is taken against that fixed period instead."""
    gap = [normal_of(p, d["lines"][key]) - d["fixed"][key][p.month - 1] for p in months]
    return mean_over(np.stack(gap), d["weights"][region])


def event_colour(e: dict, k: int) -> str:
    return [house.ACCENT, palette.MODEL["gdps"], house.COOL, "#5b8a3a"][k % 4]


def event_figure(d: dict, key: str, evs: list[dict], out: Path) -> None:
    H = 11.6
    fig, axes = plt.subplots(3, 2, figsize=(12.4, H), sharex=True)
    fig.subplots_adjust(left=0.065, right=0.985, top=1 - 1.95 / H, bottom=0.57 / H, hspace=0.24, wspace=0.16)
    x = np.arange(SPAN)
    ticks = [
        f"{m}\n{'onset year' if i == 0 else 'year after' if i == 12 else ''}" for i, m in enumerate("JFMAMJJASOND" * 2)
    ]
    said = {}
    for r, region in enumerate(REGIONS):
        rows = tracks(d, key, region, evs)
        cur = next((e for e in rows if e.get("current")), None)
        past = [e for e in rows if not e.get("current")]
        for c, what in enumerate(("anom", "total")):
            ax = axes[r, c]
            k = 0
            for e in past:
                top = e.get("default")
                colour = event_colour(e, k) if top else house.EDGE
                k += bool(top)
                ax.plot(
                    x,
                    e[what],
                    color=colour,
                    lw=1.8 if top else 1.0,
                    zorder=3 if top else 2,
                    label=e["label"] if top else None,
                )
            if past:
                ax.plot([], [], color=house.EDGE, lw=1.0, label="other El Niños, moderate or stronger")
            if cur is not None:
                ok = np.isfinite(cur[what])
                ax.plot(x[ok], cur[what][ok], color=house.WARM, lw=3.0, zorder=5, label=cur["label"])
                if ok.any():
                    ax.plot(x[ok][-1], cur[what][ok][-1], "o", ms=6, color=house.WARM, zorder=6)
            ax.axhline(0, color=house.EDGE, lw=0.9, zorder=1)
            ax.grid(color=house.GRID, lw=0.6)
            ax.set_xlim(0, SPAN - 1)
            ax.set_xticks(x, ticks)
            ax.set_ylabel("W/m² against normal" if what == "anom" else "ZJ since 1 June, against normal")
            head = "by month" if what == "anom" else "running total"
            ax.set_title(f"{REGIONS[region][0]}: {head}", loc="left", fontsize=10.5)
            ax.spines[["top", "right"]].set_visible(False)
        if cur is not None and np.isfinite(cur["total"]).any():
            last = int(np.flatnonzero(np.isfinite(cur["total"]))[-1])
            on = slice(START_MONTH - 1, last + 1)
            shift = fixed_shift(d, key, region, cur["months"][on]) * cur["days"][on]
            fixed = cur["total"][last] + (shift * d["weights"][region].sum() * 86400.0 / ZJ).sum()
            said[region] = (cur["total"][last], cur["months"][last], fixed)
    handles, names = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        names,
        loc="upper left",
        bbox_to_anchor=(0.06, 1 - 1.19 / H),
        ncol=len(names),
        frameon=False,
        fontsize=9.5,
    )
    title = f"{MEASURES[key]} through El Niño events"
    if "trop" in said:
        (total, month, fixed), (basin, _, basin_fixed) = said["trop"], said["pac"]
        days = d["days"][np.isfinite(d["daily"][key]).all((1, 2))] if d["days"].size else []
        end = min(month.end_time, days[-1]) if len(days) else month.end_time
        title = (
            f"{MEASURES[key]}, 1 June to {end:%-d %B %Y}: {total:+.1f} ZJ, tropical Pacific; {basin:+.1f}, whole Pacific\n"
            f"The normal follows the trend; against a fixed 1991–2020 one, {fixed:+.1f} and {basin_fixed:+.1f}"
        )
    fig.text(0.012, 1 - 0.12 / H, title, fontsize=13, fontweight="semibold", va="top", linespacing=1.25)
    sub = "JRA-3Q, anomalies against a normal that follows the trend since 1979, ocean cells only. 1 ZJ = 10²¹ J."
    if key != "atm" and d["days"].size and (d["source"] == "gdps").any():
        sub += " The newest days are the GDPS 00Z run's first 24 hours, its mean difference from JRA-3Q removed."
    fig.text(0.012, 1 - 0.9 / H, sub, fontsize=9.5, color=house.INK2)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, pil_kwargs={"quality": 88, "method": 6})
    plt.close(fig)


def parts_figure(d: dict, evs: list[dict], out: Path, key: str, parts: dict, head: str, sub: str) -> None:
    """The current event's months of one measure, by part."""
    cur = next((e for e in evs if e.get("current")), None)
    if cur is None:
        return
    idx = pd.period_range(f"{cur['onset']}-01", periods=SPAN, freq="M")
    fig, axes = plt.subplots(1, 3, figsize=(12.4, 5.2), sharey=True)
    fig.subplots_adjust(left=0.065, right=0.985, top=0.7, bottom=0.11, wspace=0.06)
    for ax, region in zip(axes, REGIONS):
        w = d["weights"][region]
        rows = {p: month_table(d, p, w)[0].reindex(idx) for p in parts}
        net = month_table(d, key, w)[0].reindex(idx)
        ok = np.flatnonzero(net.notna().to_numpy())
        x = np.arange(SPAN)[ok]
        up, down = np.zeros(ok.size), np.zeros(ok.size)
        for p, name in parts.items():
            v = rows[p].to_numpy()[ok]
            ax.bar(x, v, 0.72, bottom=np.where(v >= 0, up, down), color=PART_COLOURS[p], label=name, zorder=2)
            up, down = up + np.clip(v, 0, None), down + np.clip(v, None, 0)
        ax.plot(x, net.to_numpy()[ok], "o-", color=house.INK, lw=2.2, ms=4.5, label="their sum", zorder=4)
        ax.axhline(0, color=house.EDGE, lw=0.9, zorder=1)
        ax.grid(axis="y", color=house.GRID, lw=0.6)
        letters = [idx[i].strftime("%b")[0] for i in ok]
        ax.set_xticks(
            x,
            [f"{m}\n{idx[i].year}" if n == 0 or idx[i].month == 1 else m for n, (i, m) in enumerate(zip(ok, letters))],
        )
        ax.set_title(REGIONS[region][0], loc="left", fontsize=10.5)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("W/m² against normal")
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(
        handles, names, loc="upper left", bbox_to_anchor=(0.06, 0.845), ncol=len(names), frameon=False, fontsize=9.5
    )
    fig.text(0.012, 0.95, f"{head}, {cur['label']} El Niño", fontsize=13, fontweight="semibold")
    fig.text(0.012, 0.895, sub, fontsize=9.5, color=house.INK2)
    fig.savefig(out, dpi=150, pil_kwargs={"quality": 88, "method": 6})
    plt.close(fig)


def heat_peaks(evs: list[dict], hc: pd.Series) -> list[dict]:
    """The events with the month their equatorial heat content peaked (top). Two warm winters in a row behind one peak
    are one event."""
    out = []
    for e in evs:
        span = hc[pd.Period(f"{e['onset']}-01", "M") : pd.Period(f"{e['onset'] + 1}-03", "M")]
        if span.empty:
            continue
        top = span.idxmax()
        if out and out[-1]["top"] == top:
            out[-1]["label"] = out[-1]["label"][:4] + "–" + e["label"][-2:]
            continue
        out.append(dict(e, top=top))
    return out


def balance(d: dict, evs: list[dict], hc: pd.Series) -> list[dict]:
    """The equatorial Pacific's upper-ocean heat against its surface, by event, in ZJ since the heat content's peak:
    what the top 300 m lost (CPC's 160°E-80°W index, the flux region's own box) and what of it the surface's extra loss
    accounts for. Both run from mid-month to mid-month. The current event's last point is the mooring index's latest
    15-day mean, as a change from its own last full month."""
    w = d["weights"]["eq"]
    s, n = month_table(d, "net", w)
    energy = s * n * 86400.0 * w.sum() / ZJ
    out = []
    for e in heat_peaks(evs, hc):
        top = e["top"]
        months = pd.period_range(top, top + AFTER, freq="M")
        lost = ((hc[top] - hc.reindex(months)) * COLUMN * w.sum() / ZJ).to_numpy()
        flux = energy.reindex(months).to_numpy()
        up = np.r_[0.0, np.cumsum((flux[1:] + flux[:-1]) / 2)]
        ok = np.isfinite(lost) & np.isfinite(up)
        x, lost, up = np.arange(AFTER + 1.0)[ok], lost[ok], up[ok]
        if e.get("current"):
            x, lost, up = latest_point(d, x, lost, up, top, w)
        out.append(dict(e, x=x, lost=lost, up=up))
    return out


def latest_point(d: dict, x, lost, up, top: pd.Period, w: np.ndarray) -> tuple:
    """The current event's curves with the newest 15 days added, where the moorings run past the last CPC month."""
    tao = json.loads((ASSETS / "data" / "subsurface_hc.json").read_text())
    last = top + int(x[-1])
    held = dict(zip(tao["monthly"]["months"], tao["monthly"]["anom"]))
    newest = [r for r in tao["recent"][-15:] if r["raw"] is not None]
    if len(newest) < 10:
        return x, lost, up
    day = pd.Timestamp(newest[len(newest) // 2]["date"])  # the middle of the 15 days
    if str(last) not in held or day <= last.end_time:
        return x, lost, up
    fall = float(np.mean(np.array(held[str(last)], float)) - np.mean([r["raw"] for r in newest]))
    daily = pd.Series(mean_over(d["daily"]["net"], w), index=d["days"])[last.start_time + pd.Timedelta(days=15) : day]
    if not len(daily) or not np.isfinite(fall):
        return x, lost, up
    gone = daily.mean() * (day - last.start_time - pd.Timedelta(days=15)).days * 86400.0 * w.sum() / ZJ
    return (
        np.r_[x, (day - top.start_time).days / 30.44 - 0.5],
        np.r_[lost, lost[-1] + fall * COLUMN * w.sum() / ZJ],
        np.r_[up, up[-1] + gone],
    )


def balance_figure(d: dict, evs: list[dict], hc: pd.Series, out: Path) -> None:
    rows = balance(d, evs, hc)
    cur = next((r for r in rows if r.get("current") and len(r["x"]) > 1), None)
    if cur is None:
        return
    now = cur["x"][-1]
    fig = plt.figure(figsize=(12.4, 6.4))
    ax = fig.add_axes([0.065, 0.11, 0.38, 0.6])
    k = 0
    for r in rows:
        name = bool(r.get("default")) and not r.get("current")
        colour = house.WARM if r is cur else event_colour(r, k) if name else house.EDGE
        k += name
        width = 3.0 if r is cur else 1.8 if name else 1.0
        whole = len(r["x"]) - int(r["x"][-1] % 1 > 0)  # whole months; the moorings' point after them is provisional
        ax.plot(r["x"][:whole], r["lost"][:whole], color=colour, lw=width, zorder=5 if r is cur else 3)
        ax.plot(r["x"][whole - 1 :], r["lost"][whole - 1 :], color=colour, lw=width, ls=(0, (2, 1.2)), zorder=5)
        if name or r is cur:
            ax.plot([], [], color=colour, lw=3.0 if r is cur else 1.8, label=r["label"])
    ax.plot([], [], color=house.EDGE, lw=1.0, label="other El Niños")
    ax.plot(now, cur["lost"][-1], "o", ms=8, mfc="white", mec=house.WARM, mew=2, zorder=6)
    ax.axhline(0, color=house.EDGE, lw=0.9, zorder=1)
    ax.grid(color=house.GRID, lw=0.6)
    ax.set_xlim(0, AFTER)
    ax.set_xticks(range(0, AFTER + 1, 3))
    ax.set_xlabel("months since the heat content peaked")
    ax.set_ylabel("ZJ lost since the peak")
    ax.set_title("Heat lost by the top 300 m", loc="left", fontsize=10.5)
    ax.legend(loc="upper left", fontsize=9, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    for left, at, head in ((0.545, now, f"{now:.0f} months after the peak"), (0.79, AFTER, f"{AFTER} months after")):
        b = fig.add_axes([left, 0.11, 0.195, 0.6])
        got = [r for r in rows if r["x"][-1] >= at - 1e-6]
        for y, r in enumerate(got):
            lost, up = np.interp(at, r["x"], r["lost"]), np.interp(at, r["x"], r["up"])
            b.barh(y, lost, 0.7, color="#c9d6de", zorder=2, label="lost by the upper ocean" if y == 0 else None)
            b.barh(y, up, 0.34, color=house.WARM, zorder=3, label="through the surface" if y == 0 else None)
            r[f"at_{at:.0f}"] = (lost, up)
        b.axvline(0, color=house.EDGE, lw=0.9, zorder=1)
        b.grid(axis="x", color=house.GRID, lw=0.6)
        b.set_yticks(range(len(got)), [r["label"] for r in got])
        for t, r in zip(b.get_yticklabels(), got):
            t.set_fontweight("bold" if r is cur else "normal")
        b.invert_yaxis()
        b.set_xlabel("ZJ")
        b.set_title(head, loc="left", fontsize=10.5)
        b.spines[["top", "right"]].set_visible(False)
    handles, names = b.get_legend_handles_labels()
    fig.legend(handles, names, loc="upper left", bbox_to_anchor=(0.54, 0.83), ncol=2, frameon=False, fontsize=9.5)
    title = (
        f"Since {cur['top'].strftime('%B')} the equatorial Pacific's upper ocean has lost {cur['lost'][-1]:.0f} ZJ of its extra heat;\n"
        f"the surface took {cur['up'][-1]:.1f} ZJ of that and the ocean's currents carried the rest away"
    )
    fig.text(0.012, 0.98, title, fontsize=13, fontweight="semibold", va="top", linespacing=1.25)
    sub = "5°S–5°N, 160°E–80°W. Ocean: NOAA CPC's 0–300 m index, dashed: provisional, from the TAO moorings. Surface: JRA-3Q's net heat loss against normal."
    fig.text(0.012, 0.86, sub, fontsize=9.5, color=house.INK2)
    fig.savefig(out, dpi=150, pil_kwargs={"quality": 88, "method": 6})
    plt.close(fig)
    for r in rows:
        print(
            f"balance {r['label']}: peak {r['top']}, lost "
            + ", ".join(
                f"{x:.1f} mo {a:.1f} (surface {b:+.1f})" for x, a, b in list(zip(r["x"], r["lost"], r["up"]))[-1:]
            )
            + "".join(f"; {q} {v[0]:.1f}/{v[1]:+.1f}" for q, v in r.items() if q.startswith("at_"))
        )


BANDS = [(-60, -20), (-20, -5), (-5, 5), (5, 20), (20, 60)]  # °N, of the Pacific


def ocean_heat() -> tuple | None:
    """GODAS -> (months, the Pacific's 0-300 m heat anomaly (month, lat, lon) in GJ/m², its cells' area in m²)."""
    days, flux, rest = D.read("godas_monthly")
    if days.size < 12 * 30:
        return None
    months = pd.PeriodIndex(days.astype("datetime64[M]"), freq="M")
    before = next((e["onset"] for e in events() if e.get("current")), months[-1].year)
    t = flux[:, 0] / 100.0
    line = normals(months, t, before)
    heat = (t - np.stack([normal_of(p, line) for p in months])) * COLUMN / 1e9
    return months, heat.astype("float32"), region_weights(rest["wet"].astype("float64"))["pac"]


def band_change(ocean: tuple, a: pd.Period, b: pd.Period) -> np.ndarray:
    """What each of BANDS gained between two months, ZJ; a band's edge rows shared between its neighbours."""
    months, heat, area = ocean
    change = ((heat[months.get_loc(b)] - heat[months.get_loc(a)]) * area).sum(1) * 1e9 / ZJ
    share = [np.clip(np.minimum(D.LAT - s, n - D.LAT) + 0.5, 0, 1) for s, n in BANDS]
    return np.array([(change * w).sum() for w in share])


def where_figures(evs: list[dict], hc: pd.Series, out: Path, out_map: Path) -> None:
    """Where the equatorial Pacific's heat went after its peak: by latitude through this event, by band against past
    events at the same stage, and the map of the change."""
    ocean = ocean_heat()
    cur = next((e for e in evs if e.get("current")), None)
    if ocean is None or cur is None:
        print("where the heat went: no GODAS table or no current event")
        return
    months, heat, area = ocean
    box = area * region_weights(np.ones_like(area))["eq"].astype(bool)
    eq = pd.Series((heat * box).sum((1, 2)) / box.sum() * 1e9 / COLUMN, index=months)
    both = pd.concat([eq, hc], axis=1).dropna()
    print(f"GODAS table against CPC's index, its box: r {both.corr().iloc[0, 1]:.3f} over {len(both)} months")
    evs = heat_peaks(evs, hc)
    peaks = {e["label"]: e["top"] for e in evs}
    top, last = peaks[cur["label"]], months[-1]
    stage = (last - top).n
    if stage < 1:
        print("where the heat went: the heat content has not peaked")
        return

    fig = plt.figure(figsize=(12.4, 7.2))
    ax = fig.add_axes([0.065, 0.17, 0.4, 0.58])
    on = months >= pd.Period(f"{cur['onset']}-01", "M")
    rows = (heat[on] * area).sum(2) * 1e9 / ZJ  # ZJ in each 1° of latitude
    shown = np.abs(D.LAT) <= 40
    lim = float(np.percentile(np.abs(rows[:, shown]), 99))
    mesh = ax.pcolormesh(np.arange(on.sum()), D.LAT[shown], rows.T[shown], cmap="RdBu_r", vmin=-lim, vmax=lim)
    ax.axvline((top - months[on][0]).n, color=house.INK, lw=1.4, ls=(0, (4, 2)))
    for edge in (-20, -5, 5, 20):
        ax.axhline(edge, color=house.INK2, lw=0.7)
    ax.set_xticks(np.arange(on.sum()), [p.strftime("%b")[0] for p in months[on]])
    ax.set_yticks([-40, -20, -5, 5, 20, 40], ["40°S", "20°S", "5°S", "5°N", "20°N", "40°N"])
    ax.set_title(f"Pacific heat by latitude, {cur['onset']}; dashed: the peak", loc="left", fontsize=10.5)
    cax = fig.add_axes([0.115, 0.085, 0.3, 0.018])
    fig.colorbar(mesh, cax=cax, orientation="horizontal", extend="both").set_label("ZJ against normal, each degree")

    names = ["60–20°S", "20–5°S", "5°S–5°N", "5–20°N", "20–60°N"]
    past = {k: band_change(ocean, p, p + stage) for k, p in peaks.items() if p + stage in months}
    ax = fig.add_axes([0.56, 0.17, 0.425, 0.58])
    k = 0
    for e in evs:
        if e["label"] not in past or not (e.get("default") or e.get("current")):
            continue
        now = bool(e.get("current"))
        colour = house.WARM if now else event_colour(e, k)
        k += not now
        shift = 0.0 if now else (k - 2.5) * 0.16 + (0.08 if k > 2 else -0.08)
        ax.bar(np.arange(5) + shift, past[e["label"]], 0.15, color=colour, label=e["label"], zorder=3)
    ax.axhline(0, color=house.EDGE, lw=0.9)
    ax.grid(axis="y", color=house.GRID, lw=0.6)
    ax.set_xticks(range(5), names)
    ax.set_ylabel("ZJ gained since the peak")
    ax.set_title(
        f"Change in the {stage} month{'s' if stage > 1 else ''} after each event's peak", loc="left", fontsize=10.5
    )
    ax.legend(loc="best", fontsize=9, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    mine = past[cur["label"]]
    title = (
        f"{top.strftime('%B')} to {last.strftime('%B %Y')}: the Pacific's equatorial strip lost {-mine[2]:.0f} ZJ; "
        f"5–20°N changed by {mine[3]:+.0f}, 5–20°S by {mine[1]:+.0f},\nand the whole Pacific, 60°S–60°N, by {mine.sum():+.0f}"
    )
    fig.text(0.012, 0.98, title, fontsize=13, fontweight="semibold", va="top", linespacing=1.25)
    sub = "Heat in the top 300 m, coast to coast, against a normal that follows the trend since 1980. NCEP GODAS."
    fig.text(0.012, 0.865, sub, fontsize=9.5, color=house.INK2)
    fig.savefig(out, dpi=150, pil_kwargs={"quality": 88, "method": 6})
    plt.close(fig)
    for label, v in past.items():
        print(
            f"where {label}: peak {peaks[label]}, {stage} months on, "
            + ", ".join(f"{n} {x:+.1f}" for n, x in zip(names, v))
            + f", all {v.sum():+.1f}"
        )

    change = heat[-1] - heat[months.get_loc(top)]
    usual = np.stack(
        [
            heat[k + stage] - heat[k]
            for k in range(len(months) - stage)
            if months[k].month == top.month and months[k] < top
        ]
    )
    _, _, rest = D.read("godas_monthly")
    draw_map(
        change,
        outside(change, usual),
        rest["wet"].astype("float64"),
        f"Change in the upper ocean's heat, {top.strftime('%B')} to {last.strftime('%B %Y')}",
        "Coloured: only where it lies outside the 10th–90th percentile of the same months' change since 1980. Top 300 m, against normal. NCEP GODAS.",
        out_map,
        levels=[-4, -3, -2, -1.5, -1, -0.5, -0.25, 0.25, 0.5, 1, 1.5, 2, 3, 4],
        label="GJ/m² gained since the peak",
        area="basin",
    )


def daily_figure(d: dict, out: Path, last: int = 120) -> None:
    if not d["days"].size:
        return
    H = 10.7
    fig, axes = plt.subplots(3, 1, figsize=(12.4, H), sharex=True)
    fig.subplots_adjust(left=0.065, right=0.985, top=1 - 2.05 / H, bottom=0.52 / H, hspace=0.22)
    on = d["days"] > d["days"][-1] - pd.Timedelta(days=last)
    era, gdps = d["source"][on] == "jra3q", d["source"][on] == "gdps"
    t = d["days"][on]
    now = {}
    for ax, region in zip(axes, REGIONS):
        w = d["weights"][region]
        for key, colour in (("air", house.INK), ("net", house.WARM), ("atm", PART_COLOURS["airrad"])):
            s = pd.Series(mean_over(d["daily"][key][on], w), index=t)
            if key != "atm":  # its days swing too widely to print behind the others
                ax.plot(t, s, color=colour, lw=0.8, alpha=0.35, zorder=2)
            week = s.rolling(7, min_periods=7).mean()
            ax.plot(t[era], week[era], color=colour, lw=2.6, zorder=3, label=f"{MEASURES[key]}, 7-day mean")
            if gdps.any() and key != "atm":
                join = np.flatnonzero(gdps)[0] - 1
                span = slice(max(join, 0), None)
                ax.plot(t[span], week.iloc[span], color=colour, lw=2.6, ls=(0, (2.2, 1.6)), zorder=3)
            now[region, key] = float(week.iloc[-1])
        ax.axhline(0, color=house.EDGE, lw=0.9, zorder=1)
        ax.grid(color=house.GRID, lw=0.6)
        ax.set_ylabel("W/m² against normal")
        ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%-d %b"))
        ax.set_title(REGIONS[region][0], loc="left", fontsize=10.5)
        ax.spines[["top", "right"]].set_visible(False)
    handles, names = axes[0].get_legend_handles_labels()
    if gdps.any():
        handles.append(plt.Line2D([], [], color=house.INK2, lw=2.6, ls=(0, (2.2, 1.6))))
        names.append(f"GDPS days, from {t[gdps][0]:%-d %b}")
    fig.legend(
        handles, names, loc="upper left", bbox_to_anchor=(0.06, 1 - 0.95 / H), ncol=2, frameon=False, fontsize=9.5
    )
    title = f"Week to {t[-1]:%-d %B %Y}: the tropical Pacific gives the air {now['trop', 'air']:+.0f} W/m² against normal, the equatorial Pacific {now['eq', 'air']:+.0f}"
    fig.text(0.012, 1 - 0.26 / H, title, fontsize=13, fontweight="semibold")
    sub = (
        "Thin: each day. Solid: JRA-3Q. Anomalies against a normal that follows the trend since 1979, ocean cells only."
    )
    if gdps.any():
        sub += f" Dashed: the GDPS 00Z run's first 24 hours, less its mean difference from JRA-3Q over {d['overlap']} shared days."
    fig.text(0.012, 1 - 0.55 / H, sub, fontsize=9.5, color=house.INK2)
    fig.savefig(out, dpi=150, pil_kwargs={"quality": 88, "method": 6})
    plt.close(fig)


def outside(now: np.ndarray, past: np.ndarray) -> np.ndarray:
    """True where `now` lies outside the 10th-90th percentile of `past` (year, lat, lon)."""
    lo, hi = np.percentile(past, [10, 90], axis=0)
    return (now < lo) | (now > hi)


def draw_map(
    field, shown, ocean, title: str, sub: str, out: Path, levels=LEVELS, colours="RdBu_r", label=None, area="pac"
) -> None:
    from matplotlib.colors import BoundaryNorm

    fig, ax, H, pc = MS.open_map(extent=AREAS[area], central=200)
    cmap = plt.get_cmap(colours, len(levels) + 1)
    norm = BoundaryNorm(levels, cmap.N, extend="both")
    z = np.where(shown & (ocean > 0), field, np.nan)
    cf = ax.pcolormesh(
        D.LON, D.LAT, np.ma.masked_invalid(z), cmap=cmap, norm=norm, transform=pc, zorder=1, shading="nearest"
    )
    MS.features(ax, states=False)
    for _, rows, columns in REGIONS.values():
        if not rows or area == "glob":
            continue
        (s, n), (w, e) = rows, columns
        ax.plot([w, e, e, w, w], [s, s, n, n, s], color=house.INK, lw=1.0, transform=pc, zorder=5)
    MS.heading(fig, H, title, sub)
    MS.colorbar(fig, H, cf, label or "W/m² against normal, leaving the ocean").set_ticks(levels)
    MS.save(fig, out)


def since(d: dict, key: str, start: pd.Period) -> tuple:
    """The anomaly added up since the start of a month, GJ/m² -> (field, last day, the months and their days that went
    into it): the monthly means, then the days after them."""
    months, per_day = d["months"], 86400.0 / 1e9
    on = months >= start
    total = np.tensordot(months[on].days_in_month.to_numpy().astype("float64"), d["monthly"][key][on], 1) * per_day
    spans, end = [(p, p.days_in_month) for p in months[on]], months[-1].end_time.normalize()
    if d["days"].size:
        held = np.isfinite(d["daily"][key]).all((1, 2)) & (d["days"] > end)
        after = d["days"][held]
        if len(after) and (after[-1] - end).days == len(after):  # unbroken from the last monthly mean
            total = total + d["daily"][key][held].sum(0) * per_day
            end = after[-1]
            spans += [(p, int((after.to_period("M") == p).sum())) for p in after.to_period("M").unique()]
    return total, end, spans


def maps(d: dict, key: str, evs: list[dict]) -> None:
    months, m = d["months"], d["monthly"][key]
    past = months.year < months[-1].year
    name = MEASURES[key]
    tail = (
        "Coloured: only where it lies outside the 10th–90th percentile of the same months in 1979 to last year. JRA-3Q"
    )
    boxes = " Boxes: two of the charts' regions."
    held = np.isfinite(d["daily"][key]).all((1, 2)) if d["days"].size else np.zeros(0, bool)
    if held.sum() >= 30:
        t = d["days"][held][-30:]
        now = d["daily"][key][held][-30:].mean(0)
        shown = outside(now, m[past & (months.month == t[15].month)])
        src = " with GDPS for the newest days." if (d["source"][held][-30:] == "gdps").any() else "."
        for area in ("pac", "glob"):
            draw_map(
                now,
                shown,
                d["ocean"],
                f"{name}: {t[0]:%-d %B} to {t[-1]:%-d %B %Y}",
                tail + src + (boxes if area == "pac" else ""),
                ASSETS / f"heat_release_map_30d_{key}_{area}.webp",
                label=f"W/m² against normal, {GOES[key]}",
                area=area,
            )
    cur = next((e for e in evs if e.get("current")), None)
    start = pd.Period(f"{cur['onset']}-{START_MONTH:02d}", "M") if cur else None
    if cur is None or months[-1] < start:
        return
    now, end, spans = since(d, key, start)
    same = []
    for y in range(1979, months[-1].year):
        idx = [months.get_indexer([p + 12 * (y - cur["onset"])])[0] for p, _ in spans]
        if y != cur["onset"] and min(idx) >= 0 and past[idx].all():
            same.append(sum(m[k] * (n * 86400.0 / 1e9) for k, (_, n) in zip(idx, spans)))
    shown = outside(now, np.stack(same))
    for area in ("pac", "glob"):
        draw_map(
            now,
            shown,
            d["ocean"],
            f"{name}, added up from 1 {start.strftime('%B')} to {end:%-d %B %Y}",
            tail + "." + (boxes if area == "pac" else ""),
            ASSETS / f"heat_release_map_sum_{key}_{area}.webp",
            levels=SUM_LEVELS,
            label=f"GJ/m² against normal, {GOES[key]}",
            area=area,
        )


WORLD_LEVELS = [-60, -40, -20, -10, 0, 20, 40, 80, 120, 160, 200, 250, 300]


def world_map() -> None:
    """The last 30 GDPS days' heat to the air everywhere: blue where the surface gains heat from the air."""
    from matplotlib.colors import BoundaryNorm, ListedColormap

    days, flux, _ = D.read("gdps_daily")
    if days.size < 7:
        print("worldwide map: fewer than seven GDPS days")
        return
    t, last = pd.DatetimeIndex(days), min(30, days.size)
    field = leaving(flux[-last:])["air"].mean(0)
    below = sum(x < 0 for x in WORLD_LEVELS) + 1  # classes under zero, with the one beyond the ladder
    above = len(WORLD_LEVELS) + 1 - below
    colours = np.vstack(
        [plt.get_cmap("Blues_r")(np.linspace(0.15, 0.8, below)), plt.get_cmap("YlOrRd")(np.linspace(0.04, 1, above))]
    )
    cmap = ListedColormap(colours)
    fig, ax, H, pc = MS.open_map(extent=[0, 360, -90, 90], central=200)
    cf = ax.pcolormesh(
        D.LON,
        D.LAT,
        field,
        cmap=cmap,
        norm=BoundaryNorm(WORLD_LEVELS, cmap.N, extend="both"),
        transform=pc,
        zorder=1,
        shading="nearest",
    )
    MS.features(ax, states=False)
    sub = "Blue: the surface is gaining heat from the air. Land and ice included. The flux itself, not its departure from normal. GDPS 00Z runs, each one's first 24 hours."
    MS.heading(fig, H, f"{MEASURES['air']}, worldwide: {t[-last]:%-d %B} to {t[-1]:%-d %B %Y}", sub)
    MS.colorbar(fig, H, cf, "W/m² leaving the surface").set_ticks(WORLD_LEVELS)
    MS.save(fig, ASSETS / "heat_release_map_global_air.webp")


def model_only() -> int:
    """The GDPS days on their own: the fluxes themselves, by day and as 30-day maps."""
    days, flux, _ = D.read("gdps_daily")
    if days.size < 7:
        print("no JRA-3Q monthly table and fewer than seven GDPS days")
        return 1
    t, ocean, got = pd.DatetimeIndex(days), D.ocean(), leaving(flux)
    weights = region_weights(ocean)
    fig, axes = plt.subplots(2, 1, figsize=(12.4, 7.4), sharex=True)
    fig.subplots_adjust(left=0.065, right=0.985, top=0.78, bottom=0.07, hspace=0.22)
    now = {}
    for ax, region in zip(axes, REGIONS):
        for key, colour in (("air", house.INK), ("net", house.WARM)):
            s = pd.Series(mean_over(got[key], weights[region]), index=t).asfreq("D")
            ax.plot(s.index, s, color=colour, lw=0.8, alpha=0.35, zorder=2)
            week = s.rolling(7, min_periods=7).mean()
            ax.plot(week.index, week, color=colour, lw=2.6, zorder=3, label=f"{MEASURES[key]}, 7-day mean")
            now[region, key] = float(week.dropna().iloc[-1]) if week.notna().any() else np.nan
        ax.axhline(0, color=house.EDGE, lw=0.9, zorder=1)
        ax.grid(color=house.GRID, lw=0.6)
        ax.set_ylabel("W/m² leaving the ocean")
        ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%-d %b"))
        ax.set_title(REGIONS[region][0], loc="left", fontsize=10.5)
        ax.spines[["top", "right"]].set_visible(False)
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(
        handles, names, loc="upper left", bbox_to_anchor=(0.06, 0.885), ncol=len(names), frameon=False, fontsize=9.5
    )
    title = f"Week to {t[-1]:%-d %B %Y}: the tropical Pacific gives the air {now['trop', 'air']:.0f} W/m², the equatorial Pacific {now['eq', 'air']:.0f}"
    fig.text(0.012, 0.965, title, fontsize=13, fontweight="semibold")
    sub = "GDPS 00Z runs, each one's first 24 hours; ocean cells only. The fluxes themselves, not departures from normal. Thin: each day."
    fig.text(0.012, 0.925, sub, fontsize=9.5, color=house.INK2)
    ASSETS.mkdir(parents=True, exist_ok=True)
    fig.savefig(ASSETS / "heat_release_daily.webp", dpi=150, pil_kwargs={"quality": 88, "method": 6})
    plt.close(fig)
    last = min(30, days.size)
    span = f"{t[-last]:%-d %B} to {t[-1]:%-d %B %Y}"
    tail = "Coloured: the mean flux itself, not its departure from normal. Boxes: the two regions of the chart. GDPS 00Z runs, each one's first 24 hours."
    everywhere = np.ones_like(ocean, bool)
    draw_map(
        got["air"][-last:].mean(0),
        everywhere,
        ocean,
        f"{MEASURES['air']}: {span}",
        tail,
        ASSETS / "heat_release_map_30d_air.webp",
        levels=list(range(40, 261, 20)),
        colours="YlOrRd",
        label="W/m² leaving the ocean",
    )
    draw_map(
        got["net"][-last:].mean(0),
        everywhere,
        ocean,
        f"{MEASURES['net']}: {span}",
        tail + " Blue: the ocean is gaining heat.",
        ASSETS / "heat_release_map_30d_net.webp",
        levels=[-200, -150, -100, -75, -50, -25, 25, 50, 75, 100, 150, 200],
        label="W/m² leaving the ocean",
    )
    print(f"GDPS only: {days.size} days to {t[-1]:%Y-%m-%d}")
    return 0


def main() -> int:
    world_map()
    d = load()
    if d is None:
        return model_only()
    evs = events()
    for key in MEASURES:
        event_figure(d, key, evs, ASSETS / f"heat_release_event_{key}.webp")
        maps(d, key, evs)
    against = "Each bar: one month's anomaly against a normal that follows the trend since 1979, ocean cells only."
    parts_figure(
        d,
        evs,
        ASSETS / "heat_release_parts.webp",
        "net",
        PART_NAMES,
        "What the ocean's extra heat loss is made of",
        f"{against} A bar below zero keeps heat in the ocean.",
    )
    parts_figure(
        d,
        evs,
        ASSETS / "heat_release_parts_atm.webp",
        "atm",
        ATM_NAMES,
        "What the atmosphere's extra energy is made of",
        f"{against} Radiated away: longwave lost by the air, up and down, less the sunlight it absorbs.",
    )
    daily_figure(d, ASSETS / "heat_release_daily.webp")
    try:
        hc = WD.cpc_heat_content()
        where_figures(evs, hc, ASSETS / "heat_release_where.webp", ASSETS / "heat_release_where_map.webp")
        balance_figure(d, evs, hc, ASSETS / "heat_release_balance.webp")
    except (OSError, RuntimeError) as e:  # CPC's table not reachable
        print(f"::warning::heat balance not drawn ({e}); the previous figures stay")
    last = f"{d['days'][-1]:%Y-%m-%d}" if d["days"].size else "none"
    print(
        f"months to {d['months'][-1]}, days to {last} ({int((d['source'] == 'gdps').sum())} from GDPS, {d['overlap']} shared days)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
