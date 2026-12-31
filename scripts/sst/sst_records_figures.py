"""The figures of enso.html#records from the store sst_records.py keeps (its docstring has the records and the method)."""

from __future__ import annotations

import json
from pathlib import Path

import cartopy.crs as ccrs
import house
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import palette
import pandas as pd
from sst_blend import blend
from sst_sources import gap_on
from sst_records import BOX, LAT, LON, Days, load

NAMES = {
    "oisst": "OISST",
    "mur": "MUR",
    "cmc": "CMC",
    "giops": "GIOPS",
    "amsr2": "AMSR2",
    "hadsst4": "HadSST4",
    "hadisst": "HadISST",
    "cobe2": "COBE-SST2",
    "ersst5": "ERSSTv5",
    "ersst6": "ERSSTv6",
    "buoys": "Buoys",
    "blend": "Blend",
}
WHAT = {
    "oisst": "NOAA: satellites, buoys, ships, floats",
    "mur": "NASA: satellites and buoys",
    "cmc": "Canada: satellites, buoys, ships",
    "giops": "Canada: ocean model fitted to observations",
    "amsr2": "Microwave satellite alone",
    "hadsst4": "UK: ships and buoys, gaps left empty",
    "hadisst": "UK: satellites, ships, buoys, gaps filled in",
    "cobe2": "Japan: gaps filled in",
    "ersst5": "NOAA: buoys, ships, floats",
    "ersst6": "NOAA: the official indices' record",
    "buoys": "TAO/TRITON, the box's moorings",
    "blend": "This site's: the records weighed by their fit to the moorings",
}
COLOUR = palette.SST
WIDTH = {"oisst": 2.6, "blend": 3.4}  # the lines drawn heavier on the daily chart, and over the others
CREDIT = "Data: NOAA (OISST, ERSST), JMA, UK Met Office, NASA JPL, Canadian Meteorological Centre, ECCC, Remote Sensing Systems, NOAA PMEL"
MINUS = "\u2212"


def signed(x: float, n: int = 2) -> str:
    return "–" if not np.isfinite(x) else f"{x:+.{n}f}".replace("-", MINUS)


def normal(own: np.ndarray, oi: np.ndarray, years: np.ndarray, least: int = 8) -> np.ndarray:
    """A record's normal for one calendar month: its mean over its years within 1991-2020, less OISST's over the same years
    plus OISST's over all thirty. `own` and `oi` are (year, ...), aligned on `years`, NaN where missing."""
    base = (years >= 1991) & (years <= 2020)
    own, oi = own[base], oi[base]
    ok = np.isfinite(own) & np.isfinite(oi)
    n = ok.sum(0)
    with np.errstate(invalid="ignore", divide="ignore"):
        gap = np.where(ok, own - oi, 0).sum(0) / n
    return np.where(n >= least, gap + np.nanmean(oi, axis=0), np.nan)


def by_year(rec: dict, key: str, month: int, years: np.ndarray) -> np.ndarray:
    """(year, ...) of one calendar month, NaN for the years without it."""
    at = {m: k for k, m in enumerate(rec["months"])}
    empty = np.full(rec[key].shape[1:], np.nan)
    return np.stack([rec[key][at[m]] if (m := f"{y}-{month:02d}") in at else empty for y in years])


def coarse(x: np.ndarray, lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    """Maps on the 1° cells averaged over the cells of a coarser grid."""
    if lat.size == LAT.size and lon.size == LON.size:
        return x
    h = (lat[1] - lat[0]) / 2
    rows = np.stack([np.nanmean(x[:, np.abs(LAT - a) < h] , axis=1) if (np.abs(LAT - a) < h).any() else np.full((x.shape[0], LON.size), np.nan) for a in lat], 1)  # fmt: skip
    cols = [np.abs(LON - b) < h for b in lon]
    return np.stack(
        [np.nanmean(rows[..., c], axis=-1) if c.any() else np.full(rows.shape[:2], np.nan) for c in cols], -1
    )


def anomaly(recs: dict, name: str, key: str, month: str) -> tuple:
    """(anomaly, less OISST's, the same difference in each earlier year) of a month: maps for key `sst`, box means for `n34`."""
    y, m = int(month[:4]), int(month[5:])
    years = np.arange(1982, y + 1)
    rec, oi = recs[name], by_year(recs["oisst"], key, m, years)
    if key == "sst":
        oi = coarse(oi, rec["lat"], rec["lon"])
    own = by_year(rec, key, m, years)
    ref = np.nanmean(oi[(years >= 1991) & (years <= 2020)], axis=0)
    a = own - (ref if name == "giops" else normal(own, oi, years))
    return a[-1], a[-1] - (oi - ref)[-1], (a - (oi - ref))[:-1]


def daily_blend(recs: dict, daily: dict, usual: pd.Series) -> pd.Series:
    """The blend day by day: the weighted mean of the daily records' departures from their own normals (OISST's for the
    day and the record's mean difference from it for the time of year), on OISST's normal."""
    years = np.arange(1982, usual.index[-1].year + 1)
    away = {}
    for k in ("oisst", "mur", "cmc"):
        if k not in daily:
            continue
        gap = np.zeros(12)
        for m in range(12):
            oi = by_year(recs["oisst"], "n34", m + 1, years)
            gap[m] = normal(by_year(recs[k], "n34", m + 1, years), oi, years) - np.nanmean(
                oi[(years >= 1991) & (years <= 2020)]
            )
        s = daily[k].reindex(usual.index)
        away[k] = s - usual - [gap_on(d.date(), gap) for d in usual.index]
    return usual + [blend(row) for row in pd.DataFrame(away, index=usual.index).to_dict("records")]


def buoys(ref: Path, oi: dict) -> pd.Series:
    """Monthly buoys less OISST at their positions, averaged over the box's moorings (five or more)."""
    if not (ref / "buoys.csv").exists():
        return pd.Series(dtype=float)
    t = pd.read_csv(ref / "buoys.csv").rename(columns={"month": "m"})
    at = {m: k for k, m in enumerate(oi["months"])}
    t = t[t["m"].isin(at)]
    near = []
    for r in t.itertuples():
        w = np.maximum(0, 1 - np.abs(LAT - r.latitude))[:, None] * np.maximum(0, 1 - np.abs(LON - r.longitude))[None]
        x = oi["sst"][at[r.m]]
        w = np.where(np.isfinite(x), w, 0)
        near.append(float(np.nansum(x * w) / w.sum()) if w.sum() > 0.5 else np.nan)
    t["gap"] = t["sst"] - near
    g = t.groupby("m")["gap"].agg(["mean", "size"])
    return g.loc[g["size"] >= 5, "mean"]


def end_labels(ax, ends: list, gap: float) -> None:
    """Names at the lines' right ends, moved apart where they would touch: [(y, text, colour)]."""
    ends = sorted(ends)
    y = [e[0] for e in ends]
    for _ in range(200):
        for k in range(1, len(y)):
            if (d := gap - (y[k] - y[k - 1])) > 0:
                y[k] += d / 2
                y[k - 1] -= d / 2
    down = max(0.0, y[-1] + gap / 2 - ax.get_ylim()[1])  # inside the panel
    y = [v - down for v in y]
    for (y0, text, c), yy in zip(ends, y, strict=True):
        ax.annotate(
            text,
            (1, y0),
            (1.03, yy),
            xycoords=ax.get_yaxis_transform(),
            textcoords=ax.get_yaxis_transform(),
            va="center",
            color=c,
            fontsize=11,
            weight="semibold",
            arrowprops=dict(arrowstyle="-", color=c, lw=0.8, shrinkA=0, shrinkB=0, relpos=(0, 0.5)),
            annotation_clip=False,
        )


def save(fig, out: Path, name: str) -> None:
    fig.savefig(out / f"sst_records_{name}.webp", dpi=130, pil_kwargs={"quality": 88, "method": 6})
    plt.close(fig)


def fig_daily(recs: dict, daily: dict, usual: pd.Series, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(11, 5.8))
    fig.subplots_adjust(left=0.07, right=0.83, top=0.86, bottom=0.12)
    last = max(s.index[-1] for s in daily.values())
    first = last - pd.Timedelta(days=200)
    ax.plot(usual[first:], color=palette.ROLE["normal"], ls="--", lw=1.6)
    ends = [(usual.iloc[-1], "Normal", palette.ROLE["normal"])]
    for k, s in daily.items():
        ax.plot(s[first:], color=COLOUR[k], lw=WIDTH.get(k, 1.8), zorder=2 + WIDTH.get(k, 1.8))
        ends.append((s.iloc[-1], NAMES[k], COLOUR[k]))
    e = recs["ersst6"]
    months = [
        (m, v) for m, v in zip(e["months"], e["n34"], strict=True) if pd.Timestamp(m) + pd.offsets.MonthEnd() > first
    ]
    for m, v in months:
        a = max(pd.Timestamp(m), first)
        ax.plot(
            [a, pd.Timestamp(m) + pd.offsets.MonthEnd()], [v, v], color=COLOUR["ersst6"], lw=5, solid_capstyle="butt"
        )
    ends.append((months[-1][1], f"ERSSTv6 ({pd.Timestamp(months[-1][0]):%b})", COLOUR["ersst6"]))
    ax.set(xlim=(first, last), ylabel="Sea-surface temperature (°C)")
    ax.xaxis.set_major_locator(mdates.MonthLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    lo, hi = ax.get_ylim()
    end_labels(ax, ends, (hi - lo) * 0.055)
    fig.suptitle("Niño-3.4 day by day in every daily record", y=0.965, fontsize=13)
    house.source(fig, "AMSR2: 3-day means. Normal: OISST, 1991–2020. " + CREDIT)
    save(fig, out, "daily")


def fig_monthly(table: pd.DataFrame, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(11, 5.8))
    fig.subplots_adjust(left=0.07, right=0.83, top=0.86, bottom=0.12)
    ax.axhline(0, color=palette.ROLE["zero"], lw=1)
    x = pd.to_datetime(table.index)
    ends = []
    for k in table:
        s = pd.Series(table[k].values, x).dropna()
        if s.empty:
            continue
        if k == "buoys":
            ax.plot(s, "o", ms=6, mfc="none", mew=1.6, color=COLOUR[k], zorder=6)
        elif k == "blend":
            ax.plot(s, "-", color=COLOUR[k], lw=3.4, zorder=5)
        else:
            ax.plot(s, "-o", ms=3.5, color=COLOUR[k], lw=2.6 if k in ("oisst", "ersst6") else 1.7)
        behind = "" if s.index[-1] == x[-1] else f" ({s.index[-1]:%b})"
        ends.append((s.iloc[-1], NAMES[k] + behind, COLOUR[k]))
    ax.set(ylabel="Niño-3.4 anomaly (°C)", xlim=(x[0], x[-1]))
    ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=(1, 4, 7, 10)))
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(ax.xaxis.get_major_locator()))
    lo, hi = ax.get_ylim()
    end_labels(ax, ends, (hi - lo) * 0.05)
    fig.suptitle("Niño-3.4 month by month in every record with a normal", y=0.965, fontsize=13)
    house.source(fig, "Against 1991–2020. " + CREDIT)
    save(fig, out, "monthly")


def fig_maps(recs: dict, month: str, out: Path, less: bool) -> None:
    pc = ccrs.PlateCarree()
    held = [k for k in NAMES if k in recs and not (less and k == "oisst")]
    order = [k for k in held if month in recs[k]["months"]]
    rows = -(-len(order) // 3)
    high = 1.5 + 1.7 * rows
    fig = plt.figure(figsize=(13, high))
    gs = fig.add_gridspec(
        rows, 3, left=0.03, right=0.985, top=1 - 0.79 / high, bottom=0.86 / high, hspace=0.12, wspace=0.05
    )
    step = np.arange(-1.6, 1.61, 0.2) if less else np.arange(-5, 5.1, 0.5)
    cmap = plt.get_cmap("PuOr_r" if less else "RdBu_r", len(step) + 1)
    norm = plt.matplotlib.colors.BoundaryNorm(step, cmap.N, extend="both")
    for n, k in enumerate(order):
        ax = fig.add_subplot(gs[n], projection=ccrs.PlateCarree(central_longitude=200))
        ax.set_extent([140, 287, -20, 20], pc)
        rec = recs[k]
        a, d, _ = anomaly(recs, k, "sst", month)
        h = (rec["lat"][1] - rec["lat"][0]) / 2
        x = np.append(rec["lon"] - h, rec["lon"][-1] + h)
        y = np.append(rec["lat"] - h, rec["lat"][-1] + h)
        mesh = ax.pcolormesh(x, y, d if less else a, cmap=cmap, norm=norm, transform=pc, rasterized=True)
        house.coasts(ax)
        b = BOX
        ax.plot([b[2], b[3], b[3], b[2], b[2]], [b[0], b[0], b[1], b[1], b[0]], color=house.INK, lw=1.1, transform=pc)
        ax.set_title(NAMES[k] + ("*" if k == "giops" else ""), fontsize=11.5, loc="left", weight="semibold")
    cax = fig.add_axes([0.3, 0.495 / high, 0.4, 0.119 / high])
    bar = fig.colorbar(mesh, cax=cax, orientation="horizontal", ticks=step[::4] if less else np.arange(-5, 6))
    bar.set_label("Record minus OISST (°C)" if less else "Anomaly (°C)", fontsize=11)
    what = "each record less OISST" if less else "sea-surface temperature anomaly in every record"
    fig.suptitle(f"{pd.Timestamp(month):%B %Y}: {what}", y=1 - 0.23 / high, fontsize=13)
    late = ", ".join(NAMES[k] for k in held if k not in order)
    late = f"{pd.Timestamp(month):%B} not in yet: {late}. " if late else ""
    house.source(fig, f"Box: Niño-3.4. {late}*Against OISST's normal: GIOPS has no past years here. " + CREDIT)
    save(fig, out, "diff" if less else "maps")


def fig_table(rows: list, month: str, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(11, 0.46 * (len(rows) + 1) + 1.25))
    h = fig.get_figheight()
    fig.subplots_adjust(left=0.02, right=0.985, top=1 - 0.7 / h, bottom=0.5 / h)
    ax.set(xlim=(0, 1), ylim=(len(rows) + 0.5, -0.5))
    ax.axis("off")
    x = (0, 0.135, 0.57, 0.70, 0.84, 1)
    head = ("Record", "What it is", "°C", "Anomaly", "Less OISST", "Usual range")
    for n, r in enumerate([(None, *head), *rows]):
        if n:
            ax.axhline(n - 0.5, color=house.RULE, lw=0.8)
        for k, (a, t) in enumerate(zip(x, r[1:], strict=True)):
            ax.text(
                a,
                n,
                t,
                fontsize=9.5 if k == 1 or not n else 10.5,
                weight="semibold" if not n or k in (0, 3, 4) else "normal",
                color=house.MUTED if not n else COLOUR[r[0]] if k == 0 else house.INK,
                ha="left" if k < 2 else "right",
                va="center",
            )
    fig.suptitle(f"Niño-3.4 in {pd.Timestamp(month):%B %Y}", y=1 - 0.15 / h, va="top", fontsize=13)
    note = "Anomaly: against 1991–2020. Usual range: the middle 90 % of the same month's difference in earlier years."
    house.source(fig, note)
    save(fig, out, "table")


def draw(ref: Path, out: Path) -> None:
    house.apply()
    recs = {k: r for k in NAMES if (r := load(ref / f"{k}.npz"))}
    for r in recs.values():
        r["months"] = r["months"].tolist()
    month = max(set(recs["oisst"]["months"]) & set(recs["ersst6"]["months"]))
    months = [m for m in recs["oisst"]["months"] if "2025-01" <= m <= month]
    past = [k for k in recs if k != "giops"]
    table = pd.DataFrame({k: {m: float(anomaly(recs, k, "n34", m)[0]) for m in months} for k in past})
    moored = buoys(ref, recs["oisst"])
    table["blend"] = [blend(row) for row in table.to_dict("records")]
    table["buoys"] = table["oisst"] + moored.reindex(months)
    fig_monthly(table, out)

    site = json.loads((out / "data" / "enso_daily.json").read_text())["daily"]
    when = pd.to_datetime(site["dates"])
    oi = pd.Series(site["nino34_abs"], when, dtype=float)
    daily = {"oisst": oi.dropna()}
    for k in ("mur", "cmc", "giops", "amsr2"):
        s = pd.Series(Days(ref / f"{k}_days.npz").n34, dtype=float)
        if len(s):
            daily[k] = pd.Series(s.values, pd.to_datetime(s.index)).asfreq("D")
            daily[k] = daily[k][: daily[k].last_valid_index()]
    usual = (oi - pd.Series(site["nino34"], when, dtype=float)).dropna().rolling(7, center=True, min_periods=1).mean()
    near = usual[usual.index[-1] - pd.Timedelta(days=220) :]
    daily["blend"] = daily_blend(recs, daily, near).dropna()
    fig_daily(recs, daily, usual, out)
    for less in (False, True):
        fig_maps(recs, month, out, less)

    rows = []
    for k in NAMES:
        if k == "buoys" and month in moored:
            here = recs["oisst"]["n34"][recs["oisst"]["months"].index(month)] + moored[month]
            a, gap, usually = table["buoys"][month], moored[month], np.array([])
        elif k == "blend":
            here, a, usually = np.nan, table["blend"][month], np.array([])
            gap = a - table["oisst"][month]
        elif k in recs and month in recs[k]["months"]:
            here = np.nan if k == "hadsst4" else recs[k]["n34"][recs[k]["months"].index(month)]
            a, gap, usually = anomaly(recs, k, "n34", month)
            usually = usually[np.isfinite(usually)]
            if k == "giops":  # no normal of its own: the difference in temperature
                a = np.nan
        else:
            continue
        spread = np.percentile(usually, [5, 95]) if usually.size >= 8 and k != "oisst" else None
        rows.append(
            (
                k,
                NAMES[k],
                WHAT[k],
                f"{here:.2f}" if np.isfinite(here) else "–",
                signed(float(a)),
                "–" if k == "oisst" else signed(float(gap)),
                f"{signed(spread[0])} to {signed(spread[1])}" if spread is not None else "",
            )
        )
    fig_table(rows, month, out)
    print(json.dumps({r[0]: r[3:] for r in rows}, indent=1, ensure_ascii=False))
