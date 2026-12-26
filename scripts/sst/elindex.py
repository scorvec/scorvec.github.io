#!/usr/bin/env python3
"""The ENSO Longitude Index of this El Niño against past strong ones.

index     Williams & Patricola (2018): the mean longitude of the equatorial Pacific (5°S-5°N, 118°E-78°W) where the sea
          surface is at least as warm as the 5°S-5°N mean of all oceans, about the temperature deep convection needs.
          It says how far east the convection can sit, in one number that no fixed box or base period enters
daily     NOAA OISST v2.1 on 2° cells (oisst_daily.reduce_year), 15-day means, from 1982. The finished years are in
          reference/elindex_daily.json; this year and the last are read from the yearly files oisst9120 keeps
monthly   NOAA ERSSTv6 (build_nino_history.ersst_grid), from 1950. Its index runs a few degrees apart from OISST's in some
          events, so each view compares one record with itself
events    onset years whose ONI peaked at 1.5 °C or more, January of that year to December of the next; the band is
          the middle 80 % of all finished years by calendar month
closest   the event with the smallest rms difference from June of the onset year to now

outputs   assets/sst/elindex_daily.webp, assets/sst/elindex_monthly.webp

  python scripts/sst/elindex.py
  python scripts/sst/elindex.py --reference DIR     # rebuild the finished years from the oisst-daily-v1 tables in DIR
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "lib"), str(HERE.parent / "monthly")]
import house
import palette

house.apply()

ROOT = Path(os.environ["SST_SITE_ROOT"]).resolve() if os.environ.get("SST_SITE_ROOT") else HERE.parents[1]
ASSETS = ROOT / "assets" / "sst"
REF = HERE / "reference" / "elindex_daily.json"
PACIFIC = (118, 282)
STRONG = (1957, 1965, 1972, 1982, 1987, 1991, 1997, 2009, 2015, 2023)
NAMED = (1972, 1982, 1997, 2015, 2023)
SMOOTH = 15  # days
MONTHS = "JFMAMJJASOND"


def index(sst: np.ndarray, lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    """(time,) index in degrees east from sst (time, lat, lon), NaN over land."""
    j = np.abs(lat) <= 5
    x, w = sst[:, j].astype(float), np.cos(np.deg2rad(lat[j]))[None, :, None]
    w = w * np.isfinite(x)
    x = np.where(np.isfinite(x), x, 0.0)
    warm = w * (x >= ((x * w).sum((1, 2)) / w.sum((1, 2)))[:, None, None])
    warm = warm * ((lon >= PACIFIC[0]) & (lon <= PACIFIC[1]))
    return (warm * lon).sum((1, 2)) / warm.sum((1, 2))


def reference(tables: Path) -> None:
    """reference/elindex_daily.json from the finished years' oisst2_<YYYY>.npz in `tables`."""
    import oisst_daily as OD

    paths = [p for p in sorted(tables.glob("oisst2_*.npz")) if OD.complete(p, int(p.stem[-4:]))]
    dates, sst = OD.load(paths)
    out = {"start": str(dates[0]), "end": str(dates[-1]), "index": np.round(index(sst, OD.LAT, OD.LON), 2).tolist()}
    n = (dt.date.fromisoformat(out["end"]) - dt.date.fromisoformat(out["start"])).days + 1
    if n != len(dates):
        raise SystemExit(f"{len(dates)} days between {dates[0]} and {dates[-1]}, not {n}")
    REF.write_text(json.dumps(out, separators=(",", ":")) + "\n")


def daily() -> pd.Series:
    """The daily index, 15-day centred means (shorter at the newest end, at least 8 days)."""
    import oisst9120
    import oisst_daily as OD

    r = json.loads(REF.read_text())
    s = pd.Series(r["index"], index=pd.date_range(r["start"], r["end"]))
    for y in range(s.index[-1].year + 1, dt.datetime.now(dt.UTC).year + 1):
        dates, sst = OD.reduce_year(oisst9120.ensure_mean(y))
        s = pd.concat([s, pd.Series(index(sst, OD.LAT, OD.LON), index=pd.DatetimeIndex(dates))])
    s = s.asfreq("D")
    return s.rolling(SMOOTH, center=True, min_periods=SMOOTH // 2 + 1).mean()


def monthly() -> pd.Series:
    from build_nino_history import ersst_grid

    ds = ersst_grid().sel(time=slice("1950", None))
    v = index(ds["sst"].values, ds["lat"].values, ds["lon"].values)
    return pd.Series(v, index=pd.DatetimeIndex(ds["time"].values).to_period("M").to_timestamp())


def event(s: pd.Series, y0: int) -> pd.Series:
    """The index from January of the onset year to December of the next, on months since that January."""
    e = s.loc[f"{y0}-01-01" : f"{y0 + 1}-12-31"].dropna()
    t = e.index
    mid = 0.5 if len(e) <= 24 else 0.0  # a monthly mean stands at mid-month
    return pd.Series(e.to_numpy(), index=(t.year - y0) * 12 + t.month - 1 + (t.day - 1) / t.days_in_month + mid)


def closest(cur: pd.Series, past: dict[int, pd.Series]) -> int:
    """The past event nearest to the current one from June of the onset year to now."""
    x = cur.loc[5:]
    rms = {y: float(np.sqrt(np.mean((np.interp(x.index, e.index, e.to_numpy()) - x) ** 2))) for y, e in past.items()}
    return min(rms, key=rms.get)


def degrees(v: float) -> str:
    return f"{v:.0f}°E" if round(v) < 180 else "180°" if round(v) == 180 else f"{360 - v:.0f}°W"


def figure(s: pd.Series, record: str, out: Path) -> None:
    s = s.dropna()
    last = s.index[-1]
    onset = last.year if last.month >= 4 else last.year - 1
    past = {y: event(s, y) for y in STRONG if s.index[0].year <= y < onset}
    cur = event(s, onset)
    fig, ax = plt.subplots(figsize=(11.2, 6.6))
    fig.subplots_adjust(left=0.075, right=0.97, top=0.83, bottom=0.17)

    full = s.loc[: f"{onset - 1}-12-31"]
    q = full.groupby(full.index.month).quantile([0.1, 0.9]).unstack()
    x = np.arange(24) + 0.5
    ax.fill_between(
        x, np.tile(q[0.1], 2), np.tile(q[0.9], 2), color=house.EDGE, alpha=0.35, lw=0, label="80 % of all years"
    )
    for y, e in past.items():
        if y not in NAMED:
            ax.plot(e.index, e, color=house.MUTED, lw=1.0, alpha=0.75, zorder=2)
    others = [y for y in past if y not in NAMED]
    ax.plot([], [], color=house.MUTED, lw=1.0, label=", ".join(str(y) for y in others))
    for y in NAMED:
        if y in past:
            ax.plot(
                past[y].index,
                past[y],
                color=palette.EVENT.get(y, house.COOL),
                lw=2.2,
                zorder=3,
                label=f"{y}–{(y + 1) % 100:02d}",
            )
    ax.plot(cur.index, cur, color=palette.EVENT_NOW, lw=3.4, zorder=5, label=f"{onset}–{(onset + 1) % 100:02d}")
    ax.plot(cur.index[-1], cur.iloc[-1], "o", ms=7, color=palette.EVENT_NOW, zorder=6)
    rising = cur.iloc[-1] >= np.interp(cur.index[-1] - 1, cur.index, cur)  # the label keeps clear of the line
    ax.annotate(degrees(cur.iloc[-1]), (cur.index[-1], cur.iloc[-1]), xytext=(-9, 7) if rising else (10, 0),
                textcoords="offset points", ha="right" if rising else "left", va="bottom" if rising else "center",
                fontsize=12, fontweight="semibold", color=palette.EVENT_NOW, zorder=7)  # fmt: skip

    ax.set_xlim(0, 24)
    ax.set_xticks(np.arange(25), minor=True)
    ax.set_xticks(x, list(MONTHS * 2))
    ax.tick_params(axis="x", which="major", length=0)
    ax.axvline(12, color=house.EDGE, lw=1.0, zorder=1)
    for x0, t in ((6, "Year El Niño forms"), (18, "Year after")):
        ax.annotate(t, (x0, 0), xycoords=("data", "axes fraction"), xytext=(0, -24), textcoords="offset points",
                    ha="center", va="top", fontsize=10.5, color=house.INK2)  # fmt: skip
    ax.yaxis.set_major_locator(plt.MultipleLocator(10))
    ax.yaxis.set_major_formatter(lambda v, _: degrees(v))
    ax.set_ylabel("Longitude of the warm water")
    ax.grid(axis="y", color=house.GRID, lw=0.6)
    ax.legend(loc="upper left", ncol=2, frameon=False, fontsize=10)

    when = f"{last:%-d %B %Y}" if "OISST" in record else f"{last:%B %Y}"
    near = closest(cur, past)
    fig.text(0.012, 0.945, "How far east the warm water sits", fontsize=16, fontweight="semibold", family=house.SERIF)
    fig.text(0.012, 0.885, f"ENSO Longitude Index to {when}: {degrees(cur.iloc[-1])}. Closest past event since June: "
             f"{near}–{(near + 1) % 100:02d}", fontsize=11, color=house.INK2)  # fmt: skip
    house.source(fig, record)
    house.clear(fig, 130)
    fig.savefig(out, dpi=130, pil_kwargs={"quality": 88, "method": 6})
    plt.close(fig)
    print(f"{out.name}: to {when}, {degrees(cur.iloc[-1])}, closest {near}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reference", type=Path, metavar="DIR")
    a = ap.parse_args()
    if a.reference:
        reference(a.reference)
        return 0
    figure(daily(), f"NOAA OISST v2.1, {SMOOTH}-day means, since 1982", ASSETS / "elindex_daily.webp")
    figure(monthly(), "NOAA ERSSTv6, monthly means, since 1950", ASSETS / "elindex_monthly.webp")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
