#!/usr/bin/env python3
"""The ENSO Longitude Index of this El Niño against past strong ones.

index     Williams & Patricola (2018): the mean longitude of the equatorial Pacific (5°S-5°N, 118°E-78°W) where the sea
          surface is at least as warm as the 5°S-5°N mean of all oceans, about the temperature deep convection needs.
          It says how far east the convection can sit, in one number that no fixed box or base period enters
daily     NOAA OISST v2.1 on 2° cells (oisst_daily.reduce_year), the index of 15-day mean SST, from 1982. The finished years are in
          reference/elindex_daily.json; this year and the last are read from the yearly files oisst9120 keeps
monthly   NOAA ERSSTv6 (build_nino_history.ersst_grid), from 1950. Its index runs a few degrees apart from OISST's in some
          events, so each view compares one record with itself
events    onset years whose ONI peaked at 1.5 °C or more, January of that year to December of the next; the band is
          the middle 80 % of all finished years by calendar month
share     how much of that Pacific belt counts as warm. The index is a mean longitude, so it also moves east when the
          warm water in the west and centre is lost, as in April 1998; the share tells the two apart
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
from matplotlib.patheffects import withStroke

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


def index(sst: np.ndarray, lat: np.ndarray, lon: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """From sst (time, lat, lon), NaN over land: the index (time,) in degrees east, and the share (time,) in % of the
    equatorial Pacific's surface that counts as warm."""
    j = np.abs(lat) <= 5
    x, w = sst[:, j].astype(float), np.cos(np.deg2rad(lat[j]))[None, :, None]
    w = w * np.isfinite(x)
    x = np.where(np.isfinite(x), x, 0.0)
    pacific = w * ((lon >= PACIFIC[0]) & (lon <= PACIFIC[1]))
    warm = pacific * (x >= ((x * w).sum((1, 2)) / w.sum((1, 2)))[:, None, None])
    area = warm.sum((1, 2))
    return (warm * lon).sum((1, 2)) / area, 100 * area / pacific.sum((1, 2))


def frame(sst: np.ndarray, lat: np.ndarray, lon: np.ndarray, time: pd.DatetimeIndex) -> pd.DataFrame:
    return pd.DataFrame(dict(zip(("index", "share"), index(sst, lat, lon), strict=True)), index=time)


def belt(tables: tuple[np.ndarray, np.ndarray]) -> pd.DataFrame:
    """The 5°S-5°N cells of oisst_daily's (dates, sst), one row per day."""
    import oisst_daily as OD

    dates, sst = tables
    x = sst[:, np.abs(OD.LAT) <= 5]
    return pd.DataFrame(x.reshape(len(x), -1), index=pd.DatetimeIndex(dates))


def smoothed(b: pd.DataFrame) -> pd.DataFrame:
    """Index and share of the 15-day centred mean SST: the mean is taken before the threshold, as the published index
    does with monthly means. The newest days have shorter windows, at least 8 days."""
    import oisst_daily as OD

    lat = OD.LAT[np.abs(OD.LAT) <= 5]
    m = b.asfreq("D").rolling(SMOOTH, center=True, min_periods=SMOOTH // 2 + 1).mean()
    m = m[m.notna().any(axis=1)]
    return frame(m.to_numpy().reshape(len(m), len(lat), -1), lat, OD.LON, m.index)


def reference(tables: Path) -> None:
    """reference/elindex_daily.json from the finished years' oisst2_<YYYY>.npz in `tables`: every day whose window is
    whole, and the last days' SST for the windows that reach into the next year."""
    import oisst_daily as OD

    paths = [p for p in sorted(tables.glob("oisst2_*.npz")) if OD.complete(p, int(p.stem[-4:]))]
    b = belt(OD.load(paths))
    n = (b.index[-1] - b.index[0]).days + 1
    if n != len(b):
        raise SystemExit(f"{len(b)} days between {b.index[0]:%F} and {b.index[-1]:%F}, not {n}")
    s = smoothed(b).iloc[: -(SMOOTH // 2)].round(1)
    tail = b.iloc[-(SMOOTH - 1) :].round(2)
    out = {"start": f"{s.index[0]:%F}", "index": s["index"].tolist(), "share": s["share"].tolist()}
    out |= {
        "tail_start": f"{tail.index[0]:%F}",
        "tail": [[None if v != v else v for v in r] for r in tail.values.tolist()],
    }
    REF.write_text(json.dumps(out, separators=(",", ":")) + "\n")


def daily() -> pd.DataFrame:
    """Index and share by day, from 15-day means of SST."""
    import oisst9120
    import oisst_daily as OD

    r = json.loads(REF.read_text())
    done = pd.DataFrame({k: r[k] for k in ("index", "share")})
    done.index = pd.date_range(r["start"], periods=len(done))
    tail = pd.DataFrame(r["tail"], index=pd.date_range(r["tail_start"], periods=len(r["tail"])), dtype=float)
    years = range(tail.index[-1].year + 1, dt.datetime.now(dt.UTC).year + 1)
    new = smoothed(pd.concat([tail, *(belt(OD.reduce_year(oisst9120.ensure_mean(y))) for y in years)]))
    return pd.concat([done, new[new.index > done.index[-1]]])


def monthly() -> pd.DataFrame:
    from build_nino_history import ersst_grid

    ds = ersst_grid().sel(time=slice("1950", None))
    time = pd.DatetimeIndex(ds["time"].values).to_period("M").to_timestamp()
    return frame(ds["sst"].values, ds["lat"].values, ds["lon"].values, time)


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


def panel(ax, s: pd.Series, onset: int, label) -> tuple[pd.Series, dict[int, pd.Series]]:
    """One measure through the current event and the past ones; returns both, on months since the onset January."""
    past = {y: event(s, y) for y in STRONG if s.index[0].year <= y < onset}
    cur = event(s, onset)
    full = s.loc[: f"{onset - 1}-12-31"]
    q = full.groupby(full.index.month).quantile([0.1, 0.9]).unstack()
    x = np.arange(24) + 0.5
    band = (np.tile(q[0.1], 2), np.tile(q[0.9], 2))
    ax.fill_between(x, *band, color=house.EDGE, alpha=0.35, lw=0, label="80 % of all years")
    others = [y for y in past if y not in NAMED]
    for y in others:
        ax.plot(past[y].index, past[y], color=house.MUTED, lw=1.0, alpha=0.75, zorder=2)
    ax.plot([], [], color=house.MUTED, lw=1.0, label=", ".join(str(y) for y in others))
    for y in (y for y in NAMED if y in past):
        ax.plot(past[y].index, past[y], color=palette.EVENT[y], lw=2.2, zorder=3, label=winter(y))
    ax.plot(cur.index, cur, color=palette.EVENT_NOW, lw=3.4, zorder=5, label=winter(onset))
    ax.plot(cur.index[-1], cur.iloc[-1], "o", ms=7, color=palette.EVENT_NOW, zorder=6)
    rising = cur.iloc[-1] >= np.interp(cur.index[-1] - 1, cur.index, cur)  # the label keeps clear of the line
    ax.annotate(label(cur.iloc[-1]), (cur.index[-1], cur.iloc[-1]), xytext=(-9, 7) if rising else (9, 7),
                textcoords="offset points", ha="right" if rising else "left", va="bottom",
                fontsize=12, fontweight="semibold", color=palette.EVENT_NOW, zorder=7,
                path_effects=[withStroke(linewidth=2, foreground=ax.figure.get_facecolor())])  # fmt: skip
    ax.set_xlim(0, 24)
    ax.set_xticks(np.arange(25), minor=True)
    ax.set_xticks(x, list(MONTHS * 2))
    ax.tick_params(axis="x", which="major", length=0)
    ax.axvline(12, color=house.EDGE, lw=1.0, zorder=1)
    ax.yaxis.set_major_formatter(lambda v, _: label(v))
    ax.grid(axis="y", color=house.GRID, lw=0.6)
    return cur, past


def winter(y: int) -> str:
    return f"{y}–{(y + 1) % 100:02d}"


def figure(s: pd.DataFrame, record: str, out: Path) -> None:
    s = s.dropna()
    last = s.index[-1]
    onset = last.year if last.month >= 4 else last.year - 1
    fig, (ax, bx) = plt.subplots(2, 1, figsize=(11.2, 9.6), height_ratios=(1.65, 1))
    fig.subplots_adjust(left=0.085, right=0.97, top=0.865, bottom=0.105, hspace=0.2)
    cur, past = panel(ax, s["index"], onset, degrees)
    ax.yaxis.set_major_locator(plt.MultipleLocator(10))
    ax.set_ylabel("ENSO Longitude Index")
    ax.legend(loc="upper left", ncol=2, frameon=False, fontsize=10)
    share, _ = panel(bx, s["share"], onset, lambda v: f"{v:.0f} %")
    bx.set_ylabel("Share above threshold")
    for x0, t in ((6, "Year El Niño forms"), (18, "Year after")):
        bx.annotate(t, (x0, 0), xycoords=("data", "axes fraction"), xytext=(0, -24), textcoords="offset points",
                    ha="center", va="top", fontsize=10.5, color=house.INK2)  # fmt: skip

    when = f"{last:%-d %B %Y}" if "OISST" in record else f"{last:%B %Y}"
    near = winter(closest(cur, past))
    fig.text(0.012, 0.962, "ENSO Longitude Index: where the Pacific is warm enough for deep convection", fontsize=16, fontweight="semibold",
             family=house.SERIF)  # fmt: skip
    fig.text(0.012, 0.94, "Average longitude of the Pacific, 5°S–5°N, where the sea is at least as warm as the mean of all oceans in that "
             f"belt.\nTo {when}: {degrees(cur.iloc[-1])}, over {share.iloc[-1]:.0f} % of the belt. "
             f"Closest past event since June: {near}.", fontsize=11, color=house.INK2, va="top", linespacing=1.4)  # fmt: skip
    house.source(fig, f"{record}. Index: Williams & Patricola (2018), Geophys. Res. Lett. 45, doi:10.1029/2018GL079203")
    house.clear(fig, 130)
    fig.savefig(out, dpi=130, pil_kwargs={"quality": 88, "method": 6})
    plt.close(fig)
    print(f"{out.name}: to {when}, {degrees(cur.iloc[-1])}, {share.iloc[-1]:.0f} %, closest {near}")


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
