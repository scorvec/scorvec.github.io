"""The regional reflection index of Messori et al. (2022, with their 2024 corrigendum), shared by reflection_index.py,
reflection_ext.py and build_reflection_index.py.

v*T* at 100 hPa over Siberia (45-75N 140-200E, where waves go up) and Canada (45-75N 230-280E, where reflected waves come
down; heatflux100.regional). Each box is averaged over 15 days centred on the day, then standardised by one mean and one
standard deviation, those of its 15-day means in December to March 1979/80-2020/21; RI = z(Siberia) - z(Canada). Their event
is RI above 1 for ten days or more, and on ERA5 that finds the 45 of the corrigendum's Table A1, onsets within a day.

That is what the site calls a reflection event. It also says in which of them the polar vortex is at most stretched and stays
strong, a condition of the site's own, in no paper (`spells`, "a strong-vortex event"). On each day of such an event the vortex at
10 hPa is in one piece, its centre north of vortex_shape.CENTRE_LAT, and the wind around its own edge at least EDGE, or the
median of the time of year where that is lower; and the
zonal-mean westerlies at 60N do not reverse in the CALM days after its onset (a sudden warming), nor the edge wind fall among
the weakest FLOOR % of ERA5's days at that time of year (a near miss, as in January 1998). The index also rises
when waves break the vortex down, and those waves are absorbed, not sent back. The wind is taken around the edge, wherever
that lies, because the 60N mean falls when a strong vortex is only stretched.

A 15-day mean needs seven days either side: a forecast is joined to the analysed days before it, and its index stops a
week before its last day.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

import vortex_shape as VS
from quantmet.degdays import doy366

REF = Path(__file__).resolve().parent / "reference"
SERIES = tuple(REF / f"vt100_era5{part}.nc" for part in ("_early", ""))  # 1959-1990, then to the last build
WINDS = (REF / "u60_era5_early.nc", REF / "m2_strat_daily.nc")  # ERA5 to 1979, then MERRA-2
SHAPES = REF / "vortex_shape_era5.nc"  # November to April, to 2025/26
ASSETS = Path(__file__).resolve().parents[2] / "assets"
SEASON = ASSETS / "sst" / "data" / "strat_season.json"  # then GEOS FP
SEASON_SHAPES = tuple(
    ASSETS / m / "data" / f"{m}_reflection.json" for m in ("gefs", "aifssubs")
)  # then runs' first days
BOXES = ("sib", "can")
SMOOTH, HALF = 15, 7
GAPS = 3  # days of a 15-day mean that may be missing
THRESHOLD, DAYS = 1.0, 10
EDGE, CALM = 48.0, 30  # m/s, the median of ERA5's December-March days since 1958/59; days
FLOOR, NEAR = 20, 15  # %, of the ERA5 days within NEAR days of the date
FILL = 5  # missing days bridged
MEASURED = ("wind", *VS.NUMBERS)  # u at 60N, the wind around the vortex's edge, its centre, whether it is split
VORTEX = (*MEASURED, "surplus", "spare")  # what a day's vortex is judged by: those, and its edge wind less bars()
DJFM = (12, 1, 2, 3)
NORM = ("1979-12-01", "2021-03-31")
BEFORE = 30  # days of index kept before a forecast's start, for the events already under way
NO_EVENT, UNDER_WAY = -99, -1
VERDICTS = ("event", "weak", "moved", "split", "near", "warming")


def era5_boxes() -> pd.DataFrame:
    """ERA5's daily (sib, can), K m/s, the mean of 00 and 12 UTC, 1959 on."""
    parts = []
    for path in SERIES:
        with xr.open_dataset(path) as e:
            parts.append(pd.DataFrame({k: e[f"nh_{k}"].mean("hour").to_series() for k in BOXES}))
    s = pd.concat(parts)
    return s[~s.index.duplicated(keep="last")].asfreq("D")


def vortex_wind() -> pd.Series:
    """The daily zonal-mean u at 60N, 10 hPa, m/s, 1958 on: reanalysis, then this season's analyses."""
    with xr.open_dataset(WINDS[0]) as e, xr.open_dataset(WINDS[1]) as m:
        parts = [e.u60.sel(lev=10.0, drop=True).to_series(), m.u10.to_series()]
    parts[0] = parts[0][parts[0].index < parts[1].index[0]]
    if SEASON.exists():
        d = json.loads(SEASON.read_text())
        k = d["columns"].index("u10")
        live = pd.Series({pd.Timestamp(t): v[k] for t, v in d["days"].items()}, dtype=float)
        parts.append(live[live.index > parts[1].index[-1]])
    return pd.concat(parts).asfreq("D").interpolate(limit=FILL, limit_area="inside")


def vortex() -> pd.DataFrame:
    """The daily VORTEX, 1958 on; its shape in November to April only."""
    with xr.open_dataset(SHAPES) as e:
        parts = [e.to_dataframe()[list(VS.NUMBERS)]]
    for path in SEASON_SHAPES:
        if path.exists():
            d = json.loads(path.read_text()).get("shape", {})
            parts.append(pd.DataFrame.from_dict(d, "index", columns=list(VS.NUMBERS), dtype=float))
            parts[-1].index = pd.DatetimeIndex(parts[-1].index)
    s = pd.concat([x for x in parts if len(x)])
    s = s[~s.index.duplicated(keep="last")].asfreq("D").interpolate(limit=FILL, limit_area="inside")
    s = pd.concat([vortex_wind().rename("wind"), s], axis=1).asfreq("D")[list(MEASURED)]
    need, floor = bars(s.index).T
    return s.assign(surplus=s.edge - need, spare=s.edge - floor)


@lru_cache(maxsize=1)
def _bars() -> np.ndarray:
    with xr.open_dataset(SHAPES) as e:
        edge = e.edge.to_series()
    slot = np.asarray(doy366(edge.index))
    out = np.full((366, 2), np.nan)
    for k in np.unique(slot):
        out[k] = np.percentile(edge.values[np.abs((slot - k + 183) % 366 - 183) <= NEAR], [50, FLOOR])
    out[:, 0] = np.minimum(out[:, 0], EDGE)
    return out


def bars(days: pd.DatetimeIndex) -> np.ndarray:
    """(day, 2) edge winds: what an event needs, EDGE or the median of ERA5's days at that time of year where it is lower,
    and what FLOOR % of those days fall below; NaN in May to October."""
    return _bars()[np.asarray(doy366(days))]


def strong(v: np.ndarray) -> np.ndarray:
    """(..., VORTEX) -> whether each day's vortex is in one piece, in place and strong; not where it is unknown."""
    _, _, centre, split, surplus, _ = np.moveaxis(np.asarray(v, float), -1, 0)
    return (surplus >= 0) & (centre >= VS.CENTRE_LAT) & (split < 0.5)


def smooth(x: np.ndarray) -> np.ndarray:
    """(..., day, box) -> the centred 15-day means, SMOOTH - 1 days fewer; NaN where more than GAPS days are missing."""
    w = np.lib.stride_tricks.sliding_window_view(np.asarray(x, float), SMOOTH, axis=-2)
    n = np.isfinite(w).sum(-1)
    return np.where(n >= SMOOTH - GAPS, np.nansum(w, -1) / np.maximum(n, 1), np.nan)


def smooth_frame(boxes: pd.DataFrame) -> pd.DataFrame:
    b = boxes.asfreq("D")
    return pd.DataFrame(smooth(b.values), b.index[HALF:-HALF], b.columns)


def norm(era5: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """(mean, sd) of each box's 15-day means over the winters of NORM."""
    s = smooth_frame(era5)[NORM[0] : NORM[1]]
    s = s[s.index.month.isin(DJFM)]
    return s.mean().values, s.std().values


def index(z: np.ndarray) -> np.ndarray:
    return z[..., 0] - z[..., 1]


def runs(on: np.ndarray) -> list[tuple[int, int]]:
    """(first day, length) of every run of DAYS days or more."""
    on = np.r_[False, on, False]
    edge = np.flatnonzero(on[1:] != on[:-1]).reshape(-1, 2)
    return [(int(a), int(b - a)) for a, b in edge if b - a >= DAYS]


def published(ri: np.ndarray) -> list[tuple[int, int]]:
    """(first day, length) of every reflection event as Messori et al. define it: the index above THRESHOLD for DAYS days."""
    return runs(np.asarray(ri) > THRESHOLD)


def spells(ri: np.ndarray, v: np.ndarray) -> list[tuple[int, int]]:
    """(first day, length) of every strong-vortex event. The vortex (day, VORTEX) starts on the index's first day and may run on past its
    last; where it ends within CALM days of an onset, only the days there are can rule the event out."""
    ri, v = np.asarray(ri), np.asarray(v, float)
    on = (ri > THRESHOLD) & strong(v[: len(ri)])
    return [(a, n) for a, n in runs(on) if not (v[a : a + CALM + 1][:, [0, -1]] < 0).any()]


def first_of(found: list[tuple[int, int]], start: int) -> int:
    """The first of the (first day, length) `found` with a day at or after position `start`: its onset counted from there,
    UNDER_WAY if it began earlier, NO_EVENT if there is none."""
    for a, n in found:
        if a + n > start:
            return a - start if a >= start else UNDER_WAY
    return NO_EVENT


def verdict(ri: np.ndarray, v: np.ndarray, start: int) -> tuple[str, int, int] | None:
    """What the vortex does in the first reflection event with a day at or after `start`: (one of VERDICTS, first day, length),
    or None without one. "event": it stays strong, and the days are those of the strong-vortex event."""
    high = [(a, n) for a, n in published(ri) if a + n > start]
    kept = [(a, n) for a, n in spells(ri, v) if a + n > start]
    if kept or not high:
        return ("event", *kept[0]) if kept else None
    a, n = high[0]
    wind, _, centre, split, _, spare = np.asarray(v, float)[a : a + CALM + 1].T
    if (wind < 0).any():
        return "warming", a, n
    if (split[:n] >= 0.5).any():
        return "split", a, n
    if (spare < 0).any():
        return "near", a, n
    return "moved" if (centre[:n] < VS.CENTRE_LAT).any() else "weak", a, n


def joined(before: pd.DataFrame, first: pd.Timestamp, x: np.ndarray, scale) -> np.ndarray:
    """A forecast's standardised boxes: its (..., day, box) fluxes from the day `first` behind the analysed days, as
    15-day means for the days first - BEFORE .. last - HALF."""
    past = before.reindex(pd.date_range(end=first - pd.Timedelta(days=1), periods=BEFORE + HALF)).values
    past = np.broadcast_to(past, (*x.shape[:-2], *past.shape))
    return (smooth(np.concatenate([past, x], -2)) - scale[0]) / scale[1]


def joined_vortex(before: pd.DataFrame, first: pd.Timestamp, x: np.ndarray) -> np.ndarray:
    """A forecast's (member, day, MEASURED) as (member, day, VORTEX) behind the analysed days, for the days first - BEFORE .. last; the days between
    the newest analysis and the forecast's first are bridged."""
    past = before[list(MEASURED)].reindex(pd.date_range(end=first - pd.Timedelta(days=1), periods=BEFORE)).values
    w = np.concatenate([np.broadcast_to(past, (len(x), *past.shape)), x], 1)
    flat = pd.DataFrame(np.moveaxis(w, 1, 0).reshape(w.shape[1], -1))
    w = np.moveaxis(flat.interpolate(limit=FILL, limit_area="inside").to_numpy().reshape(-1, len(x), x.shape[2]), 0, 1)
    level = bars(pd.date_range(first - pd.Timedelta(days=BEFORE), periods=w.shape[1]))
    return np.concatenate([w, w[..., 1:2] - level], -1)
