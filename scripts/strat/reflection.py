"""The regional reflection index of Messori et al. (2022, with their 2024 corrigendum), shared by reflection_index.py,
reflection_ext.py and build_reflection_index.py.

v*T* at 100 hPa over Siberia (45-75N 140-200E, where waves go up) and Canada (45-75N 230-280E, where reflected waves come
down; heatflux100.regional). Each box is averaged over 15 days centred on the day, then standardised by one mean and one
standard deviation, those of its 15-day means in December to March 1979/80-2020/21; RI = z(Siberia) - z(Canada). Their event
is RI above 1 for ten days or more, and on ERA5 that finds the 45 of the corrigendum's Table A1, onsets within a day.

An event counts here only while the polar vortex stays strong: the zonal-mean westerlies at 60N, 10 hPa are at least WIND on
each of its days and do not reverse in the CALM days after its onset. The index alone also rises when waves break the vortex
down, and those waves are absorbed, not sent back.

A 15-day mean needs seven days either side: a forecast is joined to the analysed days before it, and its index stops a
week before its last day.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

REF = Path(__file__).resolve().parent / "reference"
SERIES = tuple(REF / f"vt100_era5{part}.nc" for part in ("_early", ""))  # 1959-1990, then to the last build
WINDS = (REF / "u60_era5_early.nc", REF / "m2_strat_daily.nc")  # ERA5 to 1979, then MERRA-2
SEASON = Path(__file__).resolve().parents[2] / "assets" / "sst" / "data" / "strat_season.json"  # then GEOS FP
BOXES = ("sib", "can")
SMOOTH, HALF = 15, 7
GAPS = 3  # days of a 15-day mean that may be missing
THRESHOLD, DAYS = 1.0, 10
WIND, CALM = 20.0, 30  # m/s; days
FILL = 5  # days of missing wind bridged
DJFM = (12, 1, 2, 3)
NORM = ("1979-12-01", "2021-03-31")
BEFORE = 30  # days of index kept before a forecast's start, for the events already under way
NO_EVENT, UNDER_WAY = -99, -1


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


def spells(ri: np.ndarray, wind: np.ndarray) -> list[tuple[int, int]]:
    """(first day, length) of every event. The wind starts on the index's first day and may run on past its last; where it
    ends within CALM days of an onset, only the days there are can rule the event out."""
    ri, wind = np.asarray(ri), np.asarray(wind)
    on = (ri > THRESHOLD) & (wind[: len(ri)] >= WIND)
    return [(a, n) for a, n in runs(on) if not (wind[a : a + CALM + 1] < 0).any()]


def first_event(ri: np.ndarray, wind: np.ndarray, start: int) -> int:
    """The first event with a day at or after position `start`: its onset counted from there, UNDER_WAY if it began
    earlier, NO_EVENT if there is none."""
    for a, n in spells(ri, wind):
        if a + n > start:
            return a - start if a >= start else UNDER_WAY
    return NO_EVENT


def joined(before: pd.DataFrame, first: pd.Timestamp, x: np.ndarray, scale) -> np.ndarray:
    """A forecast's standardised boxes: its (..., day, box) fluxes from the day `first` behind the analysed days, as
    15-day means for the days first - BEFORE .. last - HALF."""
    past = before.reindex(pd.date_range(end=first - pd.Timedelta(days=1), periods=BEFORE + HALF)).values
    past = np.broadcast_to(past, (*x.shape[:-2], *past.shape))
    return (smooth(np.concatenate([past, x], -2)) - scale[0]) / scale[1]


def joined_wind(before: pd.Series, first: pd.Timestamp, x: np.ndarray) -> np.ndarray:
    """A forecast's (member, day) vortex wind behind the analysed days, for the days first - BEFORE .. last; the days
    between the newest analysis and the forecast's first are bridged."""
    past = before.reindex(pd.date_range(end=first - pd.Timedelta(days=1), periods=BEFORE)).values
    w = np.concatenate([np.broadcast_to(past, (len(x), BEFORE)), x], -1)
    return pd.DataFrame(w.T).interpolate(limit=FILL, limit_area="inside").to_numpy().T
