"""The regional reflection index of Messori et al. (2022, with their 2024 corrigendum), shared by reflection_index.py,
reflection_ext.py and build_reflection_index.py.

v*T* at 100 hPa over Siberia (45-75N 140-200E, where waves go up) and Canada (45-75N 230-280E, where reflected waves come
down; heatflux100.regional). Each box is averaged over 15 days centred on the day, then standardised by one mean and one
standard deviation, those of its 15-day means in December to March 1979/80-2020/21; RI = z(Siberia) - z(Canada). An event is
RI above 1 for ten days or more. On ERA5 this finds the 45 events of the corrigendum's Table A1, onsets within a day.

A 15-day mean needs seven days either side: a forecast is joined to the analysed days before it, and its index stops a
week before its last day.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

REF = Path(__file__).resolve().parent / "reference"
SERIES = tuple(REF / f"vt100_era5{part}.nc" for part in ("_early", ""))  # 1959-1990, then to the last build
BOXES = ("sib", "can")
SMOOTH, HALF = 15, 7
GAPS = 3  # days of a 15-day mean that may be missing
THRESHOLD, DAYS = 1.0, 10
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


def spells(ri: np.ndarray) -> list[tuple[int, int]]:
    """(first day, length) of every run of THRESHOLD exceeded for DAYS days or more."""
    on = np.r_[False, np.asarray(ri) > THRESHOLD, False]
    edge = np.flatnonzero(on[1:] != on[:-1]).reshape(-1, 2)
    return [(int(a), int(b - a)) for a, b in edge if b - a >= DAYS]


def first_event(ri: np.ndarray, start: int) -> int:
    """The first event with a day at or after position `start`: its onset counted from there, UNDER_WAY if it began
    earlier, NO_EVENT if there is none."""
    for a, n in spells(ri):
        if a + n > start:
            return a - start if a >= start else UNDER_WAY
    return NO_EVENT


def joined(before: pd.DataFrame, first: pd.Timestamp, x: np.ndarray, scale) -> np.ndarray:
    """A forecast's standardised boxes: its (..., day, box) fluxes from the day `first` behind the analysed days, as
    15-day means for the days first - BEFORE .. last - HALF."""
    past = before.reindex(pd.date_range(end=first - pd.Timedelta(days=1), periods=BEFORE + HALF)).values
    past = np.broadcast_to(past, (*x.shape[:-2], *past.shape))
    return (smooth(np.concatenate([past, x], -2)) - scale[0]) / scale[1]
