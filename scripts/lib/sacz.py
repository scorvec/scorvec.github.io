"""The South Atlantic Convergence Zone's ingredients and the chance of a SACZ day they give.

A SACZ day belongs to a spell of four days or more with deep cloud (outgoing longwave radiation at or below 220 W/m2)
over at least 55 % of the band from 12 S 60 W to 27 S 35 W, 4 degrees to either side. Its ingredients are read from the
wind at 850 and 200 hPa, the 00 UTC state, on the 1.5 degree grid (LAT x LON, north to south, from 0 E):
  convergence   850 hPa convergence over the band
  westerlies    850 hPa u over central Brazil (14.5 S 54 W), the Amazon's moist flow towards the band
  southerlies   850 hPa v over Bolivia and Paraguay (22 S 62.5 W), behind a front that has stalled
  jet           200 hPa u over the southeast coast (24 S 44.5 W)
Each is a departure from its normal for the day of the year in standard deviations, averaged over three days; the chance
is a logistic function of the four, fitted on 1991-2020, November to March (scripts/mjo/src/build_sacz_ref.py, which
writes the reference read here).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

REF = Path(__file__).resolve().parents[1] / "mjo" / "data" / "reference" / "sacz_ref.json"
LAT, LON = np.linspace(90.0, -90.0, 121), np.arange(0.0, 360.0, 1.5)
NAMES = ("convergence", "westerlies", "southerlies", "jet")
MONTHS = (11, 12, 1, 2, 3)
RADIUS = 6.371e6  # m
BOX = {"westerlies": (-14.5, -54.0), "southerlies": (-22.0, -62.5), "jet": (-24.0, -44.5)}  # centres
HALF = (4.5, 6.0)  # degrees of latitude and longitude either side


def band(lat: np.ndarray, lon: np.ndarray, half: float = 4.0) -> np.ndarray:
    """True on the (lat, lon) points of the band."""
    la, lo = np.meshgrid(lat, (np.asarray(lon) + 180.0) % 360.0 - 180.0, indexing="ij")
    a, d = np.array([-60.0, -12.0]), np.array([25.0, -15.0])
    p = np.stack([lo - a[0], la - a[1]], -1)
    along = p @ d / (d @ d)
    return (along >= 0) & (along <= 1) & (np.abs(p[..., 0] * d[1] - p[..., 1] * d[0]) / np.hypot(*d) <= half)


def _mean(f: np.ndarray, where: np.ndarray) -> np.ndarray:
    w = np.cos(np.deg2rad(LAT))[:, None] * where
    return (f * w).sum((-2, -1)) / w.sum()


def ingredients(u850: np.ndarray, v850: np.ndarray, u200: np.ndarray) -> np.ndarray:
    """(..., NAMES) of winds (..., LAT, LON) in m/s: the convergence in 1e-6 s-1, the rest in m/s."""
    phi, dlon = np.deg2rad(LAT), np.deg2rad(1.5)
    cos = np.clip(np.cos(phi), 1e-6, None)[:, None]
    dudx = (np.roll(u850, -1, -1) - np.roll(u850, 1, -1)) / (2 * dlon)
    conv = -(dudx + np.gradient(v850 * cos, phi, axis=-2)) / (RADIUS * cos) * 1e6
    lon = (LON + 180.0) % 360.0 - 180.0

    def box(f, name):
        la, lo = BOX[name]
        return _mean(f, (np.abs(LAT - la) <= HALF[0])[:, None] & (np.abs(lon - lo) <= HALF[1])[None])

    return np.stack(
        [_mean(conv, band(LAT, LON)), box(u850, "westerlies"), box(v850, "southerlies"), box(u200, "jet")], axis=-1
    )


def harmonics(times) -> np.ndarray:
    """(time, 7): the mean and three harmonics of the year at each time."""
    t = 2 * np.pi * np.array([(x.timetuple().tm_yday - 1) / 365.25 for x in times])
    return np.column_stack([np.ones(len(t))] + [f(k * t) for k in (1, 2, 3) for f in (np.sin, np.cos)])


def three_day(x: np.ndarray) -> np.ndarray:
    """Centred three-day means along the day axis (second to last), two days at the ends."""
    pad = np.concatenate([x[..., :1, :] * np.nan, x, x[..., :1, :] * np.nan], axis=-2)
    return np.nanmean(np.stack([pad[..., :-2, :], pad[..., 1:-1, :], pad[..., 2:, :]]), axis=0)


def reference(path: Path = REF) -> dict:
    r = json.loads(path.read_text())
    return r | {k: np.array(r[k]) for k in ("normal", "sd", "weights", "climate")}


def standardised(x: np.ndarray, times, ref: dict) -> np.ndarray:
    """x (..., day, NAMES) as three-day departures from the normal, in standard deviations."""
    return three_day((x - harmonics(times) @ ref["normal"].T) / ref["sd"])


def chance(z: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """The chance of a SACZ day (0-1) from standardised ingredients (..., NAMES)."""
    return 1.0 / (1.0 + np.exp(-(weights[0] + z @ weights[1:])))


def normal_chance(times, ref: dict) -> np.ndarray:
    """The share of the same dates that were SACZ days in the reference years (0-1)."""
    return np.array([ref["climate"][min(t.timetuple().tm_yday, 366) - 1] for t in times])
