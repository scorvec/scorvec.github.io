"""How much of ERA5's mountain torque acts like the drag its scheme supplies: the torque split by the east-west
wavelength of the terrain it acts on, beside the parameterized gravity-wave and blocking torque.

Around a circle of latitude each wavelength of the terrain is pushed only by the same wavelength of the surface pressure,
so the parts add up to the torque exactly. Departures from the season (mean and four harmonics) are compared: surface
pressure carries an imprint of the terrain under it whose parts cancel in the sum but not one by one, and that is nearly
constant. "means" gives the average of the short part with the imprint taken out in two ways, which do not agree.

Needs the local ERA5 store: surface pressure at 0.25 degrees, 12 UTC, every fifth day of 1991-2020.

    python scripts/aambudget/resolved_drag.py          # -> studies/momentum-budget/resolved.json
"""

from __future__ import annotations

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from budget_core import OROG, A
from momentum_terms import OUT, series

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
from localdirs import env_dir

LAT = np.linspace(90, -90, 721)
STEP = np.deg2rad(0.25)
EDGES = (0, 200, 300, 500, 1000, 2000, 5000, np.inf)  # km
SHORT = EDGES.index(500)  # the bins below this one are the short hills
BLOCK, DRAWS = 6, 1000  # 30 days of samples five days apart
EVERY = 5  # the two references are tried on every fifth date
BELT = (LAT > 30) & (LAT < 60)


def terrain() -> np.ndarray:
    return xr.open_dataarray(OROG).sortby("latitude", ascending=False).values.astype(float)


H = terrain()
wavenumber = np.arange(H.shape[1] // 2 + 1)
SLOPE = np.fft.rfft(H, axis=1) * 1j * np.sin(wavenumber * STEP) / STEP  # the centred difference of the daily series
COS = np.clip(np.cos(np.deg2rad(LAT)), 0, None)
band = np.digitize(2 * np.pi * A / 1e3 * COS[:, None] / np.maximum(wavenumber, 1e-3), EDGES[1:-1])


def parts(ps: np.ndarray) -> np.ndarray:
    """The torque in Hadley of every latitude (rows) and band of wavelength (columns)."""
    twice = np.where((wavenumber == 0) | (wavenumber == wavenumber[-1]), 1, 2)
    t = (np.fft.rfft(ps, axis=1) * SLOPE.conj()).real * twice / H.shape[1]
    t *= -(A**2) * COS[:, None] * STEP**2 / 1e18
    return np.stack([np.where(band == b, t, 0).sum(1) for b in range(len(EDGES) - 1)], 1)


def centred(x: np.ndarray) -> np.ndarray:
    return x - x.mean(1, keepdims=True)


def fitted(left: np.ndarray, slope: np.ndarray) -> np.ndarray:
    """The least-squares multiple of slope in left, by latitude; nil where the ground is level."""
    size = (slope**2).sum(1, keepdims=True)
    return np.where(size > 1e-9, (left * slope).sum(1, keepdims=True) / np.maximum(size, 1e-9), 0)


def imprint(ps: np.ndarray, column: str) -> np.ndarray:
    """The pressure that one uniform column of air per latitude would put on the terrain: its torque is nil."""
    y = np.log(ps)
    if column == "isothermal":
        x = fitted(centred(y), centred(H)) * H
    else:  # 6.5 K/km, its temperature at sea level found by Newton's method
        warmth = np.full((len(LAT), 1), 285.0)
        for _ in range(6):
            cooled = 6.5e-3 * H / warmth
            slope = 5.2559 * cooled / warmth / (1 - cooled)
            warmth = np.clip(warmth + fitted(centred(y - 5.2559 * np.log(1 - cooled)), centred(slope)), 200, 330)
        x = 5.2559 * np.log(1 - 6.5e-3 * H / warmth)
    return np.exp(centred(x) + y.mean(1, keepdims=True))


def one(job: tuple) -> dict:
    path, tried = job
    with xr.open_dataset(path) as d:
        ps = d["sp"].values.astype(float)
    t = parts(ps)
    out = {"glob": t.sum(0), "b3060n": t[BELT].sum(0) + 0.5 * t[(LAT == 30) | (LAT == 60)].sum(0)}
    if tried:
        out |= {c: parts(ps - imprint(ps, c))[:, :SHORT].sum() for c in ("lapse", "isothermal")}
    return out


def departures(y: np.ndarray, days: pd.DatetimeIndex) -> np.ndarray:
    angle = 2 * np.pi * np.asarray(days.dayofyear) / 365.25
    X = np.column_stack([np.ones(len(days)), *(f(k * angle) for k in (1, 2, 3, 4) for f in (np.cos, np.sin))])
    return y - X @ np.linalg.lstsq(X, y, rcond=None)[0]


def correlation(a: np.ndarray, b: np.ndarray) -> list:
    """r and its 95 % interval over blocks of days."""
    rng = np.random.default_rng(1)
    starts = rng.integers(0, len(a) // BLOCK, (DRAWS, len(a) // BLOCK)) * BLOCK
    draws = [np.corrcoef(a[i], b[i])[0, 1] for i in ((s[:, None] + np.arange(BLOCK)).ravel() for s in starts)]
    return [round(float(x), 2) for x in (np.corrcoef(a, b)[0, 1], *np.percentile(draws, [2.5, 97.5]))]


def main() -> None:
    store = env_dir("ERA5_STORE") / "arco_0p25" / "sp"
    files = sorted(f for year in range(1991, 2021) for f in (store / str(year)).glob("*T12.nc"))
    with ProcessPoolExecutor(12) as pool:
        rows = list(pool.map(one, [(f, not i % EVERY) for i, f in enumerate(files)], chunksize=8))
    days = pd.DatetimeIndex([pd.Timestamp(f.stem[3:11]) for f in files])
    d = series().reindex(days)
    whole = np.array([r["glob"] for r in rows])
    worst = np.abs(whole.sum(1) - d.mtn_glob_h12.to_numpy()).max()
    assert worst < 1e-3, f"the parts miss the daily series' torque by {worst:.3g} Hadley"

    out = {"dates": len(days), "edges": EDGES[1:-1]}
    for area, scheme, wind in (("glob", "gwd_glob_h12", "aam_glob_h12"), ("b3060n", "gwd_b3060n", "aam_b3060n")):
        t = departures(np.array([r[area] for r in rows]), days)
        g, w = (departures(d[c].to_numpy(), days) for c in (scheme, wind))
        short = t[:, :SHORT].sum(1)
        out[area] = {
            "swing": t.std(0).round(2).tolist(),
            "with_scheme": [correlation(x, g) for x in t.T],
            "with_wind": [correlation(x, w) for x in t.T],
            "scheme_swing": round(float(g.std()), 2),
            "scheme_with_wind": correlation(g, w),
            "short": {
                "swing": round(float(short.std()), 2),
                "with_scheme": correlation(short, g),
                "with_wind": correlation(short, w),
                "swing_with_scheme": round(float((short + g).std()), 2),
            },
            "all": {"swing": round(float(t.sum(1).std()), 2), "with_wind": correlation(t.sum(1), w)},
        }
    out["means"] = {c: round(float(np.mean([r[c] for r in rows if c in r])), 1) for c in ("lapse", "isothermal")}
    (OUT / "resolved.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out))


if __name__ == "__main__":
    main()
