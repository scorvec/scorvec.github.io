#!/usr/bin/env python3
"""Reference for the regional reflection index (reflection_index.py): Messori et al.'s (2022) events in ERA5 and what
the eastern Pacific and North America did after them.

    python build_reflection_index.py      # -> reference/reflection_index.json (inputs: ERA5_STORE, committed refs)

INDEX and EVENTS as in reflection.py, an event lying whole in December-March (their first two criteria; the third, a
reflective upper stratosphere, needs winds above 10 hPa the series does not carry).

AFTER THE EVENTS (ERA5, the local WeatherBench2 1.5 deg daily store):
  epo   PSL's East Pacific Oscillation: 500 hPa height over 20-35N minus 55-65N, 160-125W, standardised by its 1991-2020
        day-of-year mean and sd (366 slots, +/-15 days); negative = a ridge over Alaska and the eastern Pacific
  tna   2 m temperature over North America (30-60N, 240-290E), K from the same kind of normal
both less their linear trend, each over days -5..0, 1..5, 6..12 and 13..24 after onset, as the difference from random
onsets in the same calendar months (N_NULL draws, two-sided: the direction is not fixed beforehand, so a one-sided count on the side the result fell
would halve the p; and Benjamini-Hochberg at 10 % over the windows of the two indices together).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO / "scripts" / "lib"))
import reflection as RI
from localdirs import env_dir
from quantmet.degdays import doy366

OUT = HERE / "reference" / "reflection_index.json"
WINDOWS = ((-5, 0), (1, 5), (6, 12), (13, 24))
N_NULL = 2000
BASE = (1991, 2020)


def events(ri: pd.Series) -> list[tuple[pd.Timestamp, int]]:
    """(onset, days) of the events that begin and end within one December-March."""
    out = [(a, a + n - 1) for a, n in RI.spells(ri.values)]
    return [(ri.index[a], b - a + 1) for a, b in out if {ri.index[a].month, ri.index[b].month} <= set(RI.DJFM)]


def anomaly(s: pd.Series, scale: bool) -> pd.Series:
    """Anomaly from the 1991-2020 day-of-year mean (366 slots, +/-15 days), over its sd with `scale`, less its trend."""
    slot = np.asarray(doy366(s.index)) + 1
    base = (s.index.year >= BASE[0]) & (s.index.year <= BASE[1])
    m, sd = np.full(367, np.nan), np.full(367, np.nan)
    for d in range(1, 367):
        sel = base & (np.abs(((slot - d) + 183) % 366 - 183) <= 15)
        m[d], sd[d] = s[sel].mean(), s[sel].std()
    a = ((s - m[slot]) / (sd[slot] if scale else 1.0)).dropna()
    t = (a.index - a.index[0]).days
    return a - np.polyval(np.polyfit(t, a.values, 1), t)


def box(var: str, la0, la1, lo0, lo1, since: int) -> pd.Series:
    parts = []
    for f in sorted(env_dir("ERA5_STORE", "wb2_1p5_daily", var).glob(f"{var}_*.nc")):
        if int(f.stem.split("_")[-1]) < since:
            continue
        a = xr.open_dataset(f)[var].transpose("time", "latitude", "longitude")
        b = a.sel(latitude=slice(la0, la1), longitude=slice(lo0, lo1))
        w = np.cos(np.deg2rad(b.latitude))
        parts.append(((b.mean("longitude") * w).sum("latitude") / w.sum()).to_series())
    s = pd.concat(parts)
    s.index = pd.DatetimeIndex(s.index)
    return s


def after(series: pd.Series, onsets, rng) -> list[dict]:
    """The series over each window after the onsets, less its mean after random onsets in the same calendar months."""
    last = series.index[-1] - pd.Timedelta(days=30)
    pool = {m: series[(series.index.month == m) & (series.index <= last)].index for m in {d.month for d in onsets}}

    def mean_after(d, a0, a1):
        return series[d + pd.Timedelta(days=a0) : d + pd.Timedelta(days=a1)].mean()

    out = []
    for a0, a1 in WINDOWS:
        x = np.array([mean_after(d, a0, a1) for d in onsets])
        null = np.array(
            [
                np.nanmean([mean_after(pool[d.month][rng.integers(len(pool[d.month]))], a0, a1) for d in onsets])
                for _ in range(N_NULL)
            ]
        )
        obs = float(np.nanmean(x))
        p = min(1.0, 2 * (min(np.sum(null >= obs), np.sum(null <= obs)) + 1) / (N_NULL + 1))
        out.append(
            {
                "days": [a0, a1],
                "mean": round(obs - float(null.mean()), 2),
                "p": float(f"{p:.3g}"),
            }
        )
    return out


def main() -> int:
    era5 = RI.era5_boxes()
    mean, sd = RI.norm(era5)
    boxes = RI.smooth_frame(era5)
    ri = pd.Series(RI.index((boxes.values - mean) / sd), boxes.index).dropna()
    ev = events(ri)
    onsets = [d for d, _ in ev]
    winters = len({d.year - (d.month < 7) for d in ri.index if d.month in RI.DJFM})
    print(f"{len(ev)} events in {winters} winters, {ri.index[0]:%Y-%m-%d} .. {ri.index[-1]:%Y-%m-%d}", flush=True)
    since = ri.index[0].year
    epo = anomaly(box("z500", 20, 35, 200, 235, since) - box("z500", 55, 65, 200, 235, since), scale=True)
    tna = anomaly(box("t2m", 30, 60, 240, 290, since), scale=False)
    rng = np.random.default_rng(2022)
    doc = {
        "built": pd.Timestamp.now("UTC").strftime("%Y-%m-%d"),
        "builder": "scripts/strat/build_reflection_index.py",
        "period": [f"{ri.index[0]:%Y-%m-%d}", f"{ri.index[-1]:%Y-%m-%d}"],
        "winters": winters,
        "events": [{"onset": f"{d:%Y-%m-%d}", "days": n} for d, n in ev],
        "epo_after": after(epo, onsets, rng),
        "tna_after": after(tna, onsets, rng),
        "definition": "RI = z(Siberia 45-75N 140-200E) - z(Canada 45-75N 230-280E), v*T* at 100 hPa in 15-day means, "
        "standardised over December-March 1979/80-2020/21, ERA5; event = RI > 1 for 10+ days within December-March",
    }
    from quantmet.stats import benjamini_hochberg

    tests = [w for k in ("epo_after", "tna_after") for w in doc[k]]
    for w, ok in zip(tests, benjamini_hochberg(np.array([w["p"] for w in tests]), 0.10), strict=True):
        w["sig"] = bool(ok)
    for k in ("epo_after", "tna_after"):
        print(
            f"  {k}: "
            + "; ".join(
                f"d{w['days'][0]}..{w['days'][1]} {w['mean']:+.2f} (p {w['p']}{'' if w['sig'] else ', not significant'})"
                for w in doc[k]
            )
        )
    OUT.write_text(json.dumps(doc, indent=1))
    print(f"wrote {OUT.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
