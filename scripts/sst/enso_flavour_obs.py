#!/usr/bin/env python3
"""How east-based is the event right now? Weekly OISST projected on the site's E and C modes.

NOAA OISST v2.1 daily anomalies (1991-2020 base, oisst9120) over the Takahashi box, averaged into the 2-degree ERSST
cells the EOFs live on and projected on the patterns of scripts/sst/reference/enso_flavour_eof.npz (written by
c3s_enso_flavour.py): the last N_WEEKS 7-day means, for the El Nino monitor's east-or-central reading and the equator
chart of the ENSO forecasts page. Runs daily in Actions; needs no Copernicus key.

    python scripts/sst/enso_flavour_obs.py      -> assets/sst/data/enso_flavour_obs.json
"""

from __future__ import annotations

import json
import os
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import oisst9120 as O
import c3s_enso_flavour as F

SITE_ROOT = Path(os.environ["SST_SITE_ROOT"]).resolve() if os.environ.get("SST_SITE_ROOT") else HERE.parents[1]
DATA = SITE_ROOT / "assets" / "sst" / "data"
OUT = DATA / "enso_flavour_obs.json"
DAILY_JSON = DATA / "enso_daily.json"
N_WEEKS = 6  # weekly means, the newest ending on the newest day


def _daily_anoms(months: list[str]) -> xr.DataArray:
    """Daily anomalies over the box (plus a 1-degree margin), every available day in `months`."""
    lat_s, lon_s = slice(F.EOF_LAT[0] - 1, F.EOF_LAT[1] + 1), slice(F.EOF_LON[0] - 1, F.EOF_LON[1] + 1)
    years = sorted({int(m[:4]) for m in months})
    parts = []
    for y in years:
        p = O.DATA / f"sst.day.mean.{y}.nc"
        if not p.exists():
            try:
                p = O.ensure_mean(y)
            except Exception as e:  # noqa: BLE001
                print(f"  OISST {y} unavailable ({str(e)[:80]})", flush=True)
                continue
        with xr.open_dataset(p) as ds:
            da = ds["sst"].sel(lat=lat_s, lon=lon_s).load()
        keep = np.isin(pd.DatetimeIndex(da["time"].values).strftime("%Y-%m"), months)
        if keep.any():
            parts.append(da.isel(time=np.where(keep)[0]))
    if not parts:
        raise SystemExit("no OISST days for the requested months")
    mean = xr.concat(parts, "time")
    c = O.clim_for(mean["time"].values, src=O.ltm().sel(lat=lat_s, lon=lon_s)).load()  # Feb 29: Feb 28/Mar 1 mean
    return mean - c.values


def _to_ersst_cells(field: np.ndarray, lat: np.ndarray, lon: np.ndarray, glat, glon) -> np.ndarray:
    """(..., lat, lon) at 1/4 degree -> (..., glat, glon): cos-weighted mean over each 2x2-degree ERSST cell."""
    out = np.full((*field.shape[:-2], len(glat), len(glon)), np.nan)
    wl = np.cos(np.deg2rad(lat))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for i, la in enumerate(glat):
            mi = (lat >= la - 1) & (lat < la + 1)
            sub = field[..., mi, :]
            w = wl[mi][:, None]
            for j, lo in enumerate(glon):
                mj = (lon >= lo - 1) & (lon < lo + 1)
                x = sub[..., mj]
                ww = np.broadcast_to(w, x.shape[-2:])
                ok = np.isfinite(x)
                num = np.nansum(x * ww, axis=(-2, -1))
                den = np.sum(ok * ww, axis=(-2, -1))
                out[..., i, j] = np.where(den > 0, num / np.where(den > 0, den, 1), np.nan)
    return out


def _fill_row(x2: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """An EOF cell OISST has no ocean in (a coastline): nearest ocean cell of the same row."""
    probe = np.isfinite(x2).all(axis=tuple(range(x2.ndim - 2))) if x2.ndim > 2 else np.isfinite(x2)
    for i, j in zip(*np.where(valid & ~probe)):
        ok = np.where(probe[i])[0]
        if ok.size:
            x2[..., i, j] = x2[..., i, ok[np.argmin(np.abs(ok - j))]]
    return x2


def _window(an, sel, lat, lon, grid, eof, final_through) -> dict:
    """Mean anomaly over the days `sel`, projected: E, C, centre, boxes, profile, dates."""
    t = pd.DatetimeIndex(an["time"].values).normalize()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # land cells: all-NaN by design
        f = np.nanmean(an.values[sel], axis=0)
    f2 = _fill_row(_to_ersst_cells(f, lat, lon, grid["lat"], grid["lon"]), eof["valid"])
    E, C = F.project(f2[None], eof)
    bx = F.box_means(f[None], lat, lon)  # the boxes at full resolution
    centre = F.warming_centre(f2[None], grid["lat"], grid["lon"])[0]
    days = t[sel]
    prelim = int((days > pd.Timestamp(final_through)).sum()) if final_through else None
    return dict(
        days=len(sel),
        first=str(days[0].date()),
        last=str(days[-1].date()),
        preliminary_days=prelim,
        E=round(float(E[0]), 2),
        C=round(float(C[0]), 2),
        lon=None if not np.isfinite(centre) else round(float(centre), 1),
        **{k: round(float(v[0]), 2) for k, v in bx.items()},
        prof=[
            None if not np.isfinite(v) else round(float(v), 2)
            for v in F.eq_profile(f2, grid["lat"], grid["lon"], grid["lon"])
        ],
    )


def observed(today: pd.Timestamp) -> list[dict]:
    """N_WEEKS 7-day means ending on the newest day (days after NCEI's final_through are preliminary)."""
    grid, eof = F.load_eof_reference()
    first = today - pd.Timedelta(days=7 * N_WEEKS + 14)  # room for days not yet published
    an = _daily_anoms([str(m) for m in pd.period_range(first, today, freq="M")])
    lat, lon = an["lat"].values.astype(float), an["lon"].values.astype(float)
    # calendar days: the NCEI top-up days and PSL's own carry different times of day
    t = pd.DatetimeIndex(an["time"].values).normalize()
    final_through = json.loads(DAILY_JSON.read_text()).get("final_through") if DAILY_JSON.exists() else None
    weeks = []
    for k in range(N_WEEKS - 1, -1, -1):
        hi = t.max() - pd.Timedelta(days=7 * k)
        lo = hi - pd.Timedelta(days=6)
        sel = np.where((t >= lo) & (t <= hi))[0]
        if len(sel) < 5:
            continue
        w = _window(an, sel, lat, lon, grid, eof, final_through)
        w["preliminary"] = bool(w["preliminary_days"])
        weeks.append(w)
        print(
            f"  OISST week {w['first']}..{w['last']}: E {w['E']:+.2f} C {w['C']:+.2f} centre {F._lonlab(w['lon'])}"
            + (" (preliminary)" if w["preliminary"] else ""),
            flush=True,
        )
    return weeks


def main() -> int:
    doc = {
        "generated": pd.Timestamp.now("UTC").strftime("%Y-%m-%d %H:%M UTC"),
        "source": "NOAA OISST v2.1 daily, anomalies vs 1991–2020 (oisst9120), averaged into the 2° ERSST cells "
        "and projected on the E/C patterns",
        "weeks": observed(pd.Timestamp.now("UTC").tz_localize(None).normalize()),
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    tmp = OUT.with_suffix(".tmp")
    tmp.write_text(json.dumps(doc, separators=(",", ":"), ensure_ascii=False, allow_nan=False))
    os.replace(tmp, OUT)
    print(f"saved {OUT.name} ({OUT.stat().st_size // 1024} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
