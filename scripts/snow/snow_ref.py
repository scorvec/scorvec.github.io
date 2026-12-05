#!/usr/bin/env python3
"""Normals for the snow monitor (snow.html), built once in Actions (snow-ref.yml) and kept in the release snow-ref-v1.

    python snow_ref.py ims 2005 ims_2005.npz              # one year of IMS 24 km snow shares (uint8, 255 = not land)
    python snow_ref.py era5 1991 1995 era5_1991.npz        # ERA5 00 UTC snow depth (cm) in the kept 0.5-degree cells
    python snow_ref.py build OUTDIR ims_*.npz era5_*.npz   # -> OUTDIR/snow_ref.npz + snow_ref.json

IMS normals: 2005-2024 (the 4 km analysis starts in February 2004); ERA5: 1991-2020. Each of the 366 calendar slots
(snowlib.doy366) pools the days within snowlib.WINDOW of it in every year:
  freq    the share of those days with the cell snow-covered (IMS: half its land; ERA5: depth >= 5 cm), in %
  p10/p50/p90 (ERA5)  percentiles of the depth, cm
  extent bands        the 10th, 50th and 90th percentiles of each region's snow-covered area, km2 (days within 3 of
                      the slot, every year)
"""

from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import snowlib as S

IMS_YEARS = (2005, 2024)
ERA5_YEARS = (1991, 2020)
BAND_HALF = 3  # days either side for the extent bands
LAND_MIN = 0.95  # an IMS cell is land when it is land on this share of the days


def ims_year(year: int, out: str, workers: int = 6) -> None:
    days = pd.date_range(f"{year}-01-01", f"{year}-12-31")
    t0 = time.time()
    with ThreadPoolExecutor(workers) as ex:
        got = list(ex.map(S.ims_day, days))
    ok = np.array([g is not None for g in got])
    share = np.stack([g if g is not None else np.full((S.IMS_M, S.IMS_M), S.NOT_LAND, np.uint8) for g in got])
    np.savez_compressed(out, dates=days.strftime("%Y-%m-%d").to_numpy(dtype="U10"), ok=ok, share=share)
    print(f"wrote {out}: {ok.sum()} of {len(days)} days, {(time.time() - t0) / 60:.1f} min")


def era5_years(y0: int, y1: int, out: str, workers: int = 16) -> None:
    ds = S.era5_open()
    idx, lat, lon, area = S.era5_grid(ds)
    days = pd.date_range(f"{y0}-01-01", f"{y1}-12-31")
    print(f"ERA5 snow depth {days[0]:%Y-%m-%d} -> {days[-1]:%Y-%m-%d}: {len(days)} days, {idx.size} cells", flush=True)
    t0 = time.time()
    got = []
    with ThreadPoolExecutor(workers) as ex:
        for i, r in enumerate(ex.map(lambda d: S.era5_day(ds, idx, d), days), 1):
            got.append(r)
            if i % 365 == 0:
                print(f"  {i}/{len(days)} days, {(time.time() - t0) / 60:.1f} min", flush=True)
    D = np.stack(got)
    if D.max() > 5000:  # cm: far beyond any seasonal snowpack once glaciers are out
        raise SystemExit(f"implausible snow depth {D.max():.0f} cm")
    np.savez_compressed(
        out,
        dates=days.strftime("%Y-%m-%d").to_numpy(dtype="U10"),
        depth=D.astype(np.float16),
        idx=idx,
        lat=lat,
        lon=lon,
        area=area,
    )
    print(f"wrote {out}: {(time.time() - t0) / 60:.1f} min")


def _bands(ext: dict[str, np.ndarray], slots: np.ndarray) -> dict:
    """Per region, the 10/50/90th percentiles of the daily extent (km2) for each slot, from the days within
    BAND_HALF of it."""
    out = {}
    for r, v in ext.items():
        q = np.full((366, 3), np.nan)
        for s in range(366):
            x = v[S.window_mask(slots, s, BAND_HALF)]
            x = x[np.isfinite(x)]
            if x.size >= 10:
                q[s] = np.percentile(x, [10, 50, 90])
        out[r] = np.round(q).astype(int).tolist()
    return out


def build_ims(parts: list[str]) -> tuple[dict, dict]:
    _, lat, lon, area = S.ims_grid()
    zs = sorted(parts)
    land_n = np.zeros(S.IMS_M * S.IMS_M, np.int32)
    ndays = 0
    for p in zs:
        z = np.load(p)
        sh = z["share"][z["ok"]].reshape(-1, S.IMS_M * S.IMS_M)
        land_n += (sh != S.NOT_LAND).sum(axis=0)
        ndays += len(sh)
    cells = np.flatnonzero(land_n >= LAND_MIN * ndays)
    masks = S.region_masks(lat.ravel()[cells], lon.ravel()[cells])
    a = area.ravel()[cells]
    count = np.zeros((366, cells.size), np.uint32)
    nsamp = np.zeros(366, np.uint32)
    slots_all, ext = [], {r: [] for r in ("nh", "na", "eu")}
    years = []
    for p in zs:
        z = np.load(p)
        ok = z["ok"]
        dates = pd.DatetimeIndex(z["dates"])[ok]
        sh = z["share"][ok].reshape(-1, S.IMS_M * S.IMS_M)[:, cells]
        snow = (sh >= 50) & (sh != S.NOT_LAND)
        slots = S.doy366(dates)
        for s in range(366):
            w = S.window_mask(slots, s)
            if w.any():
                count[s] += snow[w].sum(axis=0)
                nsamp[s] += w.sum()
        for r in ext:
            ext[r].append(snow[:, masks[r]].astype(np.float32) @ a[masks[r]])
        slots_all.append(slots)
        years.append(dates[0].year)
        print(f"IMS {dates[0].year}: {ok.sum()} days", flush=True)
    freq = np.rint(100.0 * count / nsamp[:, None]).astype(np.uint8)
    slots = np.concatenate(slots_all)
    bands = _bands({r: np.concatenate(v) for r, v in ext.items()}, slots)
    arrays = {"ims_cells": cells.astype(np.int32), "ims_freq": freq}
    meta = {"years": [min(years), max(years)], "days": len(slots), "cells": int(cells.size), "bands": bands}
    return arrays, meta


def build_era5(parts: list[str]) -> tuple[dict, dict]:
    zs = [np.load(p) for p in sorted(parts)]
    idx, lat, lon, area = (zs[0][k] for k in ("idx", "lat", "lon", "area"))
    if any((z["idx"] != idx).any() for z in zs):
        raise SystemExit("the ERA5 parts keep different cells")
    dates = pd.DatetimeIndex(np.concatenate([z["dates"] for z in zs]))
    D = np.concatenate([z["depth"] for z in zs])
    if not (np.diff(dates.values).astype("timedelta64[D]").astype(int) == 1).all():
        raise SystemExit("the ERA5 parts leave a gap or overlap")
    slots = S.doy366(dates)
    q = np.zeros((366, 3, idx.size), np.float16)
    freq = np.zeros((366, idx.size), np.uint8)
    for s in range(366):
        x = D[S.window_mask(slots, s)].astype(np.float32)
        q[s] = np.percentile(x, [10, 50, 90], axis=0)
        freq[s] = np.rint(100.0 * (x >= S.ERA5_COVER_CM).mean(axis=0))
    masks = S.region_masks(lat, lon)
    cover = D >= S.ERA5_COVER_CM
    ext = {r: cover[:, m].astype(np.float32) @ area[m] for r, m in masks.items()}
    arrays = {"era5_idx": idx, "era5_lat": lat, "era5_lon": lon, "era5_area": area, "era5_q": q, "era5_freq": freq}
    meta = {
        "years": [int(dates[0].year), int(dates[-1].year)],
        "days": len(dates),
        "cells": int(idx.size),
        "bands": _bands(ext, slots),
    }
    return arrays, meta


def build(outdir: str, parts: list[str]) -> None:
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    ims = [p for p in parts if Path(p).name.startswith("ims_")]
    era = [p for p in parts if Path(p).name.startswith("era5_")]
    a1, m1 = build_ims(ims)
    a2, m2 = build_era5(era)
    np.savez_compressed(out / "snow_ref.npz", **a1, **a2)
    meta = {"window_days": S.WINDOW, "band_days": BAND_HALF, "era5_cover_cm": S.ERA5_COVER_CM, "ims": m1, "era5": m2}
    (out / "snow_ref.json").write_text(json.dumps(meta, separators=(",", ":")))
    print(f"wrote {out}/snow_ref.npz + snow_ref.json: IMS {m1['cells']} cells, ERA5 {m2['cells']} cells")


def main() -> int:
    a = sys.argv[1:]
    if a[:1] == ["ims"] and len(a) == 3:
        ims_year(int(a[1]), a[2])
    elif a[:1] == ["era5"] and len(a) == 4:
        era5_years(int(a[1]), int(a[2]), a[3])
    elif a[:1] == ["build"] and len(a) >= 3:
        build(a[1], a[2:])
    else:
        print(__doc__)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
