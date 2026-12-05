#!/usr/bin/env python3
"""Normals for the snow monitor (snow.html), built once in Actions (snow-ref.yml) and kept in the release snow-ref-v1.

    python snow_ref.py ims 2005 ims_2005.npz              # one year of IMS 24 km snow shares (uint8, 255 = not land)
    python snow_ref.py era5 1991 1995 era5_1991.npz        # ERA5 00 UTC snow depth (cm) in the kept 0.5-degree cells
    python snow_ref.py snodas 2005 snodas_2005.npz         # one year of SNODAS 0.1-degree depth (cm) + snow shares
    python snow_ref.py build OUTDIR ims_*.npz era5_*.npz snodas_*.npz   # -> OUTDIR/snow_ref.npz + snow_ref.json

IMS and SNODAS normals: 2005-2024 (the 4 km IMS analysis starts in February 2004, SNODAS in October 2003); ERA5:
1991-2020. Each of the 366 calendar slots (snowlib.doy366) pools the days within snowlib.WINDOW of it in every year:
  freq    the share of those days with the cell snow-covered (IMS: half its land; ERA5: depth >= 5 cm; SNODAS: half
          its 1 km cells with an inch), in %
  p10/p50/p90 (ERA5, SNODAS)  percentiles of the depth, cm
  share normals (IMS, SNODAS)  the 10th percentile, mean and 90th percentile of the cell's snow-covered share (IMS:
                      of its land's 4 km cells; SNODAS: of its 1 km cells with an inch), 0-100
  extent bands        the 10th, 50th and 90th percentiles of each region's snow-covered area, km2 (days within 3 of
                      the slot, every year)
SNODAS's cells (data on LAND_MIN of the days) are the contiguous US of every dataset's "us" region.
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
SNODAS_YEARS = (2005, 2024)
BAND_HALF = 3  # days either side for the extent bands
LAND_MIN = 0.95  # an IMS cell is land (a SNODAS block covered) when it is on this share of the days


def ims_year(year: int, out: str, workers: int = 6) -> None:
    days = pd.date_range(f"{year}-01-01", f"{year}-12-31")
    t0 = time.time()
    with ThreadPoolExecutor(workers) as ex:
        got = list(ex.map(S.ims_day, days))
    ok = np.array([g is not None for g in got])
    share = np.stack([g if g is not None else np.full((S.IMS_M, S.IMS_M), S.NOT_LAND, np.uint8) for g in got])
    np.savez_compressed(out, dates=days.strftime("%Y-%m-%d").to_numpy(dtype="U10"), ok=ok, share=share)
    print(f"wrote {out}: {ok.sum()} of {len(days)} days, {(time.time() - t0) / 60:.1f} min")


def snodas_year(year: int, out: str, workers: int = 6) -> None:
    days = pd.date_range(f"{year}-01-01", f"{year}-12-31")
    t0 = time.time()
    with ThreadPoolExecutor(workers) as ex:
        got = list(ex.map(S.snodas_day, days))
    ok = np.array([g is not None for g in got])
    blank = (np.full((S.SNODAS_MY, S.SNODAS_MX), np.nan, np.float32), None)
    depth = np.stack([(g or blank)[0] for g in got]).astype(np.float16)
    share = np.stack([g[1] if g else np.full((S.SNODAS_MY, S.SNODAS_MX), S.NOT_LAND, np.uint8) for g in got])
    np.savez_compressed(out, dates=days.strftime("%Y-%m-%d").to_numpy(dtype="U10"), ok=ok, depth=depth, share=share)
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


def share_normals(sh: np.ndarray, slots: np.ndarray) -> np.ndarray:
    """(366, 3, cells) uint8: the 10th percentile (nearest rank), mean and 90th percentile of the cells' snow shares
    (0..100) over the days within snowlib.WINDOW of each slot; days off a cell's land (NOT_LAND) are left out, and a
    slot with none on the cell's land holds NOT_LAND."""
    out = np.zeros((366, 3, sh.shape[1]), np.uint8)
    for s in range(366):
        x = np.ascontiguousarray(sh[S.window_mask(slots, s)].T)  # (cells, days)
        valid = x != S.NOT_LAND
        nv = valid.sum(axis=1)
        xs = np.sort(x, axis=1, kind="stable")  # NOT_LAND (255) sorts last
        top = np.maximum(nv - 1, 0)
        for j, q in ((0, 0.1), (2, 0.9)):
            out[s, j] = np.take_along_axis(xs, np.rint(q * top).astype(np.intp)[:, None], axis=1)[:, 0]
        out[s, 1] = np.rint(np.where(valid, x, 0).sum(axis=1, dtype=np.uint32) / np.maximum(nv, 1))
        out[s, :, nv == 0] = S.NOT_LAND
    return out


def build_ims(parts: list[str], us_valid: np.ndarray) -> tuple[dict, dict]:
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
    masks = S.region_masks(lat.ravel()[cells], lon.ravel()[cells], us_valid)
    a = area.ravel()[cells]
    count = np.zeros((366, cells.size), np.uint32)
    nsamp = np.zeros(366, np.uint32)
    slots_all, ext, shares = [], {r: [] for r in ("nh", "na", "us", "eu")}, []
    years = []
    for p in zs:
        z = np.load(p)
        ok = z["ok"]
        dates = pd.DatetimeIndex(z["dates"])[ok]
        sh = z["share"][ok].reshape(-1, S.IMS_M * S.IMS_M)[:, cells]
        shares.append(sh)
        snow = (sh >= 50) & (sh != S.NOT_LAND)
        slots = S.doy366(dates)
        for s in range(366):
            w = S.window_mask(slots, s)
            if w.any():
                count[s] += snow[w].sum(axis=0, dtype=np.uint32)
                nsamp[s] += w.sum()
        for r in ext:
            ext[r].append(snow[:, masks[r]].astype(np.float32) @ a[masks[r]])
        slots_all.append(slots)
        years.append(dates[0].year)
        print(f"IMS {dates[0].year}: {ok.sum()} days", flush=True)
    freq = np.rint(100.0 * count / nsamp[:, None]).astype(np.uint8)
    slots = np.concatenate(slots_all)
    bands = S.extent_bands({r: np.concatenate(v) for r, v in ext.items()}, slots, BAND_HALF)
    fq = share_normals(np.concatenate(shares), slots)
    arrays = {"ims_cells": cells.astype(np.int32), "ims_freq": freq, "ims_fq": fq}
    meta = {"years": [min(years), max(years)], "days": len(slots), "cells": int(cells.size), "bands": bands}
    return arrays, meta


def build_era5(parts: list[str], us_valid: np.ndarray) -> tuple[dict, dict]:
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
    masks = S.region_masks(lat, lon, us_valid)
    cover = D >= S.ERA5_COVER_CM
    ext = {r: cover[:, m].astype(np.float32) @ area[m] for r, m in masks.items()}
    arrays = {"era5_idx": idx, "era5_lat": lat, "era5_lon": lon, "era5_area": area, "era5_q": q, "era5_freq": freq}
    meta = {
        "years": [int(dates[0].year), int(dates[-1].year)],
        "days": len(dates),
        "cells": int(idx.size),
        "bands": S.extent_bands(ext, slots, BAND_HALF),
    }
    return arrays, meta


def build_snodas(parts: list[str]) -> tuple[dict, dict, np.ndarray]:
    """SNODAS normals, and its covered blocks as a (SNODAS_MY, SNODAS_MX) mask: the contiguous US."""
    zs = sorted(parts)
    have = np.zeros(S.SNODAS_MY * S.SNODAS_MX, np.int32)
    ndays = 0
    for p in zs:
        z = np.load(p)
        have += (z["share"][z["ok"]].reshape(-1, have.size) != S.NOT_LAND).sum(axis=0)
        ndays += int(z["ok"].sum())
    cells = np.flatnonzero(have >= LAND_MIN * ndays)
    area = S.snodas_grid()[2].ravel()[cells]
    D, snow, shares, dates = [], [], [], []
    for p in zs:
        z = np.load(p)
        ok = z["ok"]
        D.append(z["depth"][ok].reshape(-1, have.size)[:, cells])
        sh = z["share"][ok].reshape(-1, have.size)[:, cells]
        shares.append(sh)
        snow.append((sh >= 50) & (sh != S.NOT_LAND))
        dates.append(pd.DatetimeIndex(z["dates"])[ok])
        print(f"SNODAS {dates[-1][0].year}: {ok.sum()} days", flush=True)
    D, snow, dates = np.concatenate(D), np.concatenate(snow), dates[0].append(dates[1:])
    D = np.nan_to_num(D, nan=0.0)  # a covered block's rare day without data counts as bare in the percentiles
    slots = S.doy366(dates)
    q = np.zeros((366, 3, cells.size), np.float16)
    freq = np.zeros((366, cells.size), np.uint8)
    for s in range(366):
        w = S.window_mask(slots, s)
        q[s] = np.percentile(D[w].astype(np.float32), [10, 50, 90], axis=0)
        freq[s] = np.rint(100.0 * snow[w].mean(axis=0))
    us_valid = np.zeros(S.SNODAS_MY * S.SNODAS_MX, bool)
    us_valid[cells] = True
    ext = {"us": snow.astype(np.float32) @ area}
    fq = share_normals(np.concatenate(shares), slots)
    arrays = {"snodas_cells": cells.astype(np.int32), "snodas_q": q, "snodas_freq": freq, "snodas_fq": fq}
    meta = {
        "years": [int(dates[0].year), int(dates[-1].year)],
        "days": len(dates),
        "cells": int(cells.size),
        "bands": S.extent_bands(ext, slots, BAND_HALF),
    }
    print(f"SNODAS: {cells.size} blocks of 0.1 degrees covered, {area.sum() / 1e6:.2f} million km2")
    return arrays, meta, us_valid.reshape(S.SNODAS_MY, S.SNODAS_MX)


def build(outdir: str, parts: list[str]) -> None:
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    ims = [p for p in parts if Path(p).name.startswith("ims_")]
    era = [p for p in parts if Path(p).name.startswith("era5_")]
    sno = [p for p in parts if Path(p).name.startswith("snodas_")]
    a3, m3, us_valid = build_snodas(sno)
    a1, m1 = build_ims(ims, us_valid)
    a2, m2 = build_era5(era, us_valid)
    np.savez_compressed(out / "snow_ref.npz", **a1, **a2, **a3)
    meta = {
        "window_days": S.WINDOW,
        "band_days": BAND_HALF,
        "era5_cover_cm": S.ERA5_COVER_CM,
        "snodas_snow_mm": S.SNODAS_SNOW_MM,
        "ims": m1,
        "era5": m2,
        "snodas": m3,
    }
    (out / "snow_ref.json").write_text(json.dumps(meta, separators=(",", ":")))
    print(
        f"wrote {out}/snow_ref.npz + snow_ref.json: IMS {m1['cells']} cells, ERA5 {m2['cells']}, SNODAS {m3['cells']}"
    )


def main() -> int:
    a = sys.argv[1:]
    if a[:1] == ["ims"] and len(a) == 3:
        ims_year(int(a[1]), a[2])
    elif a[:1] == ["snodas"] and len(a) == 3:
        snodas_year(int(a[1]), a[2])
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
