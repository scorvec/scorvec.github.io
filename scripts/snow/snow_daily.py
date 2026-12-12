#!/usr/bin/env python3
"""The snow monitor's daily update (snow.yml): the new IMS, ERA5 and SNODAS days, their maps and the extent series.

    python snow_daily.py --ref REFDIR [--days 45] [--keep 90] [--card]
    python snow_daily.py --check        # stale=true when a run would add a day (the backstop runs skip otherwise)

REFDIR holds snow_ref.npz and snow_ref.json (snow_ref.py, release snow-ref-v1). Each run adds the days not yet in
assets/snow/snow_series.json: IMS and SNODAS through today (NSIDC posts both in the early afternoon UTC), ERA5
through the store's last ERA5T day (about six days back), at most --days back on a first run; a dataset whose series
lacks a region (one added since) starts again from --days back, and a day since --days back that
lacks one of its products' maps (a product added since, or maps of an older look: STYLE) is drawn again. Maps, one per product, region and day, go to
assets/snow/anim/maps (published to the frames branch; --keep days kept):

  ims      IMS snow cover against its 2005-2024 frequency for the date
  imsf     IMS snow fraction (the share of the 24 km cell's land with snow) against its 2005-2024 mean, coloured only
           outside the 10th-90th percentiles
  era5c    ERA5 snow cover (depth >= 5 cm) against its 1991-2020 frequency
  era5d    ERA5 snow depth against its 1991-2020 median, coloured only outside the 10th-90th percentiles
  snodasc  SNODAS snow cover (half the 0.1-degree block's 1 km cells with an inch) against its 2005-2024 frequency
  snodasd  SNODAS snow depth against its 2005-2024 median, as for ERA5
  snodasf  SNODAS snow fraction (the share of the block's 1 km cells with an inch) against its 2005-2024 mean, as imsf

The contiguous US region ("us") is SNODAS's footprint, for every dataset. --card also draws the homepage card's
picture (assets/site/cards/snow.webp) from the run's latest ERA5 depth map of North America.

The extent series also carry NOAA's weekly snow cover record (the Climate Data Record behind the Rutgers series,
1966 on; AWS open data), read again whenever a new file is posted, with its 1991-2020 bands.

A cell's snow is unusual when it was snow-covered on at most 10 % of the normal's days within a week of the date,
its bare ground when it was snow-covered on at least 90 % of them.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import urllib.error
import urllib.request
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
import snowlib as S

OUT = Path("assets/snow")
SERIES = OUT / "snow_series.json"
ANIM = OUT / "anim"
MAPS = ANIM / "maps"
MANIFEST = ANIM / "snow_manifest.json"
SERIES_DAYS = 400
CDR_BUCKET = "https://noaa-cdr-snow-cover-ext-north-pds.s3.amazonaws.com"
CDR_NORMAL = (1991, 2020)
CDR_HALF = 7  # days either side: about two weeks of every year in each band

CARD = Path("assets/site/cards/snow.webp")
PRODUCTS = {
    "ims": ("nh", "na", "us", "eu"),
    "imsf": ("nh", "na", "us", "eu"),
    "era5c": S.REGIONS,
    "era5d": S.REGIONS,
    "snodasc": ("us",),
    "snodasd": ("us",),
    "snodasf": ("us",),
}
TITLE = {
    "ims": "IMS snow cover",
    "imsf": "IMS snow fraction",
    "era5c": "ERA5 snow cover",
    "era5d": "ERA5 snow depth",
    "snodasc": "SNODAS snow cover",
    "snodasd": "SNODAS snow depth",
    "snodasf": "SNODAS snow fraction",
}
SERIES_REGIONS = {"ims": ("nh", "na", "us", "eu"), "era5": S.REGIONS, "snodas": ("us",)}
UNUSUAL_LO, UNUSUAL_HI = 10, 90  # % of the normal's days snow-covered
DEPTH_MIN_CM = 2.0  # smaller departures from the median are not drawn
DEPTH_LV = [-100, -50, -20, -10, -5, -2, 2, 5, 10, 20, 50, 100]
SHARE_MIN = 10  # percentage points: smaller departures of the snow share from its mean are not drawn
SHARE_LV = [-80, -60, -40, -20, -10, 10, 20, 40, 60, 80]
# categories: 0 no data, 1 bare, 2 snow, 3 unusual snow, 4 unusual bare ground
CAT_COLOURS = ["#d3d0c9", "#e7dfcf", "#ffffff", "#274b7a", "#b4541f"]
CAT_LABELS = ["No data", "Bare ground", "Snow", "Snow where it is rare", "Bare where snow is usual"]
OCEAN = "#dfe6ec"
LAND = "#fbfaf7"  # under the departures, which are drawn only outside the usual range
STYLE = 2  # the maps' look: a run that finds maps of another style draws every kept day again


def categories(snow: np.ndarray, freq: np.ndarray) -> np.ndarray:
    c = np.where(snow, 2, 1).astype(np.uint8)
    c[snow & (freq <= UNUSUAL_LO)] = 3
    c[~snow & (freq >= UNUSUAL_HI)] = 4
    return c


# ── maps ─────────────────────────────────────────────────────────────────────────────────────────────────────────


def _crs(region: str):
    import cartopy.crs as ccrs

    if region == "nh":
        return ccrs.Stereographic(90, -80, true_scale_latitude=60, globe=ccrs.Globe(ellipse="WGS84"))
    if region == "na":
        return ccrs.LambertConformal(-100, 45, standard_parallels=(35, 60))
    if region == "us":
        return ccrs.LambertConformal(-96, 39, standard_parallels=(33, 45))
    if region == "eu":
        return ccrs.LambertConformal(75, 50, standard_parallels=(40, 65))
    return ccrs.SouthPolarStereo(-60)


EXTENT = {
    "nh": [-180, 180, 22, 90],
    "na": [-160, -52, 22, 74],
    "us": [-120, -73, 22.5, 50.5],
    "eu": [-12, 162, 28, 76],
    "sh": [-180, 180, -90, -22],
}
WIDTH, DPI = 9.0, 160  # every map: inches across and dots per inch
HEAD, FOOT, SIDE = 0.62, 0.74, 0.06  # inches: the title block, the key under the map, the margin either side
CARD_CENTRE, CARD_HALF = (-98.0, 52.0), 2.0e6  # the card: a square 4000 km across over Canada and the northern US


def _edges(product: str):
    """The cell edges (lat, lon) of a gridded product: ERA5's 0.5-degree cells (2 x 2 blocks of the 0.25 points) or
    SNODAS's 0.1-degree blocks."""
    if product.startswith("snodas"):
        step = S.SNODAS_BLOCK * S.SNODAS_RES
        return S.SNODAS_Y1 - step * np.arange(S.SNODAS_MY + 1), S.SNODAS_X0 + step * np.arange(S.SNODAS_MX + 1)
    return np.clip(90.125 - 0.5 * np.arange(361), -90, 90), 0.5 * np.arange(721) - 0.125


def _frame(region: str) -> tuple[float, float]:
    """A region's map in its projection: the figure's height in inches for WIDTH across, and the map's own height."""
    import cartopy.crs as ccrs
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(4, 4))
    ax = fig.add_axes([0, 0, 1, 1], projection=_crs(region))
    ax.set_extent(EXTENT[region], ccrs.PlateCarree())
    x0, x1, y0, y1 = ax.get_extent()
    plt.close(fig)
    h = (WIDTH - 2 * SIDE) * (y1 - y0) / (x1 - x0)
    return HEAD + h + FOOT, h


def ratios() -> dict[str, float]:
    """Each region's map as width over height, for the page to hold its space before the picture arrives."""
    return {r: round(WIDTH / _frame(r)[0], 4) for r in S.REGIONS}


def render(job) -> str:
    """One map: job = (product, region, date, note, payload[, card]) -> the webp written. With card (a path), the
    homepage card instead: a square crop with no title or key."""
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature
    import house
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import BoundaryNorm, ListedColormap
    from matplotlib.patches import Patch
    from PIL import Image

    product, region, day, normal, payload, *card = job
    house.apply()
    if card:
        fig = plt.figure(figsize=(4.8, 4.8), dpi=100)
        proj = _crs(region)
        ax = fig.add_axes([0, 0, 1, 1], projection=proj)
        cx, cy = proj.transform_point(*CARD_CENTRE, ccrs.PlateCarree())
        ax.set_extent([cx - CARD_HALF, cx + CARD_HALF, cy - CARD_HALF, cy + CARD_HALF], crs=proj)
    else:
        height, h = _frame(region)
        fig = plt.figure(figsize=(WIDTH, height), dpi=DPI)
        ax = fig.add_axes([SIDE / WIDTH, FOOT / height, 1 - 2 * SIDE / WIDTH, h / height], projection=_crs(region))
        ax.set_extent(EXTENT[region], ccrs.PlateCarree())
    ax.set_facecolor(OCEAN)
    cover = product in ("ims", "era5c", "snodasc")
    # the land under the data: grey where a cover map has none, near white under the departures
    ax.add_feature(cfeature.LAND.with_scale("50m"), facecolor=CAT_COLOURS[0] if cover else LAND, edgecolor="none")
    cats = ListedColormap(CAT_COLOURS)
    if product in ("ims", "imsf"):
        h2 = S.IMS_HALF
        ims_crs = ccrs.Stereographic(90, -80, true_scale_latitude=60, globe=ccrs.Globe(ellipse="WGS84"))
        kw = {"extent": [-h2, h2, -h2, h2], "transform": ims_crs, "origin": "upper", "interpolation": "nearest"}
        kw |= {} if region == "nh" else {"regrid_shape": 1400}
        if cover:
            ax.imshow(np.ma.masked_equal(payload, 0), cmap=cats, vmin=-0.5, vmax=4.5, **kw)
        else:
            anom, land = payload
            cmap = plt.get_cmap("BrBG", len(SHARE_LV) + 1)
            norm = BoundaryNorm([-1e4, *SHARE_LV, 1e4], cmap.N)
            ax.imshow(np.ma.masked_where(~land, np.zeros_like(anom)), cmap=ListedColormap([LAND]), **kw)
            pm = ax.imshow(np.ma.masked_invalid(anom), cmap=cmap, norm=norm, **kw)
    else:
        lat_e, lon_e = _edges(product)
        kw = {"transform": ccrs.PlateCarree(), "rasterized": True}
        if cover:
            ax.pcolormesh(lon_e, lat_e, np.ma.masked_equal(payload, 0), cmap=cats, vmin=-0.5, vmax=4.5, **kw)
        else:
            anom, land = payload
            lv = SHARE_LV if product.endswith("f") else DEPTH_LV
            cmap = plt.get_cmap("BrBG", len(lv) + 1)
            norm = BoundaryNorm([-1e4, *lv, 1e4], cmap.N)
            ax.pcolormesh(
                lon_e, lat_e, np.ma.masked_where(~land, np.zeros_like(anom)), cmap=ListedColormap([LAND]), **kw
            )
            pm = ax.pcolormesh(lon_e, lat_e, np.ma.masked_invalid(anom), cmap=cmap, norm=norm, **kw)
    ax.add_feature(cfeature.LAKES.with_scale("50m"), facecolor=OCEAN, edgecolor="none")
    ax.add_feature(cfeature.COASTLINE.with_scale("50m"), lw=0.5, edgecolor="#6f6b64")
    if region in ("na", "us", "eu"):
        ax.add_feature(cfeature.BORDERS.with_scale("50m"), lw=0.45, edgecolor="#8a857c")
    if region in ("na", "us"):
        ax.add_feature(cfeature.STATES.with_scale("50m"), lw=0.3, edgecolor="#a8a39a")
    if card:
        ax.spines["geo"].set_visible(False)
        png = Path(card[0]).with_suffix(".png")
        fig.savefig(png, dpi=100)
        plt.close(fig)
        Image.open(png).convert("RGB").save(card[0], "WEBP", quality=80, method=6)
        png.unlink()
        return str(card[0])
    ax.spines["geo"].set_edgecolor(house.EDGE)
    x = SIDE / WIDTH
    fig.text(x, 1 - 0.08 / height, f"{TITLE[product]}, {pd.Timestamp(day):%-d %b %Y}", fontsize=13, fontweight=600,
             color=house.INK, ha="left", va="top")  # fmt: skip
    fig.text(x, 1 - 0.37 / height, normal, fontsize=9.5, color=house.MUTED, ha="left", va="top")
    if cover:
        handles = [
            Patch(facecolor=CAT_COLOURS[k], edgecolor="#9a958c", lw=0.5, label=CAT_LABELS[k]) for k in (2, 1, 3, 4, 0)
        ]
        fig.legend(handles=handles, loc="center", ncol=5, frameon=False, fontsize=9.5, columnspacing=1.4,
                   handlelength=1.4, bbox_to_anchor=(0.5, 0.5 * FOOT / height))  # fmt: skip
    else:
        lv, label = (
            (SHARE_LV, "Snow-covered share against its mean for the date, percentage points")
            if product.endswith("f")
            else (DEPTH_LV, "Snow depth against the median for the date, cm")
        )
        cax = fig.add_axes([0.14, (FOOT - 0.2) / height, 0.72, 0.13 / height])
        cb = fig.colorbar(pm, cax=cax, orientation="horizontal", ticks=lv, extend="neither")
        cb.ax.set_xticklabels([f"{v:+d}" for v in lv])
        cb.set_label(label, fontsize=9.5)
        cb.outline.set_edgecolor(house.EDGE)
        house.spaced(cb.ax.xaxis)
    house.clear(fig, DPI)
    out = MAPS / f"{product}_{region}_{pd.Timestamp(day):%Y%m%d}.webp"
    png = out.with_suffix(".png")
    fig.savefig(png, dpi=DPI)
    plt.close(fig)
    Image.open(png).convert("RGB").save(out, "WEBP", quality=82, method=6)
    png.unlink()
    return out.name


# ── the days ─────────────────────────────────────────────────────────────────────────────────────────────────────


def _load(path: Path, default):
    try:
        return json.loads(path.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return default


def _append(series: dict, key: str, day, ext: dict) -> None:
    d = series.setdefault(key, {"dates": []})
    ds = pd.Timestamp(day).strftime("%Y-%m-%d")
    if ds in d["dates"]:
        return
    d["dates"].append(ds)
    for r, v in ext.items():
        d.setdefault(r, []).append(round(float(v)))
    order = np.argsort(d["dates"])[-SERIES_DAYS:]
    for k in list(d):
        d[k] = [d[k][i] for i in order]


def cdr_update(old: dict) -> dict | None:
    """NOAA's weekly record as region extents (km2) for every week, or None when the posted file is the one read
    last time."""
    import tempfile

    import xarray as xr

    keys = re.findall(r"<Key>(data/[^<]+\.nc)</Key>", S.fetch(f"{CDR_BUCKET}/?list-type=2&prefix=data/").decode())
    if not keys:
        raise SystemExit("no weekly snow cover file in the bucket")
    key = sorted(keys)[-1]
    if old.get("key") == key:
        return None
    with tempfile.NamedTemporaryFile(suffix=".nc") as f:
        f.write(S.fetch(f"{CDR_BUCKET}/{key}"))
        f.flush()
        with xr.open_dataset(f.name) as ds:
            land = ds.land.values == 1
            area = ds.area.values.astype(np.float64)
            masks = S.region_masks(ds.latitude.values, ds.longitude.values)
            sce = ds.snow_cover_extent.values == 1
            dates = pd.DatetimeIndex(ds.time.values)
    out = {"key": key, "dates": dates.strftime("%Y-%m-%d").tolist()}
    for r in ("nh", "na", "eu"):
        m = masks[r] & land
        out[r] = np.rint(sce[:, m].astype(np.float32) @ area[m]).astype(int).tolist()
    print(f"weekly record {key}: {len(dates)} weeks, {dates[0]:%Y-%m-%d} to {dates[-1]:%Y-%m-%d}")
    return out


def cdr_bands(cdr: dict) -> dict:
    dates = pd.DatetimeIndex(cdr["dates"])
    keep = (dates.year >= CDR_NORMAL[0]) & (dates.year <= CDR_NORMAL[1])
    ext = {r: np.asarray(cdr[r], float)[keep] for r in ("nh", "na", "eu")}
    return S.extent_bands(ext, S.doy366(dates[keep]), CDR_HALF)


def _depth_grid(depth, q, cells, size):
    """A day's depth departure from the median on the full grid, NaN unless outside the 10th-90th percentiles by
    DEPTH_MIN_CM or more."""
    p10, p50, p90 = q.astype(np.float32)
    anom = depth - p50
    show = ((depth < p10) | (depth > p90)) & (np.abs(anom) >= DEPTH_MIN_CM)
    grid = np.full(size, np.nan, np.float32)
    grid[cells[show]] = anom[show]
    return grid


def _share_grid(sh, fq, cells, size):
    """A day's snow share departure from the normal's mean (percentage points) on the full grid, NaN unless the share
    is outside the normal's 10th-90th percentiles and SHARE_MIN or more from the mean."""
    p10, mean, p90 = fq.astype(np.float32)
    x = sh.astype(np.float32)
    anom = x - mean
    ok = (sh != S.NOT_LAND) & (fq[0] != S.NOT_LAND)
    show = ok & ((x < p10) | (x > p90)) & (np.abs(anom) >= SHARE_MIN)
    grid = np.full(size, np.nan, np.float32)
    grid[cells[show]] = anom[show]
    return grid


def _days(done: list, first, last, products) -> pd.DatetimeIndex:
    """The days a dataset's loop reads: those after its series' last day (from `first` on a first run), and those
    since `first` lacking a map of one of `products` (a product added since)."""
    new = pd.Timestamp(done[-1]) + pd.Timedelta(days=1) if done else first
    have = {f.stem for f in MAPS.glob("*.webp")}
    return pd.DatetimeIndex(
        [
            d
            for d in pd.date_range(first, last)
            if d >= new or any(f"{p}_{r}_{d:%Y%m%d}" not in have for p in products for r in PRODUCTS[p])
        ]
    )


def run(refdir: str, days: int, keep: int, card: bool = False) -> None:
    MAPS.mkdir(parents=True, exist_ok=True)
    if _load(MANIFEST, {}).get("style") != STYLE:  # maps of an older look: every kept day is drawn again
        for f in MAPS.glob("*.webp"):
            f.unlink()
    ref = np.load(Path(refdir) / "snow_ref.npz")
    meta = json.loads((Path(refdir) / "snow_ref.json").read_text())
    store = _load(SERIES, {})
    series = store.get("datasets", {})
    for k in set(series) - set(SERIES_REGIONS) - {"cdr"}:  # a dataset retired since
        print(f"{k}: no longer kept, its series dropped")
        del series[k]
    for k, regions in SERIES_REGIONS.items():  # a region added since: that dataset's series starts again
        if k in series and set(regions) - set(series[k]):
            print(f"{k}: the series lacks {sorted(set(regions) - set(series[k]))}, starting it again")
            del series[k]
    us_valid = np.zeros(S.SNODAS_MY * S.SNODAS_MX, bool)
    us_valid[ref["snodas_cells"]] = True
    us_valid = us_valid.reshape(S.SNODAS_MY, S.SNODAS_MX)
    today = pd.Timestamp(datetime.now(UTC).date())
    first = today - pd.Timedelta(days=days)
    jobs = []
    usual = "Coloured where outside the 10th–90th percentiles of {}–{} for the date"

    # IMS
    _, lat, lon, area = S.ims_grid()
    cells = ref["ims_cells"]
    masks = S.region_masks(lat.ravel()[cells], lon.ravel()[cells], us_valid)
    a = area.ravel()[cells]
    y0, y1 = meta["ims"]["years"]
    ims_fq = ref["ims_fq"]
    ims_land = np.zeros(S.IMS_M * S.IMS_M, bool)
    ims_land[cells] = True
    for day in _days(series.get("ims", {}).get("dates", []), first, today, ("ims", "imsf")):
        share = S.ims_day(day)
        if share is None:
            print(f"IMS {day:%Y-%m-%d}: no file yet")
            continue
        sh = share.ravel()[cells]
        snow = (sh >= 50) & (sh != S.NOT_LAND)
        cat = np.zeros(S.IMS_M * S.IMS_M, np.uint8)
        cat[cells] = categories(snow, ref["ims_freq"][S.doy366([day])[0]])
        cat[cells[sh == S.NOT_LAND]] = 0
        _append(series, "ims", day, {r: a[m & snow].sum() for r, m in masks.items() if r != "sh"})
        note = f"Against how often each cell had snow in {y0}–{y1}"
        jobs += [("ims", region, day, note, cat.reshape(S.IMS_M, S.IMS_M)) for region in PRODUCTS["ims"]]
        grid = _share_grid(sh, ims_fq[S.doy366([day])[0]], cells, S.IMS_M * S.IMS_M)
        note = "Share of each 24 km cell's land with snow. " + usual.format(y0, y1)
        payload = (grid.reshape(S.IMS_M, S.IMS_M), ims_land.reshape(S.IMS_M, S.IMS_M))
        jobs += [("imsf", region, day, note, payload) for region in PRODUCTS["imsf"]]
        print(f"IMS {day:%Y-%m-%d}: {snow.mean():.1%} of the land snow-covered")

    # ERA5
    ds = S.era5_open()
    stop = pd.Timestamp(ds.attrs.get("valid_time_stop_era5t") or ds.attrs["valid_time_stop"])
    idx, elat, elon, earea = (ref[k] for k in ("era5_idx", "era5_lat", "era5_lon", "era5_area"))
    emasks = S.region_masks(elat, elon, us_valid)
    e0, e1 = meta["era5"]["years"]
    land = np.zeros(360 * 720, bool)
    land[idx] = True
    land = land.reshape(360, 720)
    card_job = None
    for day in _days(series.get("era5", {}).get("dates", []), first, stop, ("era5c", "era5d")):
        depth = S.era5_day(ds, idx, day)
        s = S.doy366([day])[0]
        snow = depth >= S.ERA5_COVER_CM
        _append(series, "era5", day, {r: earea[m & snow].sum() for r, m in emasks.items()})
        cat = np.zeros(360 * 720, np.uint8)
        cat[idx] = categories(snow, ref["era5_freq"][s])
        grid = _depth_grid(depth, ref["era5_q"][s], idx, 360 * 720)
        card_job = ("era5d", "na", day, "", (grid.reshape(360, 720), land), CARD)
        for region in PRODUCTS["era5c"]:
            jobs.append(
                ("era5c", region, day, f"Depth of 5 cm or more, against how often in {e0}–{e1}", cat.reshape(360, 720))
            )
            jobs.append(("era5d", region, day, usual.format(e0, e1), (grid.reshape(360, 720), land)))
        print(f"ERA5 {day:%Y-%m-%d}: {snow.mean():.1%} of the kept land snow-covered")

    # SNODAS
    scells = ref["snodas_cells"]
    sarea = S.snodas_grid()[2].ravel()[scells]
    n0, n1 = meta["snodas"]["years"]
    snodas_fq = ref["snodas_fq"]
    nsize = S.SNODAS_MY * S.SNODAS_MX
    for day in _days(series.get("snodas", {}).get("dates", []), first, today, ("snodasc", "snodasd", "snodasf")):
        got = S.snodas_day(day)
        if got is None:
            print(f"SNODAS {day:%Y-%m-%d}: no file yet")
            continue
        depth = got[0].ravel()[scells]  # NaN on a block's rare day without data: no departure drawn
        sh = got[1].ravel()[scells]
        snow = (sh >= 50) & (sh != S.NOT_LAND)
        s = S.doy366([day])[0]
        _append(series, "snodas", day, {"us": sarea[snow].sum()})
        cat = np.zeros(nsize, np.uint8)
        cat[scells] = categories(snow, ref["snodas_freq"][s])
        cat[scells[sh == S.NOT_LAND]] = 0
        grid = _depth_grid(depth, ref["snodas_q"][s], scells, nsize)
        shape = (S.SNODAS_MY, S.SNODAS_MX)
        jobs.append(("snodasc", "us", day, f"An inch or more, against how often in {n0}–{n1}", cat.reshape(shape)))
        jobs.append(("snodasd", "us", day, usual.format(n0, n1), (grid.reshape(shape), us_valid)))
        fgrid = _share_grid(sh, snodas_fq[s], scells, nsize)
        note = "Share of each 0.1° block's 1 km cells with an inch. " + usual.format(n0, n1)
        jobs.append(("snodasf", "us", day, note, (fgrid.reshape(shape), us_valid)))
        print(f"SNODAS {day:%Y-%m-%d}: {snow.mean():.1%} of the contiguous US snow-covered")
    if card:
        if card_job is None:
            raise SystemExit("--card: no new ERA5 day in this run to draw it from")
        jobs.append(card_job)

    cdr = cdr_update(series.get("cdr", {}))
    if cdr is not None:
        series["cdr"] = cdr
        store.setdefault("bands", {})["cdr"] = cdr_bands(cdr)

    if jobs:
        import cartopy.feature as cfeature

        for f in (
            cfeature.LAND,
            cfeature.LAKES,
            cfeature.COASTLINE,
            cfeature.BORDERS,
            cfeature.STATES,
        ):  # fetch Natural Earth once, before the workers race
            list(f.with_scale("50m").geometries())
        with ProcessPoolExecutor(os.cpu_count()) as ex:
            for name in ex.map(render, jobs, chunksize=2):
                print("  ", name)

    # keep the last `keep` days of maps; the manifest lists what is there
    cut = (today - pd.Timedelta(days=keep)).strftime("%Y%m%d")
    have = {}
    for f in sorted(MAPS.glob("*.webp")):
        product, region, d = f.stem.split("_")
        if d < cut or product not in PRODUCTS:  # too old, or a product retired since
            f.unlink()
            continue
        have.setdefault(product, {}).setdefault(region, []).append(d)
    manifest = {
        "dir": "maps",
        "style": STYLE,
        "ratio": ratios(),
        "updated": datetime.now(UTC).strftime("%Y-%m-%dT%H:%MZ"),
        "products": {
            p: {"regions": list(PRODUCTS[p]), "dates": sorted(set().union(*have.get(p, {}).values()))} for p in PRODUCTS
        },
    }
    old = _load(MANIFEST, {})
    if "frames_sha" in old:
        manifest["frames_sha"] = old["frames_sha"]
    MANIFEST.write_text(json.dumps(manifest, separators=(",", ":")))
    store = {
        "updated": manifest["updated"],
        "years": {k: meta[k]["years"] for k in ("ims", "era5", "snodas")} | {"cdr": list(CDR_NORMAL)},
        "bands": {k: meta[k]["bands"] for k in ("ims", "era5", "snodas")} | {"cdr": store.get("bands", {}).get("cdr")},
        "datasets": series,
    }
    SERIES.write_text(json.dumps(store, separators=(",", ":")))
    last = {k: series.get(k, {}).get("dates", ["-"])[-1] for k in ("ims", "era5", "snodas")}
    print(f"{len(jobs)} maps; series through IMS {last['ims']}, ERA5 {last['era5']}, SNODAS {last['snodas']}")


def stale() -> bool:
    """Whether a run would add anything: today's IMS or SNODAS file is posted but not in the series, or the store's
    ERA5T runs past the series' last ERA5 day. Reads only the series, two or three headers and the store's
    attributes."""
    series = _load(SERIES, {}).get("datasets", {})
    today = pd.Timestamp(datetime.now(UTC).date())

    def posted(urls) -> bool:
        for url in urls:
            try:
                req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": S.UA})
                with urllib.request.urlopen(req, timeout=30):
                    return True
            except urllib.error.URLError:
                continue
        return False

    for k, urls in (
        ("ims", [S.IMS_URL.format(y=today.year, doy=today.dayofyear, v=v) for v in S.IMS_VERSIONS]),
        ("snodas", [S.SNODAS_URL.format(d=today)]),
    ):
        have = series.get(k, {}).get("dates", [])
        if (not have or pd.Timestamp(have[-1]) < today) and posted(urls):
            return True
    attrs = json.loads(S.fetch(S.ARCO.replace("gs://", "https://storage.googleapis.com/") + "/.zattrs"))
    era5 = series.get("era5", {}).get("dates", [])
    stop = pd.Timestamp(attrs.get("valid_time_stop_era5t") or attrs["valid_time_stop"])
    return not era5 or pd.Timestamp(era5[-1]) < stop


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--check", action="store_true", help="print stale=true|false (nothing is written)")
    ap.add_argument("--ref")
    ap.add_argument("--days", type=int, default=45)
    ap.add_argument("--keep", type=int, default=90)
    ap.add_argument("--card", action="store_true", help=f"also draw the homepage card picture ({CARD})")
    a = ap.parse_args()
    if a.check:
        print(f"stale={'true' if stale() else 'false'}")
        return 0
    if not a.ref:
        ap.error("--ref is required")
    run(a.ref, a.days, a.keep, a.card)
    return 0


if __name__ == "__main__":
    sys.exit(main())
