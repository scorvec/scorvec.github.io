#!/usr/bin/env python3
"""The El Niño monitor's sea-surface temperature maps from the other daily records (enso.html#sstmaps): MUR, CMC,
OSTIA, the microwave-only analysis of Remote Sensing Systems and GIOPS, drawn as the OISST loops are, and a blend.

cells     every record on OISST's 0.25° cells: the area-weighted mean of the record's points in a cell, where half the
          cell or more is water in the record
fields    release sst-records-v1, <record>_maps.npz: the last 90 days, in hundredths of a degree. The newest week of the
          records in NASA's archive is read again each run, since a day's first analysis can be replaced
normal    OISST's 1991-2020 normal for the day plus, by calendar month, the record's mean difference from OISST over the
          record's own months within 1991-2020 (eight years or more): its own normal over those years, moved to all
          thirty by OISST. <record>_normal.npz, read once (`past`, then `normal`). OSTIA's past is its reprocessed
          record, the microwave analysis's starts in 2003, when it first reached the poles. GIOPS has no past years
          and is set against OISST's normal
blend     the plain mean of OISST, MUR, CMC, OSTIA and the microwave analysis, cell by cell, where three or more of
          them have a value on the day: of their temperatures, and of their anomalies, each against its own normal
index     assets/sst/data/sst_blend.json: the blend's daily Niño-3.4, the plain mean of the records' own box means on
          the days three or more of them have (a day some have not yet moves from the day before by the mean change
          of those that have both), with each record's beside it. Days in the loop are worked out again
          when a record's day changes; older days are kept (the store's blend_index.json), and `index-past` reads
          the days before the loop from the archives, once
frames    assets/sst/anim/<record>_<field>/D<yyyymmdd>.webp (frames store), drawn for the days whose field, normal or
          drawing code is new; manifest assets/sst/anim/sstsrc_manifest.json
tiles     the same days, and OISST's, as data for the map drawn in the browser (assets/sstmap.js): assets/sst/maps/
          <record>/a<yyyymmdd>.webp the anomaly and t<yyyymmdd>.webp the temperature, 50 steps to the degree in the red
          and green bytes (0: no value), north at the top, with a half-resolution copy of each (_h); written for the
          days that are new or changed, listed with the colour ladders in assets/sst/data/sstmap.json. The
          files of days that left the loop are named in --prune

  python scripts/sst/sst_sources.py update --ref DIR
  python scripts/sst/sst_sources.py draw --ref DIR
  python scripts/sst/sst_sources.py tiles --ref DIR --prune FILE
  python scripts/sst/sst_sources.py index --ref DIR
  python scripts/sst/sst_sources.py index-past --ref DIR --first 2026-01-01 --out FILE
  python scripts/sst/sst_sources.py past --record cmc --years 1991 1997 --out DIR      # one part, for `normal`
  python scripts/sst/sst_sources.py normal --ref DIR --parts DIR
"""

from __future__ import annotations

import argparse
import datetime as dt
import functools
import hashlib
import importlib.util
import json
import sys
import tempfile
import time
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pyproj  # noqa: F401  (before any netCDF library)
import xarray as xr

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "lib"))
sys.path.insert(0, str(HERE))
from sst_records import FILES, GHRSST, GIOPS_FIRST, ROOT, get, ghrsst_fields, giops_field, load

ANIM = ROOT / "assets" / "sst" / "anim"
MANIFEST = ANIM / "sstsrc_manifest.json"
TILES = ROOT / "assets" / "sst" / "maps"
INDEX = ROOT / "assets" / "sst" / "data" / "sstmap.json"
SERIES = ROOT / "assets" / "sst" / "data" / "sst_blend.json"
NINO34 = (-5, 5, 190, 240)  # south, north, west, east
FULL = 0.9  # of the box a record must fill for its mean to count
PER, LOW, WRITER = (
    50,
    {"a": -20.0, "t": -5.0},
    1,
)  # a tile's steps to the degree and lowest values; the writer's version
DAYS, REVISIT, GIOPS_KEPT = (
    90,
    7,
    55,
)  # the loop; days a first analysis may still be replaced; days GIOPS's server holds
STEP = 0.25
OLAT, OLON = np.arange(-90 + STEP / 2, 90, STEP), np.arange(STEP / 2, 360, STEP)
EMPTY = -32768
BASE, LEAST = ("1991", "2020"), 8  # the normal's years; the fewest of them a calendar month needs
MONTH_DAYS = 20  # a month of the past counts with this many days
NAMES = {"mur": "MUR", "cmc": "CMC", "ostia": "OSTIA", "mw": "RSS microwave", "giops": "GIOPS"}
BLEND, BLEND_LEAST = ("oisst", "mur", "cmc", "ostia", "mw"), 3  # the blend's records; the fewest a cell or a day needs
BLEND_SOURCE = "Equal-weight mean of OISST, MUR, CMC, OSTIA and RSS microwave, 0.25°"
SOURCES = {
    "oisst": "NOAA OISST v2.1 daily, 0.25°",
    "mur": "NASA JPL MUR v4.2 daily, 0.25°",
    "cmc": "CMC daily analysis, 0.1° on 0.25° cells",
    "ostia": "Met Office OSTIA daily analysis, 0.05° on 0.25° cells",
    "mw": "Remote Sensing Systems daily analysis of microwave radiometers alone, 0.25°",
    "giops": "ECCC GIOPS ocean analysis, 0.5 m, on 0.25° cells",
}
COLLECTIONS = GHRSST | {  # the records read for these maps alone: PO.DAAC collections and their first years here
    "ostia": (("OSTIA-UKMO-L4-GLOB-REP-v2.0", 1991), ("OSTIA-UKMO-L4-GLOB-v2.0", 2024)),
    "mw": (("MW_OI-REMSS-L4-GLOB-v5.1", 2003),),
}
DRAWN_BY = ("sst_sources.py", "sst-roni.py", "mapstyle.py", "../lib/house.py")


# ---- OISST's cells ---------------------------------------------------------------------------------------------------


def overlap(points, first: float, n: int, period: float = 0.0):
    """Sparse (cell, point) weights: the length of each point's interval inside each of `n` cells from `first`."""
    from scipy.sparse import coo_matrix

    points = np.asarray(points, float)
    half = float(np.median(np.abs(np.diff(points)))) / 2
    rows, cols, vals = [], [], []
    for j, p in enumerate(points):
        for shift in (-period, 0.0, period) if period else (0.0,):
            a, b = p - half + shift, p + half + shift
            for k in range(max(int(np.floor((a - first) / STEP)), 0), min(int(np.ceil((b - first) / STEP)), n)):
                w = min(b, first + (k + 1) * STEP) - max(a, first + k * STEP)
                if w > 1e-9:
                    rows.append(k)
                    cols.append(j)
                    vals.append(w)
    return coo_matrix((vals, (rows, cols)), shape=(n, points.size)).tocsr()


class Cells:
    """A record's grid averaged onto OISST's cells."""

    def __init__(self, lat, lon):
        self.rows, self.cols = overlap(lat, -90.0, OLAT.size), overlap(lon, 0.0, OLON.size, 360.0)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        ok = np.isfinite(x)
        total = self.cols @ (self.rows @ np.where(ok, x, 0.0)).T
        water = self.cols @ (self.rows @ ok.astype("f8")).T
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(water >= STEP * STEP / 2, total / water, np.nan).T.astype("f4")


def pack(x: np.ndarray, per_degree: int) -> np.ndarray:
    with np.errstate(invalid="ignore"):
        return np.where(np.isfinite(x), np.round(x * per_degree), EMPTY).astype("i2")


def unpack(p: np.ndarray, per_degree: int) -> np.ndarray:
    return np.where(p == EMPTY, np.nan, p / per_degree).astype("f4")


# ---- the last 90 days ------------------------------------------------------------------------------------------------


class Maps:
    """The newest days of one record on OISST's cells, in hundredths of a degree."""

    def __init__(self, path: Path):
        z = load(path)
        self.path, self.changed = path, False
        self.days = dict(zip(z["days"].tolist(), z["sst"], strict=True)) if z else {}

    def put(self, day: str, x: np.ndarray) -> None:
        p = pack(x, 100)
        if day not in self.days or not np.array_equal(self.days[day], p):
            self.days[day], self.changed = p, True

    def save(self) -> None:
        kept = sorted(self.days)[-DAYS:]
        if kept and (self.changed or len(kept) < len(self.days)):
            self.days = {d: self.days[d] for d in kept}
            np.savez_compressed(self.path, days=np.array(kept), sst=np.stack([self.days[d] for d in kept]))
        print(f"{self.path.name}: {len(kept)} days to {kept[-1] if kept else 'none'}", flush=True)


def update(ref: Path) -> None:
    today = dt.datetime.now(dt.UTC).date()
    first = today - dt.timedelta(DAYS + 1)

    def ghrsst(name: str, held: Maps) -> None:
        settled = {d for d in held.days if d < f"{today - dt.timedelta(REVISIT)}"}
        cells = None
        for d, lat, lon, x in ghrsst_fields(COLLECTIONS[name][-1][0], first, today, settled):
            cells = cells or Cells(lat, lon)
            held.put(d, cells(x))

    def giops(held: Maps) -> None:
        cells = None
        for k in range(GIOPS_KEPT, -1, -1):
            day = today - dt.timedelta(k)
            if day < GIOPS_FIRST or f"{day}" in held.days:
                continue
            try:
                lat, lon, x = giops_field(day)
            except (OSError, FileNotFoundError) as e:
                print(f"GIOPS {day}: {type(e).__name__}", flush=True)
                continue
            cells = cells or Cells(lat, lon)
            held.put(f"{day}", cells(x))

    for name in NAMES:
        held = Maps(ref / f"{name}_maps.npz")
        try:
            giops(held) if name == "giops" else ghrsst(name, held)
        except Exception as e:  # one source down must not stop the others, nor lose the days already read
            print(f"::warning::{NAMES[name]} maps did not update: {type(e).__name__}: {e}", flush=True)
        held.save()


# ---- the normal ------------------------------------------------------------------------------------------------------


def past(out: Path, name: str, y0: int, y1: int) -> None:
    """<record>_past_<year>.npz: the record's monthly means on OISST's cells for these years within the base period."""
    collection = [c for c, since in COLLECTIONS[name] if since <= y0][-1]
    a, b = dt.date(max(y0, int(BASE[0])), 1, 1), dt.date(min(y1, int(BASE[1])), 12, 31)
    months, cells, now, total, n = {}, None, None, None, None

    def close() -> None:
        with np.errstate(invalid="ignore", divide="ignore"):
            months[f"m{now}"] = pack(np.where(n >= MONTH_DAYS, total / n, np.nan), 500)
        print(f"{name} {now}: {int(n.max())} days", flush=True)

    for d, lat, lon, x in ghrsst_fields(collection, a, b, strict=True):
        cells = cells or Cells(lat, lon)
        if d[:7] != now:
            if now:
                close()
            now, total, n = d[:7], np.zeros((OLAT.size, OLON.size)), np.zeros((OLAT.size, OLON.size), "i2")
        on = cells(x)
        ok = np.isfinite(on)
        total += np.where(ok, on, 0.0)
        n += ok
    if now:
        close()
    np.savez_compressed(out / f"{name}_past_{y0}.npz", **months)


def normal(ref: Path, parts: Path) -> None:
    """<record>_normal.npz of each record with parts: by calendar month, its mean difference from OISST over its months."""
    with tempfile.TemporaryDirectory() as t, xr.open_dataset(get(FILES["oisst"], Path(t) / "oisst.nc")) as ds:
        oi = ds["sst"].sel(time=slice(*BASE))
        if not (np.allclose(oi["lat"], OLAT) and np.allclose(oi["lon"], OLON)):
            raise SystemExit("OISST's monthly file is not on the cells expected")
        at = {f"{m}"[:7]: k for k, m in enumerate(oi["time"].values.astype("datetime64[M]"))}
        for name in COLLECTIONS:
            own = {}
            for f in sorted(parts.rglob(f"{name}_past_*.npz")):
                own |= {k[1:]: v for k, v in load(f).items()}
            own = {m: v for m, v in own.items() if m in at}
            if not own:
                continue
            gap = np.full((12, OLAT.size, OLON.size), np.nan, "f4")
            for k in range(12):
                held = [m for m in sorted(own) if int(m[5:]) == k + 1]
                a = np.stack([unpack(own[m], 500) for m in held])
                b = oi.isel(time=[at[m] for m in held]).values
                ok = np.isfinite(a) & np.isfinite(b)
                n = ok.sum(0)
                with np.errstate(invalid="ignore", divide="ignore"):
                    gap[k] = np.where(n >= LEAST, np.where(ok, a - b, 0.0).sum(0) / n, np.nan)
            np.savez_compressed(ref / f"{name}_normal.npz", gap=pack(gap, 1000), months=np.array(sorted(own)))
            print(
                f"{name}: {len(own)} months, {min(own)} to {max(own)}; mean difference from OISST "
                f"{np.nanmean(gap):+.3f} °C, {np.isfinite(gap).mean():.0%} of the cells",
                flush=True,
            )


def gap_on(day: dt.date, gap: np.ndarray) -> np.ndarray:
    """The record's difference from OISST's normal on a day: the calendar months' values, joined mid-month to mid-month."""

    def mid(y: int, m: int) -> float:
        a, b = dt.date(y, m, 1), dt.date(y + (m == 12), m % 12 + 1, 1)
        return (a.toordinal() + b.toordinal()) / 2

    y, t = day.year, day.toordinal() + 0.5
    marks = [(mid(y - 1, 12), 11), *((mid(y, m), m - 1) for m in range(1, 13)), (mid(y + 1, 1), 0)]
    k = max(i for i, (x, _) in enumerate(marks[:-1]) if x <= t)
    (x0, m0), (x1, m1) = marks[k], marks[k + 1]
    w = (t - x0) / (x1 - x0)
    return (1 - w) * gap[m0] + w * gap[m1]


# ---- a day of a record, and of the blend ------------------------------------------------------------------------------


def day_of(days: dict, gap: np.ndarray | None, d: str) -> tuple:
    """(temperature, anomaly) of a record's day: against OISST's normal plus the record's difference from it."""
    import oisst9120

    t = unpack(days[d], 100)
    normal = oisst9120.clim_for([np.datetime64(d)]).values[0]
    if gap is not None:
        normal = normal + gap_on(dt.date.fromisoformat(d), gap)
    return t, t - normal


def blend_days(members: dict) -> list:
    """The newest days that enough of the blend's records hold."""
    every = sorted({d for days, _ in members.values() for d in days})
    return [d for d in every if sum(d in days for days, _ in members.values()) >= BLEND_LEAST][-DAYS:]


def blend_of(members: dict, d: str) -> tuple:
    """(temperature, anomaly) of the blend's day: the records' plain mean in each cell that enough of them fill."""
    parts = [day_of(days, gap, d) for days, gap in members.values() if d in days]
    out = []
    for k in (0, 1):
        x = np.stack([p[k] for p in parts])
        ok = np.isfinite(x)
        n = ok.sum(0)
        with np.errstate(invalid="ignore", divide="ignore"):
            out.append(np.where(n >= BLEND_LEAST, np.where(ok, x, 0.0).sum(0) / n, np.nan).astype("f4"))
    return tuple(out)


def blend_stamp(members: dict, d: str, start: int) -> int:
    """A checksum of everything a blend's day is made from."""
    for name in sorted(members):
        days, gap = members[name]
        if d in days:
            start = zlib.crc32(days[d].tobytes(), zlib.crc32(b"" if gap is None else gap.tobytes(), start))
    return start


# ---- the blend's daily Niño-3.4 -----------------------------------------------------------------------------------------


def nino34(a: np.ndarray) -> float | None:
    """The box's area-weighted mean of a field on OISST's cells; none where the field fills too little of it."""
    south, north, west, east = NINO34
    rows, cols = (south <= OLAT) & (north >= OLAT), (west <= OLON) & (east >= OLON)
    x = a[np.ix_(rows, cols)]
    weight = np.cos(np.radians(OLAT[rows]))[:, None] * np.ones(cols.sum())
    ok = np.isfinite(x)
    if ok.mean() < FULL:
        return None
    return round(float((x[ok] * weight[ok]).sum() / weight[ok].sum()), 3)


def level(dates: list, each: dict) -> list:
    """The blend's Niño-3.4 by day: the plain mean of the records where all have the day; on a day some have not, the
    day before's value moved by the mean change of the records with both days, so that a late record does not shift
    the level. A day with no such neighbour keeps the plain mean of what it has."""
    out = []
    for k, d in enumerate(dates):
        got = [each[n][k] for n in each if each[n][k] is not None]
        plain = sum(got) / len(got)
        next_day = k and f"{dt.date.fromisoformat(dates[k - 1]) + dt.timedelta(1)}" == d
        both = (
            [each[n][k] - each[n][k - 1] for n in each if None not in (each[n][k], each[n][k - 1])] if next_day else []
        )
        partial = len(got) < len(each) and len(both) >= BLEND_LEAST
        out.append(round(out[-1] + sum(both) / len(both) if partial else plain, 3))
    return out


def blend_members(ref: Path) -> dict:
    """{record: (its days, its difference from OISST's normal)} of the blend's records that can be set against a normal."""
    members = {"oisst": ({d: pack(x, 100) for d, x in oisst_days().items()}, None)}
    for name in BLEND[1:]:
        days, z = Maps(ref / f"{name}_maps.npz").days, load(ref / f"{name}_normal.npz")
        if days and z:
            members[name] = days, unpack(z["gap"], 1000)
    return members


def index(ref: Path) -> None:
    store = ref / "blend_index.json"
    held = json.loads(store.read_text())["days"] if store.exists() else {}
    past = ref / "blend_past.json"
    if past.exists():  # the days read from the archives, where the loop has not since worked a record's day out
        for d, row in json.loads(past.read_text())["days"].items():
            mine = held.setdefault(d, {"of": {}, "v": {}})
            mine["v"] = row["v"] | mine["v"]
    members = blend_members(ref)
    fresh = 0
    for name, (days, gap) in members.items():
        base = zlib.crc32(b"" if gap is None else gap.tobytes())
        for d in sorted(days):
            row = held.setdefault(d, {"of": {}, "v": {}})
            stamp = f"{zlib.crc32(days[d].tobytes(), base):08x}"
            if row["of"].get(name) != stamp:
                row["of"][name], row["v"][name] = stamp, nino34(day_of(days, gap, d)[1])
                fresh += 1
    store.write_text(json.dumps({"days": {d: held[d] for d in sorted(held)}}, separators=(",", ":")) + "\n")
    dates, count, each = [], [], {n: [] for n in BLEND}
    for d in sorted(held):
        v = {n: held[d]["v"].get(n) for n in BLEND}
        got = [x for x in v.values() if x is not None]
        if len(got) < BLEND_LEAST:
            continue
        dates.append(d)
        count.append(len(got))
        for n in BLEND:
            each[n].append(v[n])
    if not dates:
        print("::warning::Blend index: no day with enough records", flush=True)
        return
    mean = level(dates, each)
    at = {d: k for k, d in enumerate(dates)}

    def change(days: int) -> float | None:
        """The blend's change over these days, from the records that have both of them."""
        k = at.get(f"{dt.date.fromisoformat(dates[-1]) - dt.timedelta(days)}")
        both = [] if k is None else [each[n][-1] - each[n][k] for n in BLEND if None not in (each[n][-1], each[n][k])]
        return round(sum(both) / len(both), 3) if len(both) >= BLEND_LEAST else None

    doc = {
        "records": {n: NAMES.get(n, "OISST") for n in BLEND},
        "least": BLEND_LEAST,
        "base": "1991-2020, each record against its own normal",
        "dates": dates,
        "nino34": mean,
        "n": count,
        "each": each,
        "latest": {"date": dates[-1], "nino34": mean[-1], "n": count[-1], "d7": change(7), "d30": change(30)},
    }
    SERIES.parent.mkdir(parents=True, exist_ok=True)
    SERIES.write_text(json.dumps(doc, separators=(",", ":")) + "\n")
    print(
        f"blend index: {len(dates)} days, {dates[0]} to {dates[-1]}; {fresh} record-days worked out; "
        f"newest {mean[-1]:+.2f} °C from {count[-1]} records",
        flush=True,
    )


def index_past(ref: Path, first: dt.date, out: Path) -> None:
    """Each record's Niño-3.4 anomaly on the days from `first` to where the loop's days begin, from the archives."""
    import oisst9120

    last = dt.datetime.now(dt.UTC).date() - dt.timedelta(DAYS - REVISIT)
    days: dict = {}
    for year in range(first.year, last.year + 1):
        with xr.open_dataset(oisst9120.ensure_mean(year)) as ds:
            da = ds["sst"].sel(time=slice(f"{first}", f"{last}")).load()
        for t, x in zip(da["time"].values, da.values, strict=True):
            d = f"{t}"[:10]
            days.setdefault(d, {})["oisst"] = nino34(day_of({d: pack(x, 100)}, None, d)[1])
    for name in BLEND[1:]:
        z = load(ref / f"{name}_normal.npz")
        if not z:
            print(f"::warning::{NAMES[name]}: no normal; left out of the past days", flush=True)
            continue
        gap, cells = unpack(z["gap"], 1000), None
        for d, lat, lon, x in ghrsst_fields(COLLECTIONS[name][-1][0], first, last):
            cells = cells or Cells(lat, lon)
            days.setdefault(d, {})[name] = nino34(day_of({d: pack(cells(x), 100)}, gap, d)[1])
        print(f"{name}: {sum(name in v for v in days.values())} days", flush=True)
    out.write_text(json.dumps({"days": {d: {"v": days[d]} for d in sorted(days)}}, separators=(",", ":")) + "\n")


# ---- frames ----------------------------------------------------------------------------------------------------------


@functools.cache
def builder():
    """The module that draws the OISST loops."""
    spec = importlib.util.spec_from_file_location("sst_roni", HERE / "sst-roni.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def frame(task: tuple) -> None:
    builder()._frame_task(task)


def source_line(name: str, kind: str, span: tuple | None) -> str:
    """The line under a frame's title: the record, its grid and what the anomaly is against."""
    if name == "blend":
        removed = {"rel": " · the day's global ocean mean removed", "trel": " · the day's 20°S–20°N mean removed"}
        if kind == "abs":
            return f"{BLEND_SOURCE} · contours at 26.5, 28 and 30 °C"
        return f"{BLEND_SOURCE}, each against its own 1991–2020 normal{removed.get(kind, '')}"
    if kind == "abs":
        return f"{SOURCES[name]} · contours at 26.5, 28 and 30 °C"
    if span is None:
        against = "OISST's 1991–2020 normal"
    elif kind != "anom":
        against = "1991–2020"
    elif span == BASE:
        against = "its own 1991–2020 normal"
    else:
        against = f"1991–2020: its own {span[0]}–{span[1]} normal, moved to the thirty years with OISST"
    removed = {
        "rel": " · the day's area-weighted global ocean mean removed",
        "trel": " · the day's 20°S–20°N mean removed",
    }
    return f"{SOURCES[name]}, anomaly against {against}{removed.get(kind, '')}"


def draw(ref: Path) -> None:
    import oisst9120
    import pandas as pd

    R = builder()
    la, lo = "lat", "lon"
    clim = oisst9120.ltm()
    if not (np.allclose(clim[la], OLAT) and np.allclose(clim[lo], OLON)):
        raise SystemExit("OISST's normal is not on the cells expected")
    code = hashlib.sha256(b"".join((HERE / f).read_bytes() for f in DRAWN_BY)).hexdigest()[:8]
    old = json.loads(MANIFEST.read_text()).get("regions", {}) if MANIFEST.exists() else {}
    regions, todo, stores = {}, [], {}

    def listed(name: str, days: list, drawn: dict) -> None:
        """A record's loops in the manifest, and the frames of them still to draw."""
        files = {d: f"D{d.replace('-', '')}.webp" for d in days}
        for pid, cfg in R.PRODUCTS.items():
            rid = f"{name}_{pid}"
            (ANIM / rid).mkdir(parents=True, exist_ok=True)
            for f in (ANIM / rid).glob("*.webp"):
                if f.name not in files.values():
                    f.unlink()
            was = {f["date"]: f.get("of") for f in old.get(rid, {}).get("frames", [])}
            todo.extend((name, d, pid) for d in days if was.get(d) != drawn[d] or not (ANIM / rid / files[d]).exists())
            frames = [
                {"idx": i, "file": files[d], "date": d, "label": f"{pd.Timestamp(d):%a %b %d, %Y}", "of": drawn[d]}
                for i, d in enumerate(days)
            ]
            regions[rid] = {
                "label": f"{NAMES.get(name, 'Blend')} — {cfg['label']}",
                "n_frames": len(frames),
                "frames": frames,
            }

    for name in NAMES:
        held, z = Maps(ref / f"{name}_maps.npz"), load(ref / f"{name}_normal.npz")
        if not held.days or (name != "giops" and not z):
            print(
                f"::warning::{NAMES[name]}: {'no normal yet' if held.days else 'no days held'}; not drawn", flush=True
            )
            regions |= {rid: spec for rid, spec in old.items() if rid.startswith(f"{name}_")}
            continue
        span = (str(z["months"][0])[:4], str(z["months"][-1])[:4]) if z else None
        stores[name] = held.days, unpack(z["gap"], 1000) if z else None, span
        stamp = f"{code}{zlib.crc32(z['gap'].tobytes()) if z else 0:08x}"
        days = sorted(held.days)
        listed(name, days, {d: f"{stamp}{zlib.crc32(held.days[d].tobytes()):08x}" for d in days})
    members = {"oisst": ({d: pack(x, 100) for d, x in oisst_days().items()}, None)}
    members |= {n: stores[n][:2] for n in BLEND if n in stores}
    days = blend_days(members)
    if days:
        listed("blend", days, {d: f"{code}{blend_stamp(members, d, 0):08x}" for d in days})
    else:
        print("::warning::Blend: too few records; not drawn", flush=True)
        regions |= {rid: spec for rid, spec in old.items() if rid.startswith("blend_")}

    @functools.lru_cache(maxsize=2)
    def fields(name: str, d: str) -> tuple:
        """(temperature, anomaly) of a record's day, or of the blend's."""
        pair = blend_of(members, d) if name == "blend" else day_of(*stores[name][:2], d)
        return tuple(xr.DataArray(x, dims=(la, lo), coords={la: OLAT, lo: OLON}) for x in pair)

    def task(name: str, d: str, pid: str) -> tuple:
        kind, (sst, anom), note = R.PRODUCTS[pid]["kind"], fields(name, d), None
        if kind == "abs":
            field = sst
        elif kind == "anom":
            field, note = anom, R.daily_readout(*R.daily_nino_readout(anom, la, lo))
        elif kind == "rel":
            field = R.global_mean_removed(anom, la, lo)
        else:
            belt = float(R.tropical_mean(anom, la, lo))
            field = anom - belt
            note = f"Tropical-mean SST anomaly removed: {belt:+.2f} °C\n(20°S–20°N, cosine-weighted — RONI's belt)"
        out = str(ANIM / f"{name}_{pid}" / f"D{d.replace('-', '')}.webp")
        line = source_line(name, kind, None if name == "blend" else stores[name][2])
        return field.values, OLAT, OLON, la, lo, kind, f"{R._KIND_TITLE[kind]} — {d}", out, note, line

    todo.sort()  # a day's fields are made once for its frames
    print(f"{len(todo)} frames to draw ({R.RENDER_WORKERS} workers)", flush=True)
    if (
        todo
    ):  # the land and coastline on disk first: processes downloading one at once read each other's half-written file
        import cartopy.feature as cfeature

        for feature in (cfeature.LAND, cfeature.COASTLINE):
            next(iter(feature.with_scale("50m").geometries()), None)
    with ProcessPoolExecutor(max_workers=R.RENDER_WORKERS) as pool:
        for k in range(0, len(todo), 32):  # a few hundred MB of fields in flight at most
            list(pool.map(frame, [task(*x) for x in todo[k : k + 32]]))
    MANIFEST.write_text(json.dumps({"days": DAYS, "ver": int(time.time()), "regions": regions}, indent=1) + "\n")


# ---- data for the map drawn in the browser ----------------------------------------------------------------------------


def ladders() -> dict:
    """The colour steps of the page's maps: the site's anomaly and temperature ladders, and one for a difference."""
    import mapstyle as MS
    from matplotlib import colormaps
    from matplotlib.colors import to_hex

    def of(style: dict) -> dict:
        cmap, n = style["cmap"], len(style["levels"]) - 1
        return {
            "levels": [round(float(x), 3) for x in style["levels"]],
            "colours": [to_hex(cmap(k)) for k in range(n)],
            "under": to_hex(cmap.get_under()),
            "over": to_hex(cmap.get_over()),
            "ticks": [round(float(x), 3) for x in style["ticks"]],
        }

    pos = [0.1, 0.2, 0.3, 0.4, 0.6, 0.8, 1.0, 1.5, 2.0]
    side = colormaps["PuOr_r"](np.linspace(0, 1, 2 * len(pos) + 1))  # purple below, brown above, as the records' maps
    k = len(pos)
    diff = {
        "levels": [-x for x in pos[::-1]] + pos,
        "colours": [*(to_hex(c) for c in side[1:k]), MS.SST_NEUTRAL, *(to_hex(c) for c in side[k + 1 : -1])],
        "under": to_hex(side[0]),
        "over": to_hex(side[-1]),
        "ticks": [-2.0, -1.0, -0.4, 0.0, 0.4, 1.0, 2.0],
    }
    return {"anom": of(MS.sst_anom_style(7.0)), "abs": of(MS.sst_abs_style()), "diff": diff, "land": MS.SST_LAND}


def halved(x: np.ndarray) -> np.ndarray:
    """Means over two cells by two, where two or more of the four have a value."""
    b = np.stack([x[0::2, 0::2], x[1::2, 0::2], x[0::2, 1::2], x[1::2, 1::2]])
    ok = np.isfinite(b)
    n = ok.sum(0)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(n >= 2, np.where(ok, b, 0.0).sum(0) / n, np.nan)


def tile(job: tuple) -> None:
    """A field as an image the page reads: its steps above `low` plus one in the red and green bytes, north at the top."""
    from PIL import Image

    x, low, path = job
    with np.errstate(invalid="ignore"):
        v = np.where(np.isfinite(x), np.clip(np.round((x - low) * PER) + 1, 1, 65535), 0).astype("u2")[::-1]
    rgb = np.zeros((*v.shape, 3), "u1")
    rgb[..., 0], rgb[..., 1] = v >> 8, v & 255
    Image.fromarray(rgb).save(path, "WEBP", lossless=True, quality=100, method=4)


def oisst_days() -> dict:
    """{day: temperature} of OISST's newest days, from the year files on disk (sst.yml's cache), else downloaded."""
    import re

    import oisst9120

    files = sorted(
        f for f in oisst9120.DATA.glob("sst.day.mean.*.nc") if re.fullmatch(r"sst\.day\.mean\.\d{4}\.nc", f.name)
    )
    if not files:
        year = dt.datetime.now(dt.UTC).year
        files = [oisst9120.ensure_mean(y) for y in (year - 1, year)]
    out = {}
    for f in files[-2:]:
        with xr.open_dataset(f) as ds:
            da = ds["sst"].isel(time=slice(-DAYS, None)).load()
        if not (np.allclose(da["lat"], OLAT) and np.allclose(da["lon"], OLON)):
            raise SystemExit(f"{f.name} is not on the cells expected")
        out |= {f"{t}"[:10]: x for t, x in zip(da["time"].values, da.values, strict=True)}
    return {d: out[d] for d in sorted(out)[-DAYS:]}


def tiles(ref: Path, prune: Path) -> None:
    import oisst9120

    clim = oisst9120.ltm()
    if not (np.allclose(clim["lat"], OLAT) and np.allclose(clim["lon"], OLON)):
        raise SystemExit("OISST's normal is not on the cells expected")
    old = json.loads(INDEX.read_text())["records"] if INDEX.exists() else {}
    records, gone, jobs, members = {}, [], [], {}

    def queue(name: str, d: str, t: np.ndarray, a: np.ndarray) -> None:
        """A day's two tiles and their half-resolution copies, written a batch at a time."""
        for k, x in (("a", a), ("t", t)):
            stem = TILES / name / f"{k}{d.replace('-', '')}"
            jobs.extend([(x, LOW[k], f"{stem}.webp"), (halved(x), LOW[k], f"{stem}_h.webp")])
        if len(jobs) >= 64:  # a few hundred MB of fields at most
            write(jobs)

    def left(name: str, was: dict, of: dict) -> list:
        """The files of the days a record no longer holds."""
        return [
            f"assets/sst/maps/{name}/{k}{d.replace('-', '')}{h}.webp"
            for d in was
            if d not in of
            for k in LOW
            for h in ("", "_h")
        ]

    for name in SOURCES:
        z = load(ref / f"{name}_normal.npz")
        days = (
            {d: pack(x, 100) for d, x in oisst_days().items()}
            if name == "oisst"
            else Maps(ref / f"{name}_maps.npz").days
        )
        was = old.get(name, {}).get("of", {})
        if not days or (name in COLLECTIONS and not z):
            print(
                f"::warning::{name}: {'no normal yet' if days else 'no days held'}; its tiles stay as they are",
                flush=True,
            )
            if name in old:
                records[name] = old[name]
            continue
        gap = unpack(z["gap"], 1000) if z else None
        if name in BLEND:
            members[name] = days, gap
        base = zlib.crc32(z["gap"].tobytes() if z else b"", WRITER)
        of = {d: f"{zlib.crc32(days[d].tobytes(), base):08x}" for d in sorted(days)}
        (TILES / name).mkdir(parents=True, exist_ok=True)
        for d in of:
            if was.get(d) == of[d]:
                continue
            queue(name, d, *day_of(days, gap, d))
        gone += left(name, was, of)
        if z:
            span = (str(z["months"][0])[:4], str(z["months"][-1])[:4])
            against = (
                "its own 1991–2020 normal"
                if span == BASE
                else f"its own {span[0]}–{span[1]} normal, moved to 1991–2020 with OISST"
            )
        else:
            against = "its 1991–2020 normal" if name == "oisst" else "OISST’s 1991–2020 normal"
        records[name] = {"name": NAMES.get(name, "OISST"), "source": SOURCES[name], "against": against, "of": of}
        print(f"{name}: {len(of)} days to {max(of)}", flush=True)
    was = old.get("blend", {}).get("of", {})
    of = {d: f"{blend_stamp(members, d, WRITER):08x}" for d in blend_days(members)}
    if of:
        (TILES / "blend").mkdir(parents=True, exist_ok=True)
        for d in of:
            if was.get(d) != of[d]:
                queue("blend", d, *blend_of(members, d))
        gone += left("blend", was, of)
        against = "each record’s own 1991–2020 normal"
        records["blend"] = {"name": "Blend", "source": BLEND_SOURCE, "against": against, "of": of}
        print(f"blend: {len(of)} days to {max(of)}", flush=True)
    elif "blend" in old:
        records["blend"] = old["blend"]
    write(jobs)
    grid = {"ny": OLAT.size, "nx": OLON.size, "north": 90.0, "west": 0.0, "step": STEP}
    INDEX.parent.mkdir(parents=True, exist_ok=True)
    INDEX.write_text(
        json.dumps(
            {"grid": grid, "per": PER, "low": LOW, "ladders": ladders(), "records": records}, separators=(",", ":")
        )
        + "\n"
    )
    prune.write_text(" ".join(gone) + "\n")


def write(jobs: list) -> None:
    """Write these tiles, and empty the list."""
    with ProcessPoolExecutor() as pool:
        list(pool.map(tile, jobs))
    print(f"{len(jobs)} tiles", flush=True)
    jobs.clear()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("what", choices=("update", "draw", "tiles", "index", "index-past", "past", "normal"))
    ap.add_argument("--ref", type=Path)
    ap.add_argument("--parts", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--record", choices=COLLECTIONS)
    ap.add_argument("--years", type=int, nargs=2)
    ap.add_argument("--prune", type=Path)
    ap.add_argument("--first", type=dt.date.fromisoformat)
    a = ap.parse_args()
    if a.what == "update":
        update(a.ref)
    elif a.what == "draw":
        draw(a.ref)
    elif a.what == "tiles":
        tiles(a.ref, a.prune)
    elif a.what == "index":
        index(a.ref)
    elif a.what == "index-past":
        index_past(a.ref, a.first, a.out)
    elif a.what == "past":
        a.out.mkdir(parents=True, exist_ok=True)
        past(a.out, a.record, *a.years)
    else:
        normal(a.ref, a.parts)


if __name__ == "__main__":
    main()
