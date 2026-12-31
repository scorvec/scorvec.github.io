#!/usr/bin/env python3
"""Niño-3.4 and the tropical Pacific in every sea-surface temperature record of the ERSST and OISST study, kept current.

records   OISST v2.1, ERSSTv6, ERSSTv5 (NOAA PSL), COBE-SST2 (JMA, through PSL), HadSST.4 and HadISST1 (Met Office;
          HadISST1 comes a month after the others), MUR 0.25° v4.2 (NASA JPL) and CMC 0.1° (Canadian Meteorological Centre; its 0.2° version before 2016), both daily GHRSST files
          from NASA PO.DAAC, GIOPS (Environment and Climate Change Canada's ocean analysis and forecast, the mean of its first
          24 hours at 0.5 m; its server holds about 50 days, so the record starts on 6 November 2026) and AMSR2 v8.2
          (Remote Sensing Systems, microwave). TAO/TRITON buoys beside them (PMEL)
store     --ref, the release sst-records-v1: <record>.npz holds monthly means on 1° cells (a coarser record on its own) and the
          Niño-3.4 mean from the record's own grid; <record>_days.npz the daily box means
          and the sums of the months they fill; state.json the PSL and Met Office files' dates
normal    a record's own mean for the calendar month over its years within 1991-2020, plus OISST's difference between those
          years and all thirty: the full base period for the long records, the same reference for the short ones.
          GIOPS has no past years and is set against OISST's normal
buoys     the mean difference between the buoys in the box and OISST at their positions, added to OISST's box mean
figures   assets/sst/sst_records_{daily,monthly,maps,diff,table}.webp

  python scripts/sst/sst_records.py update --ref DIR
  python scripts/sst/sst_records.py backfill --ref DIR --record cmc --years 1991 1998     # one part, for `merge`
  python scripts/sst/sst_records.py merge --ref DIR --parts DIR
  python scripts/sst/sst_records.py draw --ref DIR
"""

from __future__ import annotations

import argparse
import datetime as dt
import gzip
import io
import json
import os
import re
import shutil
import sys
import tempfile
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pyproj  # noqa: F401  (before any netCDF library)
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
ROOT = Path(os.environ.get("SST_SITE_ROOT") or Path(__file__).resolve().parents[2])
ASSETS = ROOT / "assets" / "sst"

LAT, LON = np.arange(-29.5, 30), np.arange(120.5, 290)
BOX = (-5, 5, 190, 240)
PSL = "https://downloads.psl.noaa.gov/Datasets"
FILES = {
    "oisst": f"{PSL}/noaa.oisst.v2.highres/sst.mon.mean.nc",
    "ersst6": f"{PSL}/noaa.ersst.v6/sst.mnmean.nc",
    "ersst5": f"{PSL}/noaa.ersst.v5/sst.mnmean.nc",
    "cobe2": f"{PSL}/COBE2/sst.mon.mean.nc",
    "hadsst4": "https://www.metoffice.gov.uk/hadobs/hadsst4/data/data/HadSST.4.2.0.0_median.nc",
    "hadisst": "https://www.metoffice.gov.uk/hadobs/hadisst/data/HadISST_sst.nc.gz",
}
RSS = "https://data.remss.com/amsr2/ocean/L3/v08.2"
PMEL = "https://www.pmel.noaa.gov"
BUOY_DAYS = 15
GIOPS = (
    "https://hpfx.collab.science.gc.ca/{d}/WXO-DD/model_giops/netcdf/lat_lon/3d/00/024/"
    "CMC_giops_votemper_depth_all_latlon0.2x0.2_24h-mean_{d}00_P024.nc"
)
GIOPS_FIRST, AMSR2_FIRST = dt.date(2026, 11, 6), dt.date(2026, 6, 1)
GHRSST = {  # PO.DAAC collections and their first years here
    "cmc": (("CMC0.2deg-CMC-L4-GLOB-v2.0", 1991), ("CMC0.1deg-CMC-L4-GLOB-v3.0", 2016)),
    "mur": (("MUR25-JPL-L4-GLOB-v04.2", 2002),),
}
AGENT = {"User-Agent": "sst-records/1.0"}
WAITS = (0, 5, 30)  # seconds before each try of a PO.DAAC file


# ---- grids -----------------------------------------------------------------------------------------------------------


class Grid:
    """Averages of one source grid onto the 1° cells and over the Niño-3.4 box."""

    def __init__(self, lat, lon):
        lat, lon = np.asarray(lat, float), np.asarray(lon, float) % 360
        self.j = np.where((lat > -30) & (lat < 30))[0]
        self.i = np.where((lon >= 120) & (lon < 290))[0]
        jj, ii = np.floor(lat[self.j] + 30).astype(int), np.floor(lon[self.i] - 120).astype(int)
        self.cell = (jj[:, None] * LON.size + ii).ravel()
        self.rows = np.abs(lat[self.j]) <= BOX[1]
        self.cols = (lon[self.i] >= BOX[2]) & (lon[self.i] <= BOX[3])
        self.w = np.cos(np.deg2rad(lat[self.j][self.rows]))[:, None]

    def cut(self, a) -> np.ndarray:
        """The rows and columns wanted, of an array on the whole source grid."""
        return np.asarray(a[self.j[0] : self.j[-1] + 1])[self.j - self.j[0]][:, self.i].astype("f8")

    def cells(self, x: np.ndarray) -> np.ndarray:
        x, ok = x.ravel(), np.isfinite(x.ravel())
        n = np.bincount(self.cell[ok], minlength=LAT.size * LON.size)
        full = np.bincount(self.cell, minlength=n.size)
        s = np.bincount(self.cell[ok], x[ok], minlength=n.size)
        with np.errstate(invalid="ignore", divide="ignore"):
            out = np.where(n * 2 >= np.maximum(full, 1), s / n, np.nan)
        return out.reshape(LAT.size, LON.size).astype("f4")

    def box(self, x: np.ndarray) -> float:
        b = x[self.rows][:, self.cols]
        w = np.where(np.isfinite(b), self.w, 0)
        return float((np.nan_to_num(b) * w).sum() / w.sum()) if w.any() else np.nan


# ---- the store ------------------------------------------------------------------------------------------------------


def load(path: Path) -> dict:
    if not path.exists():
        return {}
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


def put(ref: Path, name: str, months, sst, n34, lat=LAT, lon=LON) -> None:
    np.savez_compressed(
        ref / f"{name}.npz",
        months=np.array(months),
        sst=np.asarray(sst, "f4"),
        n34=np.asarray(n34, "f8"),
        lat=np.asarray(lat, "f8"),
        lon=np.asarray(lon, "f8"),
    )


class Days:
    """Daily Niño-3.4 means, and per month the sum and count of the daily maps."""

    def __init__(self, path: Path):
        self.path, z = path, load(path)
        self.n34 = json.loads(str(z["days"])) if "days" in z else {}
        self.sums = {k[1:]: v for k, v in z.items() if k[0] == "s"}
        self.counts = {k[1:]: v for k, v in z.items() if k[0] == "n"}

    def add(self, day: str, cells: np.ndarray, box: float) -> None:
        if day in self.n34 or not np.isfinite(box):
            return
        m, ok = day[:7], np.isfinite(cells)
        zero = np.zeros((LAT.size, LON.size))
        self.sums[m] = (self.sums.get(m, zero) + np.where(ok, cells, 0)).astype("f4")
        self.counts[m] = (self.counts.get(m, zero) + ok).astype("u1")
        self.n34[day] = round(box, 3)

    def merge(self, other: Days) -> None:
        """Another part of the record, of months this one does not hold."""
        if set(self.sums) & set(other.sums):
            raise SystemExit(f"{other.path.name} repeats months already held")
        self.n34 |= other.n34
        self.sums |= other.sums
        self.counts |= other.counts

    def save(self) -> None:
        arrays = {f"s{k}": v for k, v in self.sums.items()} | {f"n{k}": v for k, v in self.counts.items()}
        np.savez_compressed(self.path, days=np.array(json.dumps(dict(sorted(self.n34.items())))), **arrays)

    def monthly(self) -> dict:
        """{month: (map, box mean)} of the finished months with 20 days or more."""
        s = pd.Series(self.n34, dtype=float)
        by = s.groupby(s.index.str[:7])
        now = f"{dt.datetime.now(dt.UTC):%Y-%m}"
        out = {}
        for m, box in by.mean().items():
            if by.size()[m] >= 20 and m < now:
                n = self.counts[m]
                out[m] = np.where(n >= 10, self.sums[m] / np.maximum(n, 1), np.nan).astype("f4"), box
        return out


# ---- sources ---------------------------------------------------------------------------------------------------------


def get(url: str, dest: Path | None = None, tries: int = 3, timeout: int = 180):
    for k in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=AGENT), timeout=timeout) as r:
                if dest is None:
                    return r.read()
                with open(dest, "wb") as f:
                    while block := r.read(1 << 22):
                        f.write(block)
                return dest
        except OSError:
            if k == tries - 1:
                raise


def month_names(times) -> list[str]:
    return list(pd.DatetimeIndex(pd.to_datetime(times)).strftime("%Y-%m"))


def whole_file(name: str, path: Path) -> tuple:
    """(months, maps, box means, lat, lon) of one of the monthly files, from 1982."""
    with xr.open_dataset(path) as ds:
        da = ds["tos" if name == "hadsst4" else "sst"]
        if name in ("hadsst4", "hadisst"):
            da = da.rename(latitude="lat", longitude="lon")
        da = da.assign_coords(lon=da["lon"] % 360).sortby("lon").sortby("lat").sel(time=slice("1982", None))
        months = month_names(da["time"].values)
        if name in ("ersst6", "ersst5", "hadsst4"):  # coarser than 1°: kept as they are
            x = da.sel(lat=slice(-30, 30), lon=slice(118, 292)).load()
            b = x.sel(lat=slice(*BOX[:2]), lon=slice(*BOX[2:]))
            w = np.cos(np.deg2rad(b["lat"]))
            return months, x.values, b.weighted(w).mean(["lat", "lon"]).values, x["lat"].values, x["lon"].values
        grid = Grid(da["lat"].values, da["lon"].values)
        maps, box = [], []
        for k in range(0, da.sizes["time"], 24):
            for a in da.isel(time=slice(k, k + 24)).values:
                x = grid.cut(np.where(a > -3, a, np.nan))  # HadISST1 marks ice with -1000
                maps.append(grid.cells(x))
                box.append(grid.box(x))
        return months, np.stack(maps), box, LAT, LON


def update_files(ref: Path) -> None:
    state_file = ref / "state.json"
    state = json.loads(state_file.read_text()) if state_file.exists() else {}
    for name, url in FILES.items():
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=AGENT, method="HEAD"), timeout=60) as r:
                stamp = r.headers.get("Last-Modified")
            if stamp and state.get(name) == stamp and (ref / f"{name}.npz").exists():
                continue
            with tempfile.TemporaryDirectory() as t:
                path = get(url, Path(t) / "x.nc", timeout=600)
                if url.endswith(".gz"):
                    packed = path.rename(Path(t) / "x.nc.gz")
                    with gzip.open(packed) as f, open(path, "wb") as g:
                        shutil.copyfileobj(f, g, 1 << 22)
                got = whole_file(name, path)
        except OSError as e:
            print(f"::warning::{name}: {e}; the months held stay", flush=True)
            continue
        put(ref, name, *got)
        state[name] = stamp
        state_file.write_text(json.dumps(state, indent=1) + "\n")
        print(f"{name}: through {got[0][-1]}", flush=True)


def ghrsst_fields(collection: str, first: dt.date, last: dt.date, held=(), strict=False):
    """(day, latitudes, longitudes, temperature in °C over water) of each daily analysis of these days not in `held`.
    A day that will not download is a warning, left for the next pass; with `strict`, for a read made once, it stops
    the read. Days refused together are tried once more after a new login, then stop it either way."""
    import earthaccess

    earthaccess.login(strategy="environment")
    sessions = [earthaccess.get_requests_https_session()]  # the last is in use; a second after a new login
    for year in range(first.year, last.year + 1):
        a, b = max(first, dt.date(year, 1, 1)), min(last, dt.date(year, 12, 31))
        span = (f"{a - dt.timedelta(1)}", f"{b + dt.timedelta(1)}")  # a MUR day starts at 21 UTC the day before
        found = earthaccess.search_data(short_name=collection, temporal=span)
        urls = {}
        for g in found:
            u = next(x for x in g.data_links() if x.endswith(".nc"))
            stamp = re.search(r"(\d{8})", u.rsplit("/", 1)[-1])[1]
            d = f"{stamp[:4]}-{stamp[4:6]}-{stamp[6:]}"
            if d not in held and f"{a}" <= d <= f"{b}":
                urls[d] = u

        def one(d, urls=urls):
            why = None
            for wait in WAITS:
                time.sleep(wait)
                try:
                    r = sessions[-1].get(urls[d], timeout=120)
                    r.raise_for_status()
                    return r.content
                except OSError as e:
                    why = e
            # the kind of failure and its status alone: the address a refusal names can carry the login
            status = getattr(getattr(why, "response", None), "status_code", "")
            print(f"::warning::{collection} {d} did not download: {type(why).__name__} {status}".rstrip(), flush=True)
            return None

        days = sorted(urls)
        with ThreadPoolExecutor(8) as pool:
            for k in range(0, len(days), 32):  # a few hundred MB in memory at most
                batch = days[k : k + 32]
                got = list(pool.map(one, batch))
                if not any(got) and len(sessions) == 1:  # the login, more likely than every file
                    time.sleep(60)
                    earthaccess.login(strategy="environment")
                    sessions.append(earthaccess.get_requests_https_session())
                    got = list(pool.map(one, batch))
                if not any(got):
                    raise RuntimeError(f"{collection}: none of the {len(batch)} days from {batch[0]} downloaded")
                for d, raw in zip(batch, got, strict=True):
                    if raw is None:
                        if strict:
                            raise RuntimeError(f"{collection} {d} did not download")
                        continue
                    with xr.open_dataset(io.BytesIO(raw), engine="h5netcdf") as ds:
                        x = ds["analysed_sst"][0].values
                        water = ds["mask"][0].values.astype(int) & 1
                        yield d, ds["lat"].values, ds["lon"].values, np.where(water == 1, x - 273.15, np.nan)
        print(f"{collection} {year}: {len(days)} new days", flush=True)


def ghrsst_days(path: Path, collection: str, first: dt.date, last: dt.date, strict=False) -> Days:
    """The daily analyses of these days that the store lacks."""
    held, grid = Days(path), None
    for d, lat, lon, x in ghrsst_fields(collection, first, last, held.n34, strict):
        grid = grid or Grid(lat, lon)
        part = grid.cut(x)
        held.add(d, grid.cells(part), grid.box(part))
    held.save()
    return held


def giops_field(day: dt.date) -> tuple:
    """(latitudes, longitudes, temperature in °C at 0.5 m) of the first 24 hours of this day's GIOPS run."""
    import fsspec
    import h5py

    url = GIOPS.format(d=f"{day:%Y%m%d}")
    with fsspec.open(url, block_size=2**20, cache_type="readahead").open() as f, h5py.File(f) as h:
        x = h["votemper"][0, 0].astype("f8")
        return h["latitude"][:], h["longitude"][:], np.where(x < 1e10, x - 273.15, np.nan)


def update_giops(ref: Path) -> Days:
    held, grid = Days(ref / "giops_days.npz"), None
    day = GIOPS_FIRST
    while day <= dt.datetime.now(dt.UTC).date():
        d = f"{day}"
        if d not in held.n34 and day > dt.date.today() - dt.timedelta(60):
            try:
                lat, lon, x = giops_field(day)
                grid = grid or Grid(lat, lon)
                x = grid.cut(x)
                held.add(d, grid.cells(x), grid.box(x))
            except (OSError, FileNotFoundError) as e:
                print(f"GIOPS {d}: {type(e).__name__}", flush=True)
        day += dt.timedelta(1)
    held.save()
    return held


def read_amsr2(url: str) -> tuple[np.ndarray, Grid]:
    with xr.open_dataset(io.BytesIO(get(url)), engine="h5netcdf") as ds:
        grid = Grid(ds["lat"].values, ds["lon"].values)
        x = grid.cut(ds["SST"].squeeze().values)
    return np.where(x > -3, x, np.nan), grid


def update_amsr2(ref: Path) -> Days:
    """The posted monthly means, and 3-day means day by day; a month not posted yet is the mean of its 3-day means."""
    held = Days(ref / "amsr2_days.npz")
    now = dt.datetime.now(dt.UTC).date()
    for year in range(AMSR2_FIRST.year, now.year + 1):
        names = sorted(
            set(re.findall(r"RSS_AMSR2_ocean_L3_3day_[\d-]+_v08\.2\.nc", get(f"{RSS}/3day/{year}/").decode()))
        )
        for n in names:
            d = n.split("_")[5]
            if d >= f"{AMSR2_FIRST}" and d not in held.n34:
                x, grid = read_amsr2(f"{RSS}/3day/{year}/{n}")
                held.add(d, grid.cells(x), grid.box(x))
    held.save()
    have = load(ref / "amsr2.npz")
    posted = set(json.loads(str(load(ref / "amsr2_posted.npz").get("months", "[]"))))
    rows = {m: (have["sst"][k], have["n34"][k]) for k, m in enumerate(have["months"])} if have else {}
    names = sorted(set(re.findall(r"RSS_AMSR2_ocean_L3_monthly_[\d-]+_v08\.2\.nc", get(f"{RSS}/monthly/").decode())))
    for n in names:
        m = n.split("_")[5]
        if m not in posted:
            x, grid = read_amsr2(f"{RSS}/monthly/{n}")
            rows[m] = grid.cells(x), grid.box(x)
            posted.add(m)
    rows |= {m: v for m, v in held.monthly().items() if m not in posted}
    np.savez(ref / "amsr2_posted.npz", months=np.array(json.dumps(sorted(posted))))
    months = sorted(rows)
    put(ref, "amsr2", months, np.stack([rows[m][0] for m in months]), [rows[m][1] for m in months])
    return held


def buoy_months(first: dt.date, last: dt.date, box=(190, 240, -5, 5)) -> dict:
    """{(longitude, latitude, month): mean} of each mooring's daily temperature at 1 m (BUOY_DAYS days or more of
    quality 1-3) between two days, within `box` (west, east, south, north), from PMEL's delivery page: a request
    makes a file, and the page answers with its address."""
    ask = {
        "script": "disdel/nojava.csh",
        "P1": "deliv",
        "P2": "sst",
        "P3": "dy",
        "P10": "one",
        "P11": "ascii",
        "P4": first.year,
        "P5": first.month,
        "P6": f"{first.day:02d}",
        "P7": last.year,
        "P8": last.month,
        "P9": f"{last.day:02d}",
        "P12": "None",
        "P13": "tt",
        "P14": "anonymous",
        "P15": "anonymous",
        "P16": "anonymous",
        "P17": "disdel",
        "P18": str(box[0]),
        "P19": str(box[1]),
        "P20": str(box[2]),
        "P21": str(box[3]),
        "P22": "html",
    }
    page = get(f"{PMEL}/cgi-tao/cover.cgi?{urllib.parse.urlencode(ask)}").decode("latin-1")
    if not (link := re.search(r'href="\s*(/cache-tao/[^"]*sst_xyt_dy\.ascii)', page)):
        raise RuntimeError("no file on PMEL's delivery page")
    text = get(PMEL + link[1]).decode("latin-1")
    lon, lat = ([float(x) for x in re.search(rf"^ *{k} *=(.+)$", text, re.M)[1].split()] for k in ("Lon", "Lat"))
    months: dict[tuple, list[float]] = {}
    for block in text.split("Time")[1:]:
        when, *rows = block.strip().splitlines()
        month = "{:04d}-{:02d}".format(*map(int, when.split()[:2]))
        for y, row in zip(lat, rows, strict=True):
            cells = row.split()  # value, quality and source of each longitude
            for x, v, quality in zip(lon, cells[::3], cells[1::3], strict=True):
                if x <= box[1] and quality in "123":
                    months.setdefault((x, y, month), []).append(float(v))
    return {k: float(np.mean(v)) for k, v in sorted(months.items()) if len(v) >= BUOY_DAYS}


def update_buoys(ref: Path) -> None:
    """The monthly means of the moorings at 5S-5N and 170-120W, from 2025."""
    months = buoy_months(dt.date(2025, 1, 1), dt.datetime.now(dt.UTC).date())
    lines = [f"{x},{y},{m},{v:.3f}" for (x, y, m), v in months.items()]
    if len(lines) > 20:
        (ref / "buoys.csv").write_text("\n".join(["longitude,latitude,month,sst", *lines]) + "\n")


def update(ref: Path) -> None:
    def tried(name, f):
        try:
            return f()
        except Exception as e:  # one source down must not stop the others
            print(f"::warning::{name} did not update: {type(e).__name__}: {e}", flush=True)

    update_files(ref)
    now = dt.datetime.now(dt.UTC).date()
    since = (now.replace(day=1) - dt.timedelta(1)).replace(day=1)
    for name, versions in GHRSST.items():
        tried(name, lambda n=name, c=versions[-1][0]: ghrsst_days(ref / f"{n}_days.npz", c, since, now))
    tried("GIOPS", lambda: update_giops(ref))
    for name in (*GHRSST, "giops"):
        rows = Days(ref / f"{name}_days.npz").monthly()
        if rows:
            put(
                ref,
                name,
                sorted(rows),
                np.stack([rows[m][0] for m in sorted(rows)]),
                [rows[m][1] for m in sorted(rows)],
            )
    tried("AMSR2", lambda: update_amsr2(ref))
    tried("buoys", lambda: update_buoys(ref))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("what", choices=("update", "backfill", "merge", "draw"))
    ap.add_argument("--ref", type=Path, required=True)
    ap.add_argument("--parts", type=Path)
    ap.add_argument("--record", choices=GHRSST)
    ap.add_argument("--years", type=int, nargs=2)
    a = ap.parse_args()
    a.ref.mkdir(parents=True, exist_ok=True)
    if a.what == "update":
        update(a.ref)
    elif a.what == "backfill":
        y0, y1 = a.years
        collection = [c for c, since in GHRSST[a.record] if since <= y0][-1]
        end = min(dt.date(y1, 12, 31), dt.datetime.now(dt.UTC).date())
        ghrsst_days(a.ref / f"{a.record}_part_{y0}.npz", collection, dt.date(y0, 1, 1), end, strict=True)
    elif a.what == "merge":
        for name in GHRSST:
            if parts := sorted(a.parts.rglob(f"{name}_part_*.npz")):
                held = Days(a.ref / f"{name}_days.npz")
                for p in parts:
                    held.merge(Days(p))
                held.save()
    else:
        import sst_records_figures

        sst_records_figures.draw(a.ref, ASSETS)


if __name__ == "__main__":
    main()
