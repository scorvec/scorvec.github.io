"""Every long-running station's temperature records: the highest and the lowest high, and the lowest and the highest low, of
each calendar date, each month and the whole record, with the year each was set.

    python records_ref.py --base base.npz --out ref.npz [--full] [--world world.json]

From GHCN-Daily (NOAA, by-year files on AWS), values that failed its checks left out. Outside the US its recent years are
patchy, so days it lacks are filled from NOAA's Synoptic Summary of the Day v2 (SSOD, since 2000), kept only within
SLACK of what the station has recorded in that month. A station counts with MIN_YEARS of both highs and lows and a report since
RECENT. --full reads every year up to last year into the base; without it the base is read and only this year added.

ref.npz: ids, name, country, wmo, lat, lon, elev, first and, for k in KINDS (hi the warmest high, lo the
coldest low, hx the coldest high, lx the warmest low): {k}_v, {k}_y, {k}_n (station x 366: value in tenths
of a degree, year, years held), {k}_mv, {k}_md (station x 12: value, date), {k}_av, {k}_ad, {k}_yrs (station), {k}_norm (station x 366:
the mean of the date since 1991, smoothed over 15 days). lo and hx are held with their sign turned, so a record is always the largest."""

import argparse
import csv
import io
import json
import re
import tarfile
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

GHCN = "https://noaa-ghcn-pds.s3.amazonaws.com/"
SSOD = "https://www.ncei.noaa.gov/oa/synoptic-summary-of-the-day/"
AGENT = {"User-Agent": "station-records/1.0"}
MIN_YEARS, RECENT, FIRST, SSOD_FIRST = 30, 2015, 1850, 2000
SLACK = 20  # tenths: a filled value further beyond the station's own monthly record is taken for an error
NONE = -32768
KINDS = {"hi": ("TMAX", 1), "lo": ("TMIN", -1), "hx": ("TMAX", -1), "lx": ("TMIN", 1)}  # the element, and its sign
META = ("ids", "name", "country", "wmo", "lat", "lon", "elev")


def get(url: str) -> bytes:
    for attempt in range(4):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=AGENT), timeout=300) as r:
                return r.read()
        except OSError:
            if attempt == 3:
                raise
    raise AssertionError


def listing(base: str, prefix: str) -> list[str]:
    return re.findall(r"<Key>(.*?)</Key>", get(f"{base}?list-type=2&prefix={prefix}").decode())


def stations() -> dict[str, np.ndarray]:
    span: dict[str, dict] = {}
    for line in get(GHCN + "ghcnd-inventory.txt").decode().splitlines():
        if line[31:35] in ("TMAX", "TMIN"):
            span.setdefault(line[:11], {})[line[31:35]] = (int(line[36:40]), int(line[41:45]))
    long = {
        k for k, v in span.items() if len(v) == 2 and all(b - a + 1 >= MIN_YEARS and b >= RECENT for a, b in v.values())
    }
    lands = {x[:2]: x[3:].strip() for x in get(GHCN + "ghcnd-countries.txt").decode("latin1").splitlines()}
    rows = [
        (
            x[:11],
            x[41:71].strip(),
            x[38:40].strip() or lands.get(x[:2], ""),
            x[80:85].strip(),
            float(x[12:20]),
            float(x[21:30]),
            float(x[31:37]),
        )
        for x in get(GHCN + "ghcnd-stations.txt").decode("latin1").splitlines()
        if x[:11] in long
    ]
    return {k: np.array(v) for k, v in zip(META, zip(*sorted(rows), strict=True), strict=True)}


def blank(n: int) -> dict[str, np.ndarray]:
    s = {}
    for k in KINDS:
        s |= {
            f"{k}_v": np.full((n, 366), NONE, "int16"),
            f"{k}_y": np.zeros((n, 366), "int16"),
            f"{k}_n": np.zeros((n, 366), "uint8"),
        }
        s |= {f"{k}_mv": np.full((n, 12), NONE, "int16"), f"{k}_md": np.zeros((n, 12), "int32")}
        s |= {f"{k}_av": np.full(n, NONE, "int16"), f"{k}_ad": np.zeros(n, "int32"), f"{k}_yrs": np.zeros(n, "int16")}
        s |= {f"{k}_sum": np.zeros((n, 366), "int32"), f"{k}_cnt": np.zeros((n, 366), "int16")}
    s["first"] = np.full(n, 9999, "int16")
    return s


def slots(year: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Each day of the year: its 366-day slot, month and date as yyyymmdd."""
    d = pd.date_range(f"{year}-01-01", f"{year}-12-31")
    leap = pd.to_datetime("2000-" + d.strftime("%m-%d"))
    return leap.dayofyear.to_numpy() - 1, d.month.to_numpy() - 1, d.strftime("%Y%m%d").astype(int).to_numpy()


def add_year(s: dict, year: int, x: dict[str, np.ndarray]) -> None:
    """One year's days (station x day of the year, NONE where missing) into the records; the first to reach a value keeps it."""
    slot, month, dates = slots(year)
    for k, v in x.items():
        at = v > s[f"{k}_v"][:, slot]
        i, j = np.nonzero(at)
        s[f"{k}_v"][i, slot[j]] = v[i, j]
        s[f"{k}_y"][i, slot[j]] = year
        got = v > NONE
        s[f"{k}_n"][:, slot] += got.astype("uint8")
        s[f"{k}_yrs"] += got.sum(1) >= 180
        s["first"] = np.where(got.any(1), np.minimum(s["first"], year), s["first"]).astype("int16")
        if year >= 1991:
            s[f"{k}_sum"][:, slot] += np.where(got, v, 0)
            s[f"{k}_cnt"][:, slot] += got
        for m in range(12):
            cols = np.nonzero(month == m)[0]
            best = v[:, cols].argmax(1)
            top = v[np.arange(len(v)), cols[best]]
            up = top > s[f"{k}_mv"][:, m]
            s[f"{k}_mv"][up, m], s[f"{k}_md"][up, m] = top[up], dates[cols[best]][up]
        up = s[f"{k}_mv"].max(1) > s[f"{k}_av"]
        m = s[f"{k}_mv"].argmax(1)
        s[f"{k}_av"][up] = s[f"{k}_mv"].max(1)[up]
        s[f"{k}_ad"][up] = s[f"{k}_md"][np.arange(len(m)), m][up]


def ghcn_year(year: int, index: pd.Series) -> dict[str, np.ndarray]:
    days = len(slots(year)[0])
    out = {k: np.full((len(index), days), NONE, "int16") for k in KINDS}
    for element in ("TMAX", "TMIN"):
        keys = listing(GHCN, f"parquet/by_year/YEAR={year}/ELEMENT={element}/")
        with ThreadPoolExecutor(8) as pool:
            parts = list(
                pool.map(
                    lambda key: pd.read_parquet(
                        io.BytesIO(get(GHCN + key)), columns=["ID", "DATE", "DATA_VALUE", "Q_FLAG"]
                    ),
                    keys,
                )
            )
        if not parts:
            continue
        f = pd.concat(parts)
        f = f[f.Q_FLAG.isna() & f.ID.isin(index.index) & f.DATA_VALUE.between(-900, 600)]
        day = pd.to_datetime(f.DATE.astype(str), format="%Y%m%d").dt.dayofyear.to_numpy() - 1
        for k, (e, sign) in KINDS.items():
            if e == element:
                out[k][index[f.ID].to_numpy(), day] = f.DATA_VALUE.to_numpy() * sign
    return out


def ssod_match(sid: str, lat: float, lon: float, meta: dict, index: pd.Series, by_wmo: dict) -> int | None:
    if sid in index.index:
        return int(index[sid])
    if sid[2] == "M" and sid[-5:] in by_wmo:
        return by_wmo[sid[-5:]]
    near = np.hypot(meta["lat"] - lat, (meta["lon"] - lon) * np.cos(np.radians(lat)))
    i = int(near.argmin())
    return i if near[i] < 0.03 else None


def ssod_fill(year: int, x: dict, s: dict, meta: dict, index: pd.Series) -> int:
    """The year's missing days of the stations outside the US, from SSOD's yearly archive."""
    names = [k for k in listing(SSOD, "v2/archive/ssod_v2.0.0_d" + str(year)) if k.endswith(".tar.gz")]
    if not names:
        return 0
    by_wmo = {w: i for i, w in enumerate(meta["wmo"]) if w}
    _, month, _ = slots(year)
    new = 0
    with tarfile.open(fileobj=io.BytesIO(get(SSOD + max(names))), mode="r:gz") as tar:
        for m in tar:
            sid = re.search(r"SSOD_(\w[\w-]{10})_", m.name)
            if not sid or sid[1].startswith("US"):
                continue
            rows = csv.reader(io.TextIOWrapper(tar.extractfile(m), "utf-8", errors="replace"))
            head = next(rows, None)
            first = next(rows, None)
            if not first:
                continue
            c = {n: head.index(n) for n in ("DATE", "LATITUDE", "LONGITUDE", "max_temperature", "min_temperature")}
            try:
                i = ssod_match(sid[1], float(first[c["LATITUDE"]]), float(first[c["LONGITUDE"]]), meta, index, by_wmo)
            except ValueError:
                continue
            if i is None:
                continue
            for r in (first, *rows):
                try:
                    j = datetime.strptime(r[c["DATE"]], "%Y-%m-%d").timetuple().tm_yday - 1
                    both = {"TMAX": float(r[c["max_temperature"]]), "TMIN": float(r[c["min_temperature"]])}
                except (ValueError, IndexError):
                    continue
                for k, (e, sign) in KINDS.items():
                    t = sign * round(both[e] * 10)
                    top = int(s[f"{k}_mv"][i, month[j]])
                    if abs(t) < 900 and x[k][i, j] == NONE and top > NONE and t <= top + SLACK:
                        x[k][i, j] = t
                        new += 1
    return new


def normals(s: dict) -> None:
    def fortnight(x):
        return sum(np.roll(x, d, axis=1).astype(float) for d in range(-7, 8))

    for k in KINDS:
        total, count = fortnight(s[f"{k}_sum"]), fortnight(s[f"{k}_cnt"])
        s[f"{k}_norm"] = np.where(count >= 100, total / np.maximum(count, 1), NONE).round().astype("int16")


def world(path: str) -> None:
    """The page's map: land, borders and the states of the largest countries (Natural Earth 1:50m), lon and lat in hundredths of a degree."""
    import cartopy.io.shapereader as sr

    def line(xy) -> list[int]:
        q = np.round(np.asarray(xy)[:, :2] * 100).astype(int)
        keep = np.r_[True, np.abs(np.diff(q, axis=0)).sum(1) > 6]
        keep[-1] = True
        return q[keep].ravel().tolist()

    def read(kind: str, name: str):
        return list(sr.Reader(sr.natural_earth("50m", kind, name)).geometries())

    land = [
        line(r.coords)
        for g in read("physical", "land")
        for p in getattr(g, "geoms", [g])
        for r in (p.exterior, *p.interiors)
        if p.area > 0.02
    ]
    lakes = [
        line(p.exterior.coords) for g in read("physical", "lakes") for p in getattr(g, "geoms", [g]) if p.area > 0.3
    ]
    lines = {
        n: [line(p.coords) for g in read("cultural", f) for p in getattr(g, "geoms", [g])]
        for n, f in (("borders", "admin_0_boundary_lines_land"), ("states", "admin_1_states_provinces_lines"))
    }
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(
        json.dumps(
            {"source": "Natural Earth 1:50m (public domain)", "land": land, "lakes": lakes, **lines},
            separators=(",", ":"),
        )
    )


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--base", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--full", action="store_true")
    p.add_argument("--world")
    a = p.parse_args()
    this = datetime.now(UTC).year
    if a.world:
        world(a.world)
    if a.full:
        meta = stations()
        s = blank(len(meta["ids"]))
        years = range(FIRST, this)
    else:
        z = np.load(a.base)
        meta, s = {k: z[k] for k in META}, {k: z[k] for k in z.files if k not in (*META, "through")}
        years = range(int(z["through"]) + 1, this)
    index = pd.Series(np.arange(len(meta["ids"])), index=meta["ids"])
    print(f"{len(index)} stations", flush=True)
    for y in (*years, this):
        x = ghcn_year(y, index)
        if y >= SSOD_FIRST:
            before = {k: v.copy() for k, v in s.items()}
            add_year(s, y, x)
            new = ssod_fill(y, x, s, meta, index)
            s = before
        else:
            new = 0
        if y == this:
            np.savez_compressed(a.base, through=this - 1, **meta, **s)
        add_year(s, y, x)
        print(f"{y}: {(x['hi'] > NONE).sum()} highs, {new} filled", flush=True)
    normals(s)
    np.savez_compressed(
        a.out,
        made=f"{datetime.now(UTC):%Y-%m-%d}",
        **meta,
        **{k: v for k, v in s.items() if not k.endswith(("_sum", "_cnt"))},
    )
    print(f"{a.out}: {Path(a.out).stat().st_size / 1e6:.0f} MB")


if __name__ == "__main__":
    main()
