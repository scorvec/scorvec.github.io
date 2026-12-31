"""The drag of the hills and gravity waves that each forecast model resolves, beside ERA5's on the same days.

  ifs-0p1      the IFS control on the 0.1-degree open data, close to its own 9 km grid
  ifs-0p25     the same forecast on the 0.25-degree open data
  aifs-single  the deterministic AIFS, 0.25 degrees
  aifs-ens     the control of AIFS-ENS, 0.25 degrees
  gdps         Canada's GDPS (GEM), 0.15 degrees, close to its own 15 km grid; no vertical velocity at 100 hPa
  era5         0.25 degrees, from ARCO-ERA5 (final or preliminary)

For the second and the tenth day of each 00 UTC forecast, at 00, 06, 12 and 18 UTC:
  mountain  the mountain torque on the model's own terrain, by the east-west wavelength of the terrain (Hadley), with the
            centred difference the budgets use and with the exact derivative
  bands     the momentum all waves carry up through a level, -[u'w']/g with w the pressure velocity, by wavelength
  near      the same near mountains only, waves shorter than CUTS; "still_" what is left in the mean of the four hours
  motion    the variance of w near mountains by the same cuts (Pa2 s-2): how much vertical motion a model keeps
Signs and methods are drag_parts.py's; near mountains is ERA5's mask for every model. Also the size and slope of the hills
under the grid, which the drag scheme works from ("under"). By two-degree belts, north to south.

ECMWF open data from the Google Cloud mirror only; the GDPS from ECCC's HPFX server, which keeps about 50 days (start dates
it no longer holds are left empty); the GFS, for the terrain test and torque_record.py, from NOAA's S3 bucket; the control
of Canada's GEPS (GEM, 25 km; 0.5-degree data), for torque_record.py, from HPFX too.

    python resolved_models.py run --dates 20261022 20261024 --out part.npz
    python resolved_models.py combine --parts parts --out resolved_models.npz
    python resolved_models.py stats --data resolved_models.npz    # -> studies/momentum-budget/resolved_models.json
    python resolved_models.py ground --dates 20261214    # do a model's published terrain and surface pressure match?
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from itertools import pairwise
from pathlib import Path

import eccodes as ec
import numpy as np
import pandas as pd
import requests as web
import xarray as xr
from drag_parts import G0, HOURS, RD, STORE, near_mountains
from resolved_drag import DRAWS, A
from resolved_drag import H as ERA5_TERRAIN
from scipy import fft

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ecmwf"))
import rangefetch as rf  # the Google Cloud mirror only, by construction

LEADS = (1, 9)  # days from the start to the day's first hour
LEVELS = (100, 200, 500, 700)  # hPa
EDGES = (0, 50, 100, 200, 300, 500, 1000, 2000, 5000, np.inf)  # km
CUTS = (100, 200, 500, 1000)  # km
SOURCES = {  # name -> (model, stream, file kind, resolution)
    "ifs-0p1": ("ifs", "oper", "fc", "0p1"),
    "ifs-0p25": ("ifs", "oper", "fc", "0p25"),
    "aifs-single": ("aifs-single", "oper", "fc", "0p25"),
    "aifs-ens": ("aifs-ens", "enfo", "cf", "0p25"),
}
GDPS = (
    "https://hpfx.collab.science.gc.ca/{date}/WXO-DD/model_gdps/15km/{hh}/{step:03d}/"
    "{date}T{hh}Z_MSC_GDPS_{name}_LatLon0.15_PT{step:03d}H.grib2"
)
GDPS_NAMES = {"gh": "GeopotentialHeight", "t": "AirTemp"}
GDPS_NAMES |= {
    "sp": "Pressure_Sfc",
    "msl": "Pressure_MSL",
    "z": "GeopotentialHeight_Sfc",
    "u": "WindU",
    "w": "VerticalVelocity",
}
GDPS_LEVELS = LEVELS[1:]
GEPS = (
    "https://hpfx.collab.science.gc.ca/{date}/WXO-DD/ensemble/geps/grib2/raw/{hh}/{step:03d}/"
    "CMC_geps-raw_{name}_latlon0p5x0p5_{date}{hh}_P{step:03d}_allmbrs.grib2"
)
GEPS_NAMES = {"sp": "PRES_SFC_0", "z": "HGT_SFC_0", "gh": "HGT_ISBL_{:04d}", "t": "TMP_ISBL_{:04d}"}
GFS = "https://noaa-gfs-bdp-pds.s3.amazonaws.com/gfs.{date}/{hh}/atmos/gfs.t{hh}z.pgrb2.0p25.f{step:03d}"
GFS_NAMES = {"sp": "PRES", "z": "HGT", "gh": "HGT", "t": "TMP", "u": "UGRD", "w": "VVEL", "msl": "PRMSL"}
METRES = ("gdps", "geps", "gfs")  # their terrain is a height; the others' a geopotential
COLUMN = (1000, 925, 850, 700, 600, 500, 400)  # hPa, from the ground up: what every model publishes
GDPS_COLUMN = (1015, 1000, 985, 970, 950, 925, 900, 875, 850, 800, 750, 700, 650, 600, 550, 500, 450)
GEPS_COLUMN = (1000, 925, 850, 700, 500, 250)
FIXED = 1_000_000  # any time in the satellite era: the fields that do not change
UNDER = {"sdor": "standard_deviation_of_orography", "slor": "slope_of_sub_gridscale_orography"}


class Grid:
    """A regular grid from pole to pole with the terrain h on it."""

    def __init__(self, h: np.ndarray):
        rows, self.n = h.shape
        edge = np.linspace(0, 90, rows)  # two-degree belts from the north pole to each row
        half = 45 / (rows - 1)
        north, south = np.clip(edge - half, 0, 90), np.clip(edge + half, 0, 90)
        belt = np.arange(90)[:, None]
        self.into = np.clip(np.minimum(south, belt + 1) - np.maximum(north, belt), 0, None) / (2 * half)
        step = 2 * np.pi / self.n
        lat = np.linspace(90, -90, rows)
        self.cos = np.clip(np.cos(np.deg2rad(lat)), 0, None)
        k = np.arange(self.n // 2 + 1)
        self.wavelength = 2 * np.pi * A / 1e3 * self.cos[:, None] / np.maximum(k, 1e-3)
        self.band = np.digitize(self.wavelength, EDGES[1:-1])
        self.twice = np.where((k == 0) | (k == k[-1]), 1.0, 2.0)
        terrain = fft.rfft(h, axis=-1)
        self.slopes = [terrain * 1j * np.sin(k * step) / step, terrain * 1j * k]
        self.slopes[1][:, -1] = 0  # the shortest wave has no slope at its own points
        self.torque = A**3 * self.cos**2 * step**2 / 1e18  # a stress summed over longitude, in Hadley
        self.push = A**2 * self.cos * step**2 / 1e18
        mask = near_mountains()
        rows_of = np.rint(np.linspace(0, mask.shape[0] - 1, rows)).astype(int)
        cols_of = np.rint(np.arange(self.n) * mask.shape[1] / self.n).astype(int) % mask.shape[1]
        self.near = mask[rows_of][:, cols_of]

    def belts(self, x: np.ndarray) -> np.ndarray:
        """Sums over two degrees of latitude (the last axis); a row on the edge of two belts is shared between them."""
        return x @ self.into.T

    def by_band(self, c: np.ndarray) -> np.ndarray:
        """Sums of a cross spectrum over each band of wavelength: (band, ..., latitude)."""
        return np.stack([np.where(self.band == b, c, 0).sum(-1) for b in range(len(EDGES) - 1)])

    def mountain(self, sp: np.ndarray) -> np.ndarray:
        """(centred or exact, band, belt)"""
        p = fft.rfft(sp.astype(float), axis=-1)
        both = [self.by_band((p * s.conj()).real * self.twice / self.n) * -self.push for s in self.slopes]
        return self.belts(np.stack(both))

    def waves(self, u: np.ndarray, w: np.ndarray, sp: np.ndarray, hpa: float) -> dict:
        """One level's fluxes and vertical motion. Under the ground nothing moves."""
        air = sp > hpa * 100
        fu, fw = (fft.rfft(x.astype(np.float32), axis=-1) for x in (u, np.where(air, w, 0)))
        cross = (fu * fw.conj()).real * self.twice / self.n
        cross[:, 0] = 0  # the zonal means' product is not a wave's
        near, motion = [], []
        for km in CUTS:
            a, b = (np.where(air, fft.irfft(np.where(self.wavelength < km, x, 0), n=self.n), 0) for x in (fu, fw))
            near.append((-a * b / G0 * self.near).sum(-1) * self.torque)
            motion.append((b**2 * self.near).sum(-1) * self.cos)
        return {
            "bands": self.belts(-self.by_band(cross) / G0 * self.torque),
            "near": self.belts(np.stack(near)),
            "motion": self.belts(np.stack(motion)) / np.maximum(self.belts(self.near.sum(-1) * self.cos), 1e-9),
        }

    def under(self, hills: dict) -> np.ndarray:
        """Belt means near mountains of the size of the hills under the grid, their slope and the two multiplied."""
        fields = (hills["sdor"], hills["slor"], hills["sdor"] * hills["slor"])
        weight = np.maximum(self.belts(self.near.sum(-1) * self.cos), 1e-9)
        return np.stack([self.belts((x * self.near).sum(-1) * self.cos) / weight for x in fields])


def decoded(blob: bytes) -> np.ndarray:
    """A message as (north to south, 0 to 360 degrees east)."""
    h = ec.codes_new_from_message(blob)
    try:
        n, rows = ec.codes_get(h, "Ni"), ec.codes_get(h, "Nj")
        north, first = (ec.codes_get(h, f"{k}OfFirstGridPointInDegrees") for k in ("latitude", "longitude"))
        assert abs(north) == 90 and n == 2 * (rows - 1), f"not a grid from pole to pole: {rows} x {n} from {north}"
        x = ec.codes_get_values(h).reshape(rows, n).astype(np.float32)
    finally:
        ec.codes_release(h)
    assert np.isfinite(x).all() and x.max() < 1e8, "missing values"
    return np.roll(x if north > 0 else x[::-1], round(first * n / 360), axis=1)


def got(url: str, **how) -> web.Response:
    """The answer to a request, tried again when the server stalls."""
    for wait in (5, 20, 60, 120, None):
        try:
            r = web.get(url, timeout=45, **how)
            if r.status_code < 500:
                r.raise_for_status()
                return r
            problem = f"HTTP {r.status_code}"
        except (web.ConnectionError, web.Timeout) as e:
            problem = e
        if wait is None:
            raise RuntimeError(f"{url}: {problem}")
        time.sleep(wait)


def canadian(date: str, step: int, wanted: list, hh: str = "00") -> dict:
    """{(parameter, level or None): values} of one step of the GDPS, one file for each field."""

    def read(key):
        p, level = key
        name = GDPS_NAMES[p] + ("" if level is None else f"_IsbL-{level:04d}")
        return key, decoded(got(GDPS.format(date=date, hh=hh, step=step, name=name)).content)

    with ThreadPoolExecutor(4) as pool:
        return dict(pool.map(read, wanted))


def control(date: str, step: int, wanted: list, hh: str = "00") -> dict:
    """{(parameter, level or None): values} of one step of the GEPS's control, the first message of each field's file."""

    def read(key):
        p, level = key
        url = GEPS.format(date=date, hh=hh, step=step, name=GEPS_NAMES[p].format(level))
        size = int.from_bytes(got(url, headers={"Range": "bytes=0-15"}).content[8:], "big")
        blob = got(url, headers={"Range": f"bytes=0-{size - 1}"}).content
        h = ec.codes_new_from_message(blob)
        kind = ec.codes_get(h, "dataType")
        ec.codes_release(h)
        assert kind == "cf", f"{url} begins with {kind}, not the control"
        return key, decoded(blob) * (10 if p == "z" else 1)  # the terrain is in tens of metres

    with ThreadPoolExecutor(4) as pool:
        return dict(pool.map(read, wanted))


def american(date: str, step: int, wanted: list, hh: str = "00") -> dict:
    """{(parameter, level or None): values} of one step of the GFS at 0.25 degrees, by byte range from NOAA's bucket."""
    url = GFS.format(date=date, hh=hh, step=step)
    lines = [x.split(":") for x in got(url + ".idx").text.splitlines()]
    where = {(x[3], x[4]): f"bytes={x[1]}-{int(after[1]) - 1}" for x, after in pairwise(lines)}

    def read(key):
        p, level = key
        place = f"{level} mb" if level else "mean sea level" if p == "msl" else "surface"
        return key, decoded(got(url, headers={"Range": where[GFS_NAMES[p], place]}).content)

    with ThreadPoolExecutor(4) as pool:
        return dict(pool.map(read, wanted))


def fields(date: str, source: str, step: int, wanted: list, hh: str = "00") -> dict:
    """{(parameter, level or None): values} of one step."""
    if source in METRES:
        return {"gdps": canadian, "geps": control, "gfs": american}[source](date, step, wanted, hh)
    model, stream, kind, resol = SOURCES[source]
    out = {}
    for levtype in ("sfc", "pl"):
        names = {(p, lev) for p, lev in wanted if (lev is None) == (levtype == "sfc")}
        if not names:
            continue
        where = {"stream": stream, "resol": resol, "levtype": levtype if resol != "0p25" else None}
        index = rf.fetch_index(date, hh, model, step, kind, **where)
        path = rf.path_for(date, hh, model, step, kind, **where) + ".grib2"
        found = {}
        for e in index:
            key = (e["param"], int(e["levelist"]) if levtype == "pl" and "levelist" in e else None)
            if e.get("levtype") == levtype and key in names:
                found[key] = e
        assert set(found) == names, f"{source} {date} +{step} h: {names - set(found)} not in the file"

        def read(item, path=path):
            key, e = item
            return key, decoded(rf.fetch_ranges(path, rf.coalesce([e])))

        with ThreadPoolExecutor(4) as pool:
            out |= dict(pool.map(read, found.items()))
    return out


def day(grid: Grid, read) -> dict:
    """The four times of a day and the fluxes of the day's mean fields; read(hour) gives {"sp", "u", "w"}."""
    rows, mean = [], {}
    for hour in HOURS:
        f = read(hour)
        rows.append(everything(grid, f))
        for k, x in f.items():
            mean[k] = mean.get(k, 0) + x / len(HOURS)
    still = everything(grid, mean)
    return {k: np.stack([r[k] for r in rows]) for k in rows[0]} | {f"still_{k}": still[k] for k in ("bands", "near")}


def everything(grid: Grid, f: dict) -> dict:
    levels = [grid.waves(f["u"][i], f["w"][i], f["sp"], p) for i, p in enumerate(LEVELS[-len(f["u"]) :])]
    return {k: np.stack([x[k] for x in levels]) for k in levels[0]} | {"mountain": grid.mountain(f["sp"])}


def forecast(date: str, source: str) -> dict:
    still = [("z", None), *((p, None) for p in UNDER if source.startswith("ifs"))]
    ground = fields(date, source, 0, still)
    grid = Grid(ground["z", None] / (1 if source in METRES else G0))
    levels = GDPS_LEVELS if source == "gdps" else LEVELS
    out = []
    for lead in LEADS:

        def read(hour, lead=lead):
            f = fields(date, source, 24 * lead + hour, [("sp", None), *((p, n) for p in "uw" for n in levels)])
            return {"sp": f["sp", None], **{p: np.stack([f[p, n] for n in levels]) for p in "uw"}}

        out.append(day(grid, read))
    out = {k: np.stack([r[k] for r in out]) for k in out[0]}
    if len(still) > 1:
        out["under"] = grid.under({p: ground[p, None] for p in UNDER})
    return out


def analysis(days: list) -> dict:
    """ERA5 on the valid days, in the order of the leads of each start date."""
    ds = xr.open_zarr(STORE, chunks=None, storage_options={"token": "anon"})
    grid, times = Grid(ERA5_TERRAIN), ds.indexes["time"]
    keep = [int(np.where(ds.level.values == p)[0][0]) for p in LEVELS]
    cube = {"u": "u_component_of_wind", "w": "vertical_velocity"}

    def read(d, hour):
        t = d + pd.Timedelta(hours=hour)

        def one(name):
            return np.asarray(ds[name].isel(time=times.get_loc(t)).values, np.float32)

        with ThreadPoolExecutor(3) as pool:
            sp, u, w = pool.map(one, ("surface_pressure", *cube.values()))
        assert all(np.isfinite(x).all() for x in (sp, u, w)), f"ERA5 {t}: missing values"
        return {"sp": sp, "u": u[keep], "w": w[keep]}

    done = {d: day(grid, partial(read, d)) for d in sorted(set(days))}
    out = {k: np.stack([done[d][k] for d in days]) for k in done[days[0]]}
    out = {k: v.reshape(-1, len(LEADS), *v.shape[1:]) for k, v in out.items()}
    fixed = {p: np.nan_to_num(ds[name].isel(time=FIXED).values) for p, name in UNDER.items()}
    return out | {"under": grid.under(fixed)}


def run(a: argparse.Namespace) -> None:
    t0, got = time.time(), {}
    for source in (*SOURCES, "gdps"):
        rows = {}
        for date in a.dates:
            try:
                rows[date] = forecast(date, source)
            except web.HTTPError as e:
                if source != "gdps" or e.response.status_code != 404:
                    raise
                print(f"::warning::GDPS {date}: no longer on the server")
                continue
            print(f"{source} {date}, {time.time() - t0:.0f} s", flush=True)
        for k, x in next(iter(rows.values()), {}).items():
            empty = np.full_like(x, np.nan)
            got[f"{source}|{k}"] = x if k == "under" else np.stack([rows.get(d, {k: empty})[k] for d in a.dates])
    days = [pd.Timestamp(d) + pd.Timedelta(days=lead) for d in a.dates for lead in LEADS]
    got |= {f"era5|{k}": v for k, v in analysis(days).items()}
    print(f"era5, {time.time() - t0:.0f} s", flush=True)
    np.savez_compressed(a.out, dates=np.array(a.dates), **{k: v.astype(np.float32) for k, v in got.items()})


def rebuilt(h: np.ndarray, heights: np.ndarray, warmth: np.ndarray, levels: tuple) -> np.ndarray:
    """Surface pressure (Pa) on the terrain h from the heights and temperatures of the levels, from the ground up: down
    from the lowest level above the ground, with the lapse rate of the layer over it."""
    above = np.argmax(heights >= h, axis=0)
    above = np.minimum(above, len(levels) - 2)[None]
    z, up = (np.take_along_axis(heights, above + i, 0)[0] for i in (0, 1))
    t, over = (np.take_along_axis(warmth, above + i, 0)[0] for i in (0, 1))
    mean = t + (t - over) / (z - up) * (h - z) / 2
    return np.array(levels)[above[0]] * 100 * np.exp(G0 * (z - h) / (RD * mean))


def ground(a: argparse.Namespace) -> None:
    """The mountain torque of the published surface pressure beside that of the pressure rebuilt on the same terrain."""
    print("day 2, 00 UTC; torque in Hadley: whole, hills under 500 km, and the rest")
    for date in a.dates:
        for source in ("ifs-0p1", "ifs-0p25", "aifs-single", "gdps", "gfs"):
            levels = GDPS_COLUMN if source == "gdps" else COLUMN
            h = fields(date, source, 0, [("z", None)])["z", None] / (1 if source in METRES else G0)
            f = fields(date, source, 24, [("sp", None), *((p, n) for p in ("gh", "t") for n in levels)])
            column = (np.stack([f[p, n] for n in levels]) for p in ("gh", "t"))
            grid, own, again = Grid(h), f["sp", None], rebuilt(h, *column, levels)
            apart = (own - again) / 100
            print(
                f"{date} {source}: pressure differs by {apart.mean():+.2f} hPa, sd {apart[grid.near].std():.2f} near mountains"
            )
            for name, area in (("globe", slice(None)), ("30-60N", slice(15, 30)), ("30-60S", slice(60, 75))):
                for label, sp in (("published", own), ("rebuilt", again)):
                    t = grid.mountain(sp)[0][:, area].sum(-1)
                    print(f"  {name:7s} {label:10s} {t.sum():7.1f} {t[:5].sum():7.1f} {t[5:].sum():7.1f}", flush=True)


def combine(a: argparse.Namespace) -> None:
    files = sorted((np.load(f) for f in Path(a.parts).rglob("*.npz")), key=lambda f: f["dates"][0])
    out = {}
    for k in files[-1].files:  # the latest start dates have every source
        if k.endswith("|under"):
            out[k] = files[-1][k]
        else:
            like = files[-1][k]
            empty = [np.full((len(f["dates"]), *like.shape[1:]), np.nan, np.float32) for f in files if k not in f]
            out[k] = np.concatenate([*empty, *(f[k] for f in files if k in f)])
    np.savez_compressed(a.out, levels=LEVELS, edges=EDGES, cuts=CUTS, leads=LEADS, **out)
    print(f"{len(out['dates'])} start dates, {Path(a.out).stat().st_size / 1e6:.1f} MB")


def statistics(a: argparse.Namespace) -> None:
    """The wave drag near mountains and the swing of the short hills' torque, each over ERA5's on the same days."""
    f = np.load(a.data)
    north = np.arange(89.0, -90, -2)
    areas = {"b3060n": (north > 30) & (north < 60), "b6030s": (north < -30) & (north > -60), "glob": north < 90}
    rng, block = np.random.default_rng(1), 4  # start dates: about a week

    def interval(stat, n):
        starts = rng.integers(0, n - block + 1, (DRAWS, -(-n // block)))
        picks = (starts[..., None] + np.arange(block)).reshape(DRAWS, -1)[:, :n]
        return np.percentile([stat(i) for i in picks], [2.5, 97.5])

    def against(x, y, stat):
        """[x over y, its interval] on the days both have"""
        both = np.isfinite(x) & np.isfinite(y)
        x, y = x[both], y[both]
        ends = interval(lambda i: stat(x[i]) / stat(y[i]), len(x))
        return [round(float(v), 2) for v in (stat(x) / stat(y), *ends)]

    def flux(source, lead, m, km):
        x = f[f"{source}|near"][:, lead].mean(1)  # date, level, cut, belt; the GDPS lacks the top level
        return x[:, LEVELS.index(500) - len(LEVELS), CUTS.index(km)][:, m].sum(-1)

    def short(source, lead, m):
        x = f[f"{source}|mountain"][:, lead].mean(1)
        return x[:, 0, : EDGES.index(500)][..., m].sum((-1, -2))

    out = {"dates": f["dates"][[0, -1]].tolist(), "n": len(f["dates"]), "days": [d + 1 for d in LEADS], "areas": {}}
    sources = [*SOURCES, "gdps"]
    out["n_gdps"] = int(np.isfinite(flux("gdps", 0, areas["glob"], 1000)).sum())
    for name, m in areas.items():
        out["areas"][name] = area = {}
        for i, day_ in enumerate(out["days"]):
            truth = {km: flux("era5", i, m, km) for km in (200, 1000)}
            area[f"day{day_}"] = {
                "era5": {str(km): round(float(x.mean()), 2) for km, x in truth.items()},
                "minus": {s: round(float(np.nanmean(flux(s, i, m, 1000) - truth[1000])), 2) for s in sources},
                "waves": {
                    s: {str(k): against(flux(s, i, m, k), x, np.mean) for k, x in truth.items()} for s in sources
                },
                "short": {s: against(short(s, i, m), short("era5", i, m), np.std) for s in sources},
                "gdps_over_ifs": against(flux("gdps", i, m, 1000), flux("ifs-0p1", i, m, 1000), np.mean),
            }
    Path(a.out).write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(required=True)
    r = sub.add_parser("run")
    r.add_argument("--dates", nargs="+", required=True)
    r.add_argument("--out", required=True)
    r.set_defaults(do=run)
    g = sub.add_parser("ground")
    g.add_argument("--dates", nargs="+", required=True)
    g.set_defaults(do=ground)
    c = sub.add_parser("combine")
    c.add_argument("--parts", required=True)
    c.add_argument("--out", required=True)
    c.set_defaults(do=combine)
    t = sub.add_parser("stats")
    t.add_argument("--data", required=True)
    t.add_argument("--out", default="studies/momentum-budget/resolved_models.json")
    t.set_defaults(do=statistics)
    a = ap.parse_args()
    a.do(a)


if __name__ == "__main__":
    main()
