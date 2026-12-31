#!/usr/bin/env python3
"""The single runs' cloud cover and type of precipitation against satellites and airports, for verification.html.

Cloud cover: total cloud cover at 00Z, days 1 to 10, against the cloud mask of GOES-19 and GOES-18 (NOAA, 2 km): the
share of a 1.5 degree cell's clear or cloudy pixels that are cloudy, where the satellite looks down at less than ZENITH
degrees from the vertical, each cell from the satellite that sees it more steeply. So the maps cover the Americas and
the oceans either side. GDPS publishes a cover weighted by the clouds' opacity (63% on average where the satellites see
overcast, the others about 90%): it has no mean error or RMSE here, only the match of its pattern.

Type of precipitation: what falls at 00Z where a model's precipitation rate is RATE or more (AIFS publishes no rate: its
mean over the six hours before), against what fell at airports then, from all their METARs and SPECIs around it and the
remarks in them (weather_type.py; NOAA's MADIS archive), read at the nearest gridpoint.

  snow    any report or forecast with snow in it, rain and snow mixed included
  rain    rain or drizzle only
  ice     freezing rain, freezing drizzle or ice pellets (AIFS has neither, and is not scored)
  wintry  snow or ice of any kind, a type the station could not tell (UP) in the cold among it
A station counts once it has reported precipitation in the window: some have no sensor for it. A type that is only known
to be wintry is a false alarm for rain and is left out of snow and ice.

Every model is scored on the same runs. Files of the database (verifydb.sh, releases verify-sky-YYYY-MM):
  sky-<m>_<init>.npz        cloud (lead, lat, lon) in percent on the 1.5 degree grid, and the type codes (TYPES) of
                            LAT_KEPT on the model's own grid
  goes-cloud_<day>.npz      the satellites' cloud cover on that grid (percent, NaN where not seen)
  airport-type_<day>.parquet  each airport's type code, temperature and what told the type (metar-type_: earlier files,
                            from the one nearest report without its remarks)

    sky.py fetch --model GFS --have have.txt --archive-out db-new      the runs the database lacks
    sky.py truth --have have.txt --archive-out db-new                  the days it lacks
    sky.py list --have have.txt                                        the files the figures need
    sky.py figures --derived fields --out assets/verification/sky
"""

from __future__ import annotations

import argparse
import gzip
import json
import re
import sys
import time
import urllib.error
import urllib.request
import warnings
from pathlib import Path

import ens_verify as E
import mverify_scores as D
import numpy as np
import pandas as pd
import weather_type

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
from latlon import G15, remap

MODELS = {"GFS": "gfs", "IFS": "ifs", "AIFS": "aifs", "GDPS": "gdps"}
DAYS = (1, 3, 5, 7, 10)
RATE = 0.2  # mm/h: below it ECCC gives no type
COVER = ("GFS", "IFS", "AIFS")  # the models whose cloud cover is a share of the sky
LAT_KEPT = (20.0, 72.0)
TYPES = {
    0: "none",
    1: "rain",
    2: "snow",
    3: "freezing rain",
    4: "ice pellets",
    5: "rain and snow",
    6: "wintry",
    9: "unknown",
}
WMO = {1: 1, 3: 3, 5: 2, 6: 2, 7: 5, 8: 4, 11: 1, 12: 3}  # GRIB code table 4.201, as ECMWF fills it
ECCC = {1: 1, 2: 5, 3: 3, 4: 4, 5: 2, 6: 0}  # ECCC's own numbers
GFS_FLAGS = (("CRAIN", "crain"), ("CSNOW", "csnow"), ("CFRZR", "cfrzr"), ("CICEP", "cicep"))

BACK = 70  # days a pass looks back
WAIT = 3  # days: MADIS opens an hour's file once it is 48 h old
WINDOW, MIN_RUNS = 60, 20
SATELLITES = ("noaa-goes19", "noaa-goes18")
ZENITH = 65.0
MIN_PIXELS = 300  # of a cell
SEEN = (156.0, 348.0)  # degrees east: what the two satellites cover between them
MADIS = "https://madis-data.ncep.noaa.gov/madisPublic1/data/archive"
REGIONS = {"na": ("North America", (25, 70, -170, -50)), "eu": ("Europe", (35, 71, -12, 42))}
NEAR = (271.15, 276.15)  # K: where rain or snow is in doubt
MIN_CASES = 200  # reports a score needs at a lead
MIN_ICE = 40
FDR_Q = 0.1


# ---- the forecasts -------------------------------------------------------------------------------------------------
def messages(blob: bytes) -> list[tuple]:
    """(shortName, latitudes, longitudes, values) of every GRIB message of a download; NaN where missing."""
    import eccodes

    out, i = [], 0
    while (i := blob.find(b"GRIB", i)) >= 0:
        n = int.from_bytes(blob[i + 8 : i + 16], "big")
        g = eccodes.codes_new_from_message(blob[i : i + n])
        i += n
        try:
            eccodes.codes_set(g, "missingValue", -1e20)
            ni, nj = eccodes.codes_get(g, "Ni"), eccodes.codes_get(g, "Nj")
            ends = (eccodes.codes_get_double(g, f"latitudeOf{e}GridPointInDegrees") for e in ("First", "Last"))
            west = eccodes.codes_get_double(g, "longitudeOfFirstGridPointInDegrees")
            lon = west + eccodes.codes_get_double(g, "iDirectionIncrementInDegrees") * np.arange(ni)
            v = eccodes.codes_get_values(g).reshape(nj, ni)
            out.append((eccodes.codes_get(g, "shortName"), np.linspace(*ends, nj), lon, np.where(v < -1e19, np.nan, v)))
        finally:
            eccodes.codes_release(g)
    return out


def recode(code: np.ndarray, table: dict) -> np.ndarray:
    """A model's own numbers of the types as TYPES; one without a type of ours is unknown."""
    code = np.rint(np.nan_to_num(code)).astype(int)
    out = np.where(code == 0, 0, 9).astype(np.uint8)
    for k, v in table.items():
        out[code == k] = v
    return out


def flagged(rain, snow, freezing, pellets) -> np.ndarray:
    """GFS's four yes-or-no fields as TYPES, the more dangerous type where several are set."""
    out = np.zeros(rain.shape, np.uint8)
    out[rain > 0.5] = 1
    out[snow > 0.5] = 2
    out[(rain > 0.5) & (snow > 0.5)] = 5
    out[pellets > 0.5] = 4
    out[freezing > 0.5] = 3
    return out


def step(model: str, init: str, day: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """One run's (cloud cover in percent, type codes, latitudes, longitudes) at a lead, on the model's own grid."""
    d, hh, h = init[:8], init[8:], 24 * day
    if model == "GFS":
        url = f"{D.GFS}/gfs.{d}/{hh}/atmos/gfs.t{hh}z.pgrb2.0p25.f{h:03d}"
        now = f"{h} hour fcst"
        want = [f"TCDC:entire atmosphere:{now}", f"PRATE:surface:{now}", *(f"{n}:surface:{now}" for n, _ in GFS_FLAGS)]
        got = {m[0]: m for m in messages(E.gefs_member(url, want))}
        cloud, rate = got["tcc"], got["prate"][3] * 3600
        kind = flagged(*(got[s][3] for _, s in GFS_FLAGS))
    elif model == "GDPS":
        base = f"{D.DATAMART}/{d}/WXO-DD/model_gdps/15km/{hh}/{h:03d}/{d}T{hh}Z_MSC_GDPS"
        cloud, rate, kind = (
            messages(D.get(f"{base}_{n}_Sfc_LatLon0.15_PT{h:03d}H.grib2"))[0]
            for n in ("TotalCloudCover", "PrecipRate", "PrecipType-Instant")
        )
        rate, kind = rate[3] * 3600, recode(kind[3], ECCC)
    else:
        base = f"{D.GOOGLE}/{d}/{hh}z/{D.MODELS[model]}/0p25/oper/{d}{hh}0000"

        def read(at: int, names: tuple) -> dict:
            blob = E.ecmwf_bytes(f"{base}-{at}h-oper-fc", {(n, "sfc", None) for n in names}, ("fc",))
            return {m[0]: m for m in messages(blob)}

        if model == "IFS":
            got = read(h, ("tcc", "tprate", "ptype"))
            rate, kind = got["tprate"][3] * 3600, recode(got["ptype"][3], WMO)
        else:
            got, was = read(h, ("tcc", "tp", "sf")), read(h - 6, ("tp", "sf"))
            fell, snow = (got[n][3] - was[n][3] for n in ("tp", "sf"))  # mm in six hours
            rate, kind = fell / 6, np.where(snow > 0.5 * fell, 2, 1).astype(np.uint8)
        cloud = got["tcc"]
    _, lat, lon, cover = cloud
    top = np.nanmax(cover)
    if not (0.9 < top <= 1.05 or 90 < top <= 105):
        raise RuntimeError(f"{model} {init} day {day}: cloud cover reaches {top}")
    return cover * (100 if top < 2 else 1), np.where(rate >= RATE, kind, 0).astype(np.uint8), lat, lon


def run_file(model: str, init: str) -> str:
    return f"sky-{MODELS[model]}_{init}.npz"


def days_back(first: int = BACK, last: int = 1) -> list[str]:
    today = pd.Timestamp.now(tz="UTC").normalize()
    return [f"{today - pd.Timedelta(days=k):%Y%m%d}" for k in range(last, first + 1)]


def fetch(a) -> None:
    have, failed = names(a.have), []
    a.archive_out.mkdir(parents=True, exist_ok=True)
    for d in days_back(D.HPFX_DAYS - 1 if a.model == "GDPS" else BACK)[: a.most]:
        init = f"{d}00"
        if run_file(a.model, init) in have:
            continue
        try:
            cloud, kinds = [], []
            for day in DAYS:
                c, k, lat, lon = step(a.model, init, day)
                keep = (lat >= LAT_KEPT[0]) & (lat <= LAT_KEPT[1])
                cloud.append(remap(c, lat, lon, G15))
                kinds.append(k[keep])
        except (RuntimeError, OSError, KeyError) as err:  # left for the next pass
            print(f"::warning::{a.model} {init}: {type(err).__name__} {err}", flush=True)
            failed.append(init)
            continue
        np.savez_compressed(
            a.archive_out / run_file(a.model, init),
            days=np.array(DAYS),
            cloud=np.rint(cloud).clip(0, 100).astype(np.uint8),
            kind=np.array(kinds),
            lat=lat[keep].astype(np.float32),
            lon=lon.astype(np.float32),
        )
        share = {TYPES[t]: f"{100 * np.mean(np.array(kinds) == t):.2f}%" for t in TYPES}
        print(a.model, init, f"cloud {np.mean(cloud):.0f}%", share, flush=True)
    if len(failed) > 5:
        raise SystemExit(f"{a.model}: {len(failed)} runs failed")


# ---- the satellites ------------------------------------------------------------------------------------------------
def seen_from(lon0: float, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Latitude, longitude and the satellite's angle from the vertical (degrees) at scan angles x (columns) and y
    (rows), NaN off the disc (GOES-R Product User Guide, vol. 3, 5.1.2.8)."""
    a, b, far = 6378137.0, 6356752.31414, 42164160.0
    x, y = np.asarray(x, float)[None], np.asarray(y, float)[:, None]
    qa = np.sin(x) ** 2 + np.cos(x) ** 2 * (np.cos(y) ** 2 + (a / b) ** 2 * np.sin(y) ** 2)
    qb = -2 * far * np.cos(x) * np.cos(y)
    disc = qb**2 - 4 * qa * (far**2 - a**2)
    r = (-qb - np.sqrt(np.where(disc > 0, disc, np.nan))) / (2 * qa)
    sx, sy, sz = r * np.cos(x) * np.cos(y), -r * np.sin(x), r * np.cos(x) * np.sin(y)
    lat = np.arctan((a / b) ** 2 * sz / np.hypot(far - sx, sy))
    turn = np.arctan2(sy, far - sx)
    apart = np.arccos(np.clip(np.cos(lat) * np.cos(turn), -1, 1))
    angle = np.arctan2(np.sin(apart), np.cos(apart) - a / far)
    lon = lon0 - np.rad2deg(turn)
    return np.rad2deg(lat), (lon + 180) % 360 - 180, np.rad2deg(angle)


def in_cells(cloudy: np.ndarray, ok: np.ndarray, lat, lon, angle) -> tuple[np.ndarray, np.ndarray]:
    """The share (percent) of each 1.5 degree cell's good pixels that are cloudy, and their mean angle."""
    ny, nx = G15.shape
    use = ok & (angle < ZENITH)  # false where the angle is NaN
    row = np.rint((90 - lat[use]) / 1.5).astype(int)
    cell = row * nx + np.rint(lon[use] / 1.5).astype(int) % nx
    n, hit, tilt = (np.bincount(cell, w, ny * nx) for w in (None, cloudy[use].astype(float), angle[use]))
    full = n >= MIN_PIXELS
    n = np.maximum(n, 1)
    return tuple(np.where(full, v, np.nan).reshape(ny, nx) for v in (100 * hit / n, tilt / n))


def pull(url: str) -> bytes | None:
    """A file, None where there is none."""
    for attempt in range(4):
        try:
            ask = urllib.request.Request(url, headers={"User-Agent": "weather-research"})
            with urllib.request.urlopen(ask, timeout=120) as r:
                return r.read()
        except urllib.error.HTTPError as err:
            if err.code == 404:
                return None
            why = f"HTTP {err.code}"
        except OSError as err:
            why = type(err).__name__
        time.sleep(10 * (attempt + 1))
    raise RuntimeError(f"{url}: {why}")


def satellites(day: str) -> np.ndarray | None:
    """The cloud cover (percent) both satellites see at 00Z of a day; None unless both have a full scan of it."""
    from netCDF4 import Dataset

    when, best = pd.Timestamp(day), None
    for bucket in SATELLITES:
        base = f"https://{bucket}.s3.amazonaws.com"
        listing = pull(f"{base}/?list-type=2&prefix=ABI-L2-ACMF/{when:%Y/%j}/00/&max-keys=1")
        key = re.search(r"<Key>([^<]+_s\d{7}000[^<]+)</Key>", (listing or b"").decode())  # begun at 00:00-00:09
        if not key:
            return None
        with Dataset("mask", memory=pull(f"{base}/{key[1]}")) as f:
            mask, good = (np.ma.filled(f[v][:], 255) for v in ("BCM", "DQF"))
            lon0 = float(f["goes_imager_projection"].longitude_of_projection_origin)
            lat, lon, angle = seen_from(lon0, f["x"][:].filled(np.nan), f["y"][:].filled(np.nan))
        cover, tilt = in_cells(mask == 1, (mask <= 1) & (good == 0), lat, lon, angle)
        if best is None:
            best, steep = cover, tilt
        else:
            best = np.where(np.isnan(best) | (tilt < steep), np.where(np.isnan(cover), best, cover), best)
    return best


# ---- the airports --------------------------------------------------------------------------------------------------
def letters(d, name: str) -> list[str]:
    """A variable of characters as text, each up to its first null."""
    from netCDF4 import chartostring

    if name not in d.variables:
        raise SystemExit(f"no {name} among {sorted(d.variables)}")
    return [str(s).split("\0")[0].strip() for s in chartostring(np.ma.filled(d[name][:], b"\0"))]


def airports(day: str) -> pd.DataFrame | None:
    """What fell at each airport at 00Z of the day: station, lat, lon, type code, temperature (K) and what told the type.
    None while the archive has not both hours' files."""
    from netCDF4 import Dataset

    when, reports, places = pd.Timestamp(day), {}, {}
    for hour in (when - pd.Timedelta(hours=1), when):
        body = pull(f"{MADIS}/{hour:%Y/%m/%d}/point/metar/netcdf/{hour:%Y%m%d_%H}00.gz")
        if body is None:
            return None
        with Dataset("metar", memory=gzip.decompress(body)) as d:
            words = [letters(d, k) for k in ("stationName", "presWeather", "rawMETAR")]
            num = [np.ma.filled(d[k][:].astype(float), np.nan) for k in ("latitude", "longitude", "timeObs", "temperature")]  # fmt: skip
        for name, weather, raw, lat, lon, time_, kelvin in zip(*words, *num):
            if LAT_KEPT[0] <= lat <= LAT_KEPT[1] and np.isfinite(time_):
                places[name] = lat, lon
                reports.setdefault(name, []).append(
                    weather_type.read(time_, weather, raw, kelvin if 200 < kelvin < 330 else np.nan)
                )
    rows = []
    for name, rs in reports.items():
        rs.sort(key=lambda r: r.time)
        if any(abs(r.time - when.timestamp()) <= weather_type.AROUND for r in rs):
            rows.append((name, *places[name], *weather_type.falling(rs, when.timestamp())))
    r = pd.DataFrame(rows, columns=["station", "lat", "lon", "code", "t", "told"])
    return r.astype({"code": np.uint8, "t": np.float32})


def truth(a) -> None:
    have = names(a.have)
    a.archive_out.mkdir(parents=True, exist_ok=True)
    for d in days_back(last=WAIT)[: a.most]:
        if (name := f"goes-cloud_{d}00.npz") not in have:
            cover = satellites(d)
            if cover is None:
                print(f"::warning::no cloud mask at 00Z of {d}")
            else:
                np.savez_compressed(a.archive_out / name, cloud=cover.astype(np.float32))
                print(d, f"satellites: {np.isfinite(cover).sum()} cells, {np.nanmean(cover):.0f}% cloudy", flush=True)
        if (name := f"airport-type_{d}00.parquet") not in have:
            r = airports(d)
            if r is None:
                print(f"::warning::no airport reports at 00Z of {d}")
            else:
                r.to_parquet(a.archive_out / name)
                print(
                    d,
                    f"{len(r)} airports",
                    {TYPES[k]: int(n) for k, n in r["code"].value_counts().items()},
                    "told by",
                    r.loc[r["code"] > 0, "told"].value_counts().to_dict(),
                    flush=True,
                )


# ---- the scores ----------------------------------------------------------------------------------------------------
def names(path: Path) -> set[str]:
    return set(path.read_text().split())


def verifying(init: str, day: int) -> str:
    return f"{pd.to_datetime(init, format='%Y%m%d%H') + pd.Timedelta(days=day):%Y%m%d}00"


def runs_of(have: set[str], kind: str) -> list[str]:
    """The newest WINDOW runs every model has whose five days the observations of a kind cover."""
    obs = "goes-cloud_{}.npz" if kind == "cloud" else "airport-type_{}.parquet"
    inits = {n.split("_")[1][:10] for n in have if n.startswith("sky-gfs_")}
    ok = [
        i
        for i in sorted(inits)
        if all(run_file(m, i) in have for m in MODELS) and all(obs.format(verifying(i, d)) in have for d in DAYS)
    ]
    return ok[-WINDOW:]


def needed(have: set[str]) -> list[str]:
    out = set()
    for kind, obs in (("cloud", "goes-cloud_{}.npz"), ("kind", "airport-type_{}.parquet")):
        for i in runs_of(have, kind):
            out |= {run_file(m, i) for m in MODELS} | {obs.format(verifying(i, d)) for d in DAYS}
    return sorted(out)


def cloud_errors(folder: Path, runs: list[str]) -> tuple[dict, dict, np.ndarray]:
    """{model: (run, day, lat, lon) error in percentage points}, {model: (run, day) rank correlation with the satellites
    over the cells they see}, and the satellites' mean over the days verified."""
    from scipy.stats import spearmanr

    seen = {}
    for v in sorted({verifying(i, d) for i in runs for d in DAYS}):
        with np.load(folder / f"goes-cloud_{v}.npz") as z:
            seen[v] = z["cloud"]
    out, match = {}, {}
    for m in MODELS:
        out[m] = np.empty((len(runs), len(DAYS), *G15.shape), np.float32)
        match[m] = np.empty((len(runs), len(DAYS)))
        for r, i in enumerate(runs):
            with np.load(folder / run_file(m, i)) as z:
                cloud = z["cloud"].astype(np.float32)
            for k, d in enumerate(DAYS):
                true = seen[verifying(i, d)]
                ok = np.isfinite(true)
                out[m][r, k] = cloud[k] - true
                match[m][r, k] = spearmanr(cloud[k][ok], true[ok]).statistic
    return out, match, np.nanmean(np.stack(list(seen.values())), axis=0)


EVENTS = {"snow": (2, 5), "rain": (1,), "ice": (3, 4), "wintry": (2, 3, 4, 5, 6)}
COUNTS = ("hit", "miss", "false")
KIND_SCORES = ("snow", "rain", "ice", "wintry", "right")


def counts(fcst: np.ndarray, obs: np.ndarray, t: np.ndarray) -> np.ndarray:
    """(score, 3) sums over stations: hits, misses and false alarms of each of EVENTS, and last, of the stations near
    freezing with rain or snow where the model has rain or snow too: those of the same type, the snow forecast as
    rain and the rain forecast as snow."""
    out = []
    for name, codes in EVENTS.items():
        known = (obs != 9) & (fcst != 9) & ((obs != 6) | (name in ("rain", "wintry")))
        f, o = np.isin(fcst, codes) & known, np.isin(obs, codes) & known
        out.append([(f & o).sum(), (o & ~f).sum(), (f & ~o).sum()])
    near = np.isin(obs, (1, 2)) & np.isin(fcst, (1, 2)) & (t >= NEAR[0]) & (t <= NEAR[1])
    f, o = fcst[near] == 2, obs[near] == 2
    out.append([(f == o).sum(), (o & ~f).sum(), (f & ~o).sum()])
    return np.array(out, float)


def kind_counts(folder: Path, runs: list[str]) -> dict:
    """{model: (run, day, region, score, 3)} sums."""
    obs = {
        v: pd.read_parquet(folder / f"airport-type_{v}.parquet") for v in {verifying(i, d) for i in runs for d in DAYS}
    }
    able = {s for r in obs.values() for s in r.loc[r["code"] > 0, "station"]}
    obs = {v: r[r["station"].isin(able)] for v, r in obs.items()}
    out = {}
    for m in MODELS:
        out[m] = np.zeros((len(runs), len(DAYS), len(REGIONS), len(KIND_SCORES), 3))
        for r, i in enumerate(runs):
            with np.load(folder / run_file(m, i)) as z:
                kind, lat, lon = z["kind"], z["lat"], z["lon"]
            for k, d in enumerate(DAYS):
                o = obs[verifying(i, d)]
                row = np.rint((o["lat"].to_numpy() - lat[0]) / (lat[1] - lat[0])).astype(int).clip(0, lat.size - 1)
                col = np.rint((o["lon"].to_numpy() - lon[0]) / (lon[1] - lon[0])).astype(int) % lon.size
                f = kind[k][row, col]
                for g, (_, (south, north, west, east)) in enumerate(REGIONS.values()):
                    w = (o["lat"].between(south, north) & o["lon"].between(west, east)).to_numpy()
                    out[m][r, k, g] = counts(f[w], o["code"].to_numpy()[w], o["t"].to_numpy()[w])
    return out


def ratio(sums: np.ndarray) -> np.ndarray:
    """hits / (hits + misses + false alarms) in percent: the threat score, and for "right" the share of the right type."""
    total = sums.sum(-1)
    return np.where(total > 0, 100 * sums[..., 0] / np.maximum(total, 1), np.nan)


def resampled(n: int, block: int = 5, draws: int = 1000) -> np.ndarray:
    """(draw, n) indices of the runs: blocks of days that follow each other, round the ends."""
    rng = np.random.default_rng(0)
    first = rng.integers(0, n, (draws, int(np.ceil(n / block))))
    return ((first[..., None] + np.arange(block)) % n).reshape(draws, -1)[:, :n]


# ---- the figures ---------------------------------------------------------------------------------------------------
def by_day(ax, lines: dict, name: str) -> None:
    """Each model's score by day, {model: (values, low, high)}, moved a little sideways so that the bars stay apart."""
    import house

    for k, (m, (v, lo, hi)) in enumerate(lines.items()):
        x, ok = np.arange(len(DAYS)) + 0.07 * (k - 1.5), np.isfinite(v)
        c = house.MODEL[MODELS[m]]
        ax.vlines(x[ok], lo[ok], hi[ok], color=c, lw=1.6, alpha=0.55)
        ax.plot(x[ok], v[ok], color=c, lw=2.4, marker="o", ms=5, label=m)
    ax.set_xticks(range(len(DAYS)), DAYS)
    ax.set_xlabel("Day of the forecast")
    ax.set_title(name, loc="left", fontsize=12, fontweight="semibold")


def dates(runs: list[str]) -> str:
    first, last = (pd.to_datetime(i, format="%Y%m%d%H") for i in (runs[0], runs[-1]))
    return f"{len(runs)} runs at 00 UTC, {first:%-d %b} to {last:%-d %b %Y}"


def cloud_figures(folder: Path, runs: list[str], out: Path) -> None:
    import cartopy.crs as ccrs
    import house
    import matplotlib.pyplot as plt
    from mverify.significance import fdr
    from verify_figs import mean_test

    err, match, seen = cloud_errors(folder, runs)
    w = np.cos(np.deg2rad(G15.lat))[:, None] * np.ones(G15.shape)
    pick = resampled(len(runs))
    lines = {}
    for m in COVER:
        e = err[m]
        ok = np.isfinite(e)
        se, n = (np.where(ok, e**2, 0) * w).sum((2, 3)), (ok * w).sum((2, 3))
        boot = np.sqrt(se[pick].sum(1) / n[pick].sum(1))
        lines[m] = (np.sqrt(se.sum(0) / n.sum(0)), *np.percentile(boot, [2.5, 97.5], axis=0))
    pattern = {m: (r.mean(0), *np.percentile(r[pick].mean(1), [2.5, 97.5], axis=0)) for m, r in match.items()}
    rows, cols = np.abs(G15.lat) <= 60, (G15.lon >= SEEN[0]) & (G15.lon <= SEEN[1])
    lat, lon = G15.lat[rows], G15.lon[cols]

    def cut(a: np.ndarray) -> np.ndarray:
        return a[..., rows, :][..., cols]

    pc, view = ccrs.PlateCarree(), ccrs.PlateCarree(central_longitude=np.mean(SEEN))
    levels = np.array([-50, -40, -30, -20, -10, -5, 5, 10, 20, 30, 40, 50])
    wide, high, tall = 0.43, 0.43 * 13 * 120 / (SEEN[1] - SEEN[0]), 15.6  # of the width; inches; inches
    for k, day in enumerate(DAYS):
        fig = plt.figure(figsize=(13, tall))
        down = house.MAST + 0.5 + high + np.array([0, high + 0.5, 2 * high + 1.95])  # inches to each row's foot
        spots = [(0.05 + 0.49 * (i % 2), 1 - down[i // 2] / tall, wide, high / tall) for i in range(6)]
        axes = [fig.add_axes(s, projection=view) for s in spots[:4]]
        for ax in axes:
            ax.set_extent([-(SEEN[1] - SEEN[0]) / 2, (SEEN[1] - SEEN[0]) / 2, -60, 60], view)
            ax.set_facecolor(house.RULE)
            house.coasts(ax)
        for ax, m in zip(axes, COVER):
            e = cut(err[m][:, k])
            mean, p = mean_test(e.reshape(len(runs), -1).T, MIN_RUNS)
            sig = (fdr(p, FDR_Q) & np.isfinite(mean)).reshape(e.shape[1:])
            shade = ax.contourf(lon, lat, mean.reshape(sig.shape), levels, cmap="BrBG", extend="both", transform=pc)
            house.dots(ax, lat, lon, sig)
            mean, area = mean.reshape(sig.shape), cut(w)
            lean = round(np.nansum(mean * area) / area[np.isfinite(mean)].sum())
            ax.set_title(m, loc="left", fontsize=12, fontweight="semibold", color=house.MODEL[MODELS[m]])
            said = f"average {lean:+d}".replace("-", "\u2212") if lean else "average 0"
            ax.set_title(said, loc="right", fontsize=11, color=house.INK2)
        base = axes[3].pcolormesh(lon, lat, cut(seen), cmap="Greys_r", vmin=0, vmax=100, transform=pc, rasterized=True)
        axes[3].set_title("What the satellites saw", loc="left", fontsize=12, fontweight="semibold")
        for (x, y, width, height), score, name in (
            (spots[4], lines, "RMSE (percentage points)"),
            (spots[5], pattern, "Match of the pattern (rank correlation)"),
        ):
            ax = fig.add_axes((x + 0.02, y, width - 0.02, height))
            by_day(ax, score, name)
            ax.legend(frameon=False, fontsize=11, ncols=2)
        for mesh, (x, y, width, _), label in (
            (shade, spots[2], "Forecast less satellites (percentage points)"),
            (base, spots[3], "Cloud cover seen (%)"),
        ):
            cax = fig.add_axes((x, y - 0.3 / tall, width, 0.16 / tall))
            fig.colorbar(mesh, cax=cax, orientation="horizontal", label=label)
        house.masthead(
            fig,
            f"GFS, IFS, AIFS, GDPS · {dates(runs)}",
            f"Cloud cover against satellites, day {day}",
            "Mean error of total cloud cover at 00 UTC. Green: too cloudy, brown: too clear. Dots: significant.",
        )
        house.source(fig, "Models: NOAA, ECMWF, ECCC. Truth: GOES-19 and GOES-18 cloud mask (NOAA).")
        fig.savefig(out / f"cloud_d{day}.webp", dpi=120)
        plt.close(fig)


def kind_figure(lines: dict, titles: dict, name: str, when: str, tall: bool):
    """The scores of one region by day, a panel each: two rows, wide as a page is, or with `tall` one column for a phone."""
    import house
    import matplotlib.pyplot as plt

    cols = 1 if tall else (len(lines) + 1) // 2
    rows = -(-len(lines) // cols)
    wide, high = (6.4, 1.9 + 3.6 * rows) if tall else (15, 1.8 + 3.45 * rows)
    fig, axes = plt.subplots(rows, cols, figsize=(wide, high), squeeze=False)
    fig.subplots_adjust(
        left=0.7 / wide,
        right=1 - 0.3 / wide,
        top=1 - (house.MAST + 0.6) / high,
        bottom=0.9 / high,
        hspace=0.48 if tall else 0.42,
        wspace=0.14,
    )
    for ax in axes.flat[len(lines) :]:
        ax.set_axis_off()
    for ax, (score, of) in zip(axes.flat, lines.items()):
        by_day(ax, of, titles[score])
        if not any(np.isfinite(v[0]).any() for v in of.values()):
            ax.text(0.5, 0.5, "Too few reports", transform=ax.transAxes, ha="center", color=house.INK2)
        if score != "right":
            ax.set_ylim(bottom=0)
    axes[0, 0].legend(frameon=False, fontsize=11, ncols=2)
    house.masthead(
        fig,
        f"GFS, IFS, AIFS, GDPS · {when}",
        f"Rain, snow or ice, {name}" if tall else f"Rain, snow or ice at airports, {name}",
        "Forecast against reported at 00 UTC. Bars: 95% range."
        if tall
        else "What falls at 00 UTC, forecast against reported. Higher is better. Bars: 95% range.",
    )
    house.source(fig, "Models: NOAA, ECMWF, ECCC. Truth: airport weather reports (NOAA MADIS).")
    return fig


def kind_figures(folder: Path, runs: list[str], out: Path) -> dict:
    import matplotlib.pyplot as plt

    sums = kind_counts(folder, runs)
    pick = resampled(len(runs))
    titles = {
        "snow": "Snow: threat score (%)",
        "rain": "Rain: threat score (%)",
        "wintry": "Snow or ice of any kind: threat score (%)",
        "right": "Rain or snow near freezing: right type (%)",
        "ice": "Freezing rain or ice pellets: threat score (%)",
    }
    tally = {}
    for g, (region, (name, _)) in enumerate(REGIONS.items()):
        lines = {score: {} for score in titles}
        for score, of in lines.items():
            for m in MODELS:
                if m == "AIFS" and score == "ice":
                    continue
                x = sums[m][:, :, g, KIND_SCORES.index(score)]
                enough = x.sum((0, 2)) >= (MIN_ICE if score == "ice" else MIN_CASES)
                boot = np.nanpercentile(ratio(x[pick].sum(1)), [2.5, 97.5], axis=0)
                of[m] = tuple(np.where(enough, v, np.nan) for v in (ratio(x.sum(0)), *boot))
        if not np.all([lo > 0 for _, lo, _ in lines["ice"].values()], axis=0).any():
            del lines["ice"]  # until every model's score is clear of zero on some day
        for tall in (False, True):
            fig = kind_figure(lines, titles, name, dates(runs), tall)
            fig.savefig(out / f"type_{region}{'_tall' if tall else ''}.webp", dpi=120)
            plt.close(fig)
        seen = sums["GFS"][:, 0, g]
        tally[region] = {s: int(seen[:, i, :2].sum()) for i, s in enumerate(EVENTS)}
    return tally


def figures(a) -> None:
    import house

    warnings.filterwarnings("ignore", "(Mean of empty slice|All-NaN slice)", RuntimeWarning)  # cells not seen stay NaN
    house.apply()
    have = {p.name for p in a.derived.iterdir()}
    a.out.mkdir(parents=True, exist_ok=True)
    manifest = {"days": DAYS, "regions": {k: v[0] for k, v in REGIONS.items()}}
    for kind, draw in (("cloud", cloud_figures), ("type", kind_figures)):
        runs = runs_of(have, kind)
        if len(runs) < MIN_RUNS:
            print(f"::warning::{kind}: {len(runs)} runs, {MIN_RUNS} needed; nothing drawn")
            continue
        manifest[kind] = dict(runs=len(runs), first=runs[0], last=runs[-1])
        if tally := draw(a.derived, runs, a.out):
            manifest[kind]["reports"] = tally
    (a.out / "sky.json").write_text(json.dumps(manifest))
    print(json.dumps(manifest))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = {k: sub.add_parser(k) for k in ("fetch", "truth", "list", "figures")}
    p["fetch"].add_argument("--model", required=True, choices=list(MODELS))
    for k in ("fetch", "truth", "list"):
        p[k].add_argument("--have", type=Path, required=True, help="names of the files the database holds")
    for k in ("fetch", "truth"):
        p[k].add_argument("--archive-out", type=Path, required=True, help="where the files to add are written")
        p[k].add_argument("--most", type=int, default=BACK, help="days looked at, the newest first")
    p["figures"].add_argument("--derived", type=Path, required=True, help="the folder holding the files")
    p["figures"].add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    if a.cmd == "list":
        print("\n".join(needed(names(a.have))))
        return
    {"fetch": fetch, "truth": truth, "figures": figures}[a.cmd](a)


if __name__ == "__main__":
    main()
