#!/usr/bin/env python3
"""JRA-3Q surface heat fluxes for the El Niño heat-release view: monthly means from 1979 and the last months by day.

  source    the Japan Meteorological Agency's JRA-3Q reanalysis on its 1.25° grid, from NSF NCAR's Geoscience Data
            Exchange (CC BY-NC-SA 4.0): d640002 holds a file per field and month, d640001 the near-real-time
            hours, every field of an hour in one GRIB2 file, about two days behind
  parts     latent and sensible heat as given, upward; net solar and net longwave from the downward less the
            upward flux at the surface; the net radiation at the top of the atmosphere. All written positive downward on the view's grid (heat_release_data),
            between the reanalysis's points
  monthly   every month from 1979 not yet held, oldest first, until one is not on the server
  daily     the hourly means of the last DAILY_DAYS days, averaged by UTC day; a day is kept only with all 24 hours

Each table is written as it grows, so a run cut short keeps what it fetched.

    python scripts/sst/heat_release_jra3q.py
"""

from __future__ import annotations

import sys
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

import heat_release_data as D

HOST = "https://data.gdex.ucar.edu"
MONTH = (
    HOST
    + "/d640002/fcst_phy2m125/{m}/jra3q-ms-mn.fcst_phy2m125.{code}.{name}1have-{level}-fc-ll125-mn.{m}0100_{m}{last}23.nc"
)
HOUR = HOST + "/d640001/fcst_phy2m125/{m}/fcst_phy2m125.{h}"
# field: (name in the archive, level, GRIB2 discipline, category, number)
FIELDS = {
    "latent_up": ("lhtfl", "sfc", (0, 0, 10)),
    "sensible_up": ("shtfl", "sfc", (0, 0, 11)),
    "sun_down": ("dswrf", "sfc", (0, 4, 7)),
    "sun_up": ("uswrf", "sfc", (0, 4, 8)),
    "longwave_down": ("dlwrf", "sfc", (0, 5, 3)),
    "longwave_up": ("ulwrf", "sfc", (0, 5, 4)),
    "top_sun_down": ("dswrf", "toa", (0, 4, 7)),
    "top_sun_up": ("uswrf", "toa", (0, 4, 8)),
    "top_longwave_up": ("ulwrf", "toa", (0, 5, 4)),
}
SURFACE = {"sfc": 1, "toa": 8}  # GRIB2 type of first fixed surface: the ground or sea, the top of the atmosphere
FIRST = "1979-01"
DAILY_DAYS = 90
WORKERS = 3
SAVE_EVERY = 24  # months between writes of the monthly table
AGENT = {"User-Agent": "heat-release-build (GitHub Actions)"}


def get(url: str) -> bytes | None:
    for _ in range(3):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=AGENT), timeout=120) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
        except OSError:
            pass
    return None


def on_grid(v: np.ndarray, lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    """A global (lat, lon) field on a regular grid -> the view's grid, linearly between the field's points."""
    v = v[np.argsort(lat)][:, np.argsort(lon % 360)]
    lat, lon = np.sort(lat), np.sort(lon % 360)
    v, lon = np.concatenate([v, v[:, :1]], 1), np.append(lon, lon[0] + 360)

    def between(points, want):
        i = np.clip(np.searchsorted(points, want, side="right") - 1, 0, points.size - 2)
        return i, (want - points[i]) / (points[i + 1] - points[i])

    (j, a), (i, b) = between(lat, D.LAT), between(lon, D.LON)
    rows = v[j] * (1 - a)[:, None] + v[j + 1] * a[:, None]
    return rows[:, i] * (1 - b) + rows[:, i + 1] * b


def downward(got: dict[str, np.ndarray]) -> np.ndarray:
    """The fields -> (part, lat, lon), positive downward."""
    parts = {
        "latent": -got["latent_up"],
        "sensible": -got["sensible_up"],
        "solar": got["sun_down"] - got["sun_up"],
        "longwave": got["longwave_down"] - got["longwave_up"],
        "top": got["top_sun_down"] - got["top_sun_up"] - got["top_longwave_up"],
    }
    return np.stack([parts[p] for p in D.WITH_TOP]).astype("float32")


def month_field(blob: bytes) -> np.ndarray:
    """A monthly file's one field on the view's grid."""
    import netCDF4

    with netCDF4.Dataset("month.nc", memory=blob) as nc:
        axis = {}
        for name, var in nc.variables.items():
            units = str(getattr(var, "units", ""))
            if var.ndim == 1 and units.startswith("degree"):
                axis["lat" if "north" in units else "lon"] = name
        if len(axis) != 2:
            raise RuntimeError(f"no latitude and longitude among {list(nc.variables)}")
        dims = tuple(nc.variables[axis[k]].dimensions[0] for k in ("lat", "lon"))
        field = [v for v in nc.variables.values() if v.dimensions[-2:] == dims]
        if len(field) != 1:
            raise RuntimeError(f"expected one field, found {[v.name for v in field]}")
        values = np.ma.filled(field[0][:].astype("float64"), np.nan)
        lat, lon = nc.variables[axis["lat"]][:], nc.variables[axis["lon"]][:]
    return on_grid(values.reshape(-1, lat.size, lon.size).mean(0), np.asarray(lat), np.asarray(lon))


def month_fields(month: pd.Period) -> np.ndarray | None:
    m = month.strftime("%Y%m")
    urls = [
        MONTH.format(m=m, code="_".join(map(str, number)), name=name, level=level, last=month.days_in_month)
        for name, level, number in FIELDS.values()
    ]
    with ThreadPoolExecutor(WORKERS) as pool:
        blobs = list(pool.map(get, urls))
    if any(b is None for b in blobs):
        return None
    return downward({name: month_field(b) for name, b in zip(FIELDS, blobs)})  # decoded one at a time


def monthly(now: pd.Timestamp) -> None:
    have, _, _ = D.read("jra3q_monthly")
    held = set(have.astype("datetime64[M]").astype(str))
    days, fields = [], []

    def save():
        if days:
            D.merged("jra3q_monthly", np.array(days, "datetime64[D]"), np.stack(fields))
            print(f"monthly: {len(days)} months written, to {days[-1]:%Y-%m}", flush=True)
            days.clear()
            fields.clear()

    for month in pd.period_range(FIRST, now.to_period("M") - 1, freq="M"):
        if str(month) in held:
            continue
        f = month_fields(month)
        if f is None or not np.isfinite(f).all():
            print(f"monthly: {month} is not on the server", flush=True)
            if month.year >= now.year - 1:
                break  # the newest months arrive in order
            continue
        days.append(month.start_time)
        fields.append(f)
        if len(days) >= SAVE_EVERY:
            save()
    save()


def messages(blob: bytes):
    """The GRIB2 messages of a file, one after another."""
    at = 0
    while at + 16 <= len(blob) and blob[at : at + 4] == b"GRIB":
        size = int.from_bytes(blob[at + 8 : at + 16], "big")
        yield blob[at : at + size]
        at += size


def hour_fields(blob: bytes) -> np.ndarray:
    """An hour's file -> (part, lat, lon), positive downward."""
    import eccodes as ec

    want = {(*number, SURFACE[level]): field for field, (_, level, number) in FIELDS.items()}
    got, seen = {}, []
    for msg in messages(blob):
        h = ec.codes_new_from_message(msg)
        try:
            key = (
                *(ec.codes_get(h, k) for k in ("discipline", "parameterCategory", "parameterNumber")),
                ec.codes_get(h, "typeOfFirstFixedSurface", int),
            )
            seen.append(key)
            if key not in want:
                continue
            ni, nj = ec.codes_get(h, "Ni"), ec.codes_get(h, "Nj")
            lat = np.linspace(
                ec.codes_get(h, "latitudeOfFirstGridPointInDegrees"),
                ec.codes_get(h, "latitudeOfLastGridPointInDegrees"),
                nj,
            )
            lon = ec.codes_get(h, "longitudeOfFirstGridPointInDegrees") + ec.codes_get(
                h, "iDirectionIncrementInDegrees"
            ) * np.arange(ni)
            got[want[key]] = on_grid(ec.codes_get_values(h).reshape(nj, ni), lat, lon)
        finally:
            ec.codes_release(h)
    if len(got) != len(FIELDS):
        raise RuntimeError(f"fields {sorted(set(FIELDS) - set(got))} not among the file's {seen}")
    return downward(got)


def day_fields(day: pd.Timestamp) -> np.ndarray | None:
    urls = [HOUR.format(m=f"{day:%Y%m}", h=f"{day:%Y%m%d}{hour:02d}") for hour in range(24)]
    with ThreadPoolExecutor(WORKERS) as pool:
        blobs = list(pool.map(get, urls))
    if any(b is None for b in blobs):
        return None
    total = np.zeros((len(D.WITH_TOP), D.LAT.size, D.LON.size))
    for blob in blobs:  # decoded one at a time
        total += hour_fields(blob)
    return total / 24.0


def daily(now: pd.Timestamp) -> None:
    have, _, _ = D.read("jra3q_daily")
    ocean = D.ocean() * np.cos(np.deg2rad(D.LAT))[:, None]
    new = 0
    for day in pd.date_range(now.normalize() - pd.Timedelta(days=DAILY_DAYS), now.normalize(), freq="D"):
        if np.datetime64(day, "D") in have:
            continue
        f = day_fields(day)
        if f is None:
            print(f"daily: {day:%Y-%m-%d} is not complete on the server", flush=True)
            if day > now - pd.Timedelta(days=10):
                break  # the newest days arrive in order
            continue
        D.merged("jra3q_daily", [np.datetime64(day, "D")], f[None], keep_days=DAILY_DAYS + 62)
        new += 1
        means = "  ".join(f"{p} {float((f[i] * ocean).sum() / ocean.sum()):+.0f}" for i, p in enumerate(D.WITH_TOP))
        print(f"daily: {day:%Y-%m-%d}: ocean means, W/m² downward: {means}", flush=True)
    print(f"daily: {new} new days")


def main() -> int:
    now = pd.Timestamp.now("UTC").tz_localize(None)
    monthly(now)
    daily(now)
    return 0


if __name__ == "__main__":
    sys.exit(main())
