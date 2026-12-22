#!/usr/bin/env python3
"""The upper ocean's heat for the El Niño heat-release view: the 0-300 m mean temperature, monthly from 1980.

  source    NCEP's GODAS ocean analysis (potential temperature, 1° x 1/3°, 74.5°S-64.5°N), one file a year from NOAA
            PSL; the analysis behind CPC's heat-content index
  reduced   each column's temperature integrated over the layers above 300 m and divided by 300 m, so 1 °C of it is
            the same heat everywhere and a shallower column counts for the water it has; then the mean of each 1° cell
  written   the table godas_monthly (heat_release_data), hundredths of a °C, with `wet`, the cells that hold water

Years not yet held are fetched one after another, oldest first, each deleted once reduced; the current year again
whenever the last finished month is missing.

    python scripts/sst/heat_release_ocean.py
"""

from __future__ import annotations

import shutil
import sys
import tempfile
import urllib.error
import urllib.request
from email.utils import parsedate_to_datetime
from pathlib import Path

import netCDF4
import numpy as np
import pandas as pd

import heat_release_data as D

URL = "https://downloads.psl.noaa.gov/Datasets/godas/pottmp.{y}.nc"
FIRST = 1980
DEPTH = 300.0
AGENT = {"User-Agent": "heat-release-build (GitHub Actions)"}


def fetch(year: int, dest: Path, written_after: pd.Timestamp) -> bool:
    """The year's file, unless the server's was last written before the month wanted had ended."""
    for _ in range(3):
        try:
            with (
                urllib.request.urlopen(urllib.request.Request(URL.format(y=year), headers=AGENT), timeout=300) as r,
                dest.open("wb") as f,
            ):
                if parsedate_to_datetime(r.headers["Last-Modified"]).replace(tzinfo=None) < written_after:
                    return False
                shutil.copyfileobj(r, f)
            return True
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return False
        except OSError:
            pass
    return False


def thickness(level: np.ndarray) -> np.ndarray:
    """The metres of each level's layer that lie above DEPTH; the layers meet midway between the levels."""
    edge = np.r_[0.0, (level[1:] + level[:-1]) / 2, level[-1]]
    return np.clip(np.minimum(edge[1:], DEPTH) - np.minimum(edge[:-1], DEPTH), 0, None)


def reduced(path: Path) -> tuple[pd.PeriodIndex, np.ndarray, np.ndarray]:
    """-> (months, mean temperature (month, lat, lon) in °C, 0 where there is no water; the wet cells)."""
    with netCDF4.Dataset(path) as nc:
        t = nc.variables["time"]
        months = pd.PeriodIndex([f"{d.year}-{d.month:02d}" for d in netCDF4.num2date(t[:], t.units)], freq="M")
        dz = thickness(np.asarray(nc.variables["level"][:], float))
        lat, lon = (np.asarray(nc.variables[k][:], float) for k in ("lat", "lon"))
        v = nc.variables["pottmp"]
        total, wet = 0.0, None
        for k in np.flatnonzero(dz):
            x = np.ma.filled(v[:, int(k)].astype("float64"), np.nan)
            if wet is None:
                wet = np.isfinite(x)
                kelvin = 273.15 if np.nanmedian(x) > 100 else 0.0
            total = total + np.nan_to_num(x - kelvin) * dz[k]
    total = np.where(wet, total / DEPTH, np.nan)
    row, col = np.floor(lat + 90.5).astype(int), np.floor(lon + 0.5).astype(int) % 360  # the 1° cell of each point
    sums, count = np.zeros((len(months), D.LAT.size, D.LON.size)), np.zeros((len(months), D.LAT.size, D.LON.size))
    j, i = np.meshgrid(row, col, indexing="ij")
    for m in range(len(months)):
        ok = np.isfinite(total[m])
        np.add.at(sums[m], (j[ok], i[ok]), total[m][ok])
        np.add.at(count[m], (j[ok], i[ok]), 1)
    return months, sums / np.maximum(count, 1), (count > 0).all(0)


def main() -> int:
    held, _, rest = D.read("godas_monthly")
    have = set(held.astype("datetime64[M]").astype(str))
    last = pd.Timestamp.now("UTC").tz_localize(None).to_period("M") - 1
    new = 0
    for year in range(FIRST, last.year + 1):
        want = [str(p) for p in pd.period_range(f"{year}-01", min(last, pd.Period(f"{year}-12", "M")), freq="M")]
        if have.issuperset(want):
            continue
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "year.nc"
            if not fetch(year, path, pd.Period(want[-1], "M").end_time):
                print(f"godas: {want[-1]} is not on the server yet", flush=True)
                continue
            months, temperature, wet = reduced(path)
        fresh = np.array([str(p) not in have for p in months])
        if not fresh.any():
            print(f"godas: {year} has no new month", flush=True)
            continue
        wet = wet & rest["wet"] if "wet" in rest else wet
        rest = {"wet": wet}
        D.merged("godas_monthly", months.to_timestamp().values, 100.0 * temperature[:, None], wet=wet)
        new += int(fresh.sum())
        area = np.cos(np.deg2rad(D.LAT))[:, None] * wet
        print(f"godas: {year}, to {months[-1]}, mean {(temperature[-1] * area).sum() / area.sum():.2f} °C", flush=True)
    print(f"godas: {new} new months")
    return 0


if __name__ == "__main__":
    sys.exit(main())
