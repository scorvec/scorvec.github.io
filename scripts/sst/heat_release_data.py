"""The surface heat flux tables behind the El Niño heat-release view: one grid, one file layout.

  grid    30°S-30°N, every degree; all longitudes from 0°E, every degree
  parts   latent heat, sensible heat, net solar and net longwave at the surface, W/m², positive downward (the
          reanalysis's convention) in the files; `upward` turns them into what leaves the surface
  files   <store>/jra3q_monthly.npz monthly means from 1979 (JRA-3Q)
          <store>/jra3q_daily.npz   daily means of the last months (JRA-3Q)
          <store>/gdps_daily.npz    daily means from the GDPS 00Z run's first 24 hours
          <store>/gdps_global.npz   the same days' fields from pole to pole (GLAT), the newest weeks only
          each: `days` (ISO dates; the first of the month for a monthly mean) and `flux` (day, part, lat, lon),
          tenths of a W/m² as int16

The store is the folder HEAT_RELEASE_DIR names, else scripts/sst/data/heat_release.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

LAT = np.arange(-30.0, 30.5, 1.0)
LON = np.arange(0.0, 360.0, 1.0)
GLAT = np.arange(-90.0, 90.5, 1.0)  # the worldwide table's latitudes
TROPICS = slice(int(LAT[0] - GLAT[0]), int(LAT[-1] - GLAT[0]) + 1)  # the view's rows among them
PARTS = ("latent", "sensible", "solar", "longwave")
SCALE = 10.0
STORE = Path(os.environ.get("HEAT_RELEASE_DIR") or Path(__file__).resolve().parent / "data" / "heat_release")


def read(name: str, rows: int = LAT.size) -> tuple[np.ndarray, np.ndarray, dict]:
    """-> (days as datetime64[D], flux (day, part, lat, lon) in W/m², the file's other arrays); empty, with `rows`
    latitudes, when absent."""
    path = STORE / f"{name}.npz"
    if not path.exists():
        return np.array([], "datetime64[D]"), np.zeros((0, len(PARTS), rows, LON.size), "float32"), {}
    with np.load(path) as z:
        rest = {k: z[k] for k in z.files if k not in ("days", "flux")}
        return z["days"].astype("datetime64[D]"), z["flux"].astype("float32") / SCALE, rest


def write(name: str, days: np.ndarray, flux: np.ndarray, **rest) -> None:
    """Days sorted, a day given twice kept as its last."""
    days = np.asarray(days, "datetime64[D]")
    _, last = np.unique(days[::-1], return_index=True)
    keep = np.sort(days.size - 1 - last)
    keep = keep[np.argsort(days[keep], kind="stable")]
    STORE.mkdir(parents=True, exist_ok=True)
    packed = np.clip(np.rint(np.asarray(flux)[keep] * SCALE), -32767, 32767).astype("int16")
    np.savez_compressed(STORE / f"{name}.npz", days=days[keep].astype(str), flux=packed, **rest)


def merged(name: str, days: np.ndarray, flux: np.ndarray, keep_days: int | None = None, **rest) -> None:
    """Add days to a file, the new ones replacing their old values; with keep_days, only the newest that many."""
    d0, f0, r0 = read(name, np.shape(flux)[-2])
    d, f = np.concatenate([d0, np.asarray(days, "datetime64[D]")]), np.concatenate([f0, np.asarray(flux, "float32")])
    if keep_days is not None and d.size:
        on = d > d.max() - np.timedelta64(keep_days, "D")
        d, f = d[on], f[on]
    write(name, d, f, **{**r0, **rest})


def ocean() -> np.ndarray:
    """(lat, lon) 1 over the sea, 0 over land: the cells whose centre lies outside Natural Earth's 1:110m land."""
    import cartopy.io.shapereader as shp
    import shapely

    land = shapely.union_all(list(shp.Reader(shp.natural_earth("110m", "physical", "land")).geometries()))
    x, y = np.meshgrid(np.where(LON > 180, LON - 360, LON), LAT)
    return (~shapely.contains_xy(land, x, y)).astype("float64")
