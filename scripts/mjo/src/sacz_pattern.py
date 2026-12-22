#!/usr/bin/env python3
"""The circulation of the South Atlantic Convergence Zone: the mean of its days, and of the band's dry spells.

ERA5's 00 UTC states (WeatherBench2, 1.5 deg) and NOAA's daily OLR (1 deg), November to March 1991-2020, the days as
build_sacz_ref.py finds them; a dry spell is four days or more with deep cloud over at most DRY of the band. Two rows,
the SACZ and the dry spells; left, OLR departures with the 850 hPa wind of those days; right, 200 hPa height departures
with the 200 hPa wind's. Departures from the normal of the day are shaded where the mean over the spells differs from
zero (t-test, a spell one case; false discovery rate 5 %), wind arrows on the right drawn where either component does.

    python src/sacz_pattern.py --work DIR --out ../../assets/sst/sacz_pattern.webp      (sacz-ref.yml)
"""

from __future__ import annotations

import argparse
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pyproj  # noqa: F401  (load pyproj's libproj before xarray/eccodes)
import numpy as np
import pandas as pd
import xarray as xr

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1] / "lib")]
import build_sacz_ref as B
import sacz

DRY = 0.20  # of the band under deep cloud
SOUTH, NORTH, WEST, EAST = -60.0, 15.0, 240.0, 345.0
FIELDS = {
    "u850": ("u_component_of_wind", 850, 1.0),
    "v850": ("v_component_of_wind", 850, 1.0),
    "u200": ("u_component_of_wind", 200, 1.0),
    "v200": ("v_component_of_wind", 200, 1.0),
    "z200": ("geopotential", 200, 1 / 9.80665),
}


def era5() -> dict:
    """{field: DataArray (time, latitude, longitude)} of the 00 UTC states over the map."""
    ds = xr.open_zarr(B.WB2, storage_options={"token": "anon"})
    ds = ds.isel(time=np.flatnonzero(ds.time.dt.hour.values == 0)).sortby("latitude", ascending=False)

    def year(job):
        name, level, scale, y = job
        d = ds[name].sel(level=level, time=str(y)).transpose("time", "latitude", "longitude")
        return (d.compute().sel(latitude=slice(NORTH, SOUTH), longitude=slice(WEST, EAST)) * scale).astype("float32")

    out = {}
    with ThreadPoolExecutor(3) as ex:
        for k, spec in FIELDS.items():
            out[k] = xr.concat(ex.map(year, [(*spec, y) for y in B.YEARS]), "time")
            print(f"  ERA5 {k}: {out[k].sizes['time']} days", flush=True)
    return out


def departures(a: xr.DataArray) -> np.ndarray:
    """a less its mean and three harmonics of the year."""
    X = sacz.harmonics(pd.DatetimeIndex(a.time.values))
    v = a.values.reshape(len(X), -1).astype(float)
    return (v - X @ np.linalg.lstsq(X, v, rcond=None)[0]).reshape(a.shape)


def spells(flag: np.ndarray) -> list:
    edge = np.diff(np.r_[0, flag.astype(int), 0])
    return [slice(a, b) for a, b in zip(np.flatnonzero(edge == 1), np.flatnonzero(edge == -1)) if b - a >= B.SPELL]


def composite(x: np.ndarray, when: list) -> tuple[np.ndarray, np.ndarray]:
    """(mean over the spells, where it differs from zero)."""
    from quantmet.stats import benjamini_hochberg
    from scipy.stats import ttest_1samp

    c = np.stack([np.nanmean(x[s], 0) for s in when])
    return c.mean(0), benjamini_hochberg(ttest_1samp(c, 0.0).pvalue, 0.05)


def draw(rows: list, lat, lon, olat, olon, out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature
    import house
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon, Rectangle

    house.apply()
    pc = ccrs.PlateCarree()
    fig = plt.figure(figsize=(13.4, 12.0))
    W, H, X, Y = 0.475, 0.385, (0.015, 0.51), (0.535, 0.12)
    levels = {
        "olr": [-40, -30, -20, -15, -10, -5, 5, 10, 15, 20, 30, 40],
        "z": [-60, -45, -30, -20, -10, -5, 5, 10, 20, 30, 45, 60],
    }
    fills = {}
    for (label, r), y in zip(rows, Y):
        for k, x in enumerate(X):
            ax = fig.add_axes([x, y, W, H], projection=pc)
            ax.set_extent([-100, -18, -52, 12], pc)
            low = k == 0
            m, ok = r["olr"] if low else r["z200"]
            la, lo = (olat, olon) if low else (lat, lon)
            fills[k] = ax.contourf(lo, la, np.where(ok, m, np.nan), levels=levels["olr" if low else "z"], extend="both",
                                   cmap="BrBG_r" if low else "RdBu_r", transform=pc)  # fmt: skip
            ax.add_feature(cfeature.COASTLINE.with_scale("50m"), lw=0.8, edgecolor="#4a463f")
            ax.add_feature(cfeature.BORDERS.with_scale("50m"), lw=0.4, edgecolor="#8a857b")
            n = 3
            if low:
                u, v = r["wind850"]
                q = ax.quiver(
                    lon[::n], lat[::n], u[::n, ::n], v[::n, ::n], transform=pc, scale=150, width=0.003, color="#1f1f1f"
                )
                ax.quiverkey(q, 0.9, 1.035, 10, "10 m/s", labelpos="E", coordinates="axes")
            else:
                (u, a), (v, b) = r["u200"], r["v200"]
                keep = a | b
                q = ax.quiver(lon[::n], lat[::n], np.where(keep, u, np.nan)[::n, ::n], np.where(keep, v, np.nan)[::n, ::n],
                              transform=pc, scale=110, width=0.003, color="#1f1f1f")  # fmt: skip
                ax.quiverkey(q, 0.9, 1.035, 5, "5 m/s", labelpos="E", coordinates="axes")
            axis, across = np.array([25.0, -15.0]), 4.0
            side = np.array([-axis[1], axis[0]]) / np.hypot(*axis) * across
            a0, a1 = np.array([-60.0, -12.0]), np.array([-35.0, -27.0])
            ax.add_patch(
                Polygon(
                    [a0 + side, a1 + side, a1 - side, a0 - side],
                    fill=False,
                    ec="#7a1f5c",
                    lw=2.2,
                    transform=pc,
                    zorder=6,
                )
            )
            for name, tag in (("westerlies", "W"), ("southerlies", "S")) if low else (("jet", "J"),):
                c = sacz.BOX[name]
                ax.add_patch(Rectangle((c[1] - sacz.HALF[1], c[0] - sacz.HALF[0]), 2 * sacz.HALF[1], 2 * sacz.HALF[0],
                                       fill=False, ec="#7a1f5c", lw=1.5, ls="--", transform=pc, zorder=6))  # fmt: skip
                ax.text(
                    c[1] - sacz.HALF[1] + 0.6,
                    c[0] + sacz.HALF[0] + 0.6,
                    tag,
                    color="#7a1f5c",
                    fontsize=11,
                    fontweight="bold",
                    transform=pc,
                    zorder=7,
                )
            ax.set_title(
                f"{label}: " + ("cloud and 850 hPa wind" if low else "200 hPa height and wind departures"),
                loc="left",
                fontsize=12,
                fontweight="bold",
            )
    for k, (x, text) in enumerate(
        ((0.09, "OLR departure, W/m² (green: more cloud and rain)"), (0.585, "200 hPa height departure, m"))
    ):
        cb = fig.colorbar(
            fills[k],
            cax=fig.add_axes([x, 0.062, 0.32, 0.012]),
            orientation="horizontal",
            ticks=levels["olr" if k == 0 else "z"][::2] if k else [-40, -20, -10, 10, 20, 40],
        )
        cb.ax.set_title(text, fontsize=10)
    fig.suptitle(
        "The South Atlantic Convergence Zone's circulation, and its opposite",
        x=0.015,
        ha="left",
        y=0.985,
        fontsize=15,
        fontweight="bold",
    )
    fig.text(0.015, 0.948, f"Mean of {rows[0][1]['n']} SACZ spells and {rows[1][1]['n']} dry spells, November to March 1991–2020. Purple: the band; "
             "W, S and J, where the outlook reads the Amazon westerlies, southerlies and upper jet.", fontsize=10, color="#3d3b37")  # fmt: skip
    fig.text(
        0.015,
        0.008,
        "ERA5 (Copernicus C3S) and NOAA daily OLR. Departures shaded where significant.",
        fontsize=8,
        color="#6f6b64",
    )
    house.clear(fig, 120)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=120, facecolor="white", pil_kwargs={"quality": 88, "method": 6})
    plt.close(fig)


def rows_of(share: np.ndarray, season: np.ndarray, e: dict, olr: xr.DataArray) -> list:
    """[(label, composites)] of the SACZ and the dry spells; share, season, e and olr on one day axis."""
    dep = {k: departures(e[k]) for k in ("z200", "u200", "v200")} | {"olr": departures(olr)}
    out = []
    for label, flag in (("SACZ", share >= B.SHARE), ("Dry spell", share <= DRY)):
        when = spells(flag & season)
        r = {k: composite(v, when) for k, v in dep.items()}
        r["wind850"] = tuple(np.mean([e[c].values[s].mean(0) for s in when], 0) for c in ("u850", "v850"))
        out.append((label, r | {"n": len(when)}))
        print(f"  {label}: {len(when)} spells, {sum(s.stop - s.start for s in when)} days", flush=True)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument(
        "--work", type=Path, required=True, help="holds the OLR files build_sacz_ref.py fetched, or takes them"
    )
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.work.mkdir(parents=True, exist_ok=True)
    e = era5()
    times = pd.DatetimeIndex(e["u850"].time.values)
    share = B.cloud(a.work).reindex(times)
    parts = []
    for p in sorted(a.work.glob("OLR-Daily_*.nc")):
        with xr.open_dataset(p) as d:
            o = d["olr"].sortby("lat")
            parts.append(o.sel(lat=slice(SOUTH, NORTH), lon=slice(WEST, EAST)).load())
    olr = xr.concat(parts, "time")
    olr = olr.assign_coords(time=olr.time.dt.floor("D")).reindex(time=times).interpolate_na("time", limit=3)
    rows = rows_of(share.fillna(0.3).to_numpy(), times.month.isin(sacz.MONTHS), e, olr)
    draw(rows, e["u850"].latitude.values, e["u850"].longitude.values, olr.lat.values, olr.lon.values, a.out)
    print(f"wrote {a.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
