#!/usr/bin/env python3
"""cloud-albedo.html: global cloud cover, albedo, absorbed sunlight and energy imbalance from NASA's CERES EBAF-TOA.

    python ceres_ebaf.py [--file EBAF.nc] [--card] [--ref ebaf_ref.npz]
    python ceres_ebaf.py --check        # stale=true when NASA has posted a file the page was not built from

EBAF-TOA is one netCDF file (about 950 MB) with every month since March 2000 on a 1-degree grid, posted again whole each
month about seven weeks after the month ends (NASA ASDC; Earthdata login, from EARTHDATA_USERNAME and
EARTHDATA_PASSWORD or a .netrc file). Every figure is drawn again from each new file, so a revised month never sits
beside an old one:

  assets/radiation/{albedo,cloud,absorbed,imbalance}.webp   the global means
  assets/radiation/trend_{cloud,albedo}.webp                the trend at each place, where significant
  assets/radiation/anim/maps/{cloud,albedo}_{m,y}_YYYYMM.webp   a month (m) or the 12 months to it (y) against normal,
                                                            the last MONTHS months (published to the frames branch)
  assets/radiation/anim/radiation_manifest.json             the file, its months and the page's numbers

Normals are 2001-2020, by calendar month. A trend is a least-squares slope of monthly departures; its uncertainty uses
the sample size left after the residuals' lag-1 autocorrelation, and the maps keep the cells that pass a 5 % false
discovery rate. --ref also writes the normals and the months since January 2024, which flashflux.py measures its
preliminary months against.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))

SHORT_NAME = "CERES_EBAF-TOA"
OUT = Path("assets/radiation")
MAPS = OUT / "anim" / "maps"
MANIFEST = OUT / "anim" / "radiation_manifest.json"
CARD = Path("assets/site/cards/cloud-albedo.webp")
BASE = slice("2001-01", "2020-12")
SCALE = 50  # steps per W/m2 or percentage point in the reference file
MONTHS = 60  # how many months of maps the page keeps
SUN_MIN = 25.0  # W/m2 of normal sunlight below which a month's albedo is not drawn (polar night)
LIMITS = {"cloud_m": 30, "cloud_y": 12, "albedo_m": 15, "albedo_y": 6}
TREND_LIMITS = {"cloud": 4, "albedo": 2.5}
CMAP = {"cloud": "PuOr", "albedo": "RdBu"}
NAME = {"cloud": "Cloud cover", "albedo": "Albedo"}
KEY = {"cloud": "brown is less cloud", "albedo": "red reflects less sunlight"}
FIELDS = {
    "sw": "toa_sw_all_mon",
    "lw": "toa_lw_all_mon",
    "solar": "solar_mon",
    "cloud": "cldarea_total_daynight_mon",
    "gsw": "gtoa_sw_all_mon",
    "gsolar": "gsolar_mon",
    "gnet": "gtoa_net_all_mon",
    "gcloud": "gcldarea_total_daynight_mon",
}

GLOBAL = ("gsw", "gsolar", "gnet", "gcloud")


def newest():
    """NASA's newest EBAF-TOA file (the search needs no login)."""
    import earthaccess

    found = earthaccess.search_data(short_name=SHORT_NAME, count=50)
    if not found:
        raise SystemExit(f"no {SHORT_NAME} file found")
    return max(
        found, key=lambda g: (g["umm"]["TemporalExtent"]["RangeDateTime"]["EndingDateTime"], g["umm"]["GranuleUR"])
    )


def stamp(granule) -> str:
    """The file's name and revision: a month added or a file replaced under the same name both change it."""
    return f"{granule['umm']['GranuleUR']} r{granule['meta'].get('revision-id', '')}"


def fetch(granule, folder: str) -> Path:
    import earthaccess

    earthaccess.login(strategy="environment" if os.environ.get("EARTHDATA_USERNAME") else "netrc")
    return Path(earthaccess.download([granule], folder)[0])


def read(path: Path):
    import xarray as xr

    with xr.open_dataset(path) as f:
        d = f[list(FIELDS.values())].rename({v: k for k, v in FIELDS.items()}).load()
    if d.time.size < 300 or (np.diff(d.time.values.astype("datetime64[M]").astype(int)) != 1).any():
        raise SystemExit("the file's months are not a complete run")
    return d.transpose("time", "lat", "lon")


def departures(x):
    return x.groupby("time.month") - x.sel(time=BASE).groupby("time.month").mean()


def trend(y: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Slope per decade of monthly departures (time first), the half-width of its 95 % range, and its p-value."""
    from scipy import stats

    n = y.shape[0]
    t = (np.arange(n) - (n - 1) / 2) / 120.0
    y = y - y.mean(0)
    slope = np.tensordot(t, y, (0, 0)) / (t**2).sum()
    left = y - np.multiply.outer(t, slope)
    r = np.clip((left[1:] * left[:-1]).sum(0) / (left**2).sum(0), 0, 0.98)
    size = np.maximum(n * (1 - r) / (1 + r), 4)
    error = np.sqrt((left**2).sum(0) / (size - 2) / (t**2).sum())
    return slope, stats.t.ppf(0.975, size - 2) * error, 2 * stats.t.sf(np.abs(slope / error), size - 2)


def discoveries(p: np.ndarray, rate: float = 0.05) -> np.ndarray:
    """The cells that pass a false discovery rate (Benjamini-Hochberg)."""
    v = np.sort(p[np.isfinite(p)])
    ok = v <= rate * np.arange(1, v.size + 1) / v.size
    return p <= (v[ok].max() if ok.any() else -1.0)


def month_maps(d) -> dict:
    """{(quantity, m or y, YYYYMM): field} for the last MONTHS months, departures in percentage points."""
    normal_sun = d.solar.sel(time=BASE).groupby("time.month").mean()
    share = 100 * d.sw / d.solar.where(d.solar > 5)
    cloud, albedo = departures(d.cloud), departures(share)
    # a year's albedo is the year's reflected sunlight over the year's sunlight, so dark months carry no weight
    year = 100 * d.sw.rolling(time=12).sum() / d.solar.rolling(time=12).sum()
    year = year - 100 * d.sw.sel(time=BASE).sum("time") / d.solar.sel(time=BASE).sum("time")
    cloud_year = cloud.rolling(time=12).mean()
    out = {}
    for i in range(d.time.size - MONTHS, d.time.size):
        when = d.time[i].dt
        ym = f"{int(when.year)}{int(when.month):02d}"
        lit = (normal_sun.sel(month=int(when.month)) > SUN_MIN).values
        out["cloud", "m", ym] = cloud[i].values
        out["albedo", "m", ym] = np.where(lit, albedo[i].values, np.nan)
        out["cloud", "y", ym] = cloud_year[i].values
        out["albedo", "y", ym] = year[i].values
    return out


def write_ref(d, path: Path) -> None:
    """The normals by calendar month and the recent months, for flashflux.py; the months as int16 of 1/SCALE units."""
    recent = d.sel(time=slice("2024-01", None))
    base = d.sel(time=BASE)

    def by_month(x):
        return x.groupby("time.month").mean().values.astype("f4")

    np.savez_compressed(
        path,
        scale=SCALE,
        months=[f"{t.year}{t.month:02d}" for t in recent.indexes["time"]],
        **{k: np.round(recent[k].values * SCALE).astype("i2") for k in ("sw", "solar", "lw", "cloud")},
        **{k: d[k].values.astype("f8") for k in GLOBAL},
        time=d.time.values.astype("datetime64[M]").astype("datetime64[D]").astype(str),
        normal_share=by_month(100 * base.sw / base.solar.where(base.solar > 5)),
        normal_cloud=by_month(base.cloud),
        normal_solar=by_month(base.solar),
        normal_year=(100 * base.sw.sum("time") / base.solar.sum("time")).values.astype("f4"),
    )


def _webp(fig, path: Path, dpi: int, **kw) -> None:
    import io

    import matplotlib.pyplot as plt
    from PIL import Image

    buf = io.BytesIO()
    fig.savefig(buf, dpi=dpi, format="png", **kw)
    plt.close(fig)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.open(buf).convert("RGB").save(path, "WEBP", quality=84, method=5)


def draw_map(job) -> str:
    """One world map: job = (path, title, colour-bar label, quantity, limit, field)."""
    import cartopy.crs as ccrs
    import matplotlib

    matplotlib.use("Agg")
    import house
    import matplotlib.pyplot as plt

    path, title, label, quantity, limit, field = job
    house.apply()
    fig = plt.figure(figsize=(9, 5.7))
    ax = fig.add_axes([0.01, 0.15, 0.98, 0.76], projection=ccrs.Robinson(-160))
    edges = np.arange(-90, 91), np.arange(0, 361)
    h = ax.pcolormesh(
        edges[1],
        edges[0],
        field,
        cmap=CMAP[quantity],
        vmin=-limit,
        vmax=limit,
        transform=ccrs.PlateCarree(),
        rasterized=True,
    )
    ax.coastlines("110m", lw=0.7, color=house.INK)
    ax.set_global()
    fig.text(0.02, 0.945, title, fontsize=14, fontweight="semibold", color=house.INK)
    bar = fig.colorbar(h, cax=fig.add_axes([0.2, 0.115, 0.6, 0.022]), orientation="horizontal", extend="both")
    bar.set_label(label)
    _webp(fig, Path(path), 110)
    return path


def draw_card(field) -> None:
    """The homepage card: the 12-month albedo departure over the eastern Pacific and the Americas."""
    import cartopy.crs as ccrs
    import matplotlib.pyplot as plt
    from PIL import Image

    fig = plt.figure(figsize=(4.8, 4.8))
    ax = fig.add_axes([0, 0, 1, 1], projection=ccrs.PlateCarree())
    ax.pcolormesh(
        np.arange(0, 361), np.arange(-90, 91), field, cmap="RdBu", vmin=-5, vmax=5, transform=ccrs.PlateCarree()
    )
    ax.coastlines("50m", lw=0.9)
    ax.set_extent([-140, -50, -45, 45], crs=ccrs.PlateCarree())  # last: the mesh and the coast each widen it
    ax.spines["geo"].set_visible(False)
    fig.canvas.draw()
    CARD.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3]).resize((480, 480)).save(CARD, "WEBP", quality=72)
    plt.close(fig)


def draw_series(path: Path, title: str, note: str, unit: str, colour: str, monthly, year, early: bool) -> None:
    """One global mean: its months (if given) and its 12-month mean, whose last point is open when `early`, that is
    when it includes preliminary months."""
    import house
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7.6, 4.3))
    t = year.time.values
    if monthly is not None:
        ax.plot(t, monthly, color=house.EDGE, lw=0.9)
    ax.axhline(0, color=house.MUTED, lw=0.9, ls="--")
    ax.plot(t, year, color=colour, lw=2.8)
    ax.plot(
        t[-1], year[-1], "o", color=colour, mfc=house.PAPER if early else colour, mew=2, ms=7, clip_on=False, zorder=5
    )
    ax.annotate(
        f"{float(year[-1]):+.2f}".replace("-", "\u2212"),
        (t[-1], float(year[-1])),
        xytext=(9, 0),
        textcoords="offset points",
        va="center",
        color=colour,
        fontweight="semibold",
        annotation_clip=False,
    )
    ax.annotate(
        f"to {year.indexes['time'][-1]:%b %Y}",
        (t[-1], float(year[-1])),
        xytext=(9, -15),
        textcoords="offset points",
        va="center",
        color=house.MUTED,
        fontsize=10,
        annotation_clip=False,
    )
    ax.set_title(title, loc="left")
    ax.set_title(note, loc="right", fontsize=11, fontweight="normal", color=house.MUTED)
    ax.set_ylabel(unit)
    ax.set_xlim(t[0], t[-1])
    _webp(fig, path, 120, bbox_inches="tight")


def draw_charts(g, measured: int) -> dict:
    """The four global charts; g holds GLOBAL by month, the first `measured` of them EBAF's and any later ones
    preliminary, which the trends leave out. Returns each chart's latest 12-month mean."""
    import house

    series = {
        "albedo": (departures(100 * g.gsw / g.gsolar), "Albedo", "Percentage points from normal", house.INK),
        "cloud": (departures(g.gcloud), "Cloud cover", "Percentage points from normal", house.COOL),
        "absorbed": (departures(g.gsolar - g.gsw), "Absorbed sunlight", "W/m² from normal", house.WARM),
        "imbalance": (g.gnet, "Energy imbalance", "W/m² gained by the planet", house.ACCENT),
    }
    latest = {}
    for k, (x, title, unit, colour) in series.items():
        year = x.rolling(time=12).mean()
        slope, half, p = (float(v[0]) for v in trend(departures(x)[:measured].values[:, None]))
        note = (
            f"{slope:+.2f} \u00b1 {half:.2f} per decade".replace("-", "\u2212") if p < 0.05 else "no significant trend"
        )
        draw_series(
            OUT / f"{k}.webp", title, note, unit, colour, None if k == "imbalance" else x, year, x.size > measured
        )
        latest[k] = float(year[-1])
    return latest


def build(path: Path, made_from: str, card: bool, ref: Path | None) -> None:
    import house
    import matplotlib

    matplotlib.use("Agg")
    house.apply()
    d = read(path)
    if ref:
        write_ref(d, ref)
    last = d.time[-1].dt
    label = f"{last.strftime('%B %Y').item()}"
    year = draw_charts(d[list(GLOBAL)], d.time.size)
    numbers = {k: round(v, 2) for k, v in year.items()}
    numbers["share"] = round(float(100 * d.gsw[-12:].sum() / d.gsolar[-12:].sum()), 1)

    jobs = []
    # each place's reflected sunlight as a share of its yearly mean sunlight, which polar night leaves defined
    local = {"cloud": departures(d.cloud), "albedo": 100 * departures(d.sw) / d.solar.sel(time=BASE).mean("time")}
    for k, x in local.items():
        slope, _, p = trend(x.transpose("time", "lat", "lon").values)
        field = np.where(discoveries(p), slope, np.nan)
        jobs.append(
            (
                str(OUT / f"trend_{k}.webp"),
                f"{NAME[k]} trend, 2000\u2013{int(last.year)}",
                f"Percentage points per decade; {KEY[k]}",
                k,
                TREND_LIMITS[k],
                field,
            )
        )
    maps = month_maps(d)
    names = {
        f"{y}{m:02d}": f"{np.datetime64(f'{y}-{m:02d}').item():%B %Y}"
        for y in range(2000, int(last.year) + 1)
        for m in range(1, 13)
    }
    for (k, span, ym), field in maps.items():
        title = f"{NAME[k]}, {names[ym] if span == 'm' else '12 months to ' + names[ym]}"
        jobs.append(
            (
                str(MAPS / f"{k}_{span}_{ym}.webp"),
                title,
                f"Percentage points from normal; {KEY[k]}",
                k,
                LIMITS[f"{k}_{span}"],
                field,
            )
        )
    for old in MAPS.glob("*.webp"):
        old.unlink()
    with ProcessPoolExecutor(min(4, os.cpu_count() or 1)) as pool:
        done = sum(1 for _ in pool.map(draw_map, jobs, chunksize=8))
    months = sorted({ym for _, _, ym in maps})
    if card:
        draw_card(maps["albedo", "y", months[-1]])
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST.write_text(
        json.dumps(
            {"made_from": made_from, "latest": label, "dir": MAPS.as_posix(), "months": months, "numbers": numbers},
            separators=(",", ":"),
        )
        + "\n"
    )
    print(f"{done} maps to {label}; {json.dumps(numbers)}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="print stale=true when a newer file is posted")
    ap.add_argument("--file", type=Path, help="an EBAF-TOA file already here, instead of a download")
    ap.add_argument("--card", action="store_true", help="also draw the homepage card's picture")
    ap.add_argument("--ref", type=Path, help="also write the reference file flashflux.py uses")
    a = ap.parse_args()
    granule = newest()
    if a.check:
        had = json.loads(MANIFEST.read_text()).get("made_from") if MANIFEST.exists() else None
        print(f"stale={'false' if had == stamp(granule) else 'true'}")
        return
    if a.file:
        if a.file.name != granule["umm"]["GranuleUR"]:
            raise SystemExit(f"{a.file.name} is not the newest file, {granule['umm']['GranuleUR']}")
        build(a.file, stamp(granule), a.card, a.ref)
        return
    with tempfile.TemporaryDirectory() as folder:
        build(fetch(granule, folder), stamp(granule), a.card, a.ref)


if __name__ == "__main__":
    main()
