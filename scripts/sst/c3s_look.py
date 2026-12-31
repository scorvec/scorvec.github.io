#!/usr/bin/env python3
"""What the C3S maps leave to the reader: a table of regions, past skill, the same season issue by issue, and how the
last forecast did. Everything comes from the tables of the release `c3s-ref-v1` (c3s_ref.py) and ERA5.

    python scripts/sst/c3s_look.py obs                      # offline, once: obs_c3s_fields.npz from the ERA5 files held
    python scripts/sst/c3s_look.py recent --issue 202612    # Actions: ERA5 for the months an older issue forecast
    python scripts/sst/c3s_look.py render --issue 202612    # figures + assets/sst/data/c3s_look.json

  regions   per region (land cells), the season from lead month 2: every system's chance of the upper and lower third
            averaged over the region (is_terc), the mean over centres, how many systems lean the same way, and the
            multi-model mean's hindcast skill for the region. A lean is named where the centres' upper-minus-lower
            difference is not zero by a t-test (false-discovery rate 0.10 over the table) and its chance reaches 40 %
  skill     correlation over the 24 hindcast years of each system's ensemble mean (hc_yem), and of the multi-model
            mean, with ERA5, both without their linear trend; coloured where positive by a one-sided t-test at 5 % with a
            false-discovery rate of 0.10 over the map
  runs      one target season as each issue saw it: the multi-model mean anomaly, coloured where the centres agree on
            its sign by a t-test over centres (false-discovery rate 0.10)
  last      the newest months already observed that an issue on hand forecast, beside ERA5
Multi-model means weight every centre equally (c3s_nino34.system_weights).
"""

from __future__ import annotations

import pyproj  # noqa: F401  before eccodes/xarray (libproj double-free trap)
import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "lib"))
import c3s_ref as CR
import mapstyle
from c3s_maps_render import MONTHS, OUT, PERIODS, REGIONS, SITE, SPEC, month_days, on_grid, period_label
from c3s_nino34 import MODELS, system_weights

DATA = SITE / "assets" / "sst" / "data" / "c3s_look.json"
FDR = 0.10
HC_YEARS = range(1993, 2017)
FIRST, LAST = (1993, 1), (2017, 6)  # the months the hindcast's targets reach
TREND_YEARS = range(1993, 2026)
MIN_CENTRES = 4
ERA5 = {"t2m": "2m_temperature", "tp": "total_precipitation", "mslp": "mean_sea_level_pressure"} | {
    "sst": "sea_surface_temperature"
}
# region -> (group, west, east, south, north); land cells only
AREAS = {
    "Pacific Northwest": ("North America", -125, -114, 42, 50),
    "California and the Southwest": ("North America", -125, -108, 31, 42),
    "Northern Rockies and Plains": ("North America", -114, -96, 41, 50),
    "Texas and southern Plains": ("North America", -107, -94, 26, 38),
    "Midwest and Great Lakes": ("North America", -96, -80, 38, 49),
    "Southeast": ("North America", -94, -75, 25, 38),
    "Northeast": ("North America", -80, -66, 38, 48),
    "Alaska": ("North America", -168, -141, 58, 71),
    "Western Canada": ("North America", -141, -102, 50, 65),
    "Eastern Canada": ("North America", -96, -55, 48, 62),
    "Mexico and Central America": ("Latin America", -110, -78, 8, 26),
    "Colombia and Venezuela": ("Latin America", -79, -60, 0, 12),
    "Amazon": ("Latin America", -72, -50, -12, 0),
    "Northeast Brazil": ("Latin America", -46, -34, -15, -2),
    "Southeast Brazil": ("Latin America", -53, -39, -25, -15),
    "Southern Brazil and northern Argentina": ("Latin America", -65, -48, -37, -25),
    "Northern Europe": ("Europe and Africa", -10, 32, 54, 71),
    "Western and central Europe": ("Europe and Africa", -10, 25, 45, 54),
    "Mediterranean": ("Europe and Africa", -10, 37, 30, 45),
    "East Africa": ("Europe and Africa", 32, 51, -5, 12),
    "Southern Africa": ("Europe and Africa", 14, 40, -34, -15),
    "India": ("Asia and Australia", 69, 88, 8, 30),
    "Southeast Asia and Indonesia": ("Asia and Australia", 95, 141, -10, 15),
    "China": ("Asia and Australia", 100, 122, 22, 42),
    "Japan and Korea": ("Asia and Australia", 126, 146, 31, 45),
    "Australia": ("Asia and Australia", 113, 154, -39, -11),
}


# ── observations ─────────────────────────────────────────────────────────────────────────────────────────────────────
def ym_index(y: int, m: int) -> int:
    return (y - FIRST[0]) * 12 + m - FIRST[1]


def to_display(key: str, v: np.ndarray) -> np.ndarray:
    """ERA5's units -> the maps' (°C, mm/day, hPa)."""
    return v * 1000.0 if key == "tp" else v * 0.01 if key == "mslp" else v - 273.15


PLAUSIBLE = {"t2m": (11, 18), "tp": (2.5, 3.4), "mslp": (1009, 1014), "sst": (10, 25)}  # any month's global mean


def checked(key: str, v: np.ndarray, lat: np.ndarray) -> np.ndarray:
    """``v`` [..., lat, lon] in the maps' units, or a stop: a file's own unit label is not proof of them."""
    w = np.where(np.isfinite(v), np.cos(np.deg2rad(lat))[:, None], 0.0)
    g = float((np.nan_to_num(v) * w).sum() / w.sum())
    if not PLAUSIBLE[key][0] < g < PLAUSIBLE[key][1]:
        raise SystemExit(f"{key}: global mean {g:.3g} is not in the units expected")
    return v


def build_obs() -> int:
    """obs_c3s_fields.npz: ERA5 monthly means on 2°, as departures from each calendar month's 1993-2016 mean, that
    mean, and the straight line through 1993-2025 (its value in 2009 and slope a year), per calendar month."""
    import xarray as xr
    from localdirs import env_dir

    src = env_dir("SST_DATA")
    want = {
        "t2m": ("era5_t2m_mon.nc", "t2m"),
        "tp": ("era5_precip_mon.nc", "precip"),
        "mslp": ("era5_mslp_mon.nc", "mslp"),
        "sst": ("seas5/era5/era5_gl_sfc_1991-2025.grib", "sst"),
    }
    out = {}
    for key, (name, var) in want.items():
        kw = {"engine": "cfgrib", "backend_kwargs": {"indexpath": ""}} if name.endswith("grib") else {}
        d = xr.open_dataset(src / name, **kw)[var]
        d = d.rename({k: v for k, v in (("latitude", "lat"), ("longitude", "lon")) if k in d.dims})
        d = d.assign_coords(lon=np.mod(d.lon.values, 360.0)).sortby("lon").sortby("lat").transpose("time", "lat", "lon")
        t = d.time.values.astype("datetime64[M]").astype(int)
        yy, mm = 1970 + t // 12, t % 12 + 1
        v = d.values.astype(np.float32)  # the monthly files hold °C, mm/day and hPa whatever their labels say
        v = checked(key, to_display(key, v) if name.endswith("grib") else v, d.lat.values)
        n = ym_index(*LAST) + 1
        dep = np.full((n, *v.shape[1:]), np.nan, np.float32)
        clim, line = np.empty((12, *v.shape[1:]), np.float32), np.empty((2, 12, *v.shape[1:]), np.float32)
        for m in range(1, 13):
            base = (mm == m) & np.isin(yy, HC_YEARS)
            tr = (mm == m) & np.isin(yy, TREND_YEARS)
            assert base.sum() == len(HC_YEARS) and tr.sum() == len(TREND_YEARS), (key, m)
            clim[m - 1] = v[base].mean(0)
            x = yy[tr] - 2009.0
            line[1, m - 1] = np.tensordot(x, v[tr] - clim[m - 1], axes=(0, 0)) / (x**2).sum()
            line[0, m - 1] = (v[tr] - clim[m - 1]).mean(0)
            for i in np.flatnonzero(mm == m):
                k = ym_index(int(yy[i]), m)
                if 0 <= k < n:
                    dep[k] = v[i] - clim[m - 1]
        out |= {f"{key}_dep": dep.astype(np.float16), f"{key}_clim": clim, f"{key}_line": line.astype(np.float16)}
        out |= {"lat": d.lat.values, "lon": d.lon.values}
    p = CR.save(CR.obs("c3s_fields"), meta={"base": "1993-2016", "trend": "1993-2025", "source": "ERA5"}, **out)
    print(f"wrote {p} ({p.stat().st_size / 1e6:.0f} MB)")
    return 0


def recent_path(y: int, m: int) -> Path:
    return CR.REF / f"obs_c3s_recent_{y}{m:02d}.npz"


def add_months(issue: str, k: int) -> tuple[int, int]:
    n = int(issue[:4]) * 12 + int(issue[4:6]) - 1 + k
    return n // 12, n % 12 + 1


def fetch_recent(issue: str) -> int:
    """ERA5 monthly means of the last three complete months not on hand: one request (published about the 6th)."""
    from cds_seq import retrieve
    from c3s_grib import messages

    now = time.gmtime()
    want = [add_months(issue, k) for k in (-3, -2, -1, 0)]
    want = [
        (y, m)
        for y, m in want
        if (y, m) < (now.tm_year, now.tm_mon)
        and not (y * 12 + m == now.tm_year * 12 + now.tm_mon - 1 and now.tm_mday < 7)
        and not recent_path(y, m).exists()
    ]
    names = {"2t": "t2m", "tp": "tp", "msl": "mslp", "sst": "sst"}
    for y in sorted({y for y, _ in want}):
        months = [m for yy, m in want if yy == y]
        dest = CR.REF.parent / f"era5_monthly_{y}_{'_'.join(f'{m:02d}' for m in months)}.grib"
        req = {
            "product_type": ["monthly_averaged_reanalysis"],
            "variable": list(ERA5.values()),
            "year": [str(y)],
            "month": [f"{m:02d}" for m in months],
            "time": ["00:00"],
            "grid": [2.0, 2.0],
            "data_format": "grib",
            "download_format": "unarchived",
        }
        if not retrieve("reanalysis-era5-single-levels-monthly-means", req, dest, f"ERA5 {y} {months}"):
            print(f"::warning::ERA5 monthly means of {y} {months} not fetched")
            continue
        got: dict[int, dict] = {}
        # by the date a field is valid at: a month's rain carries the last day of the month before as its dataDate
        for h, field, g in messages(dest, ("shortName", "validityDate")):
            key = names.get(h["shortName"])
            if key is None:
                continue
            la, lo = np.argsort(g.lat), np.argsort(np.mod(g.lon, 360.0))
            r = got.setdefault(h["validityDate"] // 100 % 100, {"lat": g.lat[la], "lon": np.mod(g.lon, 360.0)[lo]})
            r[key] = checked(key, to_display(key, field[la][:, lo]), r["lat"]).astype(np.float32)
        for m, r in got.items():
            if set(ERA5) <= set(r):
                CR.save(recent_path(y, m), meta={"source": "ERA5"}, **r)
                print(f"  ERA5 {y}-{m:02d}")
    return 0


class Obs:
    def __init__(self):
        t = CR.load(CR.obs("c3s_fields"))
        if t is None:
            raise SystemExit("obs_c3s_fields.npz is not in the table folder")
        self.t, self.lat, self.lon = t, t["lat"], t["lon"]
        self.land = ~np.isfinite(t["sst_clim"][0])

    def years(self, key: str, month: int, idx: list[int]) -> np.ndarray:
        """[24 start years, lat, lon] the departure over the lead months ``idx`` of a start in ``month``."""
        dep = self.t[f"{key}_dep"]
        return np.stack(
            [
                np.average(
                    dep[[ym_index(y, month) + i for i in idx]].astype(np.float32),
                    axis=0,
                    weights=month_days(y, month, idx),
                )
                for y in HC_YEARS
            ]
        )

    def recent(self, key: str, months: list[tuple[int, int]]) -> tuple[np.ndarray, np.ndarray]:
        """The observed departure over ``months``, and what the 1993-2025 trend line alone gives for them."""
        w = [month_days(y, m, [0])[0] for y, m in months]
        clim, line = self.t[f"{key}_clim"], self.t[f"{key}_line"].astype(np.float32)
        got = [CR.load(recent_path(y, m))[key] - clim[m - 1] for y, m in months]
        trend = [line[0, m - 1] + line[1, m - 1] * (y - 2009) for y, m in months]
        return np.average(got, axis=0, weights=w), np.average(trend, axis=0, weights=w)


# ── statistics ───────────────────────────────────────────────────────────────────────────────────────────────────────
def detrend(a: np.ndarray) -> np.ndarray:
    x = np.arange(a.shape[0]) - (a.shape[0] - 1) / 2.0
    return a - a.mean(0) - x.reshape(-1, *[1] * (a.ndim - 1)) * np.tensordot(x, a, axes=(0, 0)) / (x**2).sum()


def skill(f: np.ndarray, o: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Correlation over the years (axis 0) of two series without their straight lines, and its one-sided p (r > 0,
    a degree of freedom gone to the trend)."""
    from scipy.stats import t as student

    f, o = detrend(f.astype(np.float64)), detrend(o.astype(np.float64))
    with np.errstate(invalid="ignore", divide="ignore"):
        r = (f * o).sum(0) / np.sqrt((f**2).sum(0) * (o**2).sum(0))
        dof = f.shape[0] - 3
        p = student.sf(r * np.sqrt(dof / np.maximum(1 - r**2, 1e-9)), dof)
    return r, np.where(np.isfinite(r), p, np.nan)


def by_centre(items: list[tuple[str, np.ndarray]]) -> np.ndarray:
    """[centre, ...]: the systems' values, one centre's systems averaged."""
    c: dict[str, list] = {}
    for centre, v in items:
        c.setdefault(centre, []).append(v)
    return np.stack([np.mean(v, axis=0) for v in c.values()])


def agree_p(c: np.ndarray) -> np.ndarray:
    """Two-sided p that the centres' mean is not zero, from their own spread."""
    from scipy.stats import t as student

    n = c.shape[0]
    with np.errstate(invalid="ignore", divide="ignore"):
        t = c.mean(0) / (c.std(0, ddof=1) / np.sqrt(n))
    return np.where(np.isfinite(t), 2 * student.sf(np.abs(t), n - 1), np.nan)


def discoveries(p) -> np.ndarray:
    from quantmet.stats import benjamini_hochberg

    return benjamini_hochberg(np.asarray(p, float), FDR)


def proven(p) -> np.ndarray:
    """Skill that counts: a discovery that also passes 5 % on its own."""
    return discoveries(p) & (np.asarray(p, float) < 0.05)


def regrid(a: np.ndarray, t: dict, O: Obs) -> np.ndarray:
    a = np.asarray(a, np.float32)
    if a.ndim == 2:
        return on_grid(a, t["lat"], t["lon"], O.lat, O.lon)
    return np.stack([on_grid(x, t["lat"], t["lon"], O.lat, O.lon) for x in a])


# ── drawing ──────────────────────────────────────────────────────────────────────────────────────────────────────────
SKILL_LEVELS = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]


def style(key: str, change: bool = False):
    """(levels, colormap, norm) of a map field, the ones its anomaly map uses."""
    from matplotlib import colormaps
    from matplotlib.colors import BoundaryNorm

    if key == "sst":
        s = mapstyle.sst_change_style() if change else mapstyle.sst_anom_style(5.0)
        return s["levels"], s["cmap"], s["norm"]
    lv = mapstyle.symmetric_levels(SPEC[key][3] * (0.5 if change else 1.0))
    cm = colormaps[SPEC[key][2]]
    return lv, cm, BoundaryNorm(lv, cm.N, extend="both")


def draw_skill(r: np.ndarray, O: Obs, key: str, title: str, sub: str, out: Path, region: str) -> None:
    from matplotlib.colors import LinearSegmentedColormap

    ext, cen = REGIONS[region][1:]
    fig, ax, H, _ = mapstyle.open_map(kind=SPEC[key][4], extent=ext, central=cen)
    cmap = LinearSegmentedColormap.from_list("skill", ["#dcebe3", "#8fc2a8", "#3f8f73", "#14594a", "#062f2b"])
    m = mapstyle.contourf(ax, O.lon, O.lat, r, levels=SKILL_LEVELS, cmap=cmap, extend="both")
    mapstyle.features(ax)
    mapstyle.heading(fig, H, title, sub)
    cb = mapstyle.colorbar(fig, H, m, "Correlation of past forecasts with what happened", levels=SKILL_LEVELS)
    cb.set_ticks(SKILL_LEVELS)
    mapstyle.save(fig, out)


def panels(maps: list[dict], O: Obs, key: str, region: str, title: str, sub: str, out: Path) -> None:
    """Two or four maps of one region on one page, each {v, title, change}; one colour bar per scale used."""
    import cartopy.crs as ccrs
    import house
    import matplotlib.pyplot as plt

    house.apply()
    ext, cen = REGIONS[region][1:]
    cen = mapstyle.CENTRAL["atm"] if cen is None else cen
    la0, la1 = (-60, 85) if ext is None else ext[2:]
    span = 360.0 if ext is None else ext[1] - ext[0]
    W, gap, head, bar, cap = 11.5, 0.25, 0.72, 0.78, 0.3
    w = (W - 2 * 0.2 - gap) / 2
    h = w * (la1 - la0) / span
    nrow = (len(maps) + 1) // 2
    H = head + nrow * (h + cap) + bar
    fig = plt.figure(figsize=(W, H))
    pc, ms = ccrs.PlateCarree(), {}
    for i, d in enumerate(maps):
        x, y = 0.2 + (i % 2) * (w + gap), H - head - (i // 2 + 1) * (h + cap)
        ax = fig.add_axes([x / W, y / H, w / W, h / H], projection=ccrs.PlateCarree(central_longitude=cen))
        if ext is None or span >= 360:
            ax.set_extent([-180, 180, la0, la1], crs=ax.projection)
        else:
            ax.set_extent([*ext[:2], la0, la1], crs=pc)
        lv, cm, norm = style(key, d.get("change", False))
        ms[bool(d.get("change"))] = mapstyle.contourf(
            ax, O.lon, O.lat, d["v"], levels=lv, cmap=cm, norm=norm, extend="both"
        )
        mapstyle.features(
            ax,
            states=False,
            gridlines=False,
            **({"land_color": mapstyle.SST_LAND} if key == "sst" else {}),
        )
        fig.text(x / W, (y + h + 0.06) / H, d["title"], fontsize=9.8, fontweight="semibold", ha="left", va="bottom")
    fig.text(0.2 / W, 1 - 0.12 / H, title, fontsize=13, fontweight="bold", va="top")
    fig.text(0.2 / W, 1 - 0.44 / H, sub, fontsize=9.2, color=house.INK2, va="top")
    label, units = SPEC[key][:2]
    for j, (chg, m) in enumerate(sorted(ms.items())):
        cw = 0.42 if len(ms) > 1 else 0.5
        x = (0.05 + 0.5 * j) if len(ms) > 1 else 0.25
        cax = fig.add_axes([x, 0.52 / H, cw, 0.13 / H])
        cb = fig.colorbar(m, cax=cax, orientation="horizontal")
        text = f"Change ({units})" if chg else f"{label} anomaly ({units})"
        if key == "sst":
            st = mapstyle.sst_change_style() if chg else mapstyle.sst_anom_style(5.0)
            mapstyle.sst_colorbar(cb, st, text, size=9, tick_size=8)
        else:
            lv = style(key, chg)[0]
            t = [x for x in lv if x > 0][1 :: 2 if len(ms) > 1 else 1]
            t = [-x for x in t[::-1]] + t
            cb.set_ticks(t, labels=[f"{x:g}".replace("-", "−") for x in t])
            cb.set_label(text)
    fig.savefig(out, dpi=1840 / fig.get_size_inches()[0], pil_kwargs={"quality": 84, "method": 6})
    plt.close(fig)


# ── the parts ────────────────────────────────────────────────────────────────────────────────────────────────────────
def systems() -> list[tuple[str, str, str, str]]:
    return [(c, str(s), f"{c}_{s}", label) for c, s, label, _ in MODELS]


def issue_name(issue: str) -> str:
    return f"{MONTHS[int(issue[4:6]) - 1]} {issue[:4]}"


def weights(labels: list[str]) -> np.ndarray:
    sw = system_weights(labels)
    w = np.array([sw[x] for x in labels])
    return w / w.sum()


def hindcasts(issue: str, O: Obs) -> dict:
    """(field, period) -> [(centre, id, label, [24, lat, lon] ensemble means on the 2° grid)]."""
    out: dict = {}
    for centre, system, mid, label in systems():
        for key in SPEC:
            t = CR.load(CR.hc_yem(centre, system, key, issue[4:6]))
            if t is None or list(map(int, t["years"])) != list(HC_YEARS):
                continue
            for pid in PERIODS:
                if f"em_{pid}" in t:
                    out.setdefault((key, pid), []).append((centre, mid, label, regrid(t[f"em_{pid}"], t, O)))
    return out


def skill_maps(issue: str, O: Obs, hc: dict) -> dict:
    """The skill maps of every system and of the multi-model mean: {id: {field: [periods]}}."""
    mo = int(issue[4:6])
    have: dict = {}
    for (key, pid), items in hc.items():
        obs = O.years(key, mo, PERIODS[pid])
        season = "–".join(dict.fromkeys(MONTHS[(mo - 1 + i) % 12] for i in (PERIODS[pid][0], PERIODS[pid][-1])))
        todo = [(mid, label, f) for _, mid, label, f in items]
        if len({c for c, *_ in items}) >= MIN_CENTRES:
            w = weights([i[2] for i in items])
            todo.append(("mmm", "multi-model mean", np.tensordot(w, np.stack([i[3] for i in items]), axes=(0, 0))))
        for mid, label, f in todo:
            r, p = skill(f, obs)
            v = np.where(proven(p), r, np.nan)
            sub = (
                f"{MONTHS[mo - 1]} forecasts of 1993–2016 against ERA5, the straight-line trend taken out of both. "
                "Coloured where the skill is significant; blank = none shown."
            )
            for reg in REGIONS if mid == "mmm" else ("world",):
                name = f"c3s_{mid}_{key}_skill_{pid}{'' if reg == 'world' else '_' + reg}.webp"
                draw_skill(v, O, key, f"Past skill: {SPEC[key][0]}, {season} — {label}", sub, OUT / name, reg)
            have.setdefault(mid, {}).setdefault(key, []).append(pid)
    return have


def area_mean(a: np.ndarray, area: tuple, lat: np.ndarray, lon: np.ndarray, land: np.ndarray) -> np.ndarray:
    """Cosine-weighted mean of [..., lat, lon] over the land cells of a region; NaN cells left out."""
    _, w, e, s, n = area
    lo = (lon + 180) % 360 - 180
    m = land & ((lat >= s) & (lat <= n))[:, None] & ((lo >= w) & (lo <= e))[None, :]
    c = np.broadcast_to(np.cos(np.deg2rad(lat))[:, None], m.shape)[m]
    v = np.asarray(a, float)[..., m]
    ok = np.isfinite(v)
    return (np.where(ok, v, 0.0) * c).sum(-1) / np.maximum((ok * c).sum(-1), 1e-9)


def region_table(issue: str, O: Obs, hc: dict, pid: str = "s1") -> dict | None:
    rows, tests, sk = {}, [], []
    for key in ("t2m", "tp"):
        tabs = [(c, label, CR.load(CR.is_terc(c, s, key, issue))) for c, s, _, label in systems()]
        tabs = [(c, label, t) for c, label, t in tabs if t is not None]
        hind = hc.get((key, pid), [])
        if len({c for c, *_ in tabs}) < MIN_CENTRES or len({c for c, *_ in hind}) < MIN_CENTRES:
            return None
        obs = O.years(key, int(issue[4:6]), PERIODS[pid])
        mean = np.tensordot(weights([i[2] for i in hind]), np.stack([i[3] for i in hind]), axes=(0, 0))
        up = [(c, regrid(t[f"above_{pid}"], t, O)) for c, _, t in tabs]
        dn = [(c, regrid(t[f"below_{pid}"], t, O)) for c, _, t in tabs]
        for name, area in AREAS.items():
            u = [(c, area_mean(v, area, O.lat, O.lon, O.land)) for c, v in up]
            d = [(c, area_mean(v, area, O.lat, O.lon, O.land)) for c, v in dn]
            diff = [(c, a - b) for (c, a), (_, b) in zip(u, d, strict=True)]
            above, below = float(by_centre(u).mean()), float(by_centre(d).mean())
            side = 1 if above > below else -1
            r, p = skill(
                area_mean(mean, area, O.lat, O.lon, O.land)[:, None],
                area_mean(obs, area, O.lat, O.lon, O.land)[:, None],
            )
            cell = {
                "above": round(above, 3),
                "below": round(below, 3),
                "agree": int(sum(x * side > 0 for _, x in diff)),
                "of": len(diff),
                "r": round(float(r[0]), 2),
            }
            rows.setdefault(name, {"group": area[0]})[key] = cell
            tests.append((cell, float(agree_p(by_centre(diff)[:, None])[0])))
            sk.append((cell, float(p[0])))
    for (cell, _), ok in zip(tests, discoveries([p for _, p in tests]), strict=True):
        cell["lean"] = bool(ok) and max(cell["above"], cell["below"]) >= 0.4
    for (cell, _), ok in zip(sk, proven([p for _, p in sk]), strict=True):
        cell["skill"] = bool(ok)
    y, mo = int(issue[:4]), int(issue[4:6])
    return {"period": period_label(PERIODS[pid], y, mo), "rows": [{"name": n, **r} for n, r in rows.items()]}


def issue_fields(issue: str, key: str, idx: list[int], O: Obs) -> list[tuple[str, str, np.ndarray]]:
    """[(centre, label, anomaly over the lead months ``idx``)] of every system an issue holds."""
    y, mo = int(issue[:4]), int(issue[4:6])
    out = []
    for c, s, _, label in systems():
        t = CR.load(CR.is_anom(c, s, key, issue))
        if t is not None and max(idx) < t["mean"].shape[0]:
            f = np.average(t["mean"][idx], axis=0, weights=month_days(y, mo, idx))
            out.append((c, label, regrid(f, t, O)))
    return out if len({c for c, *_ in out}) >= MIN_CENTRES else []


def pooled(items: list, test: bool = True) -> np.ndarray:
    c = by_centre([(x[0], x[-1]) for x in items])
    v = c.mean(0)
    return np.where(discoveries(agree_p(c)), v, np.nan) if test else v


def run_maps(issue: str, O: Obs) -> dict:
    """The season under way and the next one, as each issue on hand saw them."""
    y, mo = int(issue[:4]), int(issue[4:6])
    back = [f"{a}{b:02d}" for a, b in (add_months(issue, -k) for k in range(3, -1, -1))]
    out: dict = {"targets": {}, "fields": []}
    for tid, first in (("next", 1), ("now", 0)):
        label = period_label([first, first + 1, first + 2], y, mo)
        for key in SPEC:
            got = []
            for iss in back:
                lag = back.index(issue) - back.index(iss)
                f = issue_fields(iss, key, [first + lag + i for i in range(3)], O)
                if f:
                    got.append((iss, f))
            if len(got) < 2 or got[-1][0] != issue:
                continue
            maps = [{"v": pooled(f), "title": f"{issue_name(i)} issue"} for i, f in got[-4:]]
            if len(maps) < 4:
                a, b = ({x[1]: x for x in f} for _, f in (got[0], got[-1]))
                d = [(a[k][0], k, b[k][2] - a[k][2]) for k in a if k in b]
                maps.append(
                    {"v": pooled(d), "title": f"Change, {issue_name(got[0][0])} to {issue_name(issue)}", "change": True}
                )
            sub = "Mean of the C3S systems, each centre weighted equally. Coloured where the centres agree on the sign."
            for reg in REGIONS:
                panels(
                    maps,
                    O,
                    key,
                    reg,
                    f"{SPEC[key][0]}, {label}: the forecast issue by issue",
                    sub,
                    OUT / f"c3s_runs_{tid}_{key}_{reg}.webp",
                )
            out["targets"][tid] = label
            if key not in out["fields"]:
                out["fields"].append(key)
    return out if out["fields"] else {}


def last_forecast(issue: str, O: Obs) -> dict:
    """The newest months observed that an issue on hand forecast: three of them where one issue has them, else what
    there is, the later issue where two have as many."""
    best = None
    for k in range(1, 4):
        iss = "{}{:02d}".format(*add_months(issue, -k))
        months = []
        for i in range(3):
            ym = add_months(iss, i)
            if not recent_path(*ym).exists():
                break
            months.append(ym)
        if months and issue_fields(iss, "t2m", [0], O) and (best is None or len(months) > len(best[1])):
            best = (iss, months)
    if best is None:
        return {}
    iss, months = best
    idx = list(range(len(months)))
    label = period_label(idx, int(iss[:4]), int(iss[4:6]))
    out = {"issue": issue_name(iss), "period": label, "fields": [], "scores": {}}
    c = np.broadcast_to(np.cos(np.deg2rad(O.lat))[:, None], O.land.shape)

    def match(a, b, m):
        """Pattern correlation (centred, area-weighted) over the cells of ``m``."""
        a, b, w = a[m], b[m], c[m] / c[m].sum()
        a, b = a - (w * a).sum(), b - (w * b).sum()
        return float((w * a * b).sum() / np.sqrt((w * a * a).sum() * (w * b * b).sum()))

    for key in SPEC:
        f = issue_fields(iss, key, idx, O)
        if not f:
            continue
        v, (obs, trend) = pooled(f, test=False), O.recent(key, months)
        m = np.isfinite(v) & np.isfinite(obs) & (np.abs(O.lat)[:, None] <= 70)
        r, r0 = match(v, obs, m), match(trend, obs, m)
        said, line = (f"{x:+.2f}".replace("-", "−") for x in (r, r0))
        out["scores"][key] = {"r": round(r, 2), "trend": round(r0, 2)}
        out["fields"].append(key)
        sub = (
            f"Anomalies from 1993–2016. Pattern match over 70°S–70°N: {said} (1 = perfect); the long-term trend "
            f"alone: {line}."
        )
        for reg in REGIONS:
            panels(
                [{"v": v, "title": f"Forecast, {issue_name(iss)} issue"}, {"v": obs, "title": "What happened (ERA5)"}],
                O,
                key,
                reg,
                f"{SPEC[key][0]}, {label}: the forecast and what happened",
                sub,
                OUT / f"c3s_last_{key}_{reg}.webp",
            )
    return out


def render(issue: str) -> int:
    warnings.filterwarnings("ignore", category=RuntimeWarning)  # all-NaN cells (land in SST) stay NaN
    OUT.mkdir(parents=True, exist_ok=True)
    O = Obs()
    hc = hindcasts(issue, O)
    doc = {
        "issue": f"{issue[:4]}-{issue[4:6]}",
        "issue_label": issue_name(issue),
        "views": {k: v[0] for k, v in REGIONS.items()},
        "fields": {k: v[0] for k, v in SPEC.items()},
        "regions": region_table(issue, O, hc),
        "skill": skill_maps(issue, O, hc),
        "runs": run_maps(issue, O),
        "last": last_forecast(issue, O),
    }
    DATA.write_text(json.dumps(doc, separators=(",", ":"), ensure_ascii=False))
    print(f"wrote {DATA.name}: skill for {len(doc['skill'])} models, last {doc['last'].get('period', 'none yet')}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("what", choices=("obs", "recent", "render"))
    ap.add_argument("--issue", default=time.strftime("%Y%m", time.gmtime()))
    a = ap.parse_args()
    return build_obs() if a.what == "obs" else fetch_recent(a.issue) if a.what == "recent" else render(a.issue)


if __name__ == "__main__":
    raise SystemExit(main())
