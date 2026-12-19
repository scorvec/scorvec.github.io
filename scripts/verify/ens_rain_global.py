#!/usr/bin/env python3
"""The ensembles' 24 h rain over the globe against IMERG: NASA's satellite analysis (GPM IMERG Late, daily, 0.1 deg)
averaged onto the verification's common 0.5 deg grid between 60S and 60N, land and ocean.

  * ``obs`` reads the days of a range from NASA GES DISC (an Earthdata login: EARTHDATA_USERNAME and
    EARTHDATA_PASSWORD) and writes each as imerg_<YYYYMMDD>.npz, kept in the verification database.
  * ``Scorer`` scores one run of one ensemble as scripts/verify/ens_verify.py matches it, from the precipitation
    fields it already holds: the 00Z to 00Z total of each of the 15 days, every member, cell by cell. What is kept of
    a run (ens-grain-<m>_<init>.npz) are sums that add over runs and cells, weighted by the cells' area: per region
    and day the CRPS (fair), the ensemble mean's error and the members' variance, the rank histogram and, per event
    threshold and forecast probability, the cases and the events observed; and on 1 deg map cells per lead group the
    mean, the analysis and the CRPS.
  * ``windows`` scores windows of runs from those sums (ens_rain_<runs>.json), on the runs and days every ensemble
    of the window has. Skill is against the window's own climate cell by cell, from the IMERG
    days themselves: the CRPS and the Brier score of a forecast that always issues the cell's distribution of the
    window's days. Every score carries a 95 % interval and the p value of its test over the runs (as
    mverify.significance: lag-1 autocorrelation allowed for), which the page holds to a false-discovery rate of
    10 %; the maps (ens_rain_maps.npz, drawn by verify_figs.py) keep only the cells that pass it.

    python scripts/verify/ens_rain_global.py obs --start 2026-11-01 --end 2026-12-01 --out db-new --have have.txt
    python scripts/verify/ens_rain_global.py windows --derived db --out fig-data
"""

from __future__ import annotations

import argparse
import os
import re
import urllib.request
from http.cookiejar import CookieJar
from pathlib import Path

import mverify_scores as D
import numpy as np
import pandas as pd

ENSEMBLES = {
    "IFS-ENS": "ifs",
    "AIFS-ENS": "aifs",
    "GEFS": "gefs",
    "GEPS": "geps",
}  # their codes in the database's file names
LAT = np.arange(-59.5, 59.75, D.GRID)  # the cells scored: centres of the common grid inside IMERG's 60S-60N
LON = np.arange(-180.0, 180.0, D.GRID)
DAYS = 15  # the 00Z to 00Z days of a run
THRESHOLDS = (1.0, 5.0, 10.0, 25.0, 50.0)  # mm in 24 h on a 0.5 deg cell
PBINS = 21  # forecast probabilities in steps of 5 %
RANK_BINS = 10
DRY = 0.1  # mm: less than this is no rain, for the rank of the analysis among the members
LEAD_GROUPS = (("days 1-3", 0, 3), ("days 4-7", 3, 7), ("days 8-15", 7, 15))  # day indices [a, b)
MAP_ROW, MAP_COL = np.arange(LAT.size) // 2, np.arange(LON.size) // 2  # the 1 deg map cell of each 0.5 deg cell
MAP_SHAPE = (int(MAP_ROW.max()) + 1, int(MAP_COL.max()) + 1)
REG_STATS = ("n", "crps", "se", "sse", "svar", "sm", "so")
CELL_STATS = ("n", "sm", "so", "crps")
LAND = 50  # % land of a cell that counts as land (reference/land_0p5.npz)
# (label, west, south, east, north, surface): boxes on the 0.5 deg cells; surface "land" or "ocean" keeps those cells
REGIONS = {
    "global": ("60S-60N", -180, -60, 180, 60, None),
    "land": ("Land", -180, -60, 180, 60, "land"),
    "ocean": ("Ocean", -180, -60, 180, 60, "ocean"),
    "tropics": ("Tropics 20S-20N", -180, -20, 180, 20, None),
    "nh": ("North, 20-60N", -180, 20, 180, 60, None),
    "sh": ("South, 20-60S", -180, -60, 180, -20, None),
    "north_america": ("North America", -170, 15, -50, 60, "land"),
    "south_america": ("South America", -82, -56, -34, 13, "land"),
    "europe": ("Europe", -12, 35, 40, 60, "land"),
    "africa": ("Africa", -18, -35, 52, 37, "land"),
    "south_asia": ("South Asia", 60, 5, 95, 35, "land"),
    "east_asia": ("East Asia", 95, 20, 146, 55, "land"),
    "maritime": ("Southeast Asia and the Maritime Continent", 92, -11, 155, 20, None),
    "australia": ("Australia", 112, -45, 155, -10, "land"),
}
WINDOWS = (30, 90, 180, 365, None)
MAP_RUNS, MAP_MIN_RUNS = 365, 30  # the maps' window: the newest year of runs, once there is a month
MAP_MIN_DAYS = 20  # cell-days a map cell needs
FDR_Q = 0.10
BOOT = 400  # resamples of the runs (in blocks) for the interval of the area under the ROC curve
REAL_CHANCE = 0.20  # the forecast probability counted as a warning of a heavy day
MIN_BIN = 200  # cases (area-weighted cells) a forecast probability needs for its point of a reliability curve

GESDISC = "https://gpm1.gesdisc.eosdis.nasa.gov/data/GPM_L3/GPM_3IMERGDL.07"
URS = "https://urs.earthdata.nasa.gov"


# --------------------------------------------------------------------------- the analysis
def _opener() -> urllib.request.OpenerDirector:
    """Earthdata's login as NASA documents it for scripts: basic authentication at the login host, cookies kept."""
    user, password = os.environ.get("EARTHDATA_USERNAME"), os.environ.get("EARTHDATA_PASSWORD")
    if not (user and password):
        raise SystemExit("EARTHDATA_USERNAME and EARTHDATA_PASSWORD are not set: IMERG cannot be read")
    mgr = urllib.request.HTTPPasswordMgrWithDefaultRealm()
    mgr.add_password(None, URS, user, password)
    opener = urllib.request.build_opener(
        urllib.request.HTTPBasicAuthHandler(mgr), urllib.request.HTTPCookieProcessor(CookieJar())
    )
    opener.addheaders = [("User-Agent", D.UA)]
    return opener


def _axis(n_in: int, first: float, centres: np.ndarray, wrap: bool) -> tuple[np.ndarray, np.ndarray]:
    """Which 0.1 deg cells make each 0.5 deg cell along one axis, and their weights: the four inside it and half of
    the one at each edge. ``first`` is the centre of the first 0.1 deg cell."""
    i0 = np.rint((centres - 0.25 - first) / 0.1).astype(int)
    idx = i0[:, None] + np.arange(6)[None, :]
    idx = idx % n_in if wrap else idx
    if idx.min() < 0 or idx.max() >= n_in:
        raise ValueError("the analysis does not cover the cells scored")
    return idx, np.array([0.5, 1, 1, 1, 1, 0.5])


def to_common(field: np.ndarray, lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    """A 0.1 deg ``field`` (lat, lon; NaN where missing) averaged onto the cells scored (LAT, LON); NaN where less
    than half of a cell has a value."""
    if not (np.allclose(np.diff(lat), 0.1, atol=1e-3) and np.allclose(np.diff(lon), 0.1, atol=1e-3)):
        raise ValueError("the analysis is not on a regular 0.1 deg grid")
    ok = np.isfinite(field)
    stack = np.stack([np.where(ok, field, 0.0), ok.astype(float)])
    for axis, (n, first, centres, wrap) in enumerate(
        ((lat.size, float(lat[0]), LAT, False), (lon.size, float(lon[0]), LON, True)), start=1
    ):
        idx, w = _axis(n, first, centres, wrap)
        stack = sum(wk * np.take(stack, idx[:, k], axis=axis) for k, wk in enumerate(w))
    total, cover = stack[0], stack[1] / 25.0
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(cover >= 0.5, total / stack[1], np.nan).astype(np.float32)


def imerg_name(day: pd.Timestamp) -> str:
    return f"imerg_{day:%Y%m%d}.npz"


def grain_name(model: str, init: str) -> str:
    return f"ens-grain-{ENSEMBLES[model]}_{init}.npz"


def read_imerg(path: Path) -> np.ndarray:
    """The day's rain (mm) of an IMERG daily file on the cells scored. The file's field runs (time, lon, lat)."""
    import h5py

    with h5py.File(path, "r") as f:
        v = f["precipitation"]
        a = np.asarray(v[0], dtype=np.float64).T  # (lat, lon)
        fill = v.attrs.get("_FillValue")
        lat, lon = np.asarray(f["lat"], float), np.asarray(f["lon"], float)
    a[(a < 0) | ((fill is not None) & (a == np.float64(fill)))] = np.nan
    return to_common(a, lat, lon)


def obs(a) -> None:
    """IMERG's days from --start to --end (the days the database lacks) as imerg_<YYYYMMDD>.npz in --out. A day NASA
    has not published yet is left for the next pass."""
    have = set(a.have.read_text().split()) if a.have and a.have.exists() else set()
    days = [d for d in pd.date_range(a.start, a.end, freq="1D") if imerg_name(d) not in have]
    if not days:
        print("IMERG: no day to add")
        return
    opener = _opener()
    a.out.mkdir(parents=True, exist_ok=True)
    listing: dict[str, str] = {}
    for day in days:
        folder = f"{GESDISC}/{day:%Y}/{day:%m}/"
        if folder not in listing:  # a month's listing is open; a file's version letter is in its name
            listing[folder] = D.get(folder).decode("utf-8", "replace")
        m = re.search(rf"3B-DAY-L\.MS\.MRG\.3IMERG\.{day:%Y%m%d}-S000000-E235959\.V\w+\.nc4(?=\")", listing[folder])
        if not m:
            print(f"::warning::IMERG {day:%Y-%m-%d} is not published yet", flush=True)
            continue
        raw = a.out / "imerg.nc4.part"
        with opener.open(folder + m.group(0), timeout=300) as r:
            raw.write_bytes(r.read())
        rain = read_imerg(raw)
        raw.unlink()
        np.savez_compressed(a.out / imerg_name(day), rain=rain, lat=LAT, lon=LON, source=m.group(0))
        print(
            f"IMERG {day:%Y-%m-%d}: mean {np.nanmean(rain):.2f} mm, {np.isfinite(rain).mean():.1%} of cells", flush=True
        )


class Truth:
    """IMERG's days from a directory of imerg_<YYYYMMDD>.npz files."""

    def __init__(self, folder: Path):
        self.folder = Path(folder)
        self._days: dict[pd.Timestamp, np.ndarray | None] = {}

    def day(self, day: pd.Timestamp) -> np.ndarray | None:
        if day not in self._days:
            f = self.folder / imerg_name(day)
            self._days[day] = np.load(f)["rain"].astype(np.float32) if f.exists() else None
        return self._days[day]


# --------------------------------------------------------------------------- one run
def cell_weights() -> np.ndarray:
    """The cells' relative area."""
    return np.repeat(np.cos(np.deg2rad(LAT))[:, None], LON.size, axis=1)


def region_masks() -> np.ndarray:
    """(region, lat, lon) of the cells of each of REGIONS."""
    z = np.load(Path(__file__).parent / "reference" / "land_0p5.npz")
    rows = np.rint((LAT - z["lat"][0]) / D.GRID).astype(int)
    cols = np.rint((LON - z["lon"][0]) / D.GRID).astype(int) % z["lon"].size
    land = z["land"][np.ix_(rows, cols)] >= LAND
    la, lo = np.meshgrid(LAT, LON, indexing="ij")
    out = []
    for _label, w, s, e, n, surface in REGIONS.values():
        m = (la >= s) & (la <= n) & (lo >= w) & (lo <= e)
        out.append(m & (land if surface == "land" else ~land if surface == "ocean" else True))
    return np.stack(out)


def score_day(x: np.ndarray, truth: np.ndarray, rng: np.random.Generator) -> dict[str, np.ndarray]:
    """One day's members ``x`` (member, lat, lon; mm) against ``truth`` cell by cell, as mverify.ensemble.summarise
    scores a case: the mean, the members' variance, the fair CRPS, the analysis's rank among the members as a
    randomised PIT (amounts under DRY count as none, ties split at random) and the share of members at or over each
    threshold. NaN where the analysis or a member is missing."""
    m = x.shape[0]
    ok = np.isfinite(truth) & np.isfinite(x).all(axis=0)
    srt = np.sort(x, axis=0)
    w = (2 * np.arange(m) - m + 1).reshape(-1, 1, 1)
    crps = np.abs(x - truth).mean(axis=0) - (srt * w).sum(axis=0) / (m * (m - 1))
    xr, tr = np.where(x < DRY, 0.0, x), np.where(truth < DRY, 0.0, truth)
    pit = ((xr < tr).sum(axis=0) + rng.random(truth.shape) * ((xr == tr).sum(axis=0) + 1)) / (m + 1)
    out = {
        "ok": ok,
        "mean": x.mean(axis=0),
        "var": x.var(axis=0, ddof=1),
        "crps": crps,
        "rank": np.minimum((pit * RANK_BINS).astype(int), RANK_BINS - 1),
        "p": np.stack([(x >= t).mean(axis=0) for t in THRESHOLDS]),
    }
    return {k: (v if k in ("ok", "rank") else np.where(ok, v, np.nan)) for k, v in out.items()}


class Scorer:
    """One run's sums against IMERG, day by day (``add``), written as ens-grain-<m>_<init>.npz (``write``)."""

    def __init__(self, model: str, init: str, truth: Truth):
        self.model, self.init, self.truth = model, init, truth
        self.t0 = pd.to_datetime(init, format="%Y%m%d%H")
        self.w, self.masks = cell_weights(), region_masks()
        self.rng = np.random.default_rng(int(init))
        nr, nt = len(REGIONS), len(THRESHOLDS)
        self.reg = np.zeros((nr, DAYS, len(REG_STATS)))
        self.rank = np.zeros((nr, DAYS, RANK_BINS))
        self.rel = np.zeros((nr, DAYS, nt, PBINS, 3))  # cases, summed probability, events
        self.bs = np.zeros((nr, DAYS, nt))
        self.cell = np.zeros((len(LEAD_GROUPS), *MAP_SHAPE, len(CELL_STATS)), np.float32)
        self.members = 0

    def wants(self, end_h: int) -> np.ndarray | None:
        """IMERG's day for the 24 h ending at lead ``end_h`` of the run, when that is a 00Z to 00Z day it has."""
        if end_h % 24 or not 24 <= end_h <= 24 * DAYS:
            return None
        return self.truth.day(self.t0 + pd.Timedelta(hours=end_h - 24))

    def add(self, end_h: int, fc) -> None:
        """Score the day ending at lead ``end_h`` from the precipitation fields of ``fc`` (mverify Forecast on the
        common grid, every member)."""
        from mverify.precip.accum import by_run

        if (truth := self.wants(end_h)) is None:
            return
        a, b = pd.Timedelta(hours=end_h - 24), pd.Timedelta(hours=end_h)
        totals, grid = [], None
        for (_init, member, _key), acc in sorted(by_run([f for f in fc.fields if f.var == "tp"]).items(), key=str):
            if member is not None and (total := acc.total(a, b)) is not None:
                totals.append(total)
                grid = acc.grid
        if len(totals) < 2:
            return
        rows = np.rint((LAT - grid.lat[0]) / (grid.lat[1] - grid.lat[0])).astype(int)
        lon = ((np.asarray(grid.lon, float) + 180) % 360) - 180
        order = np.argsort(lon)
        cols = order[np.clip(np.searchsorted(lon[order], LON - 1e-6), 0, lon.size - 1)]
        if not (np.allclose(grid.lat[rows], LAT) and np.allclose(lon[cols], LON)):
            raise ValueError(f"{self.model}: the forecast is not on the common grid")
        x = np.stack([t[np.ix_(rows, cols)] for t in totals]).astype(np.float32)
        self.members = max(self.members, len(totals))
        self._sum(end_h // 24 - 1, score_day(x, truth, self.rng), truth)

    def _sum(self, d: int, s: dict[str, np.ndarray], truth: np.ndarray) -> None:
        err = s["mean"] - truth
        fields = {"crps": s["crps"], "se": err, "sse": err * err, "svar": s["var"], "sm": s["mean"], "so": truth}
        pbin = np.rint(np.nan_to_num(s["p"]) * (PBINS - 1)).astype(int)
        for r, mask in enumerate(self.masks):
            k = mask & s["ok"]
            if not k.any():
                continue
            w = self.w[k]
            for j, name in enumerate(REG_STATS):
                self.reg[r, d, j] += (w * fields[name][k]).sum() if name != "n" else w.sum()
            self.rank[r, d] += np.bincount(s["rank"][k], weights=w, minlength=RANK_BINS)
            for t, thr in enumerate(THRESHOLDS):
                p, o = s["p"][t][k], (truth[k] >= thr).astype(float)
                for j, v in enumerate((w, w * p, w * o)):
                    self.rel[r, d, t, :, j] += np.bincount(pbin[t][k], weights=v, minlength=PBINS)
                self.bs[r, d, t] += (w * (p - o) ** 2).sum()
        g = next(i for i, (_n, a, b) in enumerate(LEAD_GROUPS) if a <= d < b)
        jj, ii = np.nonzero(s["ok"])
        for j, name in enumerate(CELL_STATS):
            v = np.ones(jj.size) if name == "n" else {"sm": s["mean"], "so": truth, "crps": s["crps"]}[name][jj, ii]
            np.add.at(self.cell[g, :, :, j], (MAP_ROW[jj], MAP_COL[ii]), v)

    def write(self, out: Path) -> Path | None:
        if not self.reg[..., 0].any():
            return None
        out.mkdir(parents=True, exist_ok=True)
        path = out / grain_name(self.model, self.init)
        np.savez_compressed(
            path,
            reg=self.reg,
            rank=self.rank,
            rel=self.rel,
            bs=self.bs,
            cell=self.cell,
            members=self.members,
            regions=list(REGIONS),
            thresholds=THRESHOLDS,
        )
        return path


# --------------------------------------------------------------------------- windows
def _mean(d: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The mean over the runs (axis 0) of ``d``, every other axis its own series, with its standard error and the
    degrees of freedom of its Student's t, as mverify.significance.paired_test: the runs left by the lag-1
    autocorrelation. NaN with fewer than three runs or no variance."""
    n = np.isfinite(d).sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.where(n > 0, np.nansum(d, axis=0) / n, np.nan)
        a = np.where(np.isfinite(d), d - mean, 0.0)
        den = (a * a).sum(axis=0)
        r = np.clip(np.where(den > 0, (a[1:] * a[:-1]).sum(axis=0) / den, 0.0), 0.0, 0.9)
        n_eff = np.where(n >= 4, n * (1 - r) / (1 + r), n)
        se = np.sqrt(den / (n - 1) / n_eff)
    ok = (n >= 3) & (den > 0)
    return mean, np.where(ok, se, np.nan), np.maximum(n_eff - 1, 1.0)


def _tests(d: np.ndarray) -> np.ndarray:
    """Two-sided p values that the mean over the runs of ``d`` is zero (``_mean``)."""
    from scipy import stats

    mean, se, df = _mean(d)
    with np.errstate(invalid="ignore", divide="ignore"):
        return 2 * stats.t.sf(np.abs(mean / se), df=df)


def _ratio(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The ratio of the runs' summed ``a`` to their summed ``b`` (axis 0; a run without the case has b = 0) with its
    95 % interval, from the runs' residuals a - ratio b, and the p value that the two sums are equal."""
    from scipy import stats

    on = b > 0
    with np.errstate(invalid="ignore", divide="ignore"):
        ratio = np.where(on, a, 0.0).sum(axis=0) / np.where(on, b, 0.0).sum(axis=0)
        _m, se, df = _mean(np.where(on, a - ratio * b, np.nan))
        half = stats.t.ppf(0.975, df) * se / (np.where(on, b, 0.0).sum(axis=0) / on.sum(axis=0))
    return ratio, ratio - half, ratio + half, _tests(np.where(on, a - b, np.nan))


def _passes(p: np.ndarray) -> np.ndarray:
    from mverify.significance import fdr

    return fdr(p, FDR_Q)


def _map_sums(field: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """(day, lat, lon) of the cells in ``rows`` -> the 1 deg map cells' sums over the cells that have a value."""
    out = np.zeros((field.shape[0], *MAP_SHAPE), np.float32)
    dd, jj, ii = np.nonzero(np.isfinite(field))
    np.add.at(out, (dd, MAP_ROW[rows][jj], MAP_COL[ii]), field[dd, jj, ii])
    return out


def climate(days: list[pd.Timestamp], truth: Truth) -> dict:
    """The window's own climate cell by cell, from IMERG's ``days``, and what a forecast that always issues it scores
    on each day: per cell the CRPS of the days' distribution (the mean distance to the other days less half their
    mean distance from each other) and, per threshold, the squared error of the days' event frequency. Returned
    summed: ``crps`` (day, region) and ``brier`` (day, threshold, region), area-weighted as the runs' sums, and
    ``crps_map`` (day, map lat, map lon), with the days' mean rain on the map cells (``mean_map``). A band of latitudes at a time, which a year of days needs."""
    have = [d for d in days if truth.day(d) is not None]
    w, masks = cell_weights(), region_masks()
    crps_reg = np.zeros((len(have), len(REGIONS)))
    bs_reg = np.zeros((len(have), len(THRESHOLDS), len(REGIONS)))
    crps_map = np.zeros((len(have), *MAP_SHAPE), np.float32)
    rain, cells = np.zeros(MAP_SHAPE), np.zeros(MAP_SHAPE)
    for j0 in range(0, LAT.size, 40):
        rows = np.arange(j0, min(j0 + 40, LAT.size))
        o = np.stack([truth.day(d)[rows] for d in have]).astype(np.float64)  # (day, lat, lon)
        ok = np.isfinite(o)
        n = ok.sum(axis=0)
        order = np.argsort(np.where(ok, o, np.inf), axis=0)
        srt = np.take_along_axis(np.where(ok, o, 0.0), order, axis=0)
        rank = np.argsort(order, axis=0)  # each day's place among the cell's days
        total = srt.sum(axis=0)
        b = np.take_along_axis(np.cumsum(srt, axis=0) - srt, rank, axis=0)  # the sum of the days below each day
        with np.errstate(invalid="ignore", divide="ignore"):
            dist = (o * rank - b + (total - b - o) - o * (n - 1 - rank)) / n  # mean |o_j - o_d| over the cell's days
            crps = np.where(ok, dist - np.where(ok, dist, 0.0).sum(axis=0) / n / 2, np.nan)
            sub, ww = masks[:, rows], w[rows]
            crps_reg += _region_sums(crps, sub, ww)
            crps_map += _map_sums(crps, rows)
            rain += _map_sums(o, rows).sum(axis=0)
            cells += _map_sums(ok.astype(float), rows).sum(axis=0)
            for k, t in enumerate(THRESHOLDS):
                freq = (o >= t).sum(axis=0) / n
                bs_reg[:, k] += _region_sums(np.where(ok, (freq - (o >= t)) ** 2, np.nan), sub, ww)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean_map = (rain / cells).astype(np.float32)
    return {"days": have, "crps": crps_reg, "brier": bs_reg, "crps_map": crps_map, "mean_map": mean_map}


def _region_sums(field: np.ndarray, masks: np.ndarray, w: np.ndarray) -> np.ndarray:
    """(..., lat, lon) -> (..., region): the area-weighted sum over each region's cells that have a value."""
    v = np.where(np.isfinite(field), field, 0.0) * w
    return np.stack([v[..., m].sum(axis=-1) for m in masks], axis=-1)


def load_runs(derived: Path, inits: list[str], cells: bool = False) -> tuple[list[str], list[str], dict]:
    """The window's models (those with at least mverify_scores.WINDOW_SHARE of ``inits``), the runs all of them have
    and their sums stacked over those runs, a day of a run counted only where every model scored it; the map cells'
    sums only with ``cells``."""
    files = {m: {i: derived / grain_name(m, i) for i in inits} for m in ENSEMBLES}
    held = {m: [i for i, f in fs.items() if f.exists()] for m, fs in files.items()}
    seen = sorted({i for v in held.values() for i in v})
    models = [m for m in ENSEMBLES if seen and len(held[m]) >= D.WINDOW_SHARE * len(seen)]
    used = [i for i in seen if all(i in held[m] for m in models)]
    data: dict[str, dict[str, np.ndarray]] = {}
    for m in models:
        runs = [np.load(files[m][i]) for i in used]
        data[m] = {k: np.stack([r[k] for r in runs]) for k in (("cell",) if cells else ("reg", "rank", "rel", "bs"))}
    if models and used and cells:
        common = np.all([data[m]["cell"][..., 0] > 0 for m in models], axis=0)
        for m in models:
            data[m]["cell"] *= common[..., None]
    elif models and used:
        common = np.all([data[m]["reg"][..., 0] > 0 for m in models], axis=0)  # (run, region, day)
        for m in models:
            for k, v in data[m].items():
                data[m][k] = np.where(common.reshape(common.shape + (1,) * (v.ndim - 3)), v, 0.0)
    return models, used, data


def _roc(rel: np.ndarray) -> np.ndarray:
    """The area under the ROC curve from (..., probability bin, [cases, p, events]) sums; NaN without both events
    and non-events."""
    n, o = rel[..., 0], rel[..., 2]
    hits, false = np.cumsum(o[..., ::-1], axis=-1), np.cumsum((n - o)[..., ::-1], axis=-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        h = hits / hits[..., -1:]
        f = false / false[..., -1:]
    h, f = (np.concatenate([np.zeros_like(v[..., :1]), v], axis=-1) for v in (h, f))
    return ((f[..., 1:] - f[..., :-1]) * (h[..., 1:] + h[..., :-1]) / 2).sum(axis=-1)


def _warned(rel: np.ndarray) -> np.ndarray:
    """(..., 2): of the events, the share forecast with at least REAL_CHANCE, and of those forecasts the share
    without the event (the false-alarm ratio)."""
    at = rel[..., round(REAL_CHANCE * (PBINS - 1)) :, :].sum(axis=-2)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.stack([at[..., 2] / rel[..., 2].sum(axis=-1), 1 - at[..., 2] / at[..., 0]], axis=-1)


def _events(rel: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """(3, ..., 3): the area under the ROC curve, the events warned of and the false-alarm ratio (``_roc``,
    ``_warned``) of the summed runs, with the 2.5th and 97.5th percentiles when the runs (axis 0) are drawn again
    in blocks of 15, a forecast's length, so that runs verifying on the same days stay together."""

    def stat(total):
        return np.concatenate([_roc(total)[..., None], _warned(total)], axis=-1)

    runs = rel.shape[0]
    block = min(15, runs)
    upto = np.concatenate([np.zeros_like(rel[:1]), np.cumsum(rel, axis=0)])  # the sums of the runs before each
    starts = rng.integers(0, runs - block + 1, size=(BOOT, -(-runs // block)))
    draws = np.stack([stat((upto[k + block] - upto[k]).sum(axis=0)) for k in starts])
    with np.errstate(invalid="ignore"):
        return np.stack([stat(rel.sum(axis=0)), *np.nanpercentile(draws, [2.5, 97.5], axis=0)])


def _round(a: np.ndarray, k: int = 4) -> list:
    return [None if not np.isfinite(v) else round(float(v), k) for v in np.asarray(a, float).ravel()]


def _line(v, lo=None, hi=None, p=None, k: int = 4) -> dict:
    """A score along the days as the page's charts read it: the values, their interval and the test's p values."""
    out = {"v": _round(v, k)}
    if lo is not None:
        out |= {"lo": _round(lo, k), "hi": _round(hi, k)}
    if p is not None:
        out["p"] = _round(p, 5)
    return out


def card(models: list[str], used: list[str], data: dict, clim: dict) -> dict:
    """A window's scores by region and day from the runs' sums and the window's climate: per model and region the
    CRPS, its skill against the climate and its difference from the reference ensemble's, the mean's rain over
    IMERG's, the spread over the error of the mean, and per threshold the Brier skill, the area under the ROC curve,
    the events warned of and the false-alarm ratio; per lead group the rank histogram and the reliability."""
    t0 = pd.to_datetime(used, format="%Y%m%d%H")
    day_of = {d: k for k, d in enumerate(clim["days"])}
    # the climate's score on the day each run's lead verifies: (run, region, day) and (run, region, day, threshold)
    pick = np.array([[day_of.get(t + pd.Timedelta(days=d), -1) for d in range(DAYS)] for t in t0])
    gone = pick < 0
    rc = np.where(gone[..., None], 0.0, clim["crps"][pick]).transpose(0, 2, 1)
    rb = np.where(gone[..., None, None], 0.0, clim["brier"][pick]).transpose(0, 3, 1, 2)
    regions = list(REGIONS)
    reference = "IFS-ENS" if "IFS-ENS" in models else models[0]
    out: dict = {
        "models": models,
        "reference": reference,
        "regions": [{"key": k, "label": v[0]} for k, v in REGIONS.items()],
        "days": list(range(1, DAYS + 1)),
        "thresholds": [f"{t:g}" for t in THRESHOLDS],
        "lead_groups": [g for g, _, _ in LEAD_GROUPS],
        "warning": REAL_CHANCE,
        "window": {"runs": len(used), "first": used[0], "last": used[-1]},
        "scores": {},
    }
    rng = np.random.default_rng(int(used[-1]))
    for m in models:
        d = data[m]
        reg, n = d["reg"], d["reg"][..., 0]  # (run, region, day[, stat])
        on = n > 0
        tot = reg.sum(axis=0)
        crps = _ratio(reg[..., 1], n)
        skill = _ratio(reg[..., 1], np.where(on, rc, 0.0))
        wet = _ratio(reg[..., 5], reg[..., 6])
        pct = _ratio(reg[..., 1], data[reference]["reg"][..., 1])
        brier = _ratio(d["bs"], np.where(on[..., None], rb, 0.0))  # (region, day, threshold)
        ev = _events(d["rel"], rng)  # (3, region, day, threshold, 3)
        rel = d["rel"].sum(axis=0)
        with np.errstate(invalid="ignore", divide="ignore"):
            ssr = np.sqrt(tot[..., 4] * D.FINITE[m] / tot[..., 3])
            base = rel[..., 2].sum(axis=-1) / rel[..., 0].sum(axis=-1)
        groups = {}
        for name, a, b in LEAD_GROUPS:
            rk = d["rank"][:, :, a:b].sum(axis=(0, 2))
            rg = d["rel"][:, :, a:b].sum(axis=(0, 2))  # (region, threshold, bin, 3)
            with np.errstate(invalid="ignore", divide="ignore"):
                few = rg[..., 0] < MIN_BIN
                groups[name] = {
                    r: {
                        "rank": _round(rk[i] / rk[i].sum()),
                        "reliability": {
                            f"{t:g}": {
                                "n": _round(rg[i, k, :, 0] / rg[i, k, :, 0].sum(), 5),
                                "p": _round(np.where(few[i, k], np.nan, rg[i, k, :, 1] / rg[i, k, :, 0])),
                                "o": _round(np.where(few[i, k], np.nan, rg[i, k, :, 2] / rg[i, k, :, 0])),
                            }
                            for k, t in enumerate(THRESHOLDS)
                        },
                    }
                    for i, r in enumerate(regions)
                }
        out["scores"][m] = {
            r: {
                "crps": _line(crps[0][i], crps[1][i], crps[2][i]),
                "crpss": _line(1 - skill[0][i], 1 - skill[2][i], 1 - skill[1][i], skill[3][i]),
                "ratio": _line(wet[0][i], wet[1][i], wet[2][i], wet[3][i], 3),
                "ssr": _line(ssr[i], k=3),
                **(
                    {}
                    if m == reference
                    else {
                        "pct": _line(100 * (pct[0][i] - 1), 100 * (pct[1][i] - 1), 100 * (pct[2][i] - 1), pct[3][i], 2)
                    }
                ),
                "events": {
                    f"{t:g}": {
                        "bss": _line(
                            1 - brier[0][i, :, k], 1 - brier[2][i, :, k], 1 - brier[1][i, :, k], brier[3][i, :, k]
                        ),
                        "roc": _line(ev[0, i, :, k, 0], ev[1, i, :, k, 0], ev[2, i, :, k, 0]),
                        "hit": _line(ev[0, i, :, k, 1], ev[1, i, :, k, 1], ev[2, i, :, k, 1], k=3),
                        "far": _line(ev[0, i, :, k, 2], ev[1, i, :, k, 2], ev[2, i, :, k, 2], k=3),
                        "base": _round(base[i, :, k], 5),
                    }
                    for k, t in enumerate(THRESHOLDS)
                },
                "groups": {name: g[r] for name, g in groups.items()},
            }
            for i, r in enumerate(regions)
        }
    return out


def maps(models: list[str], used: list[str], data: dict, clim: dict) -> dict[str, np.ndarray]:
    """The maps' arrays per model and lead group on the 1 deg cells: the ensemble mean's rain as a ratio of IMERG's
    (ratio_<m>) and the CRPS skill against the cell's climate (skill_<m>), NaN where a cell has too few days, each
    with the cells that pass the test over the runs (the mean's error, the CRPS against the climate's) at the
    false-discovery rate (<name>_sig); and IMERG's mean over the window's days (obs, mm a day)."""
    t0 = pd.to_datetime(used, format="%Y%m%d%H")
    day_of = {d: k for k, d in enumerate(clim["days"])}
    ref_day = clim["crps_map"]  # (day, map lat, map lon)
    out: dict[str, np.ndarray] = {
        "lat_edges": np.r_[LAT[0], LAT[np.flatnonzero(np.diff(MAP_ROW)) + 1], LAT[-1] + D.GRID] - D.GRID / 2,
        "lon_edges": np.r_[LON[0], LON[np.flatnonzero(np.diff(MAP_COL)) + 1], LON[-1] + D.GRID] - D.GRID / 2,
        "obs": clim["mean_map"],
        "models": np.array(models),
        "groups": np.array([g for g, _, _ in LEAD_GROUPS]),
        "window": np.array([used[0], used[-1], str(len(used))]),
    }
    for m in models:
        cell = data[m]["cell"].astype(np.float64)  # (run, group, lat, lon, stat)
        fields: dict[str, list[np.ndarray]] = {"ratio": [], "ratio_sig": [], "skill": [], "skill_sig": []}
        for g, (_name, a, b) in enumerate(LEAD_GROUPS):
            c = cell[:, g]
            n = c[..., 0]
            ref = np.zeros(n.shape)
            for k, t in enumerate(t0):
                for d in range(a, b):
                    if (j := day_of.get(t + pd.Timedelta(days=d))) is not None:
                        ref[k] += ref_day[j]
            ref = np.where(n > 0, ref, 0.0)
            enough = n.sum(axis=0) >= MAP_MIN_DAYS
            with np.errstate(invalid="ignore", divide="ignore"):
                tests = {
                    "ratio": ((c[..., 1] - c[..., 2]) / n, c[..., 1].sum(axis=0) / c[..., 2].sum(axis=0)),
                    "skill": ((c[..., 3] - ref) / n, 1 - c[..., 3].sum(axis=0) / ref.sum(axis=0)),
                }
            for name, (per_run, total) in tests.items():
                value = np.where(enough & np.isfinite(total), total, np.nan)
                fields[name].append(value)
                fields[f"{name}_sig"].append(
                    _passes(np.where(np.isfinite(value), _tests(np.where(n > 0, per_run, np.nan)), np.nan))
                )
        for name, v in fields.items():
            out[f"{name}_{ENSEMBLES[m]}"] = np.stack(v).astype(bool if name.endswith("_sig") else np.float32)
    return out


def windows(a) -> None:
    """ens_rain_<runs>.json in --out for the newest 30, 90, 180 and 365 runs and the whole database, each once it
    holds that many runs' sums, and the maps' arrays of the newest year (ens_rain_maps.npz)."""
    from mverify import report

    truth = Truth(a.derived)
    a.out.mkdir(parents=True, exist_ok=True)
    inits = sorted({f.stem.split("_")[1] for f in a.derived.glob("ens-grain-*_*.npz")})
    for runs in (*WINDOWS, "maps"):
        if len(inits) < (MAP_MIN_RUNS if runs == "maps" else runs or D.ALL_MIN):
            continue
        models, used, data = load_runs(a.derived, inits[-(MAP_RUNS if runs == "maps" else runs or 0) :], runs == "maps")
        if not (models and used):
            continue
        t0 = pd.to_datetime(used, format="%Y%m%d%H")
        clim = climate(list(pd.date_range(t0[0], t0[-1] + pd.Timedelta(days=DAYS - 1), freq="1D")), truth)
        if runs == "maps":
            np.savez_compressed(a.out / "ens_rain_maps.npz", **maps(models, used, data, clim))
        else:
            report.write_json(card(models, used, data, clim), a.out / f"ens_rain_{runs or 'all'}.json")
        print(f"global rain {runs or 'all'}: {len(used)} runs {used[0]} to {used[-1]}, {', '.join(models)}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    o = sub.add_parser("obs", help="IMERG's days of a range, on the common grid")
    o.add_argument("--start", required=True, help="first day, YYYY-MM-DD")
    o.add_argument("--end", required=True, help="last day, YYYY-MM-DD")
    o.add_argument("--out", type=Path, required=True, help="where the days' files are written")
    o.add_argument("--have", type=Path, help="names of the files the database holds, one per line")
    w = sub.add_parser("windows", help="the scores of windows of runs, from the runs' sums and IMERG's days")
    w.add_argument("--derived", type=Path, required=True, help="the ens-grain and imerg files")
    w.add_argument("--out", type=Path, required=True, help="where the scores and the maps' arrays are written")
    a = ap.parse_args()
    {"obs": obs, "windows": windows}[a.cmd](a)


if __name__ == "__main__":
    main()
