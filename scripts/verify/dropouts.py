#!/usr/bin/env python3
"""Forecast dropouts for verification.html: the worst day 5 forecasts of the ensemble means, the weather around them,
where their errors began and whether the ensembles' own spread warned of them.

Runs      every 00Z run of the IFS-ENS and GEFS in the verification database (releases verify-z500-YYYY-MM, from March
          2024): the ensemble mean's 500 hPa height at days 1, 2, 3 and 5, the members' variance at day 5, and ERA5.
Score     the RMSE of day 5 over a region, its logarithm less its own seasonal cycle (two harmonics), in standard
          deviations. The regions' cases are ranked on the mean of the two models' scores.
Dropout   a run in the worst 5 %; for the maps and the list, the worst of any runs less than 5 days apart alone.
Maps      the mean over the dropouts less the mean of as many runs drawn at random within 20 days of the same dates in
          any year (DRAWS times): height three times over, two days before the start, at the start and at day 5, and the
          two models' error at days 2, 3 and 5 as a ratio of the usual. A cell is dotted where a normal test on the
          draws passes Benjamini-Hochberg at 10 % over the map.
Cases     the CASES worst of each region, one figure each: the weather and both models' day 5 error.
Chance    each model's share of dropouts in each fifth of its day 5 spread over the region (seasonal cycle removed the
          same way), with 95 % intervals from a bootstrap of 10-day blocks.

    python scripts/verify/dropouts.py --out assets/verification
"""

from __future__ import annotations

import argparse
import io
import json
import sys
import urllib.error
import urllib.request
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse, stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
from latlon import G15, G25N, slot366

RELEASES = "https://github.com/scorvec/scorvec.github.io/releases/download"
FIRST = "2024-03-01"
MODELS = {"IFS-ENS": "ifs", "GEFS": "gefs"}
DAYS = (1, 2, 3, 5)
LEAD = 5
ROWS = slice(0, 54)  # 90N to 10.5N
LAT, LON = G15.lat[ROWS], G15.lon
REGIONS = {  # south, north, west, east
    "nh": ("the Northern Hemisphere", (20, 80, 0, 360)),
    "na": ("North America", (25, 70, 220, 300)),
    "eu": ("Europe", (35, 72, -12, 42)),
}
WORST, APART, SEASON, DRAWS, FDR_Q = 0.05, 5, 20, 4000, 0.10
CASES = 6  # of a region, drawn one by one
SHOWN = 0.02  # share of a map's cells dotted before its row of maps is drawn
FLOW = (-2, 0, LEAD)
WIDE = 1.55  # the type scale of the figures with three panels a row: their text as large on the page as a case's


def read(name: str, month: str) -> dict | None:
    """A file of the database, None where it has none."""
    for _ in range(4):
        try:
            with urllib.request.urlopen(f"{RELEASES}/verify-z500-{month}/{name}", timeout=120) as r:
                return dict(np.load(io.BytesIO(r.read())))
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            error = e
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            error = e
    raise RuntimeError(f"{name}: {error}") from error


def analysis(day: pd.Timestamp) -> np.ndarray | None:
    f = read(f"era5-z500_{day:%Y%m%d}00.npz", f"{day:%Y-%m}")
    return None if f is None else f["z"][ROWS].astype(np.float32)


def run(job: tuple[str, pd.Timestamp]) -> tuple[np.ndarray, np.ndarray] | None:
    """The mean's height at DAYS and the members' day 5 variance of one run."""
    code, day = job
    mean, mem = (read(f"ens-{k}-{code}_{day:%Y%m%d}00.npz", f"{day:%Y-%m}") for k in ("z500", "z500m"))
    if mean is None or mem is None:
        return None
    at = [list(mean["lead_h"]).index(24 * d) for d in DAYS]
    leads = list(mem["lead_h"])
    z = mem["z"] if mem["z"].shape[0] == len(leads) else mem["z"].swapaxes(0, 1)
    return mean["z"][at][:, ROWS].astype(np.float32), z[leads.index(24 * LEAD)].astype(np.float32).var(0, ddof=1)


def collect() -> tuple:
    """Days of the runs, ERA5's anomalies (from FIRST to day 5 of the last), and each model's error and variance."""
    today = pd.Timestamp.now("UTC").tz_localize(None).normalize()
    days = pd.date_range(FIRST, today)
    with ProcessPoolExecutor(8) as pool:
        era = list(pool.map(analysis, days, chunksize=8))
        last = max(k for k, v in enumerate(era) if v is not None)
        days = days[: last + 1]
        runs = days[: last + 1 - LEAD]
        got = list(pool.map(run, [(c, d) for c in MODELS.values() for d in runs], chunksize=8))
    blank = np.full((LAT.size, LON.size), np.nan, np.float32)
    truth = np.stack([blank if v is None else v for v in era[: last + 1]])
    n = runs.size
    err = np.full((len(MODELS), len(DAYS), n, LAT.size, LON.size), np.nan, np.float32)
    var = np.full((len(MODELS), n, *G25N.shape), np.nan, np.float32)
    for k, v in enumerate(got):
        if v is not None:
            m, i = divmod(k, n)
            err[m, :, i] = v[0] - np.stack([truth[i + d] for d in DAYS])
            var[m, i] = v[1]
    with np.load(normal_file()) as c:
        normal = c["z"][:, list(c["hours"]).index(0), ROWS]
    normal = normal[slot366(days)]
    return runs, truth - normal, normal, err, var


def normal_file() -> io.BytesIO:
    with urllib.request.urlopen(f"{RELEASES}/verify-cycles-v1/clim_z500_4h.npz", timeout=300) as r:
        return io.BytesIO(r.read())


def weights(lat: np.ndarray, lon: np.ndarray, box: tuple) -> np.ndarray:
    s, n, w, e = box
    inside = ((lat >= s) & (lat <= n))[:, None] & (((lon - w) % 360) <= e - w)
    x = inside * np.cos(np.radians(lat))[:, None]
    return x / x.sum()


def deseasoned(x: np.ndarray, runs: pd.DatetimeIndex) -> np.ndarray:
    """``x`` less its seasonal cycle, in standard deviations."""
    t = 2 * np.pi * runs.dayofyear.to_numpy() / 365.25
    basis = np.column_stack([np.ones(t.size), np.cos(t), np.sin(t), np.cos(2 * t), np.sin(2 * t)])
    ok = np.isfinite(x)
    rest = x - basis @ np.linalg.lstsq(basis[ok], x[ok], rcond=None)[0]
    return rest / np.nanstd(rest)


def cases(score: np.ndarray) -> np.ndarray:
    """The dropouts, worst first: of runs less than APART days apart, the worst alone."""
    order = np.argsort(-np.nan_to_num(score, nan=-np.inf))
    kept: list[int] = []
    for k in order[: int((score >= np.nanquantile(score, 1 - WORST)).sum())]:
        if all(abs(k - j) >= APART for j in kept):
            kept.append(int(k))
    return np.array(kept)


def random_runs(at: np.ndarray, ok: np.ndarray, doy: np.ndarray, rng) -> sparse.csr_matrix:
    """DRAWS sets of runs of the same time of year as ``at``, each a row of averaging weights over the runs."""
    cols = np.empty((DRAWS, at.size), int)
    for j, k in enumerate(at):
        near = np.abs((doy[ok] - doy[k] + 183) % 366 - 183) <= SEASON
        cols[:, j] = rng.choice(ok[near & (np.abs(ok - k) > APART)], DRAWS)
    rows = np.repeat(np.arange(DRAWS), at.size)
    return sparse.csr_matrix((np.full(cols.size, 1 / at.size), (rows, cols.ravel())), (DRAWS, doy.size))


def passes(p: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg at FDR_Q over a map."""
    o = np.sort(p.ravel())
    good = np.nonzero(o <= FDR_Q * np.arange(1, o.size + 1) / o.size)[0]
    return p <= (o[good[-1]] if good.size else -1)


def composite(x: np.ndarray, at: np.ndarray, draws: sparse.csr_matrix) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The mean of ``x`` (runs, lat, lon) over ``at``, the random runs' mean, and where the two differ."""
    flat = np.nan_to_num(x.reshape(len(x), -1)).astype(np.float64)
    mean, sets = flat[at].mean(0), draws @ flat
    usual, sd = sets.mean(0), sets.std(0)
    p = 2 * stats.norm.sf(np.abs(mean - usual) / np.maximum(sd, 1e-9))
    return tuple(v.reshape(x.shape[1:]) for v in (mean, usual, passes(p)))


def chance(bad: np.ndarray, spread: np.ndarray, rng) -> dict:
    """The share of dropouts in each fifth of the spread, % with its interval."""
    ok = np.isfinite(bad) & np.isfinite(spread)
    fifth = np.full(bad.size, -1)
    fifth[ok] = np.digitize(spread[ok], np.quantile(spread[ok], [0.2, 0.4, 0.6, 0.8]))
    hit = np.stack([(fifth == k) & (bad == 1) for k in range(5)]).astype(float)
    n = np.stack([fifth == k for k in range(5)]).astype(float)
    edges = np.arange(0, bad.size, 10)
    h, m = np.add.reduceat(hit, edges, axis=1), np.add.reduceat(n, edges, axis=1)
    pick = rng.integers(0, edges.size, (DRAWS, edges.size))
    boot = 100 * h[:, pick].sum(2) / m[:, pick].sum(2)
    return {
        "share": (100 * hit.sum(1) / n.sum(1)).round(1).tolist(),
        "lo": np.quantile(boot, 0.025, axis=1).round(1).tolist(),
        "hi": np.quantile(boot, 0.975, axis=1).round(1).tolist(),
    }


def maps_figure(rows: list, n: int, where: str, path: Path) -> None:
    import cartopy.crs as ccrs
    import house
    import matplotlib.pyplot as plt

    house.apply(WIDE)
    high = 4.95 * len(rows) + 0.75
    fig = plt.figure(figsize=(15.5, high))
    grid = fig.add_gridspec(len(rows), 4, width_ratios=[1, 1, 1, 0.035], wspace=0.05, hspace=0.12,
                            left=0.01, right=0.93, bottom=0.01, top=1 - 1.15 / high)  # fmt: skip
    for r, (label, ticks, panels) in enumerate(rows):
        for c, (title, field, sig) in enumerate(panels):
            ax = fig.add_subplot(grid[r, c], projection=ccrs.NorthPolarStereo(central_longitude=-40))
            ax.set_extent([-180, 180, 20, 90], ccrs.PlateCarree())
            lim = (ticks[0], ticks[-1])
            im = ax.contourf(np.append(LON, 360), LAT, np.c_[field, field[:, :1]], np.linspace(*lim, 21), cmap="RdBu_r",
                             extend="both", transform=ccrs.PlateCarree())  # fmt: skip
            house.coasts(ax)
            house.dots(ax, LAT, LON, sig)
            ax.set_title(title)
        bar = fig.colorbar(im, cax=fig.add_subplot(grid[r, 3]), ticks=ticks)
        bar.set_label(label)
    fig.suptitle(f"Day 5 dropouts over {where}: the mean of {n} cases", y=1 - 0.15 / high, fontweight="semibold")
    fig.savefig(path, dpi=150, format="webp", pil_kwargs={"quality": 92, "method": 4}, bbox_inches="tight")
    plt.close(fig)


def case_figure(init: pd.Timestamp, height: np.ndarray, err: np.ndarray, normal: np.ndarray, path: Path) -> None:
    """One dropout: the height at the start and at day 5 (``height``, anomalies; contours, the height itself) over each
    model's error at day 5 (``err``)."""
    import cartopy.crs as ccrs
    import house
    import matplotlib.pyplot as plt

    house.apply()
    fig = plt.figure(figsize=(12.4, 11.8))
    grid = fig.add_gridspec(2, 3, width_ratios=[1, 1, 0.035], wspace=0.05, hspace=0.12, left=0.01, right=0.92,
                            bottom=0.01, top=0.96)  # fmt: skip
    end = init + pd.Timedelta(days=LEAD)
    names = (
        f"Start, {init:%-d %b %Y} 00Z",
        f"Day {LEAD}, {end:%-d %b %Y} 00Z",
        *(f"{m} error, day {LEAD}" for m in MODELS),
    )
    bars = (("height against the normal (m)", 300), ("forecast less what happened (m)", 200))
    for k, field in enumerate((*height, *err)):
        ax = fig.add_subplot(grid[k // 2, k % 2], projection=ccrs.NorthPolarStereo(central_longitude=-40))
        ax.set_extent([-180, 180, 20, 90], ccrs.PlateCarree())
        label, lim = bars[k // 2]
        lon, v = np.append(LON, 360), np.c_[field, field[:, :1]]
        kw = dict(transform=ccrs.PlateCarree())
        im = ax.contourf(lon, LAT, v, np.linspace(-lim, lim, 21), cmap="RdBu_r", extend="both", **kw)
        truth = height[k] + normal[k] if k < 2 else height[1] + normal[1]
        ax.contour(
            lon, LAT, np.c_[truth, truth[:, :1]], np.arange(4800, 6000, 120), colors=house.INK, linewidths=0.8, **kw
        )
        house.coasts(ax)
        ax.set_title(names[k])
        if k % 2:
            bar = fig.colorbar(im, cax=fig.add_subplot(grid[k // 2, 2]), ticks=np.linspace(-lim, lim, 5))
            bar.set_label(label)
    fig.savefig(path, dpi=130, format="webp", pil_kwargs={"quality": 92, "method": 4}, bbox_inches="tight")
    plt.close(fig)


def chance_figure(table: dict, path: Path) -> None:
    import house
    import matplotlib.pyplot as plt

    house.apply(WIDE)
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 6.2), sharey=True, layout="constrained")
    for ax, (key, by) in zip(axes, table.items(), strict=True):
        for k, (m, v) in enumerate(by.items()):
            x, y = np.arange(5) + 0.4 * (k - 0.5), np.array(v["share"])
            ax.bar(x, y, 0.38, color=house.MODEL[MODELS[m]], label=m)
            ax.errorbar(x, y, [y - v["lo"], v["hi"] - y], fmt="none", ecolor=house.INK, capsize=3, lw=1.2)
        ax.axhline(100 * WORST, color=house.MUTED, ls="--", lw=1.4, label="any run")
        ax.set_xticks(range(5), ["least", "", "middle", "", "most"])
        ax.set_title(REGIONS[key][0].removeprefix("the "))
        ax.set_xlabel("members' disagreement at day 5")
    axes[0].set_ylabel("runs that became a dropout (%)")
    axes[0].legend(loc="upper left")
    fig.savefig(path, dpi=150, format="webp", pil_kwargs={"quality": 92, "method": 4})
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    runs, height, normal, err, var = collect()
    n, doy, rng = runs.size, runs.dayofyear.to_numpy(), np.random.default_rng(20240301)
    out = {"first": f"{runs[0]:%Y-%m-%d}", "last": f"{runs[-1]:%Y-%m-%d}", "runs": int(n), "regions": {}}
    chances = {}
    for key, (where, box) in REGIONS.items():
        w, w25 = weights(LAT, LON, box), weights(G25N.lat, G25N.lon, box)
        rmse = np.sqrt((err[:, DAYS.index(LEAD)] ** 2 * w).sum((2, 3)))
        z = np.stack([deseasoned(np.log(v), runs) for v in rmse])
        spread = np.stack([deseasoned(np.log((v * w25).sum((1, 2))), runs) for v in var])
        both = z.mean(0)
        at, ok = cases(both), np.flatnonzero(np.isfinite(both))
        chances[key] = {
            m: chance(np.where(np.isfinite(z[k]), z[k] >= np.nanquantile(z[k], 1 - WORST), np.nan), spread[k], rng)
            for k, m in enumerate(MODELS)
        }
        first = at[at + FLOW[0] >= 0]
        flow, growth = [], []
        for d in FLOW:
            x = np.full((n, *height.shape[1:]), np.nan, np.float32)
            x[max(0, -d) :] = height[max(0, d) : n + d]
            mean, usual, sig = composite(x, first, random_runs(first, ok[ok >= -FLOW[0]], doy, rng))
            name = "At the start" if d == 0 else f"{-d} days before the start" if d < 0 else f"Day {d}, as it happened"
            flow.append((name, mean - usual, sig))
        for d in DAYS[1:]:
            sq = (err[:, DAYS.index(d)] ** 2).mean(0)
            mean, usual, sig = composite(sq, at, random_runs(at, ok, doy, rng))
            growth.append((f"Error at day {d}", 100 * (np.sqrt(mean / usual) - 1), sig))
        rows = [("error against the usual (%)", [-80, -40, 0, 40, 80], growth)]
        if pattern := max(s.mean() for _, _, s in flow) >= SHOWN:
            rows.insert(0, ("height against the usual (m)", [-150, -75, 0, 75, 150], flow))
        maps_figure(rows, at.size, where, a.out / f"dropouts_{key}.webp")
        for i in at[:CASES]:
            two = [i, i + LEAD]
            case_figure(runs[i], height[two], err[:, DAYS.index(LEAD), i], normal[two],
                        a.out / f"dropouts_case_{runs[i]:%Y%m%d}.webp")  # fmt: skip
        out["regions"][key] = {
            "name": where,
            "cases": int(at.size),
            "pattern": bool(pattern),
            "dotted": {t: round(float(s.mean()), 3) for t, _, s in flow + growth},
            "agree": round(float(np.corrcoef(z[:, ok])[0, 1]), 2),
            "usual": {m: round(float(np.nanmedian(rmse[k])), 1) for k, m in enumerate(MODELS)},
            "worst": [
                {
                    "init": f"{runs[i]:%Y-%m-%d}",
                    "rmse": {m: round(float(rmse[k, i]), 1) for k, m in enumerate(MODELS)},
                    "spread": {
                        m: round(100 * float(np.nanmean(spread[k] < spread[k, i]))) for k, m in enumerate(MODELS)
                    },
                }
                for i in at[:CASES]
            ],
        }
        print(key, json.dumps(out["regions"][key]), chances[key], flush=True)
    chance_figure(chances, a.out / "dropouts_chance.webp")
    out["chance"] = chances
    (a.out / "dropouts.json").write_text(json.dumps(out, separators=(",", ":"), allow_nan=False))


if __name__ == "__main__":
    main()
