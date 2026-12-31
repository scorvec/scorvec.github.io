#!/usr/bin/env python3
"""The single runs' error by height and lead on verification.html, from the fields database (upper_fields.py): 925
to 1 hPa against ERA5, or 925 to 10 hPa against the radiosondes (balloons.py), at days 1, 3, 5, 7 and 10.

The runs are those every model holds, on both of the database's decks, and whose five valid days the truth covers: the
newest WINDOW of them, MIN_RUNS at least. For each model, region, variable, level and day, from each run's
area-weighted mean over the region (radiosondes: the fields read where each balloon was, a balloon weighing its CELL's
area shared among the balloons in it, MIN_SONDES at least; every model on the same balloons):

  RMSE         the root of the runs' mean squared error. Wind: the vector error's
  mean error   forecast less the truth, tested over the runs (verify_figs.mean_test: a t test, the variance inflated for
               the lag-1 autocorrelation) and kept at Benjamini-Hochberg FDR_Q over a model's panel. Wind: the speed's

A level a model does not publish (upper_fields.HIGH_OF) has no value.

Written to OUT: profile_<variable>_<region>.webp (radiosondes: profile_raob_<variable>_<region>.webp), a model to a column,
RMSE above the mean error, and the manifest profile.json, one entry a truth.

    upper_profile.py --list --have have.txt     # the database files the figures are made from
    upper_profile.py --derived fields --out assets/verification/upper
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import balloons as R
import upper_fields as U
from upper_maps import DAYS, MIN_RUNS, WINDOW, inits_of, valid
from verify_figs import FDR_Q, mean_test

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
from latlon import G15

MODELS = tuple(U.MODELS)
STORED = (*U.LEVELS, *U.HIGH)  # as the two decks hold them
LEVELS = tuple(sorted(STORED, reverse=True))  # from the lowest up
ORDER = [STORED.index(p) for p in LEVELS]
REGIONS = {  # name: (south, north, what the figure calls it)
    "glb": (-90, 90, "the globe"),
    "nh": (20, 90, "20–90°N"),
    "tr": (-20, 20, "20°S–20°N"),
    "sh": (-90, -20, "20–90°S"),
}
CELL = 10  # degrees: the boxes that share their weight among the balloons in them
MIN_SONDES = 15  # balloons with a value, for a run's mean over a region at a level
TRUTHS = ("era5", "raob")
VARS = {"t": ("Temperature", "K"), "z": ("Height", "m"), "wind": ("Wind", "m/s")}


def truth_files(truth: str, day: pd.Timestamp) -> list[str]:
    return [R.day_file(day)] if truth == "raob" else [U.truth_file(day, deck) for deck in U.DECKS]


def runs_of(have: set[str], truth: str) -> list[str]:
    """The newest WINDOW runs that every model holds on both decks and the truth covers at every day."""
    per = [
        set(inits_of(have, m)) & {n[len(pre) : len(pre) + 10] for n in have if n.startswith(pre)}
        for m in MODELS
        for pre in [f"ups-{U.MODELS[m]}_"]
    ]
    ok = [
        r
        for r in sorted(set.intersection(*per))
        if all(n in have for d in DAYS for n in truth_files(truth, valid(r, d)))
    ]
    return ok[-WINDOW:]


def needed(have: set[str]) -> list[str]:
    names = set()
    for truth in TRUTHS:
        for r in runs_of(have, truth):
            names |= {U.file_of(m, r, deck) for m in MODELS for deck in U.DECKS}
            names |= {n for d in DAYS for n in truth_files(truth, valid(r, d))}
    return sorted(names)


def column(folder: Path, names: tuple) -> dict:
    """Both decks' fields of one run or day joined along the levels: z, t, u, v as (..., level, lat, lon)."""
    low, high = (U.load(folder / n) for n in names)
    return {v: np.take(np.concatenate([low[v], high[v]], axis=-3), ORDER, axis=-3) for v in U.HIGH_VARS}


def means(x: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """(region, level) area-weighted means of (level, lat, lon), NaN for a level without values."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # a level a model lacks is all NaN
        zonal = np.nanmean(x, axis=-1)
    out = []
    for w in weights:
        ok = np.isfinite(zonal) & (w > 0)
        with np.errstate(invalid="ignore", divide="ignore"):
            out.append(np.where(ok, zonal, 0.0) @ w / (ok @ w))
    return np.array(out)


def sonde_day(path: Path) -> dict:
    """A day's balloons on LEVELS, (level, balloon): the values, where each was (row and column of the grid, with the
    fractions between) and its latitude, and each one's weight in each region, NaN and 0 where there is no value."""
    with np.load(path) as f:
        at = [LEVELS.index(p) for p in f["levels"]]
        x = {k: np.full((len(LEVELS), len(f["z"])), np.nan) for k in (*R.VARS, "lat", "lon")}
        for k, v in x.items():
            v[at] = f[k].T
    return x


def read_at(q: np.ndarray, lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    """A field (level, lat, lon) at the balloons (level, balloon), bilinear; NaN where there is no balloon."""
    here = np.isfinite(lat) & np.isfinite(lon)
    step = G15.lat[0] - G15.lat[1]
    j = (G15.lat[0] - np.where(here, lat, 0.0)) / step
    i = (np.where(here, lon, 0.0) - G15.lon[0]) % 360 / (360 / G15.shape[1])
    j0, i0 = np.clip(np.floor(j).astype(int), 0, G15.shape[0] - 2), np.floor(i).astype(int) % G15.shape[1]
    fj, fi, i1, k = j - j0, i - np.floor(i), (i0 + 1) % G15.shape[1], np.arange(len(q))[:, None]
    low = (1 - fi) * q[k, j0, i0] + fi * q[k, j0, i1]
    high = (1 - fi) * q[k, j0 + 1, i0] + fi * q[k, j0 + 1, i1]
    return np.where(here, (1 - fj) * low + fj * high, np.nan)


def sonde_means(e: np.ndarray, lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    """(region, level) means of the balloons' (level, balloon), each CELL weighing its area, NaN under MIN_SONDES."""
    out = np.full((len(REGIONS), len(e)), np.nan)
    rows, cols = 180 // CELL, 360 // CELL
    for p in range(len(e)):
        ok = np.isfinite(e[p])
        la, lo = lat[p][ok], lon[p][ok]
        row = np.clip((la + 90) // CELL, 0, rows - 1).astype(int)
        cell = row * cols + (lo % 360 // CELL).astype(int) % cols
        area = np.cos(np.deg2rad((row + 0.5) * CELL - 90))
        for g, (a, b, _) in enumerate(REGIONS.values()):
            on = (la >= a) & (la <= b)
            if on.sum() >= MIN_SONDES:
                w = area[on] / np.bincount(cell[on], minlength=rows * cols)[cell[on]]
                out[g, p] = e[p][ok][on] @ w / w.sum()
    return out


def scores(folder: Path, runs: list[str], truth: str) -> dict:
    """{model: {"me", "mse"}} of (run, variable, region, level, day)."""
    lat = G15.lat
    weights = np.array(
        [np.where((lat >= a) & (lat <= b), np.cos(np.deg2rad(lat)), 0.0) for a, b, _ in REGIONS.values()]
    )
    shape = (len(runs), len(VARS), len(REGIONS), len(LEVELS), len(DAYS))
    out = {m: {k: np.full(shape, np.nan) for k in ("me", "mse")} for m in MODELS}
    truths = {}
    for i, r in enumerate(runs):
        for d in DAYS:
            day = valid(r, d)
            if day not in truths:
                names = truth_files(truth, day)
                truths[day] = sonde_day(folder / names[0]) if truth == "raob" else column(folder, tuple(names))
        for m in MODELS:
            f = column(folder, tuple(U.file_of(m, r, deck) for deck in U.DECKS))
            for j, d in enumerate(DAYS):
                k, t = U.LEADS.index(24 * d), truths[valid(r, d)]
                x = {v: f[v][k] for v in U.HIGH_VARS}
                if truth == "raob":
                    x = {v: read_at(q, t["lat"], t["lon"]) for v, q in x.items()}
                du, dv = x["u"] - t["u"], x["v"] - t["v"]
                pairs = {
                    "t": (x["t"] - t["t"], None),
                    "z": (x["z"] - t["z"], None),
                    "wind": (np.hypot(x["u"], x["v"]) - np.hypot(t["u"], t["v"]), du**2 + dv**2),
                }
                for n, var in enumerate(VARS):
                    e, sq = pairs[var]
                    for key, val in (("me", e), ("mse", e**2 if sq is None else sq)):
                        got = sonde_means(val, t["lat"], t["lon"]) if truth == "raob" else means(val, weights)
                        out[m][key][i, n, :, :, j] = got
        truths = {day: t for day, t in truths.items() if day > valid(r, 0)}
        print(f"{r}: scored", flush=True)
    return out


def panel(s: dict) -> tuple:
    """(RMSE, mean error, significant) as (level, day) of one model's variable and region: (run, level, day) of each."""
    from mverify.significance import fdr

    held = np.isfinite(s["mse"]).any(axis=0)
    rmse = np.sqrt(np.nanmean(np.where(held, s["mse"], 0.0), axis=0))
    rmse[~held] = np.nan
    mean, p = mean_test(s["me"].reshape(len(s["me"]), -1).T, MIN_RUNS)
    sig = fdr(p, FDR_Q) & np.isfinite(mean)
    return rmse, mean.reshape(rmse.shape), sig.reshape(rmse.shape)


def figure(got: dict, var: str, region: str, runs: list[str], truth: str, out: Path) -> None:
    import house
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm, SymLogNorm
    from matplotlib.ticker import FuncFormatter, NullFormatter

    n, g = list(VARS).index(var), list(REGIONS).index(region)
    shown = [i for i, p in enumerate(LEVELS) if truth == "era5" or p in R.LEVELS]
    panels = {m: panel({k: x[:, n, g][:, shown] for k, x in got[m].items()}) for m in MODELS}
    name, unit = VARS[var]
    every = np.concatenate([p[0][np.isfinite(p[0])] for p in panels.values()])
    lo, hi = np.percentile(every, [1, 99.5])
    reach = np.percentile(np.abs(np.concatenate([p[1][np.isfinite(p[1])] for p in panels.values()])), 99)
    fig, axes = plt.subplots(2, len(MODELS), figsize=(13, 9.6), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.07, right=0.9, top=1 - (house.MAST + 0.35) / 9.6, bottom=0.085, wspace=0.07, hspace=0.1)
    x, y = np.arange(len(DAYS) + 1) - 0.5, np.arange(len(shown) + 1) - 0.5
    for c, m in enumerate(MODELS):
        rmse, mean, sig = panels[m]
        top = axes[0, c].pcolormesh(x, y, rmse, cmap="YlOrBr", norm=LogNorm(lo, hi))
        low = axes[1, c].pcolormesh(x, y, mean, cmap="RdBu_r", norm=SymLogNorm(reach / 10, vmin=-reach, vmax=reach))
        lev, day = np.nonzero(sig)
        axes[1, c].scatter(day, lev, s=7, color=house.INK, linewidths=0, zorder=3)
        axes[0, c].set_title(m, fontsize=12, fontweight="semibold", color=house.MODEL[U.MODELS[m]])
        axes[1, c].set_xlabel("Day of the forecast")
        for ax in axes[:, c]:
            ax.set_facecolor(house.RULE)
            ax.set(
                xticks=range(len(DAYS)),
                xticklabels=DAYS,
                yticks=range(len(shown)),
                yticklabels=[LEVELS[i] for i in shown],
            )
            ax.tick_params(length=0)
    for r, (mesh, label) in enumerate(((top, f"RMSE ({unit})"), (low, f"Mean error ({unit})"))):
        axes[r, 0].set_ylabel("Pressure (hPa)")
        box = axes[r, -1].get_position()
        bar = fig.colorbar(mesh, cax=fig.add_axes([0.915, box.y0, 0.013, box.height]), label=label)
        if r:
            step = float(f"{reach:.1g}")
            bar.set_ticks([t for t in (-step, -step / 10, 0, step / 10, step) if abs(t) <= reach])
        bar.ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}".replace("-", "\u2212")))
        bar.ax.yaxis.set_minor_formatter(NullFormatter())
    house.masthead(
        fig,
        f"GFS, IFS, AIFS, GDPS · {len(runs)} runs at 00 UTC to {pd.to_datetime(runs[-1], format='%Y%m%d%H'):%-d %b %Y}",
        f"{name} error by height and lead, {REGIONS[region][2]}",
        f"Against {'ERA5' if truth == 'era5' else 'radiosondes'}. Dots: a mean error that is significant. "
        "Grey: a level the model does not publish.",
    )
    source = "ERA5 (ECMWF, Copernicus Climate Change Service)" if truth == "era5" else "radiosondes (NOAA NCEI, IGRA2)"
    house.source(fig, f"Models: NOAA, ECMWF, ECCC. Truth: {source}.")
    fig.savefig(out / f"profile_{'raob_' if truth == 'raob' else ''}{var}_{region}.webp", dpi=120)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--list", action="store_true", help="print the database files the figures are made from")
    ap.add_argument("--have", type=Path, help="names of the files the database holds, one per line")
    ap.add_argument("--derived", type=Path, help="the folder holding those files")
    ap.add_argument("--out", type=Path, help="where the figures are written")
    a = ap.parse_args()
    if a.list:
        print("\n".join(needed(set(a.have.read_text().split()))))
        return
    import house

    house.apply()
    a.out.mkdir(parents=True, exist_ok=True)
    manifest = {"vars": list(VARS), "regions": list(REGIONS), "truths": {}}
    for truth in TRUTHS:
        runs = runs_of({p.name for p in a.derived.iterdir()}, truth)
        if len(runs) < MIN_RUNS:
            print(f"::warning::error by height against {truth}: {len(runs)} runs, {MIN_RUNS} needed; nothing drawn")
            continue
        got = scores(a.derived, runs, truth)
        for var in VARS:
            for region in REGIONS:
                figure(got, var, region, runs, truth, a.out)
        manifest["truths"][truth] = dict(runs=len(runs), first=runs[0], last=runs[-1])
    if not manifest["truths"]:
        return
    (a.out / "profile.json").write_text(json.dumps(manifest))
    print(json.dumps(manifest))


if __name__ == "__main__":
    main()
