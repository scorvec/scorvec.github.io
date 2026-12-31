#!/usr/bin/env python3
"""ERA5 against what radiosondes and airliners measured, for verification.html, from the verification database: ERA5's
00Z fields (upper_fields.py, 1.5 degrees), the balloons of 00Z (balloons.py) and the airliners' reports within half an
hour of it, averaged in boxes (aircraft.py).

ERA5 is read where each balloon or box was. A box of the airliners goes to the nearest level in the log of pressure. A
difference is ERA5 less the observation; one past GROSS (aircraft.py; heights: FAR_Z) is taken for a faulty sensor. The
days are the newest WINDOW that hold all three, MIN_DAYS at least, so both observers are judged on the same days.

  profiles   each day's mean over a region (upper_profile.sonde_means: a 10 degree box weighs its area, shared among
             what is in it), then the mean over the days with its 95 % interval (verify_figs.mean_test: a t test, the
             variance inflated for the lag-1 autocorrelation), and the root of the mean squared difference. "Same places"
             keeps the 10 degree boxes that hold both observers at that level on that day
  maps       each day's mean in boxes of BOX degrees, the days' mean where MAP_DAYS or more have a value, and dots where
             it passes the same test at Benjamini-Hochberg FDR_Q over the map

Written to OUT: profile_<variable>.webp (and _tall, for phones), map_<variable>_<level>.webp and era5obs.json.

    era5_obs.py --list --have have.txt
    era5_obs.py --derived fields --out assets/verification/era5obs
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import aircraft as A
import balloons as R
import upper_fields as U
import upper_profile as P
from verify_figs import FDR_Q, mean_test

WINDOW, MIN_DAYS = 90, 20
BOX, MAP_DAYS = 5, 10  # degrees; days
FAR_Z = {"low": 100.0, "high": 300.0}  # m from ERA5, up to 100 hPa and above
VARS = {"t": ("Temperature", "K"), "wind": ("Wind", "m/s"), "z": ("Height", "m")}
SEEN = {"raob": "Radiosondes", "acft": "Airliners"}
AIR_LEVELS = tuple(p for p in P.LEVELS if 200 <= p <= 925)  # the layers airliners fly through
MAP_LEVELS = {"t": (850, 500, 250, 50, 10), "wind": (850, 500, 250, 50, 10)}
STEPS = {"t": (0.2, 0.4, 0.7, 1, 1.5, 2), "wind": (0.5, 1, 1.5, 2, 3, 4)}  # the maps' colours, twice that where needed
PLACES = {"both": "Same places", **{k: v[2][0].upper() + v[2][1:] for k, v in P.REGIONS.items() if k != "glb"}}


def files_of(day: pd.Timestamp) -> list[str]:
    return [R.day_file(day), f"acobs_{day:%Y%m%d}00.npz", *(U.truth_file(day, deck) for deck in U.DECKS)]


def days_of(have: set[str]) -> list[pd.Timestamp]:
    """The newest WINDOW days that hold ERA5, the balloons and the airliners."""
    days = sorted(pd.Timestamp(n[9:17]) for n in have if n.startswith("raob-upa_"))
    return [d for d in days if have.issuperset(files_of(d))][-WINDOW:]


def differences(folder: Path, day: pd.Timestamp) -> dict[str, dict[str, np.ndarray]]:
    """{observer: {"t", "z", "wind", "wind2", "lat", "lon"}} as (level of upper_profile.LEVELS, observation): ERA5 less the
    observation, NaN where there is none. "wind" is the speed's difference, "wind2" the vector difference's square."""
    names = files_of(day)
    era = P.column(folder, tuple(names[2:]))
    b = P.sonde_day(folder / names[0])
    at = {v: P.read_at(era[v], b["lat"], b["lon"]) for v in U.HIGH_VARS}
    out = {"raob": compared(at, b)}
    with np.load(folder / names[1]) as f:
        x = {k: f[k].astype(float) for k in A.COLUMNS}
    low = U.load(folder / names[2])
    got = {v: A.at(low[v], x["lat"], x["lon"], x["p"]) for v in "tuv"}
    near = np.abs(np.log(x["p"])[:, None] - np.log(np.array(AIR_LEVELS) * 100.0)).argmin(1)
    level = np.array([P.LEVELS.index(p) for p in AIR_LEVELS])[near]
    here = np.arange(len(P.LEVELS))[:, None] == level
    spread = {k: np.where(here, v, np.nan) for k, v in x.items() if k in ("lat", "lon", "t", "u", "v")}
    out["acft"] = compared({v: np.where(here, q, np.nan) for v, q in got.items()}, spread)
    return out


def compared(era: dict, obs: dict) -> dict[str, np.ndarray]:
    d = {"lat": obs["lat"], "lon": obs["lon"], "t": era["t"] - obs["t"]}
    d["z"] = era["z"] - obs["z"] if "z" in obs else np.full_like(d["t"], np.nan)
    d["wind2"] = (era["u"] - obs["u"]) ** 2 + (era["v"] - obs["v"]) ** 2
    d["wind"] = np.hypot(era["u"], era["v"]) - np.hypot(obs["u"], obs["v"])
    d["t"][np.abs(d["t"]) > A.GROSS["t"]] = np.nan
    reach = np.where(np.array(P.LEVELS) >= 100, FAR_Z["low"], FAR_Z["high"])[:, None]
    d["z"][np.abs(d["z"]) > reach] = np.nan
    far = d["wind2"] > A.GROSS["wind"] ** 2
    d["wind"][far] = d["wind2"][far] = np.nan
    return d


def cells(lat: np.ndarray, lon: np.ndarray, size: int) -> np.ndarray:
    """The box of `size` degrees of each place, -1 where there is none."""
    ok = np.isfinite(lat) & np.isfinite(lon)
    row = np.clip((np.where(ok, lat, 0) + 90) // size, 0, 180 // size - 1).astype(int)
    return np.where(ok, row * (360 // size) + (np.where(ok, lon, 0) % 360 // size).astype(int) % (360 // size), -1)


def shared(day: dict, var: str) -> dict[str, np.ndarray]:
    """{observer: which of its values lie in a 10 degree box that holds the other's too, level by level}."""
    box = {o: np.where(np.isfinite(d[var]), cells(d["lat"], d["lon"], P.CELL), -1) for o, d in day.items()}
    a, b = box.values()
    both = [np.setdiff1d(np.intersect1d(x, y), [-1]) for x, y in zip(a, b)]
    return {o: np.array([np.isin(q, k) for q, k in zip(x, both)]) for o, x in box.items()}


def gathered(folder: Path, days: list[pd.Timestamp]) -> tuple[dict, dict]:
    """The days' region means, {(observer, variable): {"me", "mse"}} of (day, place, level), and the maps' box means,
    {(observer, variable, level): (day, box)}."""
    shape = (len(days), len(PLACES), len(P.LEVELS))
    boxes = (180 // BOX) * (360 // BOX)
    prof = {(o, v): {k: np.full(shape, np.nan) for k in ("me", "mse")} for o in SEEN for v in VARS}
    maps = {(o, v, p): np.full((len(days), boxes), np.nan) for o in SEEN for v in MAP_LEVELS for p in MAP_LEVELS[v]}
    regions = list(P.REGIONS)
    for i, day in enumerate(days):
        diff = differences(folder, day)
        for v in VARS:
            same = shared(diff, v)
            for o, d in diff.items():
                for key, e in (("me", d[v]), ("mse", d["wind2"] if v == "wind" else d[v] ** 2)):
                    every = P.sonde_means(e, d["lat"], d["lon"])
                    both = P.sonde_means(np.where(same[o], e, np.nan), d["lat"], d["lon"])[regions.index("glb")]
                    prof[o, v][key][i] = [both, *(every[regions.index(g)] for g in PLACES if g != "both")]
        for (o, v, p), out in maps.items():
            k, d = P.LEVELS.index(p), diff[o]
            ok = np.isfinite(d[v][k])
            at = cells(d["lat"][k], d["lon"][k], BOX)[ok]
            n = np.bincount(at, minlength=boxes)
            total = np.bincount(at, d[v][k][ok], minlength=boxes)
            out[i, n > 0] = total[n > 0] / n[n > 0]
        print(f"{day:%Y-%m-%d}: compared", flush=True)
    return prof, maps


def summed(s: dict) -> dict[str, np.ndarray]:
    """The days' mean difference with its interval and whether it passes the test, and the RMS difference: (place, level)."""
    from mverify.significance import fdr
    from scipy import stats

    shape = s["me"].shape[1:]
    e = s["me"].reshape(len(s["me"]), -1).T
    mean, p = mean_test(e, MIN_DAYS)
    df = np.maximum(np.isfinite(e).sum(1) - 1, 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        half = np.abs(mean) / stats.t.isf(p / 2, df) * stats.t.isf(0.025, df)
    sq = s["mse"].reshape(len(e.T), -1)
    rms = np.sqrt(np.where(np.isfinite(sq), sq, 0).sum(0) / np.maximum(np.isfinite(sq).sum(0), 1))
    rms[~np.isfinite(mean)] = np.nan
    got = dict(mean=mean, half=half, sig=fdr(p, FDR_Q) & np.isfinite(mean), rms=rms)
    return {k: v.reshape(shape) for k, v in got.items()}


def said(days: list[pd.Timestamp]) -> str:
    return f"ERA5 · {len(days)} days at 00 UTC, {days[0]:%-d %b} to {days[-1]:%-d %b %Y}"


SOURCE = (
    "Reanalysis: ERA5 (ECMWF, Copernicus Climate Change Service). Radiosondes: NOAA NCEI, IGRA2. Airliners: NOAA MADIS."
)


def profile(prof: dict, var: str, days: list[pd.Timestamp], out: Path, tall: bool) -> None:
    """The differences by height: a place to a column, or with `tall` a place to a row, for a phone."""
    import house
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FixedLocator, NullLocator

    name, unit = VARS[var]
    score = {o: summed(prof[o, var]) for o in SEEN}
    score = {o: s for o, s in score.items() if np.isfinite(s["mean"]).any()}
    places = [g for g in PLACES if g != "both" or len(score) > 1]
    wide, high = (7.2, 1.9 + 4.2 * len(places)) if tall else (14, 10.6)
    grid = (len(places), 2) if tall else (2, len(places))
    fig, axes = plt.subplots(*grid, figsize=(wide, high), sharex="col" if tall else "row", sharey=True, squeeze=False)
    fig.subplots_adjust(left=0.95 / wide, right=1 - 0.25 / wide, top=1 - (house.MAST + 0.75) / high, bottom=0.95 / high, wspace=0.12, hspace=0.42 if tall else 0.3)  # fmt: skip
    axes = axes.T if tall else axes
    y = np.arange(len(P.LEVELS))
    seen = [i for i, p in enumerate(P.LEVELS) if any(np.isfinite(s["mean"][:, i]).any() for s in score.values())]
    colour = {"raob": house.INK, "acft": house.ACCENT}
    for c, g in enumerate(places):
        k = list(PLACES).index(g)
        for r, what in enumerate(("mean", "rms")):
            ax = axes[r, c]
            for o, s in score.items():
                x, ok = s[what][k], np.isfinite(s[what][k])
                if not ok.any():
                    continue
                ax.plot(x[ok], y[ok], color=colour[o], lw=2, label=SEEN[o], zorder=3)
                if what == "mean":
                    ax.fill_betweenx(y[ok], (x - s["half"][k])[ok], (x + s["half"][k])[ok], color=colour[o], alpha=0.18, lw=0)  # fmt: skip
                    face = np.where(s["sig"][k][ok], colour[o], house.PAPER)
                    ax.scatter(x[ok], y[ok], c=face, edgecolors=colour[o], s=34, linewidths=1.5, zorder=4)
            if what == "mean":
                ax.axvline(0, color=house.INK2, lw=1)
            ax.set_title(PLACES[g], loc="left", fontsize=12, fontweight="semibold")
            ax.set_xlabel(f"{'Mean' if what == 'mean' else 'RMS'} difference ({unit})")
            ax.yaxis.set_major_locator(FixedLocator(y[seen]))
            ax.yaxis.set_minor_locator(NullLocator())
            ax.set_yticklabels([P.LEVELS[i] for i in seen])
            ax.set_ylim(seen[0] - 0.4, seen[-1] + 0.4)
    # one scale for all the places, set once every line is drawn
    axes[1, 0].set_xlim(
        0, 1.05 * max(np.nanmax(s["rms"][[list(PLACES).index(g) for g in places]]) for s in score.values())
    )
    for ax in axes[:, 0] if not tall else axes.ravel()[: len(places)]:
        ax.set_ylabel("Pressure (hPa)")
    if len(score) > 1:
        axes[0, 0].legend(fontsize=11, facecolor=house.PAPER, edgecolor="none", framealpha=1, loc="upper left")
    who = "radiosondes and airliners" if len(score) > 1 else "radiosondes"
    house.masthead(fig, said(days), f"{name}: ERA5 less {who}, by height", "Filled marks: a mean difference that is significant. Shading: 95% range.")  # fmt: skip
    house.source(fig, SOURCE)
    fig.savefig(out / f"profile_{var}{'_tall' if tall else ''}.webp", dpi=120)
    plt.close(fig)


def chart(maps: dict, var: str, level: int, days: list[pd.Timestamp], out: Path) -> list[str]:
    """The mean difference around the world at one level, a map to an observer; the observers it holds."""
    import cartopy.crs as ccrs
    import house
    import matplotlib.pyplot as plt
    from matplotlib.colors import BoundaryNorm
    from mverify.significance import fdr

    name, unit = VARS[var]
    lat, lon = np.arange(-90 + BOX / 2, 90, BOX), np.arange(BOX / 2, 360, BOX)
    got = {}
    for o in SEEN:
        mean, p = mean_test(maps[o, var, level].T, MAP_DAYS)
        if np.isfinite(mean).any():
            shape = (len(lat), len(lon))
            got[o] = mean.reshape(shape), (fdr(p, FDR_Q) & np.isfinite(mean)).reshape(shape)
    if not got:
        return []
    every = np.abs(np.concatenate([m[np.isfinite(m)] for m, _ in got.values()]))
    steps = np.array(STEPS[var]) * (2 if np.percentile(every, 95) > STEPS[var][-1] else 1)
    levels = np.concatenate([-steps[::-1], steps])
    cmap = plt.get_cmap("RdBu_r")
    norm = BoundaryNorm(levels, cmap.N, extend="both")
    wide, each = 11, 5.3
    high = house.MAST + 0.3 + each * len(got) + 1.25
    fig = plt.figure(figsize=(wide, high))
    pc = ccrs.PlateCarree()
    for i, (o, (mean, sig)) in enumerate(got.items()):
        foot = high - house.MAST - 0.3 - each * (i + 1)
        ax = fig.add_axes((0.03, foot / high, 0.94, (each - 0.45) / high), projection=ccrs.Robinson())
        ax.set_global()
        ax.set_facecolor(house.RULE)
        shade = ax.pcolormesh(np.append(lon - BOX / 2, 360), np.append(lat - BOX / 2, 90), np.ma.masked_invalid(mean), cmap=cmap, norm=norm, transform=pc, rasterized=True)  # fmt: skip
        house.coasts(ax)
        house.dots(ax, lat, lon, sig)
        ax.set_title(SEEN[o], loc="left", fontsize=12, fontweight="semibold")
    cax = fig.add_axes((0.2, 0.8 / high, 0.6, 0.17 / high))
    fig.colorbar(shade, cax=cax, orientation="horizontal", ticks=levels, label=f"ERA5 less observed ({unit})")
    cax.set_xticklabels([f"{v:g}".replace("-", "\u2212") for v in levels])
    house.masthead(fig, said(days), f"{name + (' speed' if var == 'wind' else '')} at {level} hPa: ERA5 less observed", "Dots: a difference that is significant. Grey: too few observations.")  # fmt: skip
    house.source(fig, SOURCE)
    fig.savefig(out / f"map_{var}_{level}.webp", dpi=120)
    plt.close(fig)
    return list(got)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--list", action="store_true", help="print the database files the figures are made from")
    ap.add_argument("--have", type=Path, help="names of the files the database holds, one per line")
    ap.add_argument("--derived", type=Path, help="the folder holding those files")
    ap.add_argument("--out", type=Path, help="where the figures are written")
    a = ap.parse_args()
    if a.list:
        print("\n".join(sorted(n for d in days_of(set(a.have.read_text().split())) for n in files_of(d))))
        return
    import house

    days = days_of({p.name for p in a.derived.iterdir()})
    if len(days) < MIN_DAYS:
        sys.exit(f"{len(days)} days hold ERA5, radiosondes and airliners; {MIN_DAYS} needed")
    prof, maps = gathered(a.derived, days)
    house.apply()
    a.out.mkdir(parents=True, exist_ok=True)
    for var in VARS:
        for tall in (False, True):
            profile(prof, var, days, a.out, tall)
    drawn = {v: [p for p in MAP_LEVELS[v] if chart(maps, v, p, days, a.out)] for v in MAP_LEVELS}
    manifest = dict(days=len(days), first=f"{days[0]:%Y%m%d}", last=f"{days[-1]:%Y%m%d}", vars=list(VARS), maps=drawn)
    numbers = {}
    for (o, v), s in prof.items():
        t = summed(s)
        numbers[f"{o}_{v}"] = {
            g: {str(p): [round(float(t[q][k, i]), 2) for q in ("mean", "half", "rms")] for i, p in enumerate(P.LEVELS) if np.isfinite(t["mean"][k, i])}
            for k, g in enumerate(PLACES)
        }  # fmt: skip
    (a.out / "era5obs.json").write_text(json.dumps({**manifest, "values": numbers}))
    print(json.dumps(numbers["raob_t"]), json.dumps(numbers["acft_t"]), sep="\n")


if __name__ == "__main__":
    main()
