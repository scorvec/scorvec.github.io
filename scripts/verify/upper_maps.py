#!/usr/bin/env python3
"""The single runs' upper-air error maps and cross-sections of verification.html, from the fields database
(upper_fields.py): each model's newest WINDOW runs at days 1, 3, 5, 7 and 10 against each truth.

  era5   ERA5 at 00Z of the valid day (era5-upa_)
  own    the model's own analysis: its 00Z run of the valid day, step 0. AIFS starts from the IFS analysis, so its
         step 0 is IFS's

A run is in a truth's window when that truth covers all five valid days. For each model, lead, variable and level:
  mean error   forecast less truth over the window's runs at each gridpoint, shown only where its t test passes
               Benjamini-Hochberg at FDR_Q over the map (verify_figs.mean_test: the variance inflated for the lag-1
               autocorrelation pooled over the map). Wind: the speed's error
  RMSE         the root-mean-square error, untested. Wind: the vector error's
and the same of the zonal mean over latitude and pressure (the cross-sections), tested over each section.

The levels are both of the database's decks', 925 to 1 hPa (humidity: 925 to 300); a model has no map of a level it does
not publish (upper_fields.HIGH_OF), nor of one with fewer than MIN_RUNS runs.

Each pair of models is compared on the runs both windows hold (MIN_RUNS at least): the difference of their mean errors
and of their RMSEs, the first model less the second, each tested the same way on the paired run differences (of the
error, and of the squared error).

Written to OUT (published to the frames store as assets/verification/upper/):
  <truth>_d<day>_<var><level>.png   the grids, 16-bit integers in the PNG's red and green (high and low byte,
                                    offset by 32768, PACK steps), a flag in blue (0 no value, 1 value, 2 a significant
                                    mean error), alpha 255: mean error left, RMSE right, a model to a row (MODELS)
  <truth>_d<day>_<var><level>_vs.png  the pairs' differences the same way, a pair to a row (PAIRS), the flag 2 where
                                    the difference is significant, on both sides
  <truth>_xs_<var>.json             the cross-sections, the models' and the pairs'
  coast.json                        coastlines and borders over the maps, lon/lat polylines (overlay)
and the manifest assets/verification/upper.json.

    upper_maps.py --list --have have.txt            # the database files the maps are made from
    upper_maps.py --derived fields --out assets/verification/upper --manifest assets/verification/upper.json
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import upper_fields as U
from verify_figs import FDR_Q, mean_test

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
from latlon import G15

WINDOW = 60  # runs: two months, the power to find a bias of the season
MIN_RUNS = 20  # a model with fewer runs in the window is left off that truth's maps
DAYS = (1, 3, 5, 7, 10)
TRUTHS = ("era5", "own")
MODELS = tuple(U.MODELS)
PAIRS = tuple(itertools.combinations(MODELS, 2))  # each compared as the first less the second
MAP_VARS = ("z", "t", "u", "v", "wind", "q")
# the grids' 16-bit steps (z m, t K, winds m/s, q kg/kg) and the units the page shows
PACK = {"z": 0.1, "t": 0.01, "u": 0.01, "v": 0.01, "wind": 0.01, "q": 1e-6}
UNITS = {"z": "m", "t": "K", "u": "m/s", "v": "m/s", "wind": "m/s", "q": "g/kg"}
SHOW = {"q": 1000.0}  # factor to the page's unit
DECIMALS = {"z": 1, "t": 2, "u": 2, "v": 2, "wind": 2, "q": 3}  # the cross-sections', in the page's units
COAST_TOL = 0.05  # degrees: the coastlines' simplification, well inside a 1.5 degree cell


def levels_of(var: str) -> tuple[int, ...]:
    """A variable's levels, from the lowest up."""
    return U.Q_LEVELS if var == "q" else tuple(sorted(U.LEVELS + U.HIGH, reverse=True))


def inits_of(have: set[str], model: str) -> list[str]:
    pre = f"upa-{U.MODELS[model]}_"
    return sorted(n[len(pre) : len(pre) + 10] for n in have if n.startswith(pre))


def valid(init: str, day: int) -> pd.Timestamp:
    return pd.to_datetime(init, format="%Y%m%d%H") + pd.Timedelta(days=day)


def windows(have: set[str]) -> dict[str, dict[str, list[str]]]:
    """Each truth's window of runs for each model: its newest WINDOW runs whose valid days the truth covers."""
    out = {t: {} for t in TRUTHS}
    for m in MODELS:
        runs = inits_of(have, m)
        held = set(runs)
        for truth in TRUTHS:
            if truth == "era5":
                ok = [r for r in runs if all(U.truth_file(valid(r, d)) in have for d in DAYS)]
            else:
                ok = [r for r in runs if all(f"{valid(r, d):%Y%m%d%H}" in held for d in DAYS)]
            out[truth][m] = ok[-WINDOW:]
    return out


def needed(have: set[str]) -> list[str]:
    """The database files the maps are made from: each window's runs and their truths."""
    names = set()
    for truth, per in windows(have).items():
        for m, runs in per.items():
            for r in runs:
                for deck in U.DECKS:
                    names.add(U.file_of(m, r, deck))
                    for v in (valid(r, d) for d in DAYS):
                        names.add(U.truth_file(v, deck) if truth == "era5" else U.file_of(m, f"{v:%Y%m%d%H}", deck))
    return sorted(names & have)


class Fields:
    """The database files of one model (or ERA5), packed as stored, unpacked a field at a time. ``paths``: a deck's files
    by key."""

    def __init__(self, paths: dict[str, dict[str, Path]]):
        self.packed, self.off = {}, {}
        for deck, files in paths.items():
            for key, p in files.items():
                with np.load(p) as z:
                    self.packed[deck, key] = {v: z[v] for v in U.vars_of(deck)}
                    self.off[deck, key] = U.offsets(z)

    def get(self, key: str, var: str, lead: int | None) -> np.ndarray:
        """(level, lat, lon) of ``var`` of ``key`` on levels_of(var), at lead index ``lead`` (None: a truth file); NaN on
        the levels of a deck not held."""
        out = np.full((len(levels_of(var)), *G15.shape), np.nan, np.float32)
        for deck in U.DECKS:
            if var in U.vars_of(deck) and (deck, key) in self.packed:
                a = self.packed[deck, key][var]
                rows = [levels_of(var).index(p) for p in U.levels_of(var, deck)]
                out[rows] = U.unpack(a if lead is None else a[lead], var, self.off[deck, key][var])
        return out


def errors(fc: Fields, truth: Fields, runs: list[str], day: int, own: bool) -> dict[str, np.ndarray]:
    """(runs, level, lat, lon) errors of each map variable at ``day``; wind: the speed's error, and "wind_vec" the
    vector error's square."""
    k = U.LEADS.index(24 * day)
    out = {}
    for var in U.VARS:
        f = np.stack([fc.get(r, var, k) for r in runs])
        t = np.stack([truth.get(key, var, lead) for key, lead in (tkey(r, day, own) for r in runs)])
        out[var] = f - t
        if var in ("u", "v"):
            out[var + "_f"], out[var + "_t"] = f, t
    out["wind"] = np.hypot(out.pop("u_f"), out.pop("v_f")) - np.hypot(out.pop("u_t"), out.pop("v_t"))
    out["wind_vec"] = out["u"] ** 2 + out["v"] ** 2
    return out


def tkey(run: str, day: int, own: bool) -> tuple[str, int | None]:
    """The truth's file key and lead index for a run's valid day."""
    v = valid(run, day)
    return (f"{v:%Y%m%d%H}", 0) if own else (f"{v:%Y%m%d}", None)


def stats(err: np.ndarray, sq: np.ndarray | None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Mean error, its significance and RMSE of one map or section (``err``: runs x cells; ``sq`` the squared error
    when it is not err squared: the vector wind's)."""
    from mverify.significance import fdr

    mean, p = mean_test(err.T, MIN_RUNS)
    sig = fdr(p, FDR_Q) & np.isfinite(mean)
    rmse = np.sqrt(np.nanmean(err**2 if sq is None else sq, axis=0))
    return mean, sig, rmse


def versus(ea: np.ndarray, eb: np.ndarray, sqa: np.ndarray, sqb: np.ndarray) -> tuple[np.ndarray, ...]:
    """Two models on the runs they share (runs x cells: their errors and squared errors): the difference of the mean
    errors and of the RMSEs, the first less the second, each with its significance, from the paired run differences."""
    from mverify.significance import fdr

    mean, p = mean_test((ea - eb).T, MIN_RUNS)
    msig = fdr(p, FDR_Q) & np.isfinite(mean)
    dsq = sqa - sqb
    tested, p = mean_test(dsq.T, MIN_RUNS)
    both = np.isfinite(dsq)  # the RMSEs over the same runs
    rmse = [np.sqrt(np.nanmean(np.where(both, sq, np.nan), axis=0)) for sq in (sqa, sqb)]
    diff = np.where(np.isfinite(tested), rmse[0] - rmse[1], np.nan)
    return mean, msig, diff, fdr(p, FDR_Q) & np.isfinite(diff)


def as_list(x: np.ndarray, decimals: int, shape: tuple) -> list:
    """Nested lists of ``x`` rounded, None where it is not finite (JSON has no NaN)."""
    r = np.round(x.astype(np.float64), decimals).reshape(shape).astype(object)
    r[~np.isfinite(x.reshape(shape))] = None
    return r.tolist()


def to_png(rows: list[tuple | None], step: float, path: Path) -> None:
    """A row to each (mean error, its significance, RMSE, its significance or None for untested) as [mean error |
    RMSE], 16-bit in red and green, the flag in blue (module docstring)."""
    from PIL import Image

    ny, nx = G15.shape
    img = np.zeros((ny * len(rows), 2 * nx, 4), np.uint8)
    img[..., 3] = 255
    for i, row in enumerate(rows):
        if row is None:
            continue
        mean, sig, rmse, rsig = row
        flags = (np.where(sig, 2, 1), np.ones(rmse.shape, int) if rsig is None else np.where(rsig, 2, 1))
        for j, (val, flag) in enumerate(zip((mean, rmse), flags)):
            v, ok = val.reshape(ny, nx), np.isfinite(val.reshape(ny, nx))
            q = (np.clip(np.round(np.where(ok, v, 0) / step), -32767, 32767) + 32768).astype(np.uint16)
            tile = img[i * ny : (i + 1) * ny, j * nx : (j + 1) * nx]
            tile[..., 0], tile[..., 1] = q >> 8, q & 255
            tile[..., 2] = np.where(ok, flag.reshape(ny, nx), 0)
    Image.fromarray(img, "RGBA").save(path, optimize=True)


def overlay(path: Path) -> None:
    """Coastlines (50 m) and borders as lon/lat polylines for the page to draw at any zoom: each line its first point
    then the steps to the next, in hundredths of a degree, simplified to COAST_TOL."""
    import cartopy.feature as cfeature

    def lines(feature) -> list[list[int]]:
        out = []
        for geom in feature.geometries():
            g = geom.simplify(COAST_TOL)
            for part in getattr(g, "geoms", [g]):
                q = np.round(np.asarray(part.coords) * 100).astype(int)
                if len(q) < 2:
                    continue
                out.append(np.concatenate([q[:1], np.diff(q, axis=0)]).ravel().tolist())
        return out

    body = {"coast": lines(cfeature.COASTLINE.with_scale("50m")), "borders": lines(cfeature.BORDERS.with_scale("50m"))}
    path.write_text(json.dumps(body, separators=(",", ":")))


def build(a) -> None:
    import warnings

    warnings.filterwarnings("ignore", "Mean of empty slice", RuntimeWarning)  # cells no run reaches stay NaN
    have = {p.name for p in a.derived.glob("*.npz")}
    win = windows(have)

    def held(prefix: str, size: int) -> dict[str, dict[str, Path]]:
        """Each deck's files named so, by the ``size`` characters after the name."""
        pres = {deck: prefix.format(deck) for deck in U.DECKS}
        return {k: {n[len(p) :][:size]: a.derived / n for n in have if n.startswith(p)} for k, p in pres.items()}

    era5 = Fields(held("era5-{}_", 8))
    fcs = {m: Fields(held("{}-" + U.MODELS[m] + "_", 10)) for m in MODELS}
    a.out.mkdir(parents=True, exist_ok=True)
    sections: dict[tuple, dict] = {}
    used, paired, shares = ({t: {} for t in TRUTHS} for _ in range(3))
    count = 0
    for truth in TRUTHS:
        runs = {m: win[truth][m] for m in MODELS if len(win[truth][m]) >= MIN_RUNS}
        for m in MODELS:
            if m in runs:
                used[truth][m] = {"runs": len(runs[m]), "first": runs[m][0], "last": runs[m][-1]}
                print(f"{m} against {truth}: {len(runs[m])} runs, {runs[m][0]} to {runs[m][-1]}", flush=True)
            else:
                print(f"{m} against {truth}: {len(win[truth][m])} runs, left off", flush=True)
        shared = {}  # each pair's rows of the runs both windows hold
        for pair in PAIRS:
            both = sorted(set(runs.get(pair[0], ())) & set(runs.get(pair[1], ())))
            if len(both) >= MIN_RUNS:
                shared[pair] = [np.array([runs[m].index(r) for r in both]) for m in pair]
                paired[truth]["|".join(pair)] = {"runs": len(both), "first": both[0], "last": both[-1]}
        for day in DAYS:
            e = {m: errors(fcs[m], fcs[m] if truth == "own" else era5, r, day, truth == "own") for m, r in runs.items()}
            maps: dict[tuple, list] = {}
            pairs: dict[tuple, list] = {}
            for var in MAP_VARS:
                levels, f, nd = levels_of(var), SHOW.get(var, 1.0), DECIMALS[var]
                sq = {m: x["wind_vec"] if var == "wind" else x[var] ** 2 for m, x in e.items()}
                zm = {m: np.nanmean(x[var], axis=3) for m, x in e.items()}  # runs x level x lat
                zsq = {m: np.nanmean(x, axis=3) for m, x in sq.items()}
                shape = (len(levels), G15.shape[0])
                body = sections.setdefault((truth, var), {"days": {}, "pairs": {}})
                for m in runs:
                    n = len(runs[m])
                    for li, lev in enumerate(levels):
                        rows = maps.setdefault((var, lev), [None] * len(MODELS))
                        got = stats(e[m][var][:, li].reshape(n, -1), sq[m][:, li].reshape(n, -1))
                        if np.isfinite(got[0]).any():
                            rows[MODELS.index(m)] = (*got, None)
                    mean, sig, _ = stats(zm[m].reshape(n, -1), None)
                    rmse = np.where(np.isfinite(mean), np.sqrt(np.nanmean(zsq[m], axis=0)).ravel(), np.nan)
                    body["days"].setdefault(str(day), {})[m] = {
                        "mean": as_list(mean * f, nd, shape),
                        "sig": sig.astype(int).reshape(shape).tolist(),
                        "rmse": as_list(rmse * f, nd, shape),
                    }
                for pair, rows in shared.items():
                    (ma, ia), (mb, ib) = zip(pair, rows)
                    n = len(ia)
                    for li, lev in enumerate(levels):
                        at = pairs.setdefault((var, lev), [None] * len(PAIRS))
                        got = versus(
                            e[ma][var][ia, li].reshape(n, -1),
                            e[mb][var][ib, li].reshape(n, -1),
                            sq[ma][ia, li].reshape(n, -1),
                            sq[mb][ib, li].reshape(n, -1),
                        )
                        if np.isfinite(got[0]).any():
                            at[PAIRS.index(pair)] = got
                    mean, sig, diff, rsig = versus(
                        zm[ma][ia].reshape(n, -1),
                        zm[mb][ib].reshape(n, -1),
                        zsq[ma][ia].reshape(n, -1),
                        zsq[mb][ib].reshape(n, -1),
                    )
                    body["pairs"].setdefault(str(day), {})["|".join(pair)] = {
                        "mean": as_list(mean * f, nd, shape),
                        "sig": sig.astype(int).reshape(shape).tolist(),
                        "rmse": as_list(diff * f, nd, shape),
                        "rsig": rsig.astype(int).reshape(shape).tolist(),
                    }
            for (var, lev), rows in maps.items():
                to_png(rows, PACK[var], a.out / f"{truth}_d{day}_{var}{lev}.png")
                shares[truth].setdefault(str(day), {})[f"{var}{lev}"] = [
                    None if r is None else [int(np.isfinite(r[0]).sum()), int(r[1].sum())] for r in rows
                ]
            for (var, lev), rows in pairs.items():
                to_png(rows, PACK[var], a.out / f"{truth}_d{day}_{var}{lev}_vs.png")
            count += len(maps) + len(pairs)
            del e  # a day's errors of every model at a time
    for (truth, var), body in sections.items():
        (a.out / f"{truth}_xs_{var}.json").write_text(
            json.dumps({"levels": levels_of(var), "lat": G15.lat.tolist(), **body}, separators=(",", ":"))
        )
    overlay(a.out / "coast.json")
    manifest = {
        "updated": f"{pd.Timestamp.now(tz='UTC'):%Y-%m-%dT%H:%MZ}",
        "models": list(MODELS),
        "pairs": [list(p) for p in PAIRS],
        "days": list(DAYS),
        "truths": used,
        "paired": paired,
        "vars": {
            v: {"levels": list(levels_of(v)), "unit": UNITS[v], "step": PACK[v] * SHOW.get(v, 1.0)} for v in MAP_VARS
        },
        "grid": {
            "lat0": float(G15.lat[0]),
            "dlat": float(G15.lat[1] - G15.lat[0]),
            "lon0": float(G15.lon[0]),
            "dlon": float(G15.lon[1] - G15.lon[0]),
            "ny": G15.shape[0],
            "nx": G15.shape[1],
        },
        "shares": shares,
        "fdr_q": FDR_Q,
    }
    a.manifest.parent.mkdir(parents=True, exist_ok=True)
    a.manifest.write_text(json.dumps(manifest, separators=(",", ":")) + "\n")
    print(f"{count} maps, {len(sections)} sections", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--list", action="store_true", help="print the database files the maps are made from")
    ap.add_argument("--have", type=Path, help="names of the files the database holds, one per line (--list)")
    ap.add_argument("--derived", type=Path, default=Path("fields"), help="those files, downloaded")
    ap.add_argument("--out", type=Path, default=Path("assets/verification/upper"))
    ap.add_argument("--manifest", type=Path, default=Path("assets/verification/upper.json"))
    a = ap.parse_args()
    if a.list:
        print(*needed(set(a.have.read_text().split())), sep="\n")
        return
    build(a)


if __name__ == "__main__":
    main()
