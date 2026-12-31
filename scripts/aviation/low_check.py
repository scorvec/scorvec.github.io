#!/usr/bin/env python3
"""The flight categories of low.py set against what airports report.

Every EVERY-th hour of some past days: each airport's report nearest to the hour, within AROUND of it, against the
map's own cell over the airport in the 00 or 12 UTC run AHEAD to AHEAD + 11 hours before, from the first model of
north.LOW that reaches it. Beside it PERSISTENCE, the airport's own report at the time the run started. Both are scored
on the same reports.

The scores, for each model and in all, of each of EVENTS: how often it was reported, the share of those that were
forecast (POD), the share of the forecasts that failed (FAR), CSI, the forecasts per report (bias), and the model's CSI
less persistence's; with the middle 95 % of resamplings of whole days.

The reports: NOAA's public MADIS archive. An airport counts if it reports both a visibility and the state of the sky.

    python scripts/aviation/low_check.py DAYS TO    TO/low_check.json and TO/low_check.npz, every pair
"""

from __future__ import annotations

import gzip
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import low as L
import north as N
import numpy as np
import reports as R

C, H = L.C, L.H
MADIS = "https://madis-data.ncep.noaa.gov/madisPublic1/data/archive"
AHEAD, EVERY = 6, 5  # hours: 5 has no factor in common with 24, so the days cover every hour
AROUND = 1800  # s
OLD = 3  # days before the newest hour, the archive's delay and a margin
SKY = (("skyCover", "skyLayerBase"), ("skyCvr", "skyCovLayerBase"))  # the archive's names, whichever a file has
CLOSED = ("BKN", "OVC", "VV")  # what makes a ceiling
EVENTS = {
    "marginal VFR or lower": lambda ceiling, sight: L.category(ceiling, sight) >= 2,
    "IFR or lower": lambda ceiling, sight: L.category(ceiling, sight) >= 3,
    "low IFR": lambda ceiling, sight: L.category(ceiling, sight) >= 4,
    "ceiling under 1,000 ft": lambda ceiling, sight: ceiling < L.CEILINGS[1],
    "visibility under 3 miles": lambda ceiling, sight: sight < L.SIGHTS[1],
}
CLOUD = {k: v for k, v in L.SURFACE.items() if v in ("sight", "ceiling", "zs")}
DRAWS = 2000


def rounded(ceiling, sight):
    """Reports in metres as the round feet and miles they were made in, so that 3 miles is not under 3 miles."""
    feet, miles = (np.asarray(a, float) / unit for a, unit in ((ceiling, L.FOOT), (sight, L.MILE)))
    return np.round(feet, -1) * L.FOOT, np.round(miles, 2) * L.MILE


def lowest(cover, base):
    """The ceiling (m; infinite where none) of reports' layers (report, layer), and whether the sky was reported."""
    closed = np.isin(cover, CLOSED)
    known = (cover != "").any(axis=1) & ~(closed & ~np.isfinite(base)).any(axis=1)
    return np.where(closed & np.isfinite(base), base, np.inf).min(axis=1), known


def text(var):
    """A variable of characters as words, each up to its first null."""
    from netCDF4 import chartostring

    letters = np.ma.filled(var[:], b"")  # a null is what netCDF takes for missing
    over = np.logical_or.accumulate(letters == b"", axis=-1)  # numpy reads a null as an empty string
    return np.char.strip(chartostring(np.where(over, b" ", letters)).astype("U8"))


def airports(valid):
    """{station: (lat, lon, ceiling, visibility)} (m) of the reports nearest to an hour (Unix time) on the map."""
    from netCDF4 import Dataset

    north, south, west, east = N.SPAN
    best = {}
    for t in (valid - 3600, valid):
        tag = R.start(R.hour_of(t))
        body = C.get(f"{MADIS}/{tag:%Y/%m/%d}/point/metar/netcdf/{tag:%Y%m%d_%H}00.gz")
        if body is None:
            raise RuntimeError(f"no airports' reports at {tag:%Y%m%d%H}")
        with Dataset("metar", memory=gzip.decompress(body)) as d:
            sky = next((pair for pair in SKY if pair[0] in d.variables and pair[1] in d.variables), None)
            if sky is None:
                raise SystemExit(f"the sky's names are not in {sorted(d.variables)}")
            name, cover = text(d["stationName"]), text(d[sky[0]])
            base, lat, lon, sight, when = (
                np.ma.filled(d[k][:].astype(float), np.nan)
                for k in (sky[1], "latitude", "longitude", "visibility", "timeObs")
            )
        ceiling, known = lowest(cover, base)
        ceiling, sight = rounded(ceiling, sight)
        off = np.abs(when - valid)
        ok = known & np.isfinite(sight) & (off <= AROUND)
        ok &= (lat > south) & (lat < north) & (lon > west) & (lon < east)
        for k in np.flatnonzero(ok):
            if name[k] not in best or off[k] < best[name[k]][0]:
                best[name[k]] = off[k], lat[k], lon[k], ceiling[k], sight[k]
    return {k: v[1:] for k, v in best.items()}


def forecast(valid, lat, lon, pool):
    """The ceiling and the visibility (m) of the map's cells over places, and which of north.LOW each is from (-1:
    none)."""
    rows, cols = L.places(N.SPAN)
    r = np.abs(rows[:, None] - lat).argmin(axis=0)
    c = np.abs(cols[:, None] - lon).argmin(axis=0)
    ceiling, sight, source = (np.full(lat.size, v) for v in (np.nan, np.nan, -1))
    for n, (title, area, rrfs) in enumerate(N.LOW):
        j, i, inside = (a[r, c] for a in L.cells(area))
        here = inside & (source < 0)
        if not here.any():
            continue
        try:
            found, _ = L.wanted(valid, AHEAD, area, rrfs, 0, (), CLOUD, {})
            grid = area if isinstance(area, L.Rotated) else area.grid
            got = dict(pool.map(lambda q, g=grid: (q[0][0], H.decode(C.get(*q[1]), g)), found.items()))
        except (RuntimeError, AssertionError, OSError) as err:
            print(f"::warning::airports, {R.hour_of(valid)}, without the {title}: {err}", flush=True)
            continue
        up, far = (a[j, i] for a in (L.above(got["ceiling"], got["zs"]), got["sight"]))
        fine = L.finer(valid, AHEAD, area.span) if isinstance(area, L.Rotated) else None
        if fine:
            far = np.where(fine[1][r, c], fine[0][r, c], far)
        here &= ~np.isnan(up)
        ceiling, sight = np.where(here, up, ceiling), np.where(here, far, sight)
        source = np.where(here, n, source)
    return ceiling, sight, source


def ratios(hits, forecasts, seen):
    """POD, FAR, CSI and bias from counts."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.stack(
            [hits / seen, 1 - hits / forecasts, hits / (forecasts + seen - hits), forecasts / seen], axis=-1
        )


def scores(seen, model, last, day):
    """The scores of an event from whether it was reported, forecast and reported when the run started."""
    days, at = np.unique(day, return_inverse=True)

    def counts(said):
        return np.stack([np.bincount(at, w, days.size) for w in (seen & said, said, seen)])

    pick = np.random.default_rng(0).integers(0, days.size, (DRAWS, days.size))
    out = dict(reports=int(seen.size), days=int(days.size), seen=int(seen.sum()))
    drawn = {}
    for name, said in (("model", model), ("persistence", last)):
        by = counts(said)
        value, drawn[name] = ratios(*by.sum(axis=1)), ratios(*by[:, pick].sum(axis=2))
        low, high = np.nanpercentile(drawn[name], [2.5, 97.5], axis=0)
        out[name] = {
            k: [round(float(x), 3) for x in v]
            for k, v in zip(("pod", "far", "csi", "bias"), np.stack([value, low, high], axis=-1))
        }
    gain = drawn["model"][:, 2] - drawn["persistence"][:, 2]
    out["csi_gain"] = [
        round(float(x), 3)
        for x in (out["model"]["csi"][0] - out["persistence"]["csi"][0], *np.nanpercentile(gain, [2.5, 97.5]))
    ]
    return out


def table(a):
    """{model or all: {event: scores}} of the pairs."""
    out = {}
    names = {"all": a["source"] >= 0} | {title: a["source"] == n for n, (title, *_) in enumerate(N.LOW)}
    for name, of in names.items():
        if of.any():
            out[name] = {
                event: scores(
                    *(test(a[f"{k}_c"][of], a[f"{k}_v"][of]) for k in ("seen", "model", "last")), a["day"][of]
                )
                for event, test in EVENTS.items()
            }
    return out


def main() -> int:
    days, to = int(sys.argv[1]), Path(sys.argv[2])
    end = int(R.NOW.timestamp()) // 86400 * 86400 - OLD * 86400
    pairs, starts = [], {}
    with ThreadPoolExecutor(N.THREADS) as pool:
        for valid in range(end - days * 86400, end, EVERY * 3600):
            try:
                now = airports(valid)
                run = int(C.forecast(valid, AHEAD)[0].timestamp())
                if run not in starts:
                    starts = {run: airports(run)}
            except (RuntimeError, OSError) as err:
                print(f"::warning::{R.hour_of(valid)}: {err}", flush=True)
                continue
            both = [k for k in now if k in starts[run]]
            seen, last = (np.array([x[k] for k in both]).reshape(-1, 4) for x in (now, starts[run]))
            ceiling, sight, source = forecast(valid, seen[:, 0], seen[:, 1], pool)
            ok = (source >= 0) & np.isfinite(sight)
            lead = (valid - run) // 3600
            pairs.append(
                np.column_stack(
                    [np.full(ok.size, valid), np.full(ok.size, lead), source, seen, ceiling, sight, last[:, 2:]]
                )[ok]
            )
            print(f"{R.hour_of(valid)}, {lead} h ahead: {ok.sum()} of {len(now)} airports", flush=True)
    names = ("valid", "lead", "source", "lat", "lon", "seen_c", "seen_v", "model_c", "model_v", "last_c", "last_v")
    a = dict(zip(names, np.concatenate(pairs).T))
    a["day"] = a["valid"] // 86400
    to.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        to / "low_check.npz", **{k: v.astype(np.float32 if k != "valid" else float) for k, v in a.items()}
    )
    got = table(a)
    (to / "low_check.json").write_text(json.dumps(got, indent=1) + "\n")
    for name, events in got.items():
        for event, s in events.items():
            print(f"{name}, {event}: {s}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
