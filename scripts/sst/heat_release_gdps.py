#!/usr/bin/env python3
"""Daily surface heat fluxes from the Canadian global model (GDPS), for the days JRA-3Q has not reached.

  run     the 00Z run's first 24 hours stand for that UTC day
  parts   latent and sensible heat: the instantaneous fluxes at hours 3, 6 ... 24, averaged; net solar and net
          longwave: the energy accumulated to hour 24 over the day's seconds
  grid    the model's 0.15° fields averaged onto 1° cells from pole to pole; the view's table (heat_release_data)
          keeps the tropical rows of every day, the worldwide table all rows of the last GLOBAL_DAYS days
  sign    written positive downward like the reanalysis. The files' own convention is read from the fields: over
          the tropical oceans evaporation takes heat from the surface, the sun adds it and longwave removes it, so
          a part whose ocean mean has the other sign is turned round (the sensible flux turns with the latent)

Every day still on the server and not yet in the file is fetched, oldest first; a day missing any of its files is
left for a later run.

    python scripts/sst/heat_release_gdps.py [--days 40]
"""

from __future__ import annotations

import argparse
import sys
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

import heat_release_data as D

BASE = "https://hpfx.collab.science.gc.ca/{d}/WXO-DD/model_gdps/15km/00/{L:03d}/{d}T00Z_MSC_GDPS_{v}_LatLon0.15_PT{L:03d}H.grib2"
INSTANT = {"latent": "LatentHeatNetFlux_Sfc", "sensible": "SensibleHeatNetFlux_Sfc"}
SUMMED = {"solar": "NetShortwaveRadiationFlux-Accum_Sfc", "longwave": "NetLongwaveRadiationFlux-Accum_Sfc"}
HOURS = range(3, 25, 3)
DOWNWARD = {"latent": -1, "solar": 1, "longwave": -1}  # the sign of each part's tropical-ocean mean, positive down
GLOBAL_DAYS = 35  # the worldwide table's length
AGENT = {"User-Agent": "heat-release-build (GitHub Actions)"}


def get(url: str) -> bytes | None:
    for _ in range(3):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=AGENT), timeout=120) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
        except OSError:
            pass
    return None


def on_cells(blob: bytes) -> np.ndarray:
    """One global field on a regular grid -> the mean of its points in each 1° cell, pole to pole."""
    import eccodes as ec

    h = ec.codes_new_from_message(blob)
    ni, nj = ec.codes_get(h, "Ni"), ec.codes_get(h, "Nj")
    la0, la1 = ec.codes_get(h, "latitudeOfFirstGridPointInDegrees"), ec.codes_get(h, "latitudeOfLastGridPointInDegrees")
    lo0, di = ec.codes_get(h, "longitudeOfFirstGridPointInDegrees"), ec.codes_get(h, "iDirectionIncrementInDegrees")
    v = ec.codes_get_values(h).reshape(nj, ni)
    ec.codes_release(h)
    lat, lon = np.linspace(la0, la1, nj), (lo0 + di * np.arange(ni)) % 360

    def weights(points, centres, wrap=None):
        gap = np.abs(points[None, :] - centres[:, None])
        if wrap:
            gap = np.minimum(gap, wrap - gap)
        w = (gap <= 0.5 + 1e-9).astype("float64")
        return w / w.sum(1, keepdims=True)

    return weights(lat, D.GLAT) @ v @ weights(lon, D.LON, 360.0).T


def day_fields(day: pd.Timestamp) -> np.ndarray | None:
    """-> (part, lat pole to pole, lon) in the files' own signs, or None when a file is missing."""
    d = f"{day:%Y%m%d}"
    jobs = [(p, BASE.format(d=d, L=L, v=v)) for p, v in INSTANT.items() for L in HOURS]
    jobs += [(p, BASE.format(d=d, L=24, v=v)) for p, v in SUMMED.items()]
    first = get(jobs[0][1])  # a day the server does not hold costs one request
    if first is None:
        return None
    with ThreadPoolExecutor(4) as pool:
        blobs = [first, *pool.map(lambda job: get(job[1]), jobs[1:])]
    if any(b is None for b in blobs):
        return None
    got: dict[str, list] = {p: [] for p in D.PARTS}
    for (part, _), blob in zip(jobs, blobs):  # decoded one at a time
        got[part].append(on_cells(blob))
    return np.stack([np.mean(got[p], 0) if p in INSTANT else got[p][0] / 86400.0 for p in D.PARTS])


def downward(fields: np.ndarray, ocean: np.ndarray) -> np.ndarray:
    """The day's parts with the reanalysis's sign, read from their tropical-ocean means."""
    w = ocean * np.cos(np.deg2rad(D.LAT))[:, None]
    mean = {p: float((fields[i, D.TROPICS] * w).sum() / w.sum()) for i, p in enumerate(D.PARTS)}
    turn = {p: 1.0 if mean[p] * DOWNWARD[p] > 0 else -1.0 for p in DOWNWARD}
    turn["sensible"] = turn["latent"]
    return fields * np.array([turn[p] for p in D.PARTS])[:, None, None]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=40, help="how far back to look for days not yet held")
    a = ap.parse_args()
    ocean = D.ocean()
    have, _, _ = D.read("gdps_daily")
    whole, _, _ = D.read("gdps_global", D.GLAT.size)
    today = pd.Timestamp.now("UTC").tz_localize(None).normalize()
    new = 0
    for day in pd.date_range(today - pd.Timedelta(days=a.days), today, freq="D"):
        stamp = np.datetime64(day, "D")
        recent = day > today - pd.Timedelta(days=GLOBAL_DAYS)
        if stamp in have and (stamp in whole or not recent):
            continue
        fields = day_fields(day)
        if fields is None:
            print(f"{day:%Y-%m-%d}: not complete on the server", flush=True)
            continue
        fields = downward(fields, ocean)
        D.merged("gdps_daily", [stamp], fields[None, :, D.TROPICS], keep_days=420)
        if recent:
            D.merged("gdps_global", [stamp], fields[None], keep_days=GLOBAL_DAYS)
        new += 1
        w = ocean * np.cos(np.deg2rad(D.LAT))[:, None]
        means = "  ".join(
            f"{p} {float((fields[i, D.TROPICS] * w).sum() / w.sum()):+.0f}" for i, p in enumerate(D.PARTS)
        )
        print(f"{day:%Y-%m-%d}: tropical-ocean means, W/m² downward: {means}", flush=True)
    print(f"{new} new days")
    return 0


if __name__ == "__main__":
    sys.exit(main())
