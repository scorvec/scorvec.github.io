#!/usr/bin/env python3
"""The seasonal models' Nino-3.4 hindcasts, reduced for the day-length outlook's skill test (aam_page.outlook).

Offline, from the C3S hindcast GRIBs the ENSO forecasts keep (scripts/sst/data/c3s/hindcast/<centre>_<system>_<MM>_n34.grib:
sea-surface temperature on the Nino-3.4 box, every member, start months 1993-2016, lead months 1-6 with lead 1 the
start month). Nothing is downloaded. Per system, start month and lead the ensemble mean is turned into an anomaly from
the other years' mean (so a year never sits in its own normal); a centre with two systems is averaged first, then the
centres. Output: data/reference/lod_outlook_hindcast.csv (start, year, lead, n34, centres).

    python build_lod_outlook_hindcast.py
"""

from __future__ import annotations

import re
from pathlib import Path

import eccodes
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
HC = HERE.parents[2] / "scripts" / "sst" / "data" / "c3s" / "hindcast"
OUT = HERE.parent / "data" / "reference" / "lod_outlook_hindcast.csv"
SYSTEMS = {  # the ENSO forecasts' centres and the systems their hindcasts are held under
    "ecmwf": ("51",),
    "ukmo": ("610",),
    "meteo_france": ("9",),
    "ncep": ("2",),
    "eccc": ("4", "5"),
}


def box_means(path: Path) -> dict:
    """{(year, lead): ensemble mean of the box-mean SST} of one hindcast file."""
    acc: dict = {}
    with open(path, "rb") as fh:
        while (h := eccodes.codes_grib_new_from_file(fh)) is not None:
            try:
                key = "indexingDate" if eccodes.codes_is_defined(h, "indexingDate") else "dataDate"  # lagged starts
                v = eccodes.codes_get_values(h)
                k = (eccodes.codes_get_long(h, key) // 10000, eccodes.codes_get_long(h, "forecastMonth"))
                acc.setdefault(k, []).append(float(v[v < 9000].mean()))
            finally:
                eccodes.codes_release(h)
    return {k: float(np.mean(v)) for k, v in acc.items()}


def main() -> int:
    rows = []
    for centre, systems in SYSTEMS.items():
        for system in systems:
            for f in sorted(HC.glob(f"{centre}_{system}_??_n34.grib")):
                start = int(re.search(r"_(\d\d)_n34", f.name).group(1))
                rows += [(centre, system, start, y, lead, v) for (y, lead), v in box_means(f).items()]
    t = pd.DataFrame(rows, columns=["centre", "system", "start", "year", "lead", "sst"])
    g = t.groupby(["centre", "system", "start", "lead"]).sst
    t["n34"] = t.sst - (g.transform("sum") - t.sst) / (g.transform("count") - 1)
    by_centre = t.groupby(["centre", "start", "year", "lead"]).n34.mean().reset_index()
    out = by_centre.groupby(["start", "year", "lead"]).n34.agg(n34="mean", centres="count").reset_index()
    out["n34"] = out.n34.round(3)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT, index=False)
    print(
        f"wrote {OUT} ({len(out)} rows: start months {sorted(map(int, out.start.unique()))}, {out.year.min()}-{out.year.max()})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
