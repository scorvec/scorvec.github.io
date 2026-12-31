#!/usr/bin/env python3
"""A blend of the sea-surface temperature records of sst_records.py, weighed by how each follows the moorings.

fit     Each record's monthly means are set against the TAO/TRITON moorings' (PMEL; 1 m, 8S-9N across the Pacific) in
        the record's cell at each mooring. A record's error is its departure from its own mean for the calendar month
        at the mooring, less the mooring's from its own: a constant offset, as between the temperature of a skin and
        of the water a metre down, does not count. The weights are those of least error variance for a weighted mean
        whose weights add to 1 and are none below 0, from the records' error covariances. They are fitted on the even
        years and scored on the odd, and the other way round, against the plain mean of the records and each record
        alone.

        Most of the records take the moorings in, so they are not an independent truth: a record that leans on them
        harder scores better here than it would elsewhere.

blend   WEIGHTS are that fit's over 2003-2026 (68 moorings, 10,434 months): on the years held out its error against
        the moorings was 0.137 °C, the plain mean's 0.192 and the best single record's 0.141. `blend` is the weighted
        mean of the records' anomalies, the weights shared again among the records that have the month.

  python scripts/sst/sst_blend.py fit --ref DIR --to DIR [--first 2003]
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path

import numpy as np
import sst_records as R
from scipy.optimize import nnls

RECORDS = ("oisst", "ersst6", "ersst5", "cobe2", "hadisst", "hadsst4", "cmc", "mur")
WEIGHTS = {"cmc": 0.593, "mur": 0.288, "cobe2": 0.052, "oisst": 0.042, "ersst6": 0.025}
LEAST = 0.5  # of the weight a month needs among its records
ARRAY = (137, 265, -8, 9)  # the moorings' reach: west, east, south, north
SPAN = 5  # years of moorings asked for at a time
ENOUGH = 60  # months a mooring needs with every record


def blend(anomalies: dict) -> float:
    """The weighted mean of the records' anomalies ({record: value}, NaN or absent where a record has none); no
    number where the records present hold less than LEAST of the weight."""
    have = {k: w for k, w in WEIGHTS.items() if np.isfinite(anomalies.get(k, np.nan))}
    if sum(have.values()) < LEAST:
        return float("nan")
    return float(sum(w * anomalies[k] for k, w in have.items()) / sum(have.values()))


def moorings(first: int, last: dt.date) -> dict:
    """{(longitude, latitude, month): mean} of the array from a year on, a few years at a time."""
    out = {}
    for year in range(first, last.year + 1, SPAN):
        end = min(dt.date(year + SPAN - 1, 12, 31), last)
        out |= R.buoy_months(dt.date(year, 1, 1), end, ARRAY)
        print(f"moorings {year}-{end.year}: {len(out)} months so far", flush=True)
    return out


def paired(ref: Path, buoys: dict, names) -> tuple:
    """(months, mooring number, the moorings' departures, the records' (record, sample)) where every record has the
    mooring's month; departures are from each one's own mean for the calendar month over those samples at that
    mooring, for moorings with ENOUGH of them."""
    cells = {}
    for name in names:
        z = R.load(ref / f"{name}.npz")
        cells[name] = ({m: k for k, m in enumerate(z["months"])}, z["sst"], z["lat"], z["lon"])
    rows = []
    for (x, y, month), v in buoys.items():
        got = []
        for at, sst, lat, lon in cells.values():
            j, i = np.abs(lat - y).argmin(), np.abs(lon - x).argmin()
            got.append(sst[at[month], j, i] if month in at else np.nan)
        if np.isfinite(got).all():
            rows.append((month, x, y, v, *got))
    months = np.array([r[0] for r in rows])
    place = np.unique([f"{r[1]} {r[2]}" for r in rows], return_inverse=True)[1]
    values = np.array([r[3:] for r in rows], float)
    cal = np.array([int(m[5:]) for m in months])
    keep = np.zeros(len(rows), bool)
    for p in np.unique(place):
        here = place == p
        if here.sum() >= ENOUGH:
            keep |= here
            for c in range(1, 13):
                q = here & (cal == c)
                values[q] -= values[q].mean(axis=0)
    return months[keep], place[keep], values[keep, 0], values[keep, 1:].T


def weights(errors) -> np.ndarray:
    """The weights, none below 0 and adding to 1, of the weighted mean of least error variance, from the records'
    errors (record, sample)."""
    n = errors.shape[0]
    big = 1e3 * np.sqrt(np.mean(errors**2))
    w, _ = nnls(np.vstack([errors.T, np.full((1, n), big)]), np.r_[np.zeros(errors.shape[1]), big])
    return w / w.sum()


def rms(x) -> float:
    return float(np.sqrt(np.mean(x**2)))


def fit(ref: Path, first: int, names=RECORDS) -> dict:
    last = dt.datetime.now(dt.UTC).date()
    months, place, buoy, records = paired(ref, moorings(first, last), names)
    errors = records - buoy
    year = np.array([int(m[:4]) for m in months])
    out = dict(
        records=list(names),
        first=first,
        samples=int(buoy.size),
        moorings=int(np.unique(place).size),
        rms={n: round(rms(e), 4) for n, e in zip(names, errors)},
        correlation=np.round(np.corrcoef(errors), 3).tolist(),
        weights=dict(zip(names, np.round(weights(errors), 3).tolist())),
        halves=[],
    )
    for name, train in (("fitted on even years", year % 2 == 0), ("fitted on odd years", year % 2 == 1)):
        w = weights(errors[:, train])
        test = errors[:, ~train]
        out["halves"].append(
            dict(
                name=name,
                weights=dict(zip(names, np.round(w, 3).tolist())),
                blend=round(rms(w @ test), 4),
                plain=round(rms(test.mean(axis=0)), 4),
                alone={n: round(rms(e), 4) for n, e in zip(names, test)},
            )
        )
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["fit"])
    ap.add_argument("--ref", type=Path, required=True)
    ap.add_argument("--to", type=Path, required=True)
    ap.add_argument("--first", type=int, default=2003, help="the first year: MUR starts in September 2002")
    a = ap.parse_args()
    a.to.mkdir(parents=True, exist_ok=True)
    got = {"all": fit(a.ref, a.first), "long": fit(a.ref, 1991, [n for n in RECORDS if n != "mur"])}
    (a.to / "blend_fit.json").write_text(json.dumps(got, indent=1))
    print(json.dumps(got, indent=1))


if __name__ == "__main__":
    main()
