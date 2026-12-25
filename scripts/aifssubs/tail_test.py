#!/usr/bin/env python3
"""Whether AIFS-SUBS makes days of extreme heating demand as often as they happen: the test of the tail risk.

    python tail_test.py read --ref DIR --out series.npz     (DIR: aifssubs_degdays_fit.npz, aifssubs_drift_t2m.npz)
    python tail_test.py score --ref DIR --series series.npz --out tail_test.json

`read` takes both members of every hindcast start day by day (hindcast.py daily) to national gas-weighted heating degree
days as aifs_degdays.py does, the model's drift removed, and ERA5's own temperatures of the same days the same way.
`score` sets them beside CPC's record of the same dates, all as departures in the standard deviations of aifs_ddtail.py:

  spread   the standard deviation of the daily departures over CPC's
  days     the share of days at least --sigmas from normal, cold and warm
  spells   the share of members, and of winters, with at least one such day in the period
  ERA5     the same from ERA5: what the step from 00 UTC temperatures to CPC's daily mean does without any forecast

Each with the scatter MISS of that step added and without. Ranges are 95 %, from resampling winters, hindcast and record
together. The hindcast's twenty years are a small sample of severe winters, so its spells are also set beside those of
the start dates in every winter of the record ("all winters"), each resampled on its own. Starts before the fit's first winter have no record and are left out.
"""

from __future__ import annotations

import argparse
import io
import json
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "gefs"), str(HERE.parent / "lib")]
import aifs_ddtail as T
import degdays_fit as F
import drift_test as DT
from hindcast import STARTS, YEARS, member_days
from reduce import US_BOX

DAILY = DT.RELEASE.replace("hindcast-v1", "hindcast-daily-v1")
PERIODS = {
    "days 1-7": (1, 7),
    "days 8-14": (8, 14),
    "days 15-28": (15, 28),
    "days 29-44": (29, 44),
    "days 1-44": (1, 44),
}
MISS_DRAWS = 40
DRAWS = 2000


class Arrays(dict):
    """Arrays read out of a file, as member_days asks for them."""

    files = property(list)


def arrays(url, names) -> Arrays:
    with zipfile.ZipFile(io.BufferedReader(DT.Remote(url), 1 << 20)) as z:
        held = set(z.namelist())
        return Arrays({n: np.load(io.BytesIO(z.read(f"{n}.npy"))) for n in names if f"{n}.npy" in held})


def heating(kelvin, days, fit):
    """National GWHDD from 00 UTC temperatures (..., lead day, division): the last day has none, nothing closing it."""
    t = (kelvin - 273.15) * 1.8 + 32.0
    return F.national(F.apply(fit["coef"], t[..., :-1, :], t[..., 1:, :], days[:-1]), fit, fit["sd"])[0]


def read(a):
    fit, table = (np.load(Path(a.ref) / f"aifssubs_{n}.npz") for n in ("degdays_fit", "drift_t2m"))
    drift = dict(zip(table["starts"].astype(str), table["t2m"].astype("float64")))
    cells = lambda x: x[..., *US_BOX].reshape(*x.shape[:-2], -1)[..., fit["cell"]]  # noqa: E731
    valid, at = DT.valid()
    era5 = cells(DT.observed("t2m", valid))
    print(f"ERA5: {len(valid)} days", flush=True)

    def one(job):
        i, md, k, y = job
        days = arrays(f"{DAILY}hcd_{md}_{y}.npz", ("m0_t2m", "m1_t2m"))
        held = {} if "m1_t2m" in days else arrays(f"{DT.RELEASE}hc_{md}_{y}.npz", ("d_t2m",))
        when = valid[at[i, k]]
        return (
            heating(cells(member_days(days, held, "t2m") - drift[md]), when, fit),
            heating(era5[at[i, k]].astype("float64"), when, fit),
            when[:-1].strftime("%Y%m%d").to_numpy().astype("U8"),
            "m1_t2m" in days,
        )

    jobs = [(i, md, k, y) for i, md in enumerate(STARTS) for k, y in enumerate(YEARS)]
    with ThreadPoolExecutor(8) as pool:
        model, truth, days, both = zip(*pool.map(one, jobs))
    np.savez_compressed(
        a.out,
        start=np.array([j[1] for j in jobs]),
        year=np.array([j[3] for j in jobs]),
        model=np.stack(model),
        era5=np.stack(truth),
        days=np.stack(days),
        both=np.array(both),
    )
    print(f"{len(jobs)} starts, both members run again in {sum(both)}")


def rates(z, lead, level) -> dict:
    """{measure: each start's value} of departures z (draw or member axes ..., start, day)."""
    z = z[..., lead]
    over = tuple(range(z.ndim - 2))
    out = {"square": (z**2).mean((*over, -1)), "mean": z.mean((*over, -1))}
    for side, (sign, _) in T.SIDES.items():
        hit = sign * z >= level
        out |= {f"{side} days": hit.mean((*over, -1)), f"{side} spells": hit.any(-1).mean(over)}
    return out


def every_winter(record, sign, level, lead):
    """The share of the start dates with a spell in each winter of the record."""
    out = []
    for w in range(1991, 2021):
        first = [pd.Timestamp(f"{w if md > '0701' else w + 1}-{md[:2]}-{md[2:]}") for md in STARTS]
        z = np.stack([record.z.reindex(pd.date_range(d, periods=lead.stop + 1)[1:]).to_numpy() for d in first])
        if not np.isfinite(z).all():
            sys.exit(f"winter {w}: the record has gaps")
        out.append((sign * z[:, lead] >= level).any(-1).mean())
    return np.array(out)


def score(a):
    s = np.load(a.series)
    record = T.Record(np.load(Path(a.ref) / "aifssubs_degdays_fit.npz"))
    fit = record.fit
    cpc = pd.Series(fit["national"][:, 0], pd.to_datetime(fit["days"]))
    days = pd.DatetimeIndex(s["days"].ravel())
    shape = s["days"].shape
    truth = cpc.reindex(days).to_numpy().reshape(shape)
    ok = np.isfinite(truth).all(1)
    norm, sigma = T.DD.normal(fit, days)[:, 0].reshape(shape), record.sigma(days).reshape(shape)
    std = lambda x: ((x - norm) / sigma)[..., ok, :]  # noqa: E731
    first = days[:: shape[1]][ok]
    winter = np.where(first.month >= 7, first.year, first.year - 1)
    rng = np.random.default_rng(0)
    model = np.moveaxis(s["model"], 1, 0)
    print(f"{ok.sum()} of {len(ok)} starts have a record, {len(set(winter))} winters")
    miss = s["era5"][ok] - truth[ok]
    print(f"ERA5 through the fit less CPC: mean {miss.mean():+.2f}, sd {miss.std():.2f}, scatter added {T.MISS}")
    noise = lambda x: x + rng.normal(0, T.MISS, (MISS_DRAWS, *x.shape))  # noqa: E731
    sets = {
        "record": std(truth),
        "hindcast": std(noise(model)),
        "hindcast, no scatter": std(model),
        "ERA5": std(noise(s["era5"])),
        "ERA5, no scatter": std(s["era5"]),
    }
    names = np.unique(winter)
    pick = rng.integers(0, len(names), (DRAWS, len(names)))
    count = np.stack([(pick == k).sum(1) for k in range(len(names))], 1)[:, np.searchsorted(names, winter)]

    def drawn(x):  # the mean over the starts, and over those of every resampled set of winters
        return x.mean(), (count * x).sum(1) / count.sum(1)

    out = {"starts": int(ok.sum()), "winters": len(names), "sigmas": a.sigmas, "periods": {}}
    for period, (lo, hi) in PERIODS.items():
        got = {k: rates(z, slice(lo - 1, hi), a.sigmas) for k, z in sets.items()}
        was = {m: drawn(v) for m, v in got["record"].items()}
        rows = {}
        for k, v in got.items():
            row = {}
            for m, x in v.items():
                now, draws = drawn(x)
                if m == "square":
                    row["spread"] = [now / was[m][0], *np.percentile(draws / was[m][1], (2.5, 97.5))]
                    row["spread"] = [round(float(q) ** 0.5, 3) for q in row["spread"]]
                elif k == "record":
                    row[m] = [round(float(q), 4) for q in (now, *np.percentile(draws, (2.5, 97.5)))]
                else:
                    row[m] = [round(float(now), 4)]
                    row[f"{m}, less record"] = [
                        round(float(q), 4) for q in (now - was[m][0], *np.percentile(draws - was[m][1], (2.5, 97.5)))
                    ]
            rows[k] = row
        rows["all winters"] = {}
        for side, (sign, _) in T.SIDES.items():
            x = every_winter(record, sign, a.sigmas, slice(lo - 1, hi))
            now, draws = drawn(got["hindcast"][f"{side} spells"])
            other = x[rng.integers(0, len(x), (DRAWS, len(x)))].mean(1)
            rows["all winters"] |= {
                f"{side} spells": [round(float(q), 4) for q in (x.mean(), *np.percentile(other, (2.5, 97.5)))],
                f"{side} spells, hindcast less all winters": [
                    round(float(q), 4) for q in (now - x.mean(), *np.percentile(draws - other, (2.5, 97.5)))
                ],
            }
        out["periods"][period] = rows
        print(f"\n{period}")
        for k, row in rows.items():
            print(f"  {k:22s} " + "  ".join(f"{m} {v}" for m, v in row.items()))
    Path(a.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    q = sub.add_parser("read")
    q.set_defaults(run=read)
    q = sub.add_parser("score")
    q.add_argument("--series", required=True)
    q.add_argument("--sigmas", type=float, default=T.SIGMAS)
    q.set_defaults(run=score)
    for q in sub.choices.values():
        q.add_argument("--ref", required=True, help="the directory of the degree-day fit and the temperature's drift")
        q.add_argument("--out", required=True)
    a = p.parse_args()
    a.run(a)
