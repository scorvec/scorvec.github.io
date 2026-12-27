#!/usr/bin/env python3
"""Every strong turbulence reading airliners sent by themselves over a span of months, with a sample of the rest.

DATA. The eddy dissipation rate (EDR, m2/3 s-1) in NOAA's public MADIS aircraft archive, one file an hour, FL200-450
(`high`) or 1,000 ft to FL200 (`low`).
The archive names an aircraft only by a code of its own, which is kept to find faulty sensors.

KEPT. Of each month: every reading of at least KEEP; a share SAMPLE of all readings, whatever their EDR; how many
readings each aircraft sent and how many were strong; and the readings in each box of BOX degrees and LAYER metres.

    python scripts/turbulence/edr_events.py month 202511 --out edr       one month -> edr/202511.npz
    python scripts/turbulence/edr_events.py join --out edr               all of them -> edr/events.npz and a summary
"""

from __future__ import annotations

import argparse
import calendar
import datetime as dt
import gzip
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

MADIS = "https://madis-data.ncep.noaa.gov/madisPublic1/data/archive"
BANDS = dict(high=(6096.0, 13716.0), low=(304.8, 6096.0))  # m of pressure altitude
KEEP, SAMPLE = 0.22, 0.002
STRONG, SEVERE = 0.30, 0.45  # EDR of the events; severe for a large aircraft
BOX, LAYER = 5, 1524.0
NUMBERS = dict(
    time="timeObs", lat="latitude", lon="longitude", alt="altitude", edr="maxEDR", med="medEDR",
    temp="temperature", speed="windSpeed", wdir="windDir", heading="heading",
)  # fmt: skip
NEAR_KM, NEAR_S, NEAR_M = 150.0, 2700.0, 1500.0  # readings this close to one another are one event
FAULTY_SHARE, FAULTY_LEAST = 0.05, 5  # an aircraft with this share of strong readings, and at least so many
JUMPY_SHARE, JUMPY_LEAST = 0.2, 10  # the same of severe ones among its strong ones


def fetch(at):
    """One hour's file, or the reason there is none."""
    url = f"{MADIS}/{at:%Y/%m/%d}/point/acars/netcdf/{at:%Y%m%d_%H}00.gz"
    for attempt in range(4):
        try:
            with urllib.request.urlopen(
                urllib.request.Request(url, headers={"User-Agent": "weather-research"}), timeout=90
            ) as r:
                return at, gzip.decompress(r.read())
        except urllib.error.HTTPError as err:
            if err.code == 404:
                return at, "no file"
            why = f"HTTP {err.code}"
        except Exception as err:  # noqa: BLE001  asked again, then the hour is listed as missing
            why = type(err).__name__
        time.sleep(5 * (attempt + 1))
    return at, why


def read(body, band):
    """The readings with an EDR in a band of heights -> {name: values}, among them `plane`, the archive's code for it."""
    from netCDF4 import Dataset, chartostring

    with Dataset("acars", memory=body) as d:
        got = {k: np.ma.filled(d[v][:].astype(float), np.nan) for k, v in NUMBERS.items() if v in d.variables}
        plane = chartostring(d["en_tailNumber"][:])
    ok = (
        (got["edr"] >= 0)
        & (got["edr"] < 1.5)
        & (got["alt"] >= band[0])
        & (got["alt"] < band[1])
        & np.isfinite(got["lat"])
    )
    return {k: v[ok] for k, v in got.items()} | {"plane": np.char.strip(plane[ok].astype("U12"))}


def boxes(a, band):
    """Counts of the readings by latitude, longitude and height."""
    return np.histogramdd(
        np.column_stack([a["lat"], a["lon"], a["alt"]]),
        bins=(np.arange(-90, 91, BOX), np.arange(-180, 181, BOX), np.arange(band[0], band[1] + LAYER, LAYER)),
    )[0].astype(np.int32)


def month(name, out, band):
    """One month of files -> name.npz."""
    y, m = int(name[:4]), int(name[4:])
    first = dt.datetime(y, m, 1)
    hours = [first + dt.timedelta(hours=h) for h in range(24 * calendar.monthrange(y, m)[1])]
    rng = np.random.default_rng(int(name))
    kept, some, planes, total, missing = [], [], {}, 0, []
    with ThreadPoolExecutor(2) as ex:
        for k in range(0, len(hours), 24):
            for at, body in ex.map(fetch, hours[k : k + 24]):
                if isinstance(body, str):
                    missing.append(f"{at:%d %H} {body}")
                    continue
                a = read(body, band)
                n = a["edr"].size
                if not n:
                    missing.append(f"{at:%d %H} no EDR in it")
                    continue
                strong = a["edr"] >= KEEP - 1e-4
                kept.append({k: v[strong] for k, v in a.items()})
                pick = rng.random(n) < SAMPLE
                some.append({k: v[pick] for k, v in a.items()})
                total = total + boxes(a, band)
                for code, s in ((a["plane"], 0), (a["plane"][strong], 1)):
                    for p, c in zip(*np.unique(code, return_counts=True)):
                        planes.setdefault(p, [0, 0])[s] += int(c)
            print(f"  to {hours[k]:%d %b}: {np.sum(total):,} readings, {len(missing)} hours missing", flush=True)
    save = {f"{p}_{k}": np.concatenate([x[k] for x in g if k in x]) for p, g in (("kept", kept), ("some", some)) for k in [*NUMBERS, "plane"] if any(k in x for x in g)}  # fmt: skip
    codes = sorted(planes)
    np.savez_compressed(
        out / f"{name}.npz",
        **save,
        boxes=total,
        planes=np.array(codes),
        sent=np.array([planes[c] for c in codes]),
        missing=np.array(missing, dtype="U40"),
        hours=len(hours),
    )


def jumpy(plane, edr):
    """Aircraft whose readings of KEEP or more are too often severe: a sensor that jumps, not rough air."""
    codes, at = np.unique(plane, return_inverse=True)
    n, s = np.bincount(at), np.bincount(at, edr >= SEVERE - 1e-4)
    return codes[(s >= JUMPY_LEAST) & (s > JUMPY_SHARE * n)]


def km(la, lo, la1, lo1):
    a, b, c = np.radians(la), np.radians(la1), np.radians(lo - lo1)
    return 6371 * 2 * np.arcsin(np.sqrt(np.sin((a - b) / 2) ** 2 + np.cos(a) * np.cos(b) * np.sin(c / 2) ** 2))


def events(a):
    """Readings close in place, height and time chained into events -> the event of each."""
    order = np.argsort(a["time"])
    t, la, lo, z = (a[k][order] for k in ("time", "lat", "lon", "alt"))
    root = np.arange(t.size)

    def top(i):
        while root[i] != i:
            i = root[i]
        return i

    for i in range(t.size):
        j = np.arange(i + 1, np.searchsorted(t, t[i] + NEAR_S, "right"))
        for q in j[(km(la[i], lo[i], la[j], lo[j]) <= NEAR_KM) & (np.abs(z[j] - z[i]) <= NEAR_M)]:
            root[top(q)] = top(i)
    out = np.empty(t.size, int)
    out[order] = np.unique([top(i) for i in range(t.size)], return_inverse=True)[1]
    return out


def join(out):
    """The months together, aircraft with a faulty sensor set apart, and the strong readings grouped into events."""
    files = sorted(out.glob("[0-9]*.npz"))
    got = [np.load(f) for f in files]
    a = {k: np.concatenate([g[k] for g in got]) for k in got[0].files if k.startswith(("kept_", "some_"))}
    sent = {}
    for g in got:
        for p, (n, s) in zip(g["planes"], g["sent"]):
            q = sent.setdefault(str(p), [0, 0])
            q[0], q[1] = q[0] + int(n), q[1] + int(s)
    faulty = sorted(p for p, (n, s) in sent.items() if s >= FAULTY_LEAST and s > FAULTY_SHARE * n)
    boxed = np.sum([g["boxes"] for g in got], axis=0)
    kept = {k[5:]: v for k, v in a.items() if k.startswith("kept_")}
    faulty = sorted({*faulty, *jumpy(kept["plane"], kept["edr"])})
    bad = np.isin(kept["plane"], faulty)
    good = (kept["edr"] >= STRONG - 1e-4) & ~bad
    strong = {k: v[good] for k, v in kept.items()}
    strong["event"] = events(strong)
    np.savez_compressed(
        out / "events.npz",
        **{f"strong_{k}": v for k, v in strong.items()},
        **a,
        boxes=boxed,
        faulty=np.array(faulty, dtype="U12"),
    )
    print(f"{len(files)} months, {boxed.sum():,} readings from {len(sent):,} aircraft")
    for f, g in zip(files, got):
        print(f"  {f.stem}: {g['boxes'].sum():,} readings, {len(g['missing'])} of {int(g['hours'])} hours missing")
    print(f"aircraft set apart as faulty: {len(faulty)}, with {bad.sum()} of the {bad.size} readings of {KEEP} or more")
    ev, peak = strong["event"], strong["edr"]
    for least in (STRONG, 0.35, 0.40, SEVERE):
        e = ev[peak >= least - 1e-4]
        print(f"EDR {least:.2f} or more: {e.size} readings in {np.unique(e).size} events")
    n = np.unique(ev).size
    planes = np.array([np.unique(strong["plane"][ev == i]).size for i in range(n)])
    print(f"events felt by more than one aircraft: {(planes > 1).sum()} of {n}")
    print("the strongest events, at their peak:")
    order = np.argsort(-peak)
    for i in order[np.sort(np.unique(ev[order], return_index=True)[1])][:40]:
        when = dt.datetime.fromtimestamp(strong["time"][i], dt.UTC)
        print(
            f"  {when:%Y-%m-%d %H:%M}Z  EDR {peak[i]:.2f} (median {strong['med'][i]:.2f})  FL{strong['alt'][i] / 30.48:.0f}"
            f"  {strong['lat'][i]:6.1f} {strong['lon'][i]:7.1f}  {planes[ev[i]]} aircraft"
        )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("what", choices=("month", "join"))
    ap.add_argument("month", nargs="?", help="YYYYMM")
    ap.add_argument("--band", choices=tuple(BANDS), default="high")
    ap.add_argument("--out", default="edr")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    month(a.month, out, BANDS[a.band]) if a.what == "month" else join(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
