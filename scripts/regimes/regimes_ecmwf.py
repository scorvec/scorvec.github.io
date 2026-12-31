#!/usr/bin/env python3
"""Weather-regime labels from AIFS-ENS and IFS-ENS members, days 1-15, and AIFS-SUBS members, days 1-46 - the ECMWF half of the multi-model regime view
(2026-09-28). NO NEW DOWNLOADS: it reads the 500 hPa height files the stratosphere jobs already fetch from the
Google mirror into the shared store cache, and does nothing if they are not there.

  aifs   strat.yml (light job): wave_maps.py's 50 perturbed members of z at 500/100/10 hPa and polarcap.py's
         control at the same levels, daily steps 0-360 h -> 51 members
  ifs    strat-ifs.yml (heights job): the shared IFS-ENS gh file (ifs_ens.spec_gh), all 50 perturbed members (open data
         has no IFS control on pressure levels), daily steps 0-360 h -> 50 members

00Z cycles only (day d = the UTC day init + d - 1 = the mean of the 00Z fields at steps 24(d-1) and 24d, so every day
is a whole UTC day, as the GEPS/GEFS days are). Each field is box-averaged to the 2.5 deg NCEP grid (regime_core.box25)
and taken as an anomaly against the ERA5 1991-2020 day-of-year climatology (data/era5_z500_clim.npz) - the base the
regimes are defined on (NCEP R1 1991-2020 anomalies; the two reanalyses' anomalies agree far more closely than their
means do). Neither of the two has an open reforecast, so the drift cannot be removed the GEPS/GEFS way. Instead each run
archives its ensemble-mean zonal-mean anomaly by latitude and lead in each sector
(assets/regimes/data/regimes_drift_<model>.json); the lead-dependent drift is the mean over past runs of [lead-L
forecast - the day-1 forecast of the run started on that valid day], and it is subtracted, shrunk by n / (n + 10), at
the leads with >= 10 verified pairs. Until then the members are used as they come, and the JSON says so.

Then the same classification as every other model (regime_core: 5-day running mean along the lead, the set of each
valid day's season, "no regime" below pattern correlation 0.25) -> assets/regimes/data/regimes_members_<model>.json.

  aifssubs  ECMWF's AIFS-SUBS (beta), run off this repository to day 46: the members' 500 hPa heights arrive already
         on the 2.5 deg grid (--npz, from release aifs-subs-run; aifs-subs.yml). The model's days are its 00Z states
         from day 1 on, so day d is the mean of the states that bound it and day 1, which would need the analysis, is
         the state at its end. Its drift is not removed: in its own hindcast that did not help.

    python scripts/regimes/regimes_ecmwf.py --model aifs --date 20260928 --time 00
    python scripts/regimes/regimes_ecmwf.py --model aifssubs --date 20261221 --npz aifssubs_z500_20261221.npz
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO / "scripts" / "ecmwf"))
import regime_core as RC

G0 = 9.80665
NDAYS = {"aifs": 15, "ifs": 15, "aifssubs": 46}
MAX_AGE = {"aifs": 2, "ifs": 2, "aifssubs": 3}  # days a run stays in the multi-model view
OUT = REPO / "assets" / "regimes" / "data"
DRIFT_MIN, DRIFT_K, DRIFT_KEEP = 10, 10.0, 60
LABEL = {"aifs": "AIFS-ENS", "ifs": "IFS-ENS", "aifssubs": "AIFS-SUBS"}


def files(model, date, time):
    """The cached GRIB files holding member z500 for this cycle; nothing is fetched."""
    import store as E

    cyc = E.Cycle(date, time)
    steps = tuple(E.STEPS)
    if model == "aifs":  # the 50 perturbed members from the wave maps' file, the control from the polar cap's
        got = [E.path(cyc, E.Spec("aifs-ens", k, "z", "pl", (500, 100, 10), steps)) for k in ("pf", "cf")]
        return [p for p in got if p.exists()]
    sys.path.insert(0, str(REPO / "scripts" / "strat"))
    import ifs_ens as IE

    p = E.path(cyc, IE.spec_gh())
    return [p] if p.exists() else []


def read_z500(paths):
    """{(member, step): (73, 144) height in m on the 2.5 deg grid (box mean at read time: 50 members x 16 steps at
    0.25 deg would be 6.6 GB)}."""
    import eccodes as ec

    out = {}
    for p in paths:
        with open(p, "rb") as f:
            while True:
                h = ec.codes_grib_new_from_file(f)
                if h is None:
                    break
                try:
                    if int(ec.codes_get(h, "level")) != 500 or ec.codes_get(h, "shortName") not in ("z", "gh"):
                        continue
                    ni, nj = ec.codes_get(h, "Ni"), ec.codes_get(h, "Nj")
                    assert abs(ec.codes_get(h, "latitudeOfFirstGridPointInDegrees") - 90.0) < 1e-6
                    v = ec.codes_get_values(h).reshape(nj, ni)
                    lon0 = ec.codes_get(h, "longitudeOfFirstGridPointInDegrees") % 360.0
                    v = np.roll(v, int(np.rint(lon0 / (360.0 / ni))), axis=1)
                    if ec.codes_get(h, "shortName") == "z":
                        v = v / G0
                    num = int(ec.codes_get(h, "number")) if ec.codes_get(h, "dataType") != "cf" else 0
                    out[(num, int(ec.codes_get(h, "step")))] = RC.box25(v, 360.0 / ni)
                finally:
                    ec.codes_release(h)
    return out


def daily_grib(model, date, time, nd):
    """(nd, members, 73, 144) daily-mean height from the cycle's cached files, each day the mean of the 00Z fields
    that bound it; None (with a warning) when the files or enough complete members are missing."""
    paths = files(model, date, time)
    if not paths:
        print(f"::warning::{LABEL[model]} {date} {time}Z: no cached 500 hPa member file - regimes skipped")
        return None
    fields = read_z500(paths)
    steps = [24 * k for k in range(nd + 1)]
    members = [m for m in sorted({m for m, _ in fields}) if all((m, s) in fields for s in steps)]
    if len(members) < 10:
        print(f"::warning::{LABEL[model]}: only {len(members)} complete members - regimes skipped")
        return None
    z = np.full((nd, len(members), 73, 144), np.nan)
    for j, m in enumerate(members):
        b = np.stack([fields[(m, s)] for s in steps])  # (nd + 1, 73, 144)
        z[:, j] = 0.5 * (b[:-1] + b[1:])
    return z


def daily_reduced(path, nd):
    """(nd, members, 73, 144) from a file of members' 00Z heights on the 2.5 deg grid at days 1..nd (packed:
    z = offset + q / scale)."""
    f = np.load(path)
    b = float(f["offset"]) + f["q"][:, :nd].astype("float64") / float(f["scale"])  # (members, nd, 73, 144)
    z = np.concatenate([b[:, :1], 0.5 * (b[:, :-1] + b[:, 1:])], axis=1)
    return z.transpose(1, 0, 2, 3)


def era5_clim(dates):
    z = np.load(RC.DATA / "era5_z500_clim.npz")
    c, nh = z["coef"].astype("float64"), int(z["nharm"])
    # the harmonics are fitted on the 366-slot calendar (29 Feb its own slot) when the file records it; a file built
    # before that indexes by the plain day of year, and its own mapping is the one that matches its coefficients
    cal366 = "calendar" in z.files
    out = []
    for d in dates:
        t = 2 * np.pi * ((RC.doy(d) if cal366 else d.timetuple().tm_yday) - 1) / 366.0
        x = [1.0] + [f(h * t) for h in range(1, nh + 1) for f in (np.cos, np.sin)]
        out.append(np.tensordot(np.array(x), c, 1))  # (37, 144): 90N .. 0
    return np.stack(out)


def zonal_profile(anom_mean, sk):
    """(days, 73, 144) ensemble-mean anomaly -> (days, lat) sector zonal mean."""
    sec, _, _ = RC.sector_cut(anom_mean, RC.SECTORS[sk])
    return sec.mean(-1)


def drift_table(arch, init, nd):
    """{sk: (drift (days, lat), n (days,))} from the archived runs verified by later runs' day 1."""
    runs = arch.get("runs", {})
    out = {}
    for sk in RC.SECTORS:
        acc, n = None, np.zeros(nd)
        for d0, r in runs.items():
            if sk not in r:
                continue
            f = np.array(r[sk], dtype="float64")  # (days, lat)
            for L in range(1, f.shape[0]):
                v = (RC.parse_date(d0) + dt.timedelta(days=L)).strftime("%Y%m%d")
                if v >= init.strftime("%Y%m%d") or v not in runs or sk not in runs[v]:
                    continue
                if acc is None:
                    acc = np.zeros((nd, f.shape[1]))
                acc[L] += f[L] - np.array(runs[v][sk], dtype="float64")[0]
                n[L] += 1
        if acc is not None:
            out[sk] = (acc / np.maximum(n, 1)[:, None], n)
    return out


def member_anoms(z, days):
    """(days, M, 73, 144) heights -> anomalies from the ERA5 normal; NaN south of the equator (unused)."""
    an = np.full(z.shape, np.nan)
    an[:, :, :37] = z[:, :, :37] - era5_clim(days)[:, None]  # (days, 37, 144) normal, 90N .. 0
    return an


def without_drift(sec, drift):
    """A sector's anomalies (days, M, lat, lon) less its entry of drift_table, shrunk, at the leads with enough pairs
    -> (anomalies, {leads corrected, pairs per lead} or None)."""
    if drift is None:
        return sec, None
    d, n = drift
    ok = n >= DRIFT_MIN
    if ok.any():
        sec = sec - ((n / (n + DRIFT_K))[:, None] * d * ok[:, None])[:, None, :, None]
    return sec, {"leads_corrected": [int(i + 1) for i in np.flatnonzero(ok)], "pairs": [int(x) for x in n]}


def archived_drift(model, date, an, out):
    """This run's ensemble-mean profiles added to the model's archive -> (drift_table of the runs in it, their number)."""
    arch_p = out / f"regimes_drift_{model}.json"
    try:
        arch = json.loads(arch_p.read_text())
    except Exception:  # noqa: BLE001
        arch = {"runs": {}}
    with np.errstate(invalid="ignore"):
        mean = an.mean(1)  # SH rows stay NaN (unused)
    arch["runs"][date] = {sk: np.round(zonal_profile(mean, sk), 1).tolist() for sk in RC.SECTORS}
    keep = sorted(arch["runs"])[-DRIFT_KEEP:]
    arch["runs"] = {k: arch["runs"][k] for k in keep}
    arch["note"] = (
        "per 00Z run: ensemble-mean 500 hPa anomaly (m, vs ERA5 1991-2020) averaged over each regime sector's "
        "longitudes, by lead day (rows, day 1 first) and latitude (80N -> 20N, 2.5 deg); regimes_ecmwf.py"
    )
    arch_p.write_text(json.dumps(arch, separators=(",", ":")))
    return drift_table(arch, RC.parse_date(date), len(an)), len(keep)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=tuple(LABEL))
    ap.add_argument("--date", required=True)
    ap.add_argument("--time", default="00")
    ap.add_argument("--npz", help="aifssubs: the run's members, reduced where it was made")
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()
    if a.time != "00":
        print(f"  {a.time}Z cycle: regimes use the 00Z cycles only (whole UTC days) - skipped")
        return 0
    nd = NDAYS[a.model]
    z = daily_reduced(a.npz, nd) if a.model == "aifssubs" else daily_grib(a.model, a.date, a.time, nd)
    if z is None:
        return 0
    nd = len(z)  # a reduced run may hold fewer days
    n_mem = z.shape[1]
    init = RC.parse_date(a.date)
    days = [init + dt.timedelta(days=d) for d in range(nd)]
    an = member_anoms(z, days)
    del z
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    # AIFS-SUBS has a hindcast (scripts/aifssubs/drift_test.py): taking its 500 hPa drift off did not improve the years
    # left out of it, so nothing is removed
    table, held = ({}, 0) if a.model == "aifssubs" else archived_drift(a.model, a.date, an, out)
    applied = {}
    labs, strong = {}, {}
    for sk, spec in RC.SECTORS.items():
        sec, done = without_drift(RC.sector_cut(an, spec)[0], table.get(sk))  # (days, M, lat, lon)
        if done is not None:
            applied[sk] = done
        v = RC.running_partial(sec, RC.SMOOTH, axis=0)
        nd, nm = v.shape[:2]
        ref = RC.Ref()
        lab, _ = ref.classify_dated(v.reshape(nd * nm, *v.shape[2:]), np.repeat(days, nm), sk)
        labs[sk] = lab.reshape(nd, nm)
        strong[sk] = ref.classify_series(v, days, sk)
    drift_note = (
        "lead-dependent drift removed (zonal mean by latitude, shrunk n/(n+10)) at the leads with >= 10 verified "
        "runs: " + "; ".join(f"{sk} days {v['leads_corrected']}" for sk, v in applied.items() if v["leads_corrected"])
        if any(v["leads_corrected"] for v in applied.values())
        else "model drift not removed: removing it did not improve its hindcast"
        if a.model == "aifssubs"
        else f"no drift correction yet (accruing: {held} archived runs, needs 10 verified pairs per lead)"
    )
    rec = RC.members_record(
        a.model,
        LABEL[a.model],
        init,
        n_mem,
        days,
        labs,
        notes=(
            "ECMWF AIFS-SUBS v0.1 (beta), run for this site from ECMWF IFS open-data analyses, 00Z; not an ECMWF forecast"
            if a.model == "aifssubs"
            else f"ECMWF {LABEL[a.model]} open data (Google Cloud mirror), 00Z"
        )
        + f"; anomalies vs ERA5 1991-2020; {drift_note}",
        max_age_days=MAX_AGE[a.model],
        strong_by_sector=strong,
    )
    rec["drift"] = {"applied": applied, "note": drift_note}
    (out / f"regimes_members_{a.model}.json").write_text(json.dumps(rec))
    ref = RC.Ref()
    for sk in RC.SECTORS:
        P = RC.family_probs(ref, sk, labs[sk], days)
        print(
            f"  {LABEL[a.model]} {sk}: {n_mem} members; "
            + "  ".join(f"wk{w['w0'] // 7 + 1} " + "/".join(f"{p * 100:.0f}" for p in w["p"]) for w in RC.weekly(P))
        )
    print(f"  -> {out / f'regimes_members_{a.model}.json'}; {drift_note}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
