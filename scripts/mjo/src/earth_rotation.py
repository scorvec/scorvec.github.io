#!/usr/bin/env python3
"""Length of day from the IERS and the atmosphere's share of it from GFZ, as one small daily table.

Sources (fetched in Actions, never on a laptop):
  IERS Rapid Service / Prediction Centre finals2000A.data (1992 onward + a year of predictions): UT1-UTC per day
      from Bulletin A, flagged I (observed) or P (predicted), and from Bulletin B, the IERS final values (the
      space-geodetic combination, about a month behind). Bulletin A's combination took in atmospheric angular
      momentum until February 2010 (now only its predictions do), so the test against the atmosphere uses Bulletin B.
  GFZ ESMGFZ effective atmospheric angular momentum functions (ECMWF operational analysis, 3-hourly, one file a
      year, inverted barometer over the oceans, atmospheric tides removed): chi3 mass and motion terms
  With --water, GFZ's mass-conserving ESMGFZ v2 set from its own server, refreshed on Mondays: atmosphere (AAM) and
      ocean (OAM, 3-hourly), land water (HAM, LISFLOOD, daily) and the barystatic sea level that returns to the ocean
      the water and air that leave the land (SLAM, daily, from the sea-level equation)

Length of day (excess over 86 400 s) is minus the rate of UT1-UTC, from centred differences over two days after
leap seconds are taken out. The zonal Earth tides are removed from UT1 first (IERS Conventions 2010, chapter 8,
RG_ZONT2: 62 terms, periods 5 days to 18.6 years), so the tide-free day length is the rate of UT1R.
The atmosphere's day length is 86 400 s x (chi3 mass + chi3 motion): the effective functions already carry the
Love-number factors (0.756 mass, 0.998 motion).

    python src/earth_rotation.py --out ../data/reference/earth_rotation.csv.gz
-> date, flag (I/P), lod (ms, raw), lod_tf (ms, tide-free, Bulletin A), lod_b (ms, tide-free, Bulletin B),
   atm_mass, atm_motion (ms, GFZ daily means; anomalies on 2003-2014)
   and, beside it, lod_prediction_archive.csv.gz: each day's Bulletin A prediction (the file keeps only the newest),
   issue (its last observed day), date, lead (days after issue), lod_tf (ms), for leads 0-PRED_LEADS
    python src/earth_rotation.py --water --out ../data/reference/earth_rotation_water.csv.gz
-> date, atm_mass, atm_motion, ocn_mass, ocn_motion, hyd_mass, hyd_motion, slam_mass (ms, ESMGFZ v2 daily means)
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts") / "lib"))
from webget import get_text

FINALS_URLS = (
    "https://datacenter.iers.org/data/10/finals2000A.data",
    "https://maia.usno.navy.mil/ser7/finals2000A.data",
)
PRED_LEADS = 20  # days of each Bulletin A prediction kept, for scoring against the IFS-ENS day-length forecast
GFZ_URL = "https://datacenter.iers.org/products/geofluids/atmosphere/eamf/GGFC2010/GFZ/ESMGFZ_AAM_v1.0_03h_{year}.asc"
GFZ_FIRST = 1992  # the IERS series starts in 1992
ESM_URL = "https://esmdata.gfz.de/files/GGFC/angular-momentum/{p}/ESMGFZv20/ESMGFZ_{p}_{v}_{step}_{year}.asc"
# the ESMGFZ v2 set: column prefix -> (product, version, time step, values a day)
WATER = {
    "atm": ("AAM", "v2.0", "03h", 8),
    "ocn": ("OAM", "v2.0", "03h", 8),
    "hyd": ("HAM", "v2.3", "24h", 1),
    "slam": ("SLAM", "v2.0", "24h", 1),
}
DAY_S = 86400.0
MJD_J2000 = 51544.5

# RG_ZONT2 (IERS Conventions 2010, Table 8.1): multipliers of l, l', F, D, Omega, then the UT1 sine and cosine
# (1e-4 s) and the LOD cosine and sine (1e-5 s) coefficients. The omega columns are not needed here.
ZONT2 = np.array(
    [
        [1, 0, 2, 2, 2, -0.0235, 0.0000, 0.2617, 0.0000],
        [2, 0, 2, 0, 1, -0.0404, 0.0000, 0.3706, 0.0000],
        [2, 0, 2, 0, 2, -0.0987, 0.0000, 0.9041, 0.0000],
        [0, 0, 2, 2, 1, -0.0508, 0.0000, 0.4499, 0.0000],
        [0, 0, 2, 2, 2, -0.1231, 0.0000, 1.0904, 0.0000],
        [1, 0, 2, 0, 0, -0.0385, 0.0000, 0.2659, 0.0000],
        [1, 0, 2, 0, 1, -0.4108, 0.0000, 2.8298, 0.0000],
        [1, 0, 2, 0, 2, -0.9926, 0.0000, 6.8291, 0.0000],
        [3, 0, 0, 0, 0, -0.0179, 0.0000, 0.1222, 0.0000],
        [-1, 0, 2, 2, 1, -0.0818, 0.0000, 0.5384, 0.0000],
        [-1, 0, 2, 2, 2, -0.1974, 0.0000, 1.2978, 0.0000],
        [1, 0, 0, 2, 0, -0.0761, 0.0000, 0.4976, 0.0000],
        [2, 0, 2, -2, 2, 0.0216, 0.0000, -0.1060, 0.0000],
        [0, 1, 2, 0, 2, 0.0254, 0.0000, -0.1211, 0.0000],
        [0, 0, 2, 0, 0, -0.2989, 0.0000, 1.3804, 0.0000],
        [0, 0, 2, 0, 1, -3.1873, 0.2010, 14.6890, 0.9266],
        [0, 0, 2, 0, 2, -7.8468, 0.5320, 36.0910, 2.4469],
        [2, 0, 0, 0, -1, 0.0216, 0.0000, -0.0988, 0.0000],
        [2, 0, 0, 0, 0, -0.3384, 0.0000, 1.5433, 0.0000],
        [2, 0, 0, 0, 1, 0.0179, 0.0000, -0.0813, 0.0000],
        [0, -1, 2, 0, 2, -0.0244, 0.0000, 0.1082, 0.0000],
        [0, 0, 0, 2, -1, 0.0470, 0.0000, -0.2004, 0.0000],
        [0, 0, 0, 2, 0, -0.7341, 0.0000, 3.1240, 0.0000],
        [0, 0, 0, 2, 1, -0.0526, 0.0000, 0.2235, 0.0000],
        [0, -1, 0, 2, 0, -0.0508, 0.0000, 0.2073, 0.0000],
        [1, 0, 2, -2, 1, 0.0498, 0.0000, -0.1312, 0.0000],
        [1, 0, 2, -2, 2, 0.1006, 0.0000, -0.2640, 0.0000],
        [1, 1, 0, 0, 0, 0.0395, 0.0000, -0.0968, 0.0000],
        [-1, 0, 2, 0, 0, 0.0470, 0.0000, -0.1099, 0.0000],
        [-1, 0, 2, 0, 1, 0.1767, 0.0000, -0.4115, 0.0000],
        [-1, 0, 2, 0, 2, 0.4352, 0.0000, -1.0093, 0.0000],
        [1, 0, 0, 0, -1, 0.5339, 0.0000, -1.2224, 0.0000],
        [1, 0, 0, 0, 0, -8.4046, 0.2500, 19.1647, 0.5701],
        [1, 0, 0, 0, 1, 0.5443, 0.0000, -1.2360, 0.0000],
        [0, 0, 0, 1, 0, 0.0470, 0.0000, -0.1000, 0.0000],
        [1, -1, 0, 0, 0, -0.0555, 0.0000, 0.1169, 0.0000],
        [-1, 0, 0, 2, -1, 0.1175, 0.0000, -0.2332, 0.0000],
        [-1, 0, 0, 2, 0, -1.8236, 0.0000, 3.6018, 0.0000],
        [-1, 0, 0, 2, 1, 0.1316, 0.0000, -0.2587, 0.0000],
        [1, 0, -2, 2, -1, 0.0179, 0.0000, -0.0344, 0.0000],
        [-1, -1, 0, 2, 0, -0.0855, 0.0000, 0.1542, 0.0000],
        [0, 2, 2, -2, 2, -0.0573, 0.0000, 0.0395, 0.0000],
        [0, 1, 2, -2, 1, 0.0329, 0.0000, -0.0173, 0.0000],
        [0, 1, 2, -2, 2, -1.8847, 0.0000, 0.9726, 0.0000],
        [0, 0, 2, -2, 0, 0.2510, 0.0000, -0.0910, 0.0000],
        [0, 0, 2, -2, 1, 1.1703, 0.0000, -0.4135, 0.0000],
        [0, 0, 2, -2, 2, -49.7174, 0.4330, 17.1056, 0.1490],
        [0, 2, 0, 0, 0, -0.1936, 0.0000, 0.0666, 0.0000],
        [2, 0, 0, -2, -1, 0.0489, 0.0000, -0.0154, 0.0000],
        [2, 0, 0, -2, 0, -0.5471, 0.0000, 0.1670, 0.0000],
        [2, 0, 0, -2, 1, 0.0367, 0.0000, -0.0108, 0.0000],
        [0, -1, 2, -2, 1, -0.0451, 0.0000, 0.0082, 0.0000],
        [0, 1, 0, 0, -1, 0.0921, 0.0000, -0.0167, 0.0000],
        [0, -1, 2, -2, 2, 0.8281, 0.0000, -0.1425, 0.0000],
        [0, 1, 0, 0, 0, -15.8887, 0.1530, 2.7332, 0.0263],
        [0, 1, 0, 0, 1, -0.1382, 0.0000, 0.0225, 0.0000],
        [1, 0, 0, -1, 0, 0.0348, 0.0000, -0.0053, 0.0000],
        [2, 0, -2, 0, 0, -0.1372, 0.0000, -0.0079, 0.0000],
        [-2, 0, 2, 0, 1, 0.4211, 0.0000, -0.0203, 0.0000],
        [-1, 1, 0, 1, 0, -0.0404, 0.0000, 0.0008, 0.0000],
        [0, 0, 0, 0, 2, 7.8998, 0.0000, 0.1460, 0.0000],
        [0, 0, 0, 0, 1, -1617.2681, 0.0000, -14.9471, 0.0000],
    ]
)
# Delaunay arguments l, l', F, D, Omega (IERS 2010 FUNDARG, Simon et al. 1994): arcsec polynomials in T
FUNDARG = np.array(
    [
        [485868.249036, 1717915923.2178, 31.8792, 0.051635, -0.00024470],
        [1287104.79305, 129596581.0481, -0.5532, 0.000136, -0.00001149],
        [335779.526232, 1739527262.8478, -12.7512, -0.001037, 0.00000417],
        [1072260.70369, 1602961601.2090, -6.3706, 0.006593, -0.00003169],
        [450160.398036, -6962890.5431, 7.4722, 0.007702, -0.00005939],
    ]
)
ARCSEC = np.pi / 648000.0


def zonal_tides(mjd) -> tuple[np.ndarray, np.ndarray]:
    """(dUT1 in s, dLOD in s) of the zonal Earth tides at `mjd` (RG_ZONT2; T in Julian centuries of TT, where the
    69 s TT-UTC offset is far below the shortest 5-day period)."""
    t = (np.atleast_1d(np.asarray(mjd, dtype=np.float64)) - MJD_J2000) / 36525.0
    powers = np.stack([t**k for k in range(5)])  # (5, n)
    args = np.mod(FUNDARG @ powers, 1296000.0) * ARCSEC  # (5 arguments, n)
    arg = ZONT2[:, :5] @ args  # (62, n)
    dut = (ZONT2[:, 5:6] * np.sin(arg) + ZONT2[:, 6:7] * np.cos(arg)).sum(0) * 1e-4
    dlod = (ZONT2[:, 7:8] * np.cos(arg) + ZONT2[:, 8:9] * np.sin(arg)).sum(0) * 1e-5
    return dut, dlod


def num(ln: str, a: int, b: int) -> float:
    """The float in columns a+1..b of a fixed-width line, NaN where blank or missing."""
    try:
        return float(ln[a:b])
    except ValueError:
        return np.nan


def parse_finals(text: str) -> pd.DataFrame:
    """finals2000A rows with a Bulletin A UT1-UTC: mjd (cols 8-15), flag I/P (col 58), UT1-UTC in s (cols 59-68), the
    Bulletin A LOD in ms where it is filled (cols 80-86) and the Bulletin B UT1-UTC in s where it is (cols 155-165)."""
    rows = []
    for ln in text.splitlines():
        if len(ln) < 68 or ln[57] not in "IP":
            continue
        try:
            mjd, ut = float(ln[7:15]), float(ln[58:68])
        except ValueError:
            continue
        rows.append((mjd, ln[57], ut, num(ln, 79, 86), num(ln, 154, 165)))
    cols = ["mjd", "flag", "ut1utc", "lod_a", "ut1utc_b"]
    df = pd.DataFrame(rows, columns=cols).drop_duplicates("mjd").sort_values("mjd")
    if len(df) < 1000 or not np.allclose(np.diff(df.mjd), 1.0):
        raise ValueError(f"finals2000A: {len(df)} rows, or not one per day")
    return df.reset_index(drop=True)


def day_length(df: pd.DataFrame) -> pd.DataFrame:
    """Raw and tide-free length of day (ms over 86 400 s) from UT1-UTC, by centred differences over two days, so the
    day length dated d is the mean rotation rate from 00 UTC on d-1 to 00 UTC on d+1. A leap second moves UT1-UTC up
    by 1 s; those steps (found in Bulletin A, the same days in Bulletin B) come out before differencing."""
    ut = df.ut1utc.to_numpy()
    step = np.diff(ut)
    leaps = np.concatenate([[0.0], np.cumsum(np.where(step > 0.5, 1.0, 0.0))])
    dut, _ = zonal_tides(df.mjd.to_numpy())
    u = ut - leaps  # continuous UT1 - TAI + const
    ub = df.ut1utc_b.to_numpy() - leaps
    out = df[["mjd", "flag", "lod_a"]].copy()
    for name, x in (("lod", u), ("lod_tf", u - dut), ("lod_b", ub - dut)):
        v = np.full(len(x), np.nan)
        v[1:-1] = -(x[2:] - x[:-2]) / 2.0 * 1e3
        out[name] = v
    out["date"] = pd.to_datetime(out.mjd - 40587.0, unit="D").dt.normalize()  # MJD 40587 = 1970-01-01
    return out


def parse_eam(text: str, prefix: str = "atm", per_day: int = 8) -> pd.DataFrame:
    """Daily means of an ESMGFZ file's chi3 mass term (z of the mass term, field 8) and motion term (field 11, where the
    file has one), as day length in ms, on days with all `per_day` values: columns <prefix>_mass[, <prefix>_motion]."""
    rows = []
    for ln in text.splitlines():
        c = ln.split()
        if len(c) < 8 or not (c[0].isdigit() and len(c[0]) == 4):
            continue
        try:
            rows.append(
                (pd.Timestamp(int(c[0]), int(c[1]), int(c[2])), float(c[7]), float(c[10]) if len(c) >= 11 else np.nan)
            )
        except ValueError:
            continue
    df = pd.DataFrame(rows, columns=["date", f"{prefix}_mass", f"{prefix}_motion"])
    if df[f"{prefix}_motion"].isna().all():
        df = df.drop(columns=f"{prefix}_motion")
    g = df.groupby("date")
    full = g.size() == per_day
    return g.mean()[full] * DAY_S * 1e3


def fetch_years(have: pd.DataFrame | None, today: pd.Timestamp, url: str, parse, recheck: set) -> pd.DataFrame | None:
    """One product's days: the years missing from `have` (fewer than 365 days), less the complete ones, plus `recheck`."""
    years = set(range(GFZ_FIRST, today.year + 1))
    if have is not None and len(have):
        done = {y for y, n in have.groupby(have.index.year).size().items() if n >= 365}
        years -= done - recheck
    parts = [] if have is None else [have]
    name = url.rsplit("/", 1)[-1].replace("_{year}", "")
    for y in sorted(years):
        try:
            parts.append(parse(get_text(url.format(year=y), timeout=120)))
            print(f"  {name} {y}: {len(parts[-1])} days")
        except Exception as e:  # noqa: BLE001
            print(f"  {name} {y}: not fetched ({repr(e)[:80]})")
    if not parts:
        return None
    out = pd.concat(parts)
    return out[~out.index.duplicated(keep="last")].sort_index()


def fetch_gfz(have: pd.DataFrame | None, today: pd.Timestamp) -> pd.DataFrame:
    """GFZ days: years missing from `have` once, the current year (and the last one in early January) every run."""
    return fetch_years(have, today, GFZ_URL, parse_eam, {today.year, (today - pd.Timedelta(days=20)).year})


def archive_prediction(lod: pd.DataFrame, path: Path) -> None:
    """Append this copy's Bulletin A prediction of the tide-free day length (leads 0 to PRED_LEADS days after its last
    observed day; lead 0 already leans on the first predicted UT1). A newer copy of the same issue replaces it."""
    issue = lod.index[lod.flag == "I"][-1]
    p = lod.lod_tf[issue : issue + pd.Timedelta(days=PRED_LEADS)].dropna()
    new = pd.DataFrame({"issue": issue, "date": p.index, "lead": (p.index - issue).days, "lod_tf": p.to_numpy()})
    if path.exists():
        old = pd.read_csv(path, parse_dates=["issue", "date"])
        new = pd.concat([old[old.issue != issue], new])
    new.sort_values(["issue", "lead"]).to_csv(
        path, index=False, date_format="%Y-%m-%d", float_format="%.4f", compression={"method": "gzip", "mtime": 0}
    )
    print(f"  Bulletin A prediction of {issue:%Y-%m-%d} archived: {new.issue.nunique()} issues in {path.name}")


def update(out: Path) -> int:
    old = None
    if out.exists():
        old = pd.read_csv(out, parse_dates=["date"]).set_index("date")
    text = None
    for url in FINALS_URLS:
        try:
            text = get_text(url, timeout=90)
            print(f"IERS finals2000A.data from {url}")
            break
        except Exception as e:  # noqa: BLE001
            print(f"  {url}: {repr(e)[:80]}")
    if text is None:
        print("::warning::no IERS finals2000A.data: earth_rotation keeps its last copy")
        return 1
    lod = day_length(parse_finals(text)).set_index("date")
    a = lod.lod_a.notna() & lod.lod.notna()
    rms = float(np.sqrt(np.mean((lod.lod[a] - lod.lod_a[a]) ** 2))) if a.any() else np.nan
    print(
        f"  {len(lod)} days {lod.index[0]:%Y-%m-%d}..{lod.index[-1]:%Y-%m-%d}, observed to "
        f"{lod.index[lod.flag == 'I'][-1]:%Y-%m-%d}; UT1-rate LOD vs Bulletin A LOD: rms {rms:.3f} ms over {int(a.sum())}"
    )
    if not rms < 0.1:
        raise SystemExit("day length from UT1-UTC disagrees with the Bulletin A LOD column")
    b = lod.lod_b.notna() & lod.lod_tf.notna() & (lod.flag == "I")
    if b.sum() < 365:
        raise SystemExit(f"finals2000A: Bulletin B day length on only {int(b.sum())} days")
    recent = lod[b].iloc[-1000:]  # a misread column shows as a large difference from Bulletin A
    rms_b = float(np.sqrt(np.mean((recent.lod_b - recent.lod_tf) ** 2)))
    print(
        f"  Bulletin B {lod.index[b][0]:%Y-%m-%d}..{lod.index[b][-1]:%Y-%m-%d}; vs Bulletin A, last 1000 days: rms {rms_b:.4f} ms"
    )
    if not rms_b < 0.1:
        raise SystemExit("Bulletin B day length disagrees with Bulletin A")
    today = pd.Timestamp.now(tz="UTC").tz_localize(None).normalize()
    gfz_old = old[["atm_mass", "atm_motion"]].dropna() if old is not None else None
    gfz = fetch_gfz(gfz_old, today)
    df = lod[["flag", "lod", "lod_tf", "lod_b"]].join(gfz, how="outer")
    df = df[df.index >= pd.Timestamp(GFZ_FIRST, 1, 1)]
    out.parent.mkdir(parents=True, exist_ok=True)
    df.reset_index().rename(columns={"index": "date"}).to_csv(
        out, index=False, date_format="%Y-%m-%d", float_format="%.4f", compression={"method": "gzip", "mtime": 0}
    )
    print(f"wrote {out}: {len(df)} days, GFZ to {gfz.index[-1]:%Y-%m-%d}")
    archive_prediction(lod, out.with_name("lod_prediction_archive.csv.gz"))
    return 0


def update_water(out: Path) -> int:
    """The ESMGFZ v2 table: every product's complete years once; on Mondays (and the first run) the incomplete ones,
    as the current year grows and GFZ publishes land water and sea level for the last (about a year behind)."""
    today = pd.Timestamp.now(tz="UTC").tz_localize(None).normalize()
    old = pd.read_csv(out, parse_dates=["date"]).set_index("date") if out.exists() else None
    if old is not None and today.dayofweek != 0:
        print(f"{out.name}: refreshed on Mondays")
        return 0
    parts = []
    for prefix, (prod, ver, step, per_day) in WATER.items():
        cols = [c for c in (old.columns if old is not None else []) if c.startswith(prefix + "_")]
        have = old[cols].dropna(how="all") if cols else None
        url = ESM_URL.format(p=prod, v=ver, step=step, year="{year}")
        got = fetch_years(have, today, url, lambda t, k=prefix, n=per_day: parse_eam(t, k, n), set())
        if got is None:
            print(f"::warning::ESMGFZ {prod} {ver}: nothing fetched; {out.name} keeps its last copy")
            return 1
        parts.append(got)
    df = pd.concat(parts, axis=1).sort_index()
    df = df[df.index >= pd.Timestamp(GFZ_FIRST, 1, 1)]
    out.parent.mkdir(parents=True, exist_ok=True)
    df.reset_index().rename(columns={"index": "date"}).to_csv(
        out, index=False, date_format="%Y-%m-%d", float_format="%.5f", compression={"method": "gzip", "mtime": 0}
    )
    last = {k: df[f"{k}_mass"].last_valid_index() for k in WATER}
    print(f"wrote {out}: {len(df)} days; last day " + ", ".join(f"{k} {d:%Y-%m-%d}" for k, d in last.items()))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--water", action="store_true", help="the ESMGFZ v2 atmosphere, ocean, land water and sea level")
    a = ap.parse_args()
    return update_water(Path(a.out)) if a.water else update(Path(a.out))


if __name__ == "__main__":
    sys.exit(main())
