#!/usr/bin/env python3
"""Flag near-record soundings for the Skew-T map's "record watch".

For each just-mirrored latest sounding, compute the level indices and compare
them to that station's climatology (climo/{gid}.json) for the same day of year
and synoptic hour (00Z or 12Z). Any index below the 5th or above the 95th
percentile is flagged; a record also needs a long enough reference, a full sounding and a clear margin (REC_MIN_N
and the constants beside it). Writes anomalies.json
{wmo: {dt, flags: [{k, v, pct, sense}]}} into the mirror output, which the map
fetches to color and annotate the anomalous stations.

    python scripts/skewt/flag_anomalies.py SOUNDINGS_DIR CLIMO_DIR OUT.json
"""

from __future__ import annotations

import json
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from quantmet.degdays import doy366

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from build_climo import PCTS, PHYS as CLIMO_PHYS, RD, profile_indices, synoptic_class

STATIONS = HERE.parents[1] / "skewt" / "stations.json"
# Only the indices worth interrupting someone for. PWAT and K-index fire on any
# humid day and would drown the signal; these four actually mark an unusual
# airmass or an unusual amount of instability.
WATCH = ("h500", "thick", "850t", "ecape")
# Variables checked ONLY for actual records (tie/beat the station's stored
# extreme) — they never produce P95 "near record" noise, but a record-humid
# column or record-warm 700 mb is exactly the kind of thing the record map
# should carry. All exist in the climo JSONs.
RECORD_ONLY = ("700t", "500t", "850td", "700td", "pwat", "850spd", "250spd")
# Some indices are only interesting at ONE end. A station with no convective
# energy is in its normal state — "record low ECAPE" is not news, it's just a
# quiet day, and it crowds out the genuinely unstable soundings. Heights,
# thicknesses and 850 mb temperatures matter at both ends (a record-cold airmass
# is as notable as a record-warm one).
HIGH_ONLY = {"ecape", "ship", "850spd", "250spd"}  # a quiet or calm sounding is not news (app.js CLIMO_HIGH_ONLY)
# A value must also be big enough to mean anything. Where an index is almost
# always zero (SHIP in the Arctic; ECAPE over the poles), the percentile is
# computed against a spike at zero and any trace value scores "P99".
FLOOR = {"ecape": 100.0, "ship": 0.5}
LABELS = {
    "h500": "500mb hgt",
    "thick": "1000-500 thick",
    "850t": "850mb T",
    "ecape": "ECAPE",
    "700t": "700mb T",
    "500t": "500mb T",
    "850td": "850mb Td",
    "700td": "700mb Td",
    "pwat": "PWAT",
    "850spd": "850mb wind",
    "250spd": "250mb wind",
}
PHYS = CLIMO_PHYS  # outside these bounds is a data error anywhere on Earth, whatever the station's own envelope says
G = 9.80665

# What a RECORD needs on top of a flag. A station's mark over a few years falls by chance every few weeks (a third of
# the records once flagged came from references under ten station-years), so a record needs ten years of soundings in
# its window (21 days a year) and an all-time record twenty; and it has to beat the old mark by more than the reports'
# own rounding (TEMP heights come in whole decametres), not tie it.
REC_MIN_N, ALL_MIN_N = 210, 420
MARGIN = {"h500": 10.0, "thick": 10.0, "pwat": 1.0, "850spd": 2.0, "250spd": 2.0, "ecape": 100.0}  # others 0.5 degC
MIN_LEVELS = 16  # a standard-levels-only report (the 12-level feeds) sets no records
MAX_GAP = 10000.0  # Pa: no value at a level more than 100 hPa of missing reports is bridged across
HYDRO_TOL = 60.0  # m: a reported 500 hPa height this far from the hydrostatic one is a garbled report
DRY_RH = 5.0  # %: a dewpoint under this humidity is at the sensor's floor, which older sondes could not report
MAX_AGE_H = 36.0  # a station's latest sounding older than this is no longer news


def rh_at(P, T, D, plevel: float) -> float:
    """Relative humidity (%) at plevel (hPa), in ln p between the reporting levels; NaN outside the profile."""
    P, T, D = map(np.asarray, (P, T, D))
    es = lambda k: 6.112 * np.exp(17.67 * (k - 273.15) / (k - 29.65))  # noqa: E731
    rh = 100.0 * es(D) / es(T)
    pv, ok = plevel * 100.0, np.isfinite(rh)  # levels with no dewpoint are skipped, not carried into the answer
    if ok.sum() < 2 or not (P[ok][-1] <= pv <= P[ok][0]):
        return np.nan
    return float(np.interp(-np.log(pv), -np.log(P[ok]), rh[ok]))


def hydrostatic_error(P, T, D, H) -> float:
    """Reported less hydrostatic 500 hPa height (m): the surface height carried up through the profile's own virtual
    temperatures. NaN when the profile does not reach 500 hPa."""
    P, T, D, H = map(np.asarray, (P, T, D, H))
    if P[0] <= 50000 or P[-1] > 50000:
        return np.nan
    e = 611.2 * np.exp(17.67 * (D - 273.15) / (D - 29.65))
    e = np.where(np.isfinite(e), e, 0.0)  # a level with no dewpoint counts as dry: at most a few metres at 500 hPa
    tv, lnp = T / (1 - 0.378 * e / P), np.log(P)
    z = H[0] + np.concatenate([[0.0], np.cumsum(RD * 0.5 * (tv[1:] + tv[:-1]) / G * -np.diff(lnp))])
    at = -np.log(50000.0)
    return float(np.interp(at, -lnp, H) - np.interp(at, -lnp, z))


def parse_csv(text):
    P, T, D, H, W = [], [], [], [], []
    for ln in text.splitlines()[1:]:
        c = ln.split(",")
        if len(c) < 7:
            continue
        try:
            p = float(c[3])
            t = float(c[5])
            dp = float(c[6])
            h = float(c[4])
        except ValueError:
            continue
        if p < 20:
            continue
        try:
            w = float(c[12])
        except (ValueError, IndexError):
            w = np.nan
        P.append(p * 100)
        H.append(h)
        T.append(t + 273.15)
        D.append(dp + 273.15)
        W.append(w)
    return P, T, D, H, W


def pct_of(d, v):
    # The climo sanitizer nulls physically-impossible record min/max entries,
    # so either end may be None: fall back to p1/p99 — percentile
    # scoring still works, and the record-tier logic independently skips
    # slots whose record value is absent.
    lo = d["min"] if d["min"] is not None else d["p"][0]
    hi = d["max"] if d["max"] is not None else d["p"][-1]
    X = [lo] + d["p"] + [hi]
    Y = [0, *PCTS, 100]
    if v <= X[0]:
        return 0.0
    if v >= X[-1]:
        return 100.0
    # scan from the RIGHT so a tied plateau (p75==p90==p95) scores the highest
    # percentile it equals — the left scan under-scored plateau highs to P75
    for i in range(len(X) - 1, 0, -1):
        if v > X[i - 1]:
            f = (v - X[i - 1]) / ((X[i] - X[i - 1]) or 1)
            return Y[i - 1] + min(1.0, f) * (Y[i] - Y[i - 1])
    return 0.0


def climo_tables(climo: dict, dt: str):
    """(table for the sounding's synoptic hour, every hour's table) of a station climatology.

    Format-2 files hold one table per synoptic hour; a launch more than the builder's tolerance from 00Z
    and 12Z, or at an hour the station has no climatology for, gets no table. Older files pool every hour
    in "idx" and are used as they are."""
    hours = climo.get("hr")
    if hours is None:
        t = climo.get("idx") or {}
        return t, [t]
    try:
        cls = synoptic_class(int(dt[11:13]))
    except ValueError:
        cls = None
    return (hours.get(f"{cls:02d}") if cls is not None else None), list(hours.values())


def all_time(tables: list, k: str, sense: str):
    """(value, year) of the station's all-time extreme of index k across every hour's anchors, or None."""
    v, y = ("max", "maxY") if sense == "high" else ("min", "minY")
    marks = [(m, yr) for t in tables if k in t for m, yr in zip(t[k][v], t[k][y]) if m is not None]
    if not marks:
        return None
    return max(marks) if sense == "high" else min(marks)


def ecape_for(sdir: Path, south: list[str]) -> dict:
    """ECAPE per station, from the SAME WebAssembly build the browser runs — so
    the live value and its climatological percentile share identical physics.
    south: the stations south of the equator, where the winds go in mirrored."""
    js = HERE / "ecape_latest.js"
    if not js.exists():
        return {}
    try:
        r = subprocess.run(
            ["node", str(js), str(sdir), *south], capture_output=True, text=True, timeout=300, check=False
        )
    except Exception as e:  # noqa: BLE001
        print(f"  ecape helper unavailable ({repr(e)[:40]})", flush=True)
        return {}
    out = {}
    for ln in r.stdout.splitlines():
        q = ln.split()
        if len(q) == 2:
            try:
                v = float(q[1])
            except ValueError:
                continue
            # the WASM helper returns a ~1e8 missing-value sentinel when a profile is
            # too short for a parcel (truncated soundings ending near 650 hPa): that is
            # "no value", not an implausible one to be logged and skipped downstream
            if np.isfinite(v) and 0.0 <= v < 1.0e5:
                out[q[0]] = v
    print(f"  ECAPE computed for {len(out)} soundings", flush=True)
    return out


def main() -> int:
    sdir, cdir, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    stations = sorted(json.loads(STATIONS.read_text())["stations"], key=lambda s: s.get("y1", 0))
    wmo2gid = {s["id"]: s["gid"] for s in stations}  # a reused WMO index maps to its most recent station
    ecape = ecape_for(sdir, [s["id"] for s in stations if s["id"] and s["la"] < 0])
    manifest = (
        json.loads((sdir.parent / "manifest.json").read_text())
        if (sdir.parent / "manifest.json").exists()
        else {"entries": {}}
    )
    entries = manifest.get("entries", {})

    anomalies, now = {}, datetime.now(UTC)
    for wmo, e in entries.items():
        gid = wmo2gid.get(wmo)
        cf = cdir / f"{gid}.json" if gid else None
        csv = sdir / f"{wmo}.csv"
        if not gid or not cf or not cf.exists() or not csv.exists():
            continue
        try:
            P, T, D, H, W = map(np.asarray, parse_csv(csv.read_text()))
            idx = profile_indices(P, T, D, H, W, max_gap=MAX_GAP)
            climo = json.loads(cf.read_text())
            age_h = (
                now - datetime.strptime(e.get("dt", "")[:16], "%Y-%m-%d %H:%M").replace(tzinfo=UTC)
            ).total_seconds() / 3600
        except Exception:  # noqa: BLE001
            continue
        if age_h > MAX_AGE_H:
            continue
        if abs(hydrostatic_error(P, T, D, H)) > HYDRO_TOL:
            print(f"    {wmo}: 500 hPa height off the hydrostatic one — heights skipped", file=sys.stderr)
            idx = {k: v for k, v in idx.items() if k not in ("h500", "thick", "fzl")}
        # a record needs a full sounding and a climatology of its own synoptic hour
        can_record = len(P) >= MIN_LEVELS and "hr" in climo
        if wmo in ecape:
            idx["ecape"] = ecape[wmo]
        idx = {k: v for k, v in idx.items() if k in WATCH or k in RECORD_ONLY}
        # day-of-year climatology: nearest 5-day anchor to the sounding's date, same synoptic hour
        try:
            dt = datetime.strptime(e.get("dt", "")[:10], "%Y-%m-%d")
            doy = int(doy366([dt])[0]) + 1  # build_climo's 366-slot calendar: 1 March = 61
        except ValueError:
            continue
        anchors = climo.get("doy") or []
        table, tables = climo_tables(climo, e.get("dt") or "")
        if not anchors or not table:
            continue
        s = min(range(len(anchors)), key=lambda i: min(abs(anchors[i] - doy), 366 - abs(anchors[i] - doy)))
        flags, garbled = [], False  # one impossible value condemns the sounding: its other values share the fault
        for k, v in idx.items():
            A = table.get(k)
            if not A or not A["p"][s] or A["p"][s][0] is None or A["n"][s] < 30:
                continue
            d = {"p": A["p"][s], "min": A["min"][s], "max": A["max"][s]}
            pct = pct_of(d, v)
            # A degenerate tail is not an anomaly. ECAPE is zero on almost every
            # Antarctic sounding, so a zero there sits at the MEDIAN — but a naive
            # percentile calls it P0 and flags a "record low". Require the value to
            # be genuinely separated from the bulk: below p5 AND strictly below p25
            # (or above p95 AND strictly above p75).
            pp = A["p"][s]
            if k in PHYS and not (PHYS[k][0] <= v <= PHYS[k][1]):
                print(f"    {wmo} {k}: {v:.1f} physically implausible — skipped", file=sys.stderr)
                garbled = garbled or k not in FLOOR  # the parcel helper's sentinel says nothing of the profile
                continue
            if k in FLOOR and v < FLOOR[k]:
                continue  # too small to be news
            if pct >= 95 and not (pp[6] > pp[4]):
                continue  # distribution is a spike
            low_ok = (
                pct <= 5
                and v < pp[3]  # p[3] = 25th percentile
                and k not in HIGH_ONLY
            )
            high_ok = pct >= 95 and v > pp[5]  # p[5] = 75th percentile
            if low_ok or high_ok:
                # An actual record (clears the stored extreme by its margin) is a
                # different claim from "P100": rounding used to promote P99.6
                # to "P100 high", which reads as a record when the value was
                # 15 m short of one. Non-records now cap at P99; records carry
                # the mark they broke. The all-time envelope is exact — every
                # sounding lands inside some ±10-day anchor window of its hour,
                # so the max over anchors and hours IS the station's all-time
                # extreme.
                # A "record" that beats the station's ALL-HISTORY extreme by
                # several tail-widths is almost certainly corrupt source data,
                # not weather (Reno published a 6224 m 500-hPa height — 230 m
                # over its all-time max). Each side is fenced by its own tail.
                if k not in FLOOR:
                    up, down = max(pp[8] - pp[4], 1.0), max(pp[4] - pp[0], 1.0)  # p99 − p50, p50 − p1
                    mxa = A["max"][s]
                    mna = A["min"][s]
                    if (mxa is not None and v > mxa + 3.0 * up) or (mna is not None and v < mna - 3.0 * down):
                        print(
                            f"    {wmo} {k}: {v:.1f} beyond plausibility fence "
                            f"(env [{mna},{mxa}], spans {down:.1f}/{up:.1f}) — skipped",
                            file=sys.stderr,
                        )
                        garbled = True
                        continue
                rec = None
                mx, mn = A["max"][s], A["min"][s]
                nrec = A.get("nr", A["n"])[s]  # the soundings behind the records: every year, not the ranking's 30
                by = MARGIN.get(k, 0.5)
                ok = can_record and nrec >= REC_MIN_N
                if k in ("850td", "700td") and low_ok and rh_at(P, T, D, int(k[:3])) < DRY_RH:
                    ok = False
                if ok and high_ok and mx is not None and v >= mx + by:
                    rec = {"t": "high", "prev": mx, "y": A["maxY"][s]}
                    at = all_time(tables, k, "high")
                    if nrec >= ALL_MIN_N and v >= at[0] + by:
                        rec.update(tier="all", prev=at[0], y=at[1])
                elif ok and low_ok and mn is not None and v <= mn - by:
                    rec = {"t": "low", "prev": mn, "y": A["minY"][s]}
                    at = all_time(tables, k, "low")
                    if nrec >= ALL_MIN_N and v <= at[0] - by:
                        rec.update(tier="all", prev=at[0], y=at[1])
                if k in RECORD_ONLY and not rec:
                    continue  # these only speak when a record falls
                f = {
                    "k": k,
                    "lab": LABELS.get(k, k),
                    "v": round(v, 1),
                    "pct": 100 if rec else min(99, round(pct)),
                    "sense": "high" if pct >= 95 else "low",
                }
                if rec:
                    f["rec"] = rec
                flags.append(f)
        if garbled:
            print(f"    {wmo}: an impossible value in the sounding — none of it flagged", file=sys.stderr)
        elif flags:
            flags.sort(key=lambda f: abs(f["pct"] - 50), reverse=True)
            anomalies[wmo] = {"dt": e.get("dt", ""), "flags": flags}

    out.write_text(json.dumps(anomalies, separators=(",", ":")))
    print(f"  flagged {len(anomalies)} near-record stations", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
