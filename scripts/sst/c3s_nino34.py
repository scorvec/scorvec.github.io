#!/usr/bin/env python3
"""C3S multi-model ENSO seasonal forecast — Niño-3.4 and relative Niño-3.4.

Every member of the Copernicus Climate Change Service (C3S) multi-system seasonal ensemble, as the monthly anomaly of
two indices, written to assets/sst/data/enso_forecast.json for the ENSO forecasts page (stills_seasonal.py draws it):

  Niño-3.4  — the traditional Niño-3.4 SST anomaly. Its 3-month running mean is the
              ONI.
  rNiño-3.4 — the Relative Niño-3.4 anomaly (CPC/ECMWF): the Niño-3.4 anomaly minus
              the 20°S–20°N tropical-mean anomaly, rescaled per calendar month by
              σ(ONI)/σ(relative) so it stays in °C on ONI's thresholds. Its 3-month
              running mean is the RONI. This removes the background tropical warming
              that inflates the traditional index.

Each model is anomalized against its own 1993–2016 hindcast (drift/bias removed), putting all centres on one scale.

To keep every centre on the SAME initialization month, the issue is resolved by
quorum: the most recent month for which at least QUORUM models have published (so
the chart never flips to a new month on the back of a single early centre, and
never silently mixes issues).

Two area-subsets are pulled per model: the small Niño-3.4 box at FINE resolution
(1°, 11×51 cells) and the broad 20°S–20°N band at COARSE resolution (5°) for the
tropical mean — so the headline index is properly sampled while the band average,
where 5° is ample, keeps the lagged burst ensembles out of the big-request MARS
queue and within memory. Each model's hindcast climatology (Niño-3.4 and tropical
mean, per start-month, per lead) is cached in c3s_nino34_clim.csv (committed), so
only a never-seen start-month pays the reforecast download. The RONI rescale reuses
roni_sigma.json (the site's OISST-derived σ(ONI)/σ(relative), CPC/ECMWF method).

Data: CDS `seasonal-monthly-single-levels`, sea_surface_temperature, monthly_mean.
Requires a CDS API key (.cdsapirc, or CDSAPI_URL/CDSAPI_KEY).

  python c3s_nino34.py                 # latest issue (by quorum), all models
  python c3s_nino34.py --issue 202606  # specific issue
"""

from __future__ import annotations

import pyproj  # noqa: F401  before eccodes (c3s_grib): c3s_ref, imported later, brings pyproj (libproj double-free trap)
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

import c3s_grib

HERE = Path(__file__).resolve().parent
SITE_ROOT = Path(os.environ["SST_SITE_ROOT"]).resolve() if os.environ.get("SST_SITE_ROOT") else HERE.parents[1]
ASSETS = SITE_ROOT / "assets" / "sst"
DATA = HERE / "data" / "c3s"
CLIM_PATH = HERE / "c3s_nino34_clim.csv"  # committed cache (per model, start-month, lead) — v2 dual-res
SIGMA_PATH = HERE / "roni_sigma.json"  # RONI σ(ONI)/σ(relative) per calendar month

DATASET = "seasonal-monthly-single-levels"
# TWO area/grid requests per model, so each index is sampled at the right scale:
#   Niño-3.4  — a small box (10°×50°); pulled FINE (1°, 11×51 = 561 cells). At 5°
#               the box collapses to 3 latitude rows (−5/0/+5) × 11 lon = 33 cells,
#               too coarse for the headline index — hence the dedicated fine pull.
#   tropical  — the 20°S–20°N band (for the relative index's tropical mean); pulled
#               COARSE (5°). A 40°-wide band mean is a heavy area-average, so 5° is
#               ample, and it keeps the lagged burst ensembles (NCEP/UKMO), whose
#               (number × init × step) hypercube would peak ~22 GB RAM at 1° over the
#               whole band, down to ~6 GB. Resolution bias cancels in the
#               forecast−hindcast anomaly (both sampled identically). The two requests
#               share an identical member/init/step structure, so the per-member
#               Niño-3.4 (fine) and tropical mean (coarse) pair element-for-element.
AREA_N34, GRID_N34 = [5, -170, -5, -120], [1.0, 1.0]  # Niño-3.4 box, fine
AREA_TROP, GRID_TROP = [20, -180, -20, 180], [5.0, 5.0]  # 20°S–20°N band, coarse
LEADS = ["1", "2", "3", "4", "5", "6"]
MAXLEAD = 6
CLIM_YEARS = [str(y) for y in range(1993, 2017)]  # C3S common hindcast period
N34_LAT, N34_LON = (-5, 5), (-170, -120)  # Niño-3.4 in −180..180 longitude
TROP_LAT = (-20, 20)  # tropical mean, all longitudes
QUORUM = 4  # models needed to accept an issue month, of the 5 the plume keeps (enso_models.EXCLUDE_SYSTEMS)

# (centre, system, label, colour) — the C3S systems of the ENSO plume and of every C3S
# card on seasonal.html (the stratosphere products keep their own lists). CMCC (35) and
# JMA had no recent data as of 2026-07 and are omitted; add them back here if/when they
# return. BoM ACCESS-S2 is not used anywhere (poor ENSO skill and drift).
MODELS = [
    ("ecmwf", "51", "ECMWF SEAS5", "#d62728"),
    ("ukmo", "610", "UKMO GloSea6", "#1f77b4"),
    ("meteo_france", "9", "Météo-France 9", "#2ca02c"),
    ("dwd", "22", "DWD GCFS2", "#9467bd"),
    ("ncep", "2", "NCEP CFSv2", "#ff7f0e"),
    # CanSIPS is a TWO-model ensemble: the CDS carries its components as
    # separate systems (4 = GEM5-NEMO, 5 = CanESM5, 20 members each). Each is
    # anomalized against its own hindcast, then MERGED below into one 40-member
    # CanSIPS — either alone is only half the ensemble.
    ("eccc", "4", "ECCC GEM5-NEMO", "#8c564b"),
    ("eccc", "5", "ECCC CanESM5", "#8c564b"),
]


_QUEUE = {"by": time.time() + 30 * 60}  # epoch s: when this process stops waiting for a place in the CDS queue


def queue_budget(minutes: float) -> None:
    """This process's requests wait for a place in the CDS queue until `minutes` from now (30 unless set)."""
    _QUEUE["by"] = time.time() + 60 * minutes


def cds_fetch(dataset: str, req: dict, dest: Path, label: str, force: bool = False) -> bool:
    """One CDS request → dest, the one way every C3S script fetches (cds_seq.retrieve): a request an earlier run left
    in the CDS queue is taken over, one the CDS holds in its cache comes at once, and any other waits its turn on the
    key, then for a place in the CDS queue, until the queue budget ends. False when the CDS has no such data, the
    request failed or it found no place in time (left for a later run). force: fetch over a file already held."""
    if dest.exists() and dest.stat().st_size > 0 and not force:
        return True
    from c3s_ref import guard_fetch  # CDS downloads run in GitHub Actions only (c3s.yml)
    from cds_seq import retrieve

    guard_fetch("Copernicus CDS")
    new = dest.with_name(dest.name + ".new") if force else dest
    ok = retrieve(dataset, req, new, label, start_by=_QUEUE["by"], probe=True)
    if ok and force:
        new.replace(dest)
    return ok


def _retrieve(centre, system, years, month, dest: Path, area, grid) -> bool:
    """Area-subset SST retrieval → dest. False when the CDS has no such data or the request did not come (skip)."""
    req = {
        "originating_centre": centre,
        "system": system,
        "variable": "sea_surface_temperature",
        "product_type": "monthly_mean",
        "year": list(years),
        "month": month,
        "leadtime_month": LEADS,
        "area": area,
        "grid": grid,
        "data_format": "grib",
    }
    return cds_fetch(DATASET, req, dest, f"{centre}/{system} {month}")


def _box_series(path: Path, lat_rng, lon_rng, keys=("number", "dataDate", "dataTime", "forecastMonth")) -> dict:
    """{(number, start date, start time, lead): cosine-weighted box mean in °C} for one GRIB, NaN
    where the box has no finite point (the key is the message's values of `keys`). Read message by
    message (c3s_grib: NCEP's lagged ensemble is a ~6 GB hypercube per file through cfgrib); lead =
    `forecastMonth`, 1 = the issue month."""
    out, box = {}, None
    for m, v, g in c3s_grib.messages(path, keys):
        if box is None:  # one grid per request
            lat, lon = np.meshgrid(g.lat, (g.lon + 180.0) % 360.0 - 180.0, indexing="ij")
            box = (lat >= lat_rng[0]) & (lat <= lat_rng[1])
            if lon_rng is not None:
                box &= (lon >= lon_rng[0]) & (lon <= lon_rng[1])
            w = np.cos(np.deg2rad(lat))
        ok = box & np.isfinite(v)
        key = tuple(m[k] for k in keys)
        out[key] = float(w[ok] @ v[ok] / w[ok].sum()) - 273.15 if ok.any() else np.nan
    return out


def _members_by_lead(n34_path: Path, trop_path: Path):
    """{lead(1..MAXLEAD) → (n34_arr, trop_arr)} in °C — PAIRED, element-aligned.

    Niño-3.4 comes from the FINE (1°) box file, the tropical mean from the COARSE (5°) band file.
    Both requests hold the same (member, start, lead) messages and pair by that key; a member
    counts at a lead only where both means are finite (needed for the per-member relative index).
    Members are ordered by (number, start) at every lead."""
    n34 = _box_series(n34_path, N34_LAT, N34_LON)
    trop = _box_series(trop_path, TROP_LAT, None)
    if n34.keys() != trop.keys():
        raise ValueError(f"N34 (1°) and tropical (5°) files hold different messages: {len(n34)} vs {len(trop)}")
    out = {}
    for L in range(1, MAXLEAD + 1):
        keys = sorted(k for k in n34 if k[3] == L and np.isfinite(n34[k]) and np.isfinite(trop[k]))
        if keys:
            out[L] = (np.array([n34[k] for k in keys]), np.array([trop[k] for k in keys]))
    return out


# ── hindcast climatology (per model, per start-month), cached ─────────────────
def _load_clim() -> pd.DataFrame:
    if CLIM_PATH.exists():
        return pd.read_csv(CLIM_PATH)
    return pd.DataFrame(columns=["model", "month", "lead", "clim_n34", "clim_trop"])


def _clim_rows(df, model, month):
    sub = df[(df.model == model) & (df.month == month)].sort_values("lead")
    if len(sub) < MAXLEAD:
        return None
    n = sub.set_index("lead")["clim_n34"].reindex(range(1, MAXLEAD + 1)).values
    t = sub.set_index("lead")["clim_trop"].reindex(range(1, MAXLEAD + 1)).values
    return (n, t) if np.isfinite(n).all() and np.isfinite(t).all() else None


def _save_clim(model, month, clim_n34, clim_trop):
    df = _load_clim()
    df = df[~((df.model == model) & (df.month == month))]
    rows = pd.DataFrame(
        {
            "model": model,
            "month": month,
            "lead": range(1, MAXLEAD + 1),
            "clim_n34": np.round(clim_n34, 4),
            "clim_trop": np.round(clim_trop, 4),
        }
    )
    df = pd.concat([df, rows], ignore_index=True).sort_values(["model", "month", "lead"])
    tmp = CLIM_PATH.with_suffix(".tmp.csv")
    df.to_csv(tmp, index=False)
    os.replace(tmp, CLIM_PATH)


def climatology(model, centre, system, month):
    """(clim_n34[lead], clim_trop[lead]) for a model & start-month, cached."""
    cached = _clim_rows(_load_clim(), model, month)
    if cached is not None:
        return cached
    print(
        f"  building hindcast climatology: {model} start-month {month:02d} ({CLIM_YEARS[0]}–{CLIM_YEARS[-1]}) …",
        flush=True,
    )
    n34_dest = DATA / "hindcast" / f"{centre}_{system}_{month:02d}_n34.grib"  # 1° box
    trop_dest = DATA / "hindcast" / f"{centre}_{system}_{month:02d}.grib"  # 5° band (cached)
    if not _retrieve(centre, system, CLIM_YEARS, f"{month:02d}", n34_dest, AREA_N34, GRID_N34):
        return None
    if not _retrieve(centre, system, CLIM_YEARS, f"{month:02d}", trop_dest, AREA_TROP, GRID_TROP):
        return None
    by_lead = _members_by_lead(n34_dest, trop_dest)
    if len(by_lead) < MAXLEAD:
        return None
    cn = np.array([by_lead[L][0].mean() for L in range(1, MAXLEAD + 1)])
    ct = np.array([by_lead[L][1].mean() for L in range(1, MAXLEAD + 1)])
    _save_clim(model, month, cn, ct)
    return cn, ct


# ── RONI per-calendar-month rescale (CPC/ECMWF σ(ONI)/σ(relative)) ─────────────
def _roni_scale_table():
    if not SIGMA_PATH.exists():
        return {}
    tab = json.loads(SIGMA_PATH.read_text()).get("scale_by_month", {})
    return {int(k): float(v) for k, v in tab.items()}


def _month_of_lead(start_month: int, L: int) -> int:
    # CDS leadtime_month 1 IS the initialization month (forecasts start on the
    # 1st): a July issue's lead 1 is July. Verified against the hindcast
    # climatology's annual cycle — ECMWF July-start lead-1 clim is 27.28 °C,
    # July's observed 27.2, not August's 26.8. The old start+L mapping labelled
    # every valid month one late and σ-scaled RONI with the wrong month.
    return ((start_month - 1 + L - 1) % 12) + 1


# ── per-model member trajectories for one issue ───────────────────────────────
def model_members(centre, system, ym):
    """Per-lead member anomalies for one model & issue, both indices (°C):
      {'n34': {lead → array}, 'rnino': {lead → array}}  (rNiño already RONI-scaled)
    None if the model has no data for this issue."""
    month = int(ym[4:])
    # Retrieve the (cheap) forecast FIRST — bail before touching the ~1.4 GB
    # hindcast if this issue month isn't published yet (matters for the quorum
    # probe of a not-yet-released month).
    n34_dest = DATA / "forecast" / f"{centre}_{system}_{ym}_n34.grib"  # 1° box
    trop_dest = DATA / "forecast" / f"{centre}_{system}_{ym}.grib"  # 5° band (cached)
    if not _retrieve(centre, system, [ym[:4]], ym[4:], n34_dest, AREA_N34, GRID_N34):
        return None
    if not _retrieve(centre, system, [ym[:4]], ym[4:], trop_dest, AREA_TROP, GRID_TROP):
        return None
    # keyed by centre AND system: ECCC contributes two component models
    # (GEM5-NEMO + CanESM5) with very different drifts — a centre-only key
    # once served GEM5-NEMO's climatology to CanESM5, suppressing its warm tail
    clim = climatology(f"{centre}_{system}", centre, system, month)
    if clim is None:
        return None
    cn, ct = clim
    by = _members_by_lead(n34_dest, trop_dest)
    if len(by) < MAXLEAD:
        return None
    tab = _roni_scale_table()
    n34_mem, rnino_mem = {}, {}
    for L in range(1, MAXLEAD + 1):
        n34_arr, trop_arr = by[L]
        n34_mem[L] = n34_arr - cn[L - 1]
        rel = (n34_arr - trop_arr) - (cn[L - 1] - ct[L - 1])
        rnino_mem[L] = rel * tab.get(_month_of_lead(month, L), 1.0)
    return {"n34": n34_mem, "rnino": rnino_mem}


# components pooled into one display model (each anomalized vs its own
# hindcast FIRST, then members concatenated — the CanSIPS construction)
MERGE = {"ECCC CanSIPSv3": ("ECCC GEM5-NEMO", "ECCC CanESM5")}


def system_weights(labels) -> dict:
    """{label: weight} for an equal-weight mean over SYSTEMS: the components of one system (MERGE) share its weight,
    so CanSIPS counts once, as in the plume, and not once per component model."""
    part = {c: parts for parts in MERGE.values() for c in parts}
    return {m: 1.0 / sum(c in labels for c in part[m]) if m in part else 1.0 for m in labels}


def collect(ym):
    """{label → (member_dict, colour)} for every model with data at this issue, less the systems in
    enso_models.EXCLUDE_SYSTEMS (not even fetched)."""
    from enso_models import EXCLUDE_SYSTEMS

    out = {}
    for centre, system, label, colour in MODELS:
        if label in EXCLUDE_SYSTEMS:
            continue
        r = model_members(centre, system, ym)
        if r is None:
            print(f"  {label:16s} unavailable — skipped", flush=True)
            continue
        out[label] = (r, colour)
        n = np.array([r["n34"][L].mean() for L in range(1, MAXLEAD + 1)])
        rn = np.array([r["rnino"][L].mean() for L in range(1, MAXLEAD + 1)])
        print(
            f"  {label:16s} {r['n34'][1].size:>3d} mem · "
            f"Niño-3.4 {n[0]:+.2f}→{n[-1]:+.2f}  rNiño-3.4 {rn[0]:+.2f}→{rn[-1]:+.2f}",
            flush=True,
        )
    for merged, parts in MERGE.items():
        if merged in EXCLUDE_SYSTEMS:
            for p in parts:
                out.pop(p, None)
            continue
        have = [p for p in parts if p in out]
        if len(have) < 2:
            if have:  # one component alone: keep it, labelled as-is
                print(f"  {merged}: only {have[0]} available — shown unmerged", flush=True)
            continue
        colour = out[have[0]][1]
        pooled = {
            k: {L: np.concatenate([out[p][0][k][L] for p in have]) for L in range(1, MAXLEAD + 1)}
            for k in ("n34", "rnino")
        }
        for p in have:
            del out[p]
        out[merged] = (pooled, colour)
        n = np.array([pooled["n34"][L].mean() for L in range(1, MAXLEAD + 1)])
        print(
            f"  {merged:16s} {pooled['n34'][1].size:>3d} mem (merged: "
            f"{' + '.join(have)}) · Niño-3.4 {n[0]:+.2f}→{n[-1]:+.2f}",
            flush=True,
        )
    return out


def resolve_issue(explicit):
    """(ym, results) — honour --issue, else the newest month meeting QUORUM."""
    if explicit:
        return explicit, collect(explicit)
    now = pd.Timestamp.now("UTC")
    best = None
    for back in range(3):
        ym = (now - pd.DateOffset(months=back)).strftime("%Y%m")
        print(f"probing issue {ym} …", flush=True)
        res = collect(ym)
        print(f"  → {len(res)} model(s) available for {ym} (quorum {QUORUM})", flush=True)
        if len(res) >= QUORUM:
            return ym, res
        if best is None or len(res) > len(best[1]):
            best = (ym, res)
    if best and best[1]:
        print(f"no issue met quorum {QUORUM}; using best available {best[0]} ({len(best[1])} models)", flush=True)
        return best
    raise SystemExit("no recent C3S issue with data found on the CDS")


def publish_forecast_json(ym: str, results: dict, out_path: Path) -> None:
    """Every member trajectory as one JSON feed for the ENSO forecasts page's
    charts.

    models.<label>.n34 / .rnino : [leads][members] anomalies in °C
    (rnino is already RONI-scaled per calendar month).
    """
    start = pd.Timestamp(f"{ym[:4]}-{ym[4:]}-01")
    valid = [(start + pd.DateOffset(months=L - 1)).strftime("%Y-%m") for L in range(1, MAXLEAD + 1)]
    models = {}
    for label, (r, colour) in results.items():
        models[label] = {
            "color": colour,
            "n34": [[round(float(v), 3) for v in r["n34"][L]] for L in range(1, MAXLEAD + 1)],
            "rnino": [[round(float(v), 3) for v in r["rnino"][L]] for L in range(1, MAXLEAD + 1)],
        }
    payload = {
        "generated": pd.Timestamp.now("UTC").strftime("%Y-%m-%d %H:%M UTC"),
        "issue": f"{ym[:4]}-{ym[4:]}",
        "valid_months": valid,
        "hindcast": "1993-2016 (each model vs its own)",
        "models": models,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, separators=(",", ":")))
    nmem = sum(len(m["n34"][0]) for m in models.values())
    print(f"saved {out_path.name} ({len(models)} models, {nmem} members, {out_path.stat().st_size // 1024} KB)")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--issue", help="YYYYMM (default: latest available, by quorum)")
    ap.add_argument(
        "--require-quorum",
        action="store_true",
        help="with --issue: exit 3 and write nothing unless QUORUM systems have published it",
    )
    args = ap.parse_args()
    print("C3S multi-model ENSO (Niño-3.4 + rNiño-3.4)")
    ym, results = resolve_issue(args.issue)
    if args.require_quorum and len(results) < QUORUM:
        print(f"issue {ym}: {len(results)} system(s) published, quorum {QUORUM} — not built yet")
        return 3
    publish_forecast_json(ym, results, ASSETS / "data" / "enso_forecast.json")
    print(f"systems: {len(results)} ({', '.join(results)})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
