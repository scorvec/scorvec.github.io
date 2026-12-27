#!/usr/bin/env python3
"""Where along the equator the forecast warmth sits, and the observed east/central (E and C) indices.

Writes assets/sst/data/enso_flavour.json, the equatorial anomaly profiles that stills_seasonal.py draws for
enso-forecasts.html: each C3S system's average for the seasons its issue covers, and the past El Niños in the same
seasons. It also holds the site's one definition of the E and C indices and of the east-based, basin-wide and central
classes, used by the daily OISST step (enso_flavour_obs.py), the impacts studies and the Hadley-cell study.

THE INDICES (Takahashi, Montecinos, Goubanova & Dewitte 2011, GRL 38, L10704)
  EOF1 and EOF2 of monthly tropical Pacific SST anomalies, 10°S–10°N, 140°E–80°W, from NOAA
  ERSSTv6 on its native 2° grid, anomalies against a FIXED 1991–2020 monthly climatology (no
  detrending), sqrt(cos lat) weighted, EOFs trained on 1979–2020. PCs are standardised over the
  training period. EOF1 is the basin-wide warming (sign: warm over Niño-3.4); EOF2 the east–west
  dipole (sign: warm in Niño-4, cold in Niño-1+2, as Takahashi). Then
      E = (PC1 − PC2)/√2    eastern-Pacific (coastal, "canonical") warming
      C = (PC1 + PC2)/√2    central-Pacific warming
  both in units of their own 1979–2020 standard deviation. Every other month since 1950 is
  PROJECTED onto the same EOFs and scaled by the same training σ.

  Also, for readers who think in boxes: Niño-1+2 (0–10°S, 90–80°W), Niño-3 (5°N–5°S, 150–90°W),
  Niño-3.4 (5°N–5°S, 170–120°W), Niño-4 (5°N–5°S, 160°E–150°W), and the "centre of the warming":
  the longitude of the largest equatorial (2°S–2°N) anomaly after a 10°-wide running mean along
  the equator, searched between 150°E and 80°W.

THE FORECAST
  C3S `seasonal-postprocessed-single-levels`, product_type monthly_mean, variable
  sea_surface_temperature_anomaly: every MEMBER's anomaly already taken against its own model's
  1993–2016 hindcast climate — the same construction c3s_nino34.py does by hand for the plume,
  which it reproduces to the third decimal (checked 2026-09-27: ECMWF Niño-3.4 per member), so no
  hindcast download at all. One strip per system, 10°S–10°N × 120°E–70°W at 1° (~2–8 MB). The
  anomalies are moved from the models' 1993–2016 base to the observed 1991–2020 base with the
  observed difference of the two climatologies (per calendar month and grid point, a few
  hundredths of a degree), so the forecast sits on the same ruler as the past events. The profile is the
  2°S–2°N mean at the ERSST 2° longitudes.

  ECCC's two components (GEM5-NEMO + CanESM5) are merged into one CanSIPS, as in the plume.

Runs monthly in GitHub Actions (.github/workflows/c3s.yml, CDS key secret).

    python scripts/sst/c3s_enso_flavour.py                 # issue from enso_forecast.json
    python scripts/sst/c3s_enso_flavour.py --issue 202609
    python scripts/sst/c3s_enso_flavour.py --fetch-only --issue 202608
"""

from __future__ import annotations

import argparse
import calendar
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import c3s_grib
from c3s_nino34 import MODELS as _ALL_MODELS, MERGE, cds_fetch  # one registry, one way to the CDS
from enso_models import EXCLUDE_SYSTEMS

# the systems the page leaves out are neither fetched nor tested (a merged system by its merged label)
_EXCL_PARTS = {p for m, parts in MERGE.items() if m in EXCLUDE_SYSTEMS for p in parts}
MODELS = [m for m in _ALL_MODELS if m[2] not in EXCLUDE_SYSTEMS and m[2] not in _EXCL_PARTS]

SITE_ROOT = Path(os.environ["SST_SITE_ROOT"]).resolve() if os.environ.get("SST_SITE_ROOT") else HERE.parents[1]
ASSETS = SITE_ROOT / "assets" / "sst"
OUT = ASSETS / "data" / "enso_flavour.json"
FC_JSON = ASSETS / "data" / "enso_forecast.json"
ERSST = HERE / "data" / "ersst_v6_mnmean.nc"
ERSST_URL = "https://downloads.psl.noaa.gov/Datasets/noaa.ersst.v6/sst.mnmean.nc"
CACHE = HERE / "data" / "c3s" / "strip"
# The observed patterns, committed so the daily OISST step in Actions (enso_flavour_obs.py)
# projects on exactly the same EOFs without needing ERSST.
EOF_REF = HERE / "reference" / "enso_flavour_eof.npz"

DATASET = "seasonal-postprocessed-single-levels"
AREA = [10, 120, -10, -70]  # N, W, S, E  → 120°E … 290°E (70°W)
GRID = [1.0, 1.0]
LEADS = ["1", "2", "3", "4", "5", "6"]

EOF_LAT, EOF_LON = (-10.0, 10.0), (140.0, 280.0)
TRAIN = ("1979-01", "2020-12")
BASE = (1991, 2020)
HINDCAST_BASE = (1993, 2016)
BOXES = {  # (lat range, lon range in °E)
    "n12": ((-10, 0), (270, 280)),
    "n3": ((-5, 5), (210, 270)),
    "n34": ((-5, 5), (190, 240)),
    "n4": ((-5, 5), (160, 210)),
}
EQ_LAT = (-2, 2)
CENTRE_SEARCH = (150.0, 280.0)
SMOOTH_DEG = 10.0
SEASONS = {"SON": (9, 10, 11), "OND": (10, 11, 12), "NDJ": (11, 12, 1), "DJF": (12, 1, 2)}


def issue_seasons(start: int) -> list[str]:
    """The seasons, in SEASONS order, whose three months all fall within the leads of an issue starting in
    calendar month `start`: the only ones a forecast or hindcast of that start has (an October start has OND,
    NDJ and DJF but no SON)."""
    vmon = {(start - 1 + L) % 12 + 1 for L in range(len(LEADS))}
    return [s for s, mons in SEASONS.items() if vmon.issuperset(mons)]


# ─────────────────────────────────────────────────────────────────────────── C3S strip
def strip_path(centre: str, system: str, issue: str) -> Path:
    return CACHE / issue / f"{centre}_{system}.grib"


def fetch_strip(centre: str, system: str, issue: str) -> Path | None:
    dest = strip_path(centre, system, issue)
    req = {
        "originating_centre": centre,
        "system": system,
        "variable": ["sea_surface_temperature_anomaly"],
        "product_type": ["monthly_mean"],
        "year": [issue[:4]],
        "month": [issue[4:6]],
        "leadtime_month": LEADS,
        "area": AREA,
        "grid": GRID,
        "data_format": "grib",
    }
    return dest if cds_fetch(DATASET, req, dest, f"{centre}/{system} {issue}") else None


def fetch_all(issue: str) -> dict:
    """{(centre, system): path} for every registry system that has this issue."""
    got = {}
    for centre, system, _label, _c in MODELS:
        p = fetch_strip(centre, system, issue)
        if p is not None:
            got[(centre, system)] = p
    return got


def load_strip(path: Path) -> xr.DataArray:
    """Member anomalies (member, lead, lat, lon) in °C, lat ascending, lon 120..290 °E.

    Read message by message (c3s_grib) rather than through cfgrib's hypercube: a lagged
    ensemble (UKMO, NCEP: 31 start dates, steps in days) becomes a mostly-empty
    number × start × step cube that way. Each GRIB message carries its own `forecastMonth`
    (lead 1 = the issue month) and start, so a member is one (start, number) pair."""
    fields, grid = {}, None
    for m, v, g in c3s_grib.messages(path, ("dataDate", "dataTime", "number", "forecastMonth")):
        fields.setdefault((m["dataDate"], m["dataTime"], m["number"]), {})[m["forecastMonth"]] = v
        grid = g
    nl = len(LEADS)
    keys = sorted(k for k, d in fields.items() if all(L in d for L in range(1, nl + 1)))
    if not keys:
        raise ValueError(f"{path.name}: no member has all {nl} leads")
    x = np.stack([np.stack([fields[k][L] for L in range(1, nl + 1)]) for k in keys])
    da = xr.DataArray(
        x,
        dims=("member", "lead", "latitude", "longitude"),
        coords=dict(
            member=np.arange(len(keys)),
            lead=np.arange(1, nl + 1),
            latitude=np.round(grid.lat, 3),
            longitude=np.round(grid.lon, 3),
        ),
    )
    return da.sortby("latitude")


# ─────────────────────────────────────────────────────────────────────────── observed
def _ym(t) -> str:
    return f"{t.year:04d}-{t.month:02d}"


def load_obs() -> dict:
    """ERSSTv6 over the EOF box, 1950 → latest, anomalies against the fixed 1991–2020 base.
    Also the 1993–2016 climatology, for moving the models onto that base."""
    if not ERSST.exists():
        from urllib.request import urlretrieve

        ERSST.parent.mkdir(parents=True, exist_ok=True)
        urlretrieve(ERSST_URL, ERSST)
    ds = xr.open_dataset(ERSST)
    sst = ds["sst"].sortby("lat").sel(lat=slice(*EOF_LAT), lon=slice(*EOF_LON), time=slice("1950-01-01", None)).load()
    ds.close()
    t = pd.DatetimeIndex(sst["time"].values)
    x = sst.values.astype("float64")
    mo, yr = t.month.values, t.year.values

    def clim(y0, y1):
        with np.errstate(invalid="ignore"):
            import warnings

            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                return np.stack([np.nanmean(x[(mo == m) & (yr >= y0) & (yr <= y1)], 0) for m in range(1, 13)])

    c91, c93 = clim(*BASE), clim(*HINDCAST_BASE)
    return dict(
        lat=sst["lat"].values.astype(float),
        lon=sst["lon"].values.astype(float),
        months=[_ym(v) for v in t],
        a=x - c91[mo - 1],
        c91=c91,
        c93=c93,
    )


def fit_eofs(obs: dict) -> dict:
    lat, lon, a, months = obs["lat"], obs["lon"], obs["a"], obs["months"]
    valid = np.isfinite(a).all(0)
    w = np.sqrt(np.cos(np.deg2rad(lat)))[:, None] * np.ones_like(lon)[None, :]
    tr = np.array([TRAIN[0] <= m <= TRAIN[1] for m in months])
    X = a[tr][:, valid] * w[valid][None]
    _, S, Vt = np.linalg.svd(X, full_matrices=False)
    var = S**2 / np.sum(S**2)
    e1, e2 = Vt[0].copy(), Vt[1].copy()

    def as_map(v):
        P = np.full(valid.shape, np.nan)
        P[valid] = v / w[valid]
        return P

    b = {k: _box_mask(lat, lon, *BOXES[k]) for k in ("n34", "n4", "n12")}
    if np.nanmean(as_map(e1)[b["n34"]]) < 0:
        e1 = -e1
    P2 = as_map(e2)
    if np.nanmean(P2[b["n4"]]) - np.nanmean(P2[b["n12"]]) < 0:  # warm Niño-4, cold Niño-1+2
        e2 = -e2
    pc1, pc2 = X @ e1, X @ e2
    s1, s2 = float(pc1.std()), float(pc2.std())
    return dict(
        valid=valid, w=w, e1=e1, e2=e2, s1=s1, s2=s2, var=var[:4], pat1=as_map(e1) * s1, pat2=as_map(e2) * s2
    )  # °C per standard deviation


def save_eof_reference(obs: dict, eof: dict) -> None:
    np.savez_compressed(
        EOF_REF,
        lat=obs["lat"],
        lon=obs["lon"],
        valid=eof["valid"],
        w=eof["w"],
        e1=eof["e1"],
        e2=eof["e2"],
        s1=eof["s1"],
        s2=eof["s2"],
        var=eof["var"],
        train=np.array(TRAIN),
        base=np.array(BASE),
    )


def load_eof_reference() -> tuple[dict, dict]:
    """(grid, eof) as fit_eofs returns them, from the committed reference."""
    z = np.load(EOF_REF)
    eof = dict(valid=z["valid"], w=z["w"], e1=z["e1"], e2=z["e2"], s1=float(z["s1"]), s2=float(z["s2"]), var=z["var"])
    return dict(lat=z["lat"], lon=z["lon"]), eof


def project(field: np.ndarray, eof: dict) -> tuple[np.ndarray, np.ndarray]:
    """(..., lat, lon) anomalies on the EOF grid → (E, C). NaN at an EOF cell → that sample is NaN."""
    X = field[..., eof["valid"]] * eof["w"][eof["valid"]]
    pc1 = (X @ eof["e1"]) / eof["s1"]
    pc2 = (X @ eof["e2"]) / eof["s2"]
    return (pc1 - pc2) / np.sqrt(2), (pc1 + pc2) / np.sqrt(2)


def _box_mask(lat, lon, la, lo):
    return ((lat >= la[0]) & (lat <= la[1]))[:, None] & ((lon >= lo[0]) & (lon <= lo[1]))[None, :]


def box_means(field: np.ndarray, lat, lon) -> dict:
    """cos-weighted box means over the last two axes, NaN-skipping."""
    out = {}
    for k, (la, lo) in BOXES.items():
        m = _box_mask(lat, lon, la, lo)
        wgt = np.cos(np.deg2rad(lat))[:, None] * m
        num = np.nansum(field * wgt, axis=(-2, -1))
        den = np.sum(wgt * np.isfinite(field), axis=(-2, -1))
        with np.errstate(invalid="ignore", divide="ignore"):
            out[k] = num / den
    return out


def warming_centre(field: np.ndarray, lat, lon) -> np.ndarray:
    """Longitude (°E) of the centre of the equatorial warming.

    The 2°S–2°N mean anomaly, run through a 10°-wide running mean along the equator, is searched
    between 150°E and 80°W; the centre is the anomaly-weighted mean longitude of the stretch that
    is within 30 % of the peak. A bare maximum jumps between two near-equal humps (DJF 2023–24
    reads 102°W by maximum and 131°W this way, 2018–19 90°W against 144°W) — the flavour of an
    event should not flip on a tenth of a degree. NaN when no part of the equator is warm."""
    eq = (lat >= EQ_LAT[0]) & (lat <= EQ_LAT[1])
    with np.errstate(invalid="ignore"):
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            prof = np.nanmean(field[..., eq, :], axis=-2)  # (..., lon)
            dx = float(np.median(np.diff(lon)))
            k = round(SMOOTH_DEG / dx) // 2
            sm = np.stack([np.nanmean(prof[..., max(0, j - k) : j + k + 1], -1) for j in range(prof.shape[-1])], -1)
    srch = (lon >= CENTRE_SEARCH[0]) & (lon <= CENTRE_SEARCH[1])
    q = np.where(srch, sm, np.nan)
    mx = np.nanmax(q, axis=-1, keepdims=True)
    wgt = np.where((q >= 0.7 * mx) & (mx > 0), q, 0.0)
    wgt = np.nan_to_num(wgt)
    with np.errstate(invalid="ignore", divide="ignore"):
        c = (wgt * lon).sum(-1) / wgt.sum(-1)
    return np.where(mx[..., 0] > 0, c, np.nan)


def eq_profile(field: np.ndarray, lat, lon, at_lon) -> np.ndarray:
    """2°S–2°N mean anomaly sampled at the longitudes `at_lon` (the ERSST 2° points)."""
    eq = (lat >= EQ_LAT[0]) & (lat <= EQ_LAT[1])
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        prof = np.nanmean(field[..., eq, :], axis=-2)
    j = [int(np.argmin(np.abs(lon - v))) for v in at_lon]
    return prof[..., j]


def obs_seasons(obs: dict, eof: dict) -> dict:
    """{season: DataFrame indexed by onset year} from season-MEAN fields (the centre is nonlinear)."""
    a, lat, lon, months = obs["a"], obs["lat"], obs["lon"], obs["months"]
    idx = {m: i for i, m in enumerate(months)}
    out = {}
    for s, mons in SEASONS.items():
        rows = {}
        for y in range(int(months[0][:4]), int(months[-1][:4]) + 1):
            keys = [f"{y + (1 if (m < mons[0]) else 0)}-{m:02d}" for m in mons]
            if not all(k in idx for k in keys):
                continue
            w = [calendar.monthrange(int(k[:4]), int(k[5:7]))[1] for k in keys]  # a time mean: days per month
            f = np.average([a[idx[k]] for k in keys], axis=0, weights=w)
            E, C = project(f[None], eof)
            bx = box_means(f[None], lat, lon)
            rows[y] = dict(
                E=float(E[0]),
                C=float(C[0]),
                lon=float(warming_centre(f[None], lat, lon)[0]),
                prof=eq_profile(f, lat, lon, lon),
                **{k: float(v[0]) for k, v in bx.items()},
            )
        df = pd.DataFrame(rows).T
        for c in df.columns:
            if c != "prof":
                df[c] = df[c].astype(float)
        out[s] = df
    return out


# ─────────────────────────────────────────────────────────────────────────── forecast
def model_profiles(da: xr.DataArray, issue: str, obs: dict) -> dict:
    """One system's equatorial profile per member and season, and its Niño-3.4 by lead for the check against the plume.

    The anomaly is moved from the model's 1993–2016 base onto the observed 1991–2020 base by adding
    the observed climatology difference for the valid calendar month."""
    start = int(issue[4:6])
    vmon = [((start - 1 + L - 1) % 12) + 1 for L in range(1, len(LEADS) + 1)]
    d_obsgrid = xr.DataArray(
        obs["c93"] - obs["c91"],
        dims=("m", "latitude", "longitude"),
        coords=dict(m=np.arange(1, 13), latitude=obs["lat"], longitude=obs["lon"]),
    )
    lat, lon = da["latitude"].values, da["longitude"].values
    # the base shift on the 1° strip: interpolated inside the EOF box, nearest outside it
    d1 = np.nan_to_num(
        d_obsgrid.interp(latitude=lat, longitude=lon)
        .combine_first(d_obsgrid.interp(latitude=lat, longitude=lon, method="nearest", kwargs={"fill_value": None}))
        .values
    )
    x = da.values + np.stack([d1[m - 1] for m in vmon])  # (mem, lead, lat, lon)
    seas = {}
    for s in issue_seasons(start):
        li = [vmon.index(m) for m in SEASONS[s]]
        wd = [calendar.monthrange(int(issue[:4]) + (start - 1 + i) // 12, vmon[i])[1] for i in li]  # days per month
        seas[s] = eq_profile(np.average(x[:, li], axis=1, weights=wd), lat, lon, obs["lon"])
    return dict(
        season=seas,
        raw_n34=box_means(da.values, lat, lon)["n34"],  # on the model base
        n=da.sizes["member"],
        valid_months=[f"{int(issue[:4]) + (start - 1 + i) // 12}-{m:02d}" for i, m in enumerate(vmon)],
    )


def collect(issue: str, obs: dict) -> dict:
    """{label: profiles} with the ECCC pair merged into CanSIPS."""
    out = {}
    for centre, system, label, _colour in MODELS:
        p = strip_path(centre, system, issue)
        if not p.exists():
            p = fetch_strip(centre, system, issue)
        if p is None:
            print(f"  {label:16s} unavailable — skipped", flush=True)
            continue
        try:
            out[label] = model_profiles(load_strip(p), issue, obs)
        except Exception as e:  # noqa: BLE001
            print(f"  {label:16s} unreadable ({str(e)[:90]}) — skipped", flush=True)
            continue
        print(f"  {label:16s} {out[label]['n']:>3d} mem", flush=True)
    for merged, parts in MERGE.items():
        have = [q for q in parts if q in out]
        if len(have) < 2:
            continue
        rs = [out.pop(q) for q in have]
        out[merged] = {
            "season": {s: np.concatenate([r["season"][s] for r in rs]) for s in rs[0]["season"]},
            "raw_n34": np.concatenate([r["raw_n34"] for r in rs]),
            "n": sum(r["n"] for r in rs),
            "valid_months": rs[0]["valid_months"],
        }
        print(f"  {merged:16s} {out[merged]['n']:>3d} mem (merged: {' + '.join(have)})", flush=True)
    return out


# ─────────────────────────────────────────────────────────────────────────── east-based or central
EAST_MARGIN = 1.0  # E − C ≥ 1 σ: east-based; ≤ −1 σ: central; between: basin-wide


def classify(E, C):
    B = np.asarray(E) - np.asarray(C)
    return np.where(B >= EAST_MARGIN, "east", np.where(B <= -EAST_MARGIN, "central", "basin"))


def _lonlab(L) -> str:
    if L is None or not np.isfinite(L):
        return "—"
    return f"{L:.0f}°E" if L <= 180 else f"{360 - L:.0f}°W"


def events_table(seas: dict) -> pd.DataFrame:
    """Every winter since 1950 with its CPC class, keyed by onset year, for each season."""
    off = {}
    p = ASSETS / "data" / "cpc_official.json"
    if p.exists():
        off = json.loads(p.read_text()).get("oni", {})
    rows = []
    djf = seas["DJF"]
    for yi in djf.index:
        y = int(yi)
        win = [
            off.get(f"{yy}-{mm:02d}")
            for yy, mm in [(y, 7), (y, 8), (y, 9), (y, 10), (y, 11), (y, 12), (y + 1, 1), (y + 1, 2)]
        ]
        win = [v for v in win if v is not None]
        nd = [off.get(f"{y}-12"), off.get(f"{y + 1}-01")]  # NDJ, DJF (centred months)
        nd = [v for v in nd if v is not None]
        if not nd:
            continue
        kind = "el nino" if max(nd) >= 0.5 else ("la nina" if min(nd) <= -0.5 else "neutral")
        peak = max(win) if kind == "el nino" else (min(win) if kind == "la nina" else None)
        if kind == "el nino":
            strength = (
                "very strong" if peak >= 2.0 else "strong" if peak >= 1.5 else "moderate" if peak >= 1.0 else "weak"
            )
        else:
            strength = None
        rows.append(dict(year=y, label=f"{y}–{str(y + 1)[2:]}", kind=kind, peak_oni=peak, strength=strength))
    ev = pd.DataFrame(rows).set_index("year")
    return ev


PAST_EVENTS = (1982, 1997, 2009, 2015, 2023)  # the El Niños whose profiles are written


def build(issue: str) -> dict:
    obs = load_obs()
    eof = fit_eofs(obs)
    save_eof_reference(obs, eof)
    print(
        f"EOFs {TRAIN[0]}–{TRAIN[1]} (ERSSTv6, fixed {BASE[0]}–{BASE[1]} base): variance "
        f"{eof['var'][0]:.1%} / {eof['var'][1]:.1%}",
        flush=True,
    )
    res = collect(issue, obs)
    if len(res) < 3:
        raise SystemExit(f"only {len(res)} systems for {issue}")
    # the sanity check against the plume: same product, same members, same box
    F = json.loads(FC_JSON.read_text()) if FC_JSON.exists() else {}
    if F.get("issue", "").replace("-", "") == issue:
        both = [k for k in res if k in F["models"]]
        diff = {k: np.abs(np.mean(F["models"][k]["n34"], axis=1) - res[k]["raw_n34"].mean(axis=0)).max() for k in both}
        print(
            "  Niño-3.4 vs the plume's own (max |Δ| of the model mean over 6 leads): "
            + ", ".join(f"{k} {v:.3f}" for k, v in diff.items()),
            flush=True,
        )

    # 2°S–2°N, at the ERSST 2° longitudes: each model's mean by season, and the past El Niños in the same seasons
    def rounded(v):
        return [round(float(x), 2) if np.isfinite(x) else None for x in v]

    covered = issue_seasons(int(issue[4:6]))
    past = {s: d["prof"] for s, d in obs_seasons(obs, eof).items() if s in covered}
    return {
        "generated": pd.Timestamp.now("UTC").strftime("%Y-%m-%d %H:%M UTC"),
        "issue": f"{issue[:4]}-{issue[4:]}",
        "valid_months": next(iter(res.values()))["valid_months"],
        "profiles": {
            "lon": [float(v) for v in obs["lon"]],
            "forecast": {
                s: {"models": {k: rounded(np.nanmean(r["season"][s], axis=0)) for k, r in res.items()}} for s in covered
            },
            "events": {
                f"{y}–{str(y + 1)[2:]}": {s: rounded(past[s][y]) for s in covered if y in past[s].index}
                for y in PAST_EVENTS
            },
        },
        "excluded": sorted(EXCLUDE_SYSTEMS),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--issue", help="YYYYMM (default: the plume's issue in enso_forecast.json)")
    ap.add_argument("--fetch-only", action="store_true")
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()
    issue = a.issue or json.loads(FC_JSON.read_text())["issue"].replace("-", "")
    if a.fetch_only:
        got = fetch_all(issue)
        print(f"{len(got)}/{len(MODELS)} systems cached for {issue}")
        return 0 if got else 1
    doc = build(issue)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(doc, separators=(",", ":"), ensure_ascii=False, allow_nan=False))
    os.replace(tmp, out)
    print(f"saved {out.name} ({out.stat().st_size // 1024} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
