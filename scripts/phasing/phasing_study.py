#!/usr/bin/env python3
"""Trough phasing and intense cyclones, ERA5 November-March 1991-2020 at 00 and 12 UTC: does the merger of a
northern-stream and a southern-stream shortwave trough come before explosive cyclone deepening more often than a
northern-stream trough that does not merge? A study, run in Actions (phasing-study.yml); nothing here is on the site.

The two streams are the two isentropic layers of the jet-branch product (scripts/mjo/src/jet_branches.py): PV in the
315-330 K layer carries the northern (polar) stream's troughs, PV in the 340-355 K layer the southern (subtropical)
stream's (Winters & Martin 2014; Christenson et al. 2017). Same source and the same 0.5 deg reduction as that
product's ERA5 reference (WeatherBench 2, 0.25 deg, 13 levels), then 2 x 2 block means to 1 deg.

  fetch     one cold season -> npz: layer-mean PV of both layers and mean sea-level pressure, 1 deg, 15-80N
  analyse   the seasons -> printed results and a JSON:
              troughs    each layer's PV less its 1991-2020 day-of-season normal; a trough is a connected region above
                         the layer's 95th percentile (25-70N) of at least AREA_KM2, tracked 12 h to 12 h by its
                         nearest centroid within STEP_KM
              merger     a northern- and a southern-stream trough that first overlap by OVERLAP of the smaller's cells,
                         when 24 h earlier both troughs existed apart (less overlap, centroids >= APART_KM)
              cyclones   sea-level pressure minima (25-75N, surface below 1000 m) tracked by the nearest centre within
                         900 km; a bomb deepens >= 1 Bergeron in 24 h (24 hPa x sin 60 / sin latitude; Sanders &
                         Gyakum 1980)
              test       a merger is followed by a bomb when one starts its fastest 24 h within -12..+48 h and RADIUS_KM
                         of it; the control is each northern-stream trough that never merges, at its strongest; the
                         ratio of the two rates with a 95 % interval from resampling the winters, for the hemisphere
                         and by region (by the event's position). Also: the share of bombs a merger comes before,
                         against the same with the mergers of other winters (the chance share), and the same with a
                         sub-975 hPa low as the outcome. Sensitivity to the thresholds is printed beside the main result.

    python phasing_study.py fetch --winter 2016 --out p_2016.npz
    python phasing_study.py analyse parts/p_*.npz --out phasing_study.json
    python phasing_study.py superposition parts/p_*.npz --events ../mjo/data/reference/jet_branches_events.csv --out s.json

  superposition  the jet product's superposition events (published thresholds) against the same cyclones: bomb and
                 deep-low rates after each onset near its centre, against the same place and calendar time in the
                 other winters
"""

from __future__ import annotations

import pyproj  # noqa: F401  before eccodes/xarray: eckit's bundled libproj otherwise clashes (double free at exit)

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[0] / "mjo" / "src"))
sys.path.insert(0, str(HERE.parents[0] / "lib"))
import build_jet_branches_ref as BJ
import jet_branches as JB

LAT = np.round(np.arange(15.25, 80.0, 1.0), 2)  # 1 deg block centres (2 x 2 of the 0.5 deg band)
LON = np.round(np.arange(0.25, 360.0, 1.0), 2)
MSL = "mean_sea_level_pressure"
OROG = "geopotential_at_surface"

PCT = 95.0  # trough threshold: percentile of the PV anomaly over 25-70N
AREA_KM2 = 3e5
STEP_KM = 1200.0
OVERLAP = 0.1
APART_KM = 1000.0
RADIUS_KM = 1500.0
WINDOW_H = (-12, 48)
DEEP_HPA = 975.0
REGIONS = {  # (lat0, lat1, lon0, lon1), degrees east; by the event's position
    "eastern North America": (25, 55, 250, 300),
    "western and central Atlantic": (30, 65, 300, 340),
    "eastern Pacific and western North America": (25, 60, 180, 250),
    "western Pacific": (25, 60, 120, 180),
    "Europe and the Mediterranean": (30, 65, 340, 400),
}
SENS = [  # (pct, radius km, apart km); the first is the main result
    (95.0, 1500.0, 1000.0),
    (95.0, 1000.0, 1000.0),
    (95.0, 2000.0, 1000.0),
    (95.0, 1500.0, 600.0),
    (95.0, 1500.0, 1500.0),
    (90.0, 1500.0, 1000.0),
    (97.5, 1500.0, 1000.0),
]


# ── fetch ────────────────────────────────────────────────────────────────────────────────────────────────────────────
def blocks(f05) -> np.ndarray:
    """(..., BAND, LON) at 0.5 deg -> (..., LAT, LON) 1 deg means of 2 x 2 blocks (NaN where any member is NaN)."""
    r0 = int(np.flatnonzero(JB.BAND == 15.0)[0])
    f = f05[..., r0 : r0 + 2 * LAT.size, :]
    f = f.reshape(*f.shape[:-2], LAT.size, 2, LON.size, 2)
    return f.mean(axis=(-3, -1))


def fetch(winter: int, out: str, days=None, workers=8) -> None:
    import xarray as xr

    times = BJ.analyses(winter, days)
    ds = xr.open_zarr(BJ.WB2, chunks=None, storage_options={"token": "anon"})
    rows = JB.band_rows025(ds.latitude.values)
    sl = slice(int(rows.min()), int(rows.max()) + 1)
    flip = rows[0] > rows[-1]

    def field2d(name, ts=None):
        da = ds[name] if ts is None else ds[name].sel(time=ts)
        a = da.isel(latitude=sl).transpose("latitude", "longitude").values.astype(np.float64)
        return blocks(JB.to_half((a[::-1] if flip else a)[None]))[0]

    orog = field2d(OROG) / 9.80665
    q = np.full((2, len(times), LAT.size, LON.size), np.nan, np.float32)
    msl = np.empty((len(times), LAT.size, LON.size), np.float32)
    t0 = time.time()
    with ThreadPoolExecutor(4) as ex:
        mfut = [ex.submit(field2d, MSL, ts) for ts in times]
        for i, (ts, t, u, v) in enumerate(BJ.stream(BJ.WB2, times, workers)):
            if ts != times[i]:
                raise RuntimeError(f"out of order: {ts} for {times[i]}")
            d = JB.diagnose_025(t, u, v)
            for k, name in enumerate(("polar", "stj")):
                q[k, i] = blocks(d["pv"][name].mean(axis=0))
            msl[i] = mfut[i].result() / 100.0
            if i % 40 == 0:
                print(f"  {ts:%Y-%m-%d %H}Z ({i + 1}/{len(times)}, {time.time() - t0:.0f} s)", flush=True)
    if not (np.nanmin(msl) > 850 and np.nanmax(msl) < 1090):
        raise RuntimeError(f"sea-level pressure {np.nanmin(msl):.0f}..{np.nanmax(msl):.0f} hPa")
    np.savez_compressed(out, times=np.array(times, "datetime64[h]"), q=q.astype(np.float16), msl=msl, orog=orog)
    print(f"wrote {out}: {len(times)} analyses, {time.time() - t0:.0f} s")


# ── analysis helpers ─────────────────────────────────────────────────────────────────────────────────────────────────
CELL_KM2 = (np.deg2rad(1.0) * JB.A_EARTH / 1000.0) ** 2 * np.cos(np.deg2rad(LAT))[:, None] * np.ones(LON.size)


def km(lat1, lon1, lat2, lon2):
    return JB.great_circle_km(lat1, lon1, lat2, lon2)


def label_wrap(mask):
    """8-connected labels of a (lat, lon) mask, joined across the dateline."""
    from scipy import ndimage

    lab, n = ndimage.label(mask, structure=np.ones((3, 3)))
    if n == 0:
        return lab, 0
    parent = np.arange(n + 1)

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for r in range(mask.shape[0]):
        for dr in (-1, 0, 1):
            rr = r + dr
            if 0 <= rr < mask.shape[0] and lab[r, -1] and lab[rr, 0]:
                a, b = find(lab[r, -1]), find(lab[rr, 0])
                if a != b:
                    parent[max(a, b)] = min(a, b)
    roots = np.array([find(a) for a in range(n + 1)])
    uniq, lab2 = np.unique(roots[lab], return_inverse=True)
    lab2 = lab2.reshape(lab.shape)
    if uniq[0] != 0:  # no background cell at all
        lab2 += 1
    return lab2, int(lab2.max())


def objects(anom, thr, band):
    """Troughs at one time: (label image, list of dict(lat, lon, area, cells index))."""
    m = (anom >= thr) & band
    lab, n = label_wrap(m)
    out = []
    for k in range(1, n + 1):
        cells = lab == k
        area = CELL_KM2[cells].sum()
        if area < AREA_KM2:
            lab[cells] = 0
            continue
        w = anom[cells] * CELL_KM2[cells]
        rr, cc = np.nonzero(cells)
        ang = np.deg2rad(LON[cc])
        lon = np.rad2deg(np.arctan2((w * np.sin(ang)).sum(), (w * np.cos(ang)).sum())) % 360
        out.append({"lat": float((w * LAT[rr]).sum() / w.sum()), "lon": float(lon), "area": float(area),
                    "peak": float(w.sum()), "label": k})  # fmt: skip
    return lab, out


def track(objs, times, step_km):
    """Greedy nearest-centroid linking between consecutive analyses 12 h apart (a track never crosses the gap between
    seasons): assigns obj['track'] in place."""
    nxt = 0
    for i, cur in enumerate(objs):
        prev = objs[i - 1] if i and times[i] - times[i - 1] == pd.Timedelta(hours=12) else []
        pairs = sorted(
            (km(a["lat"], a["lon"], b["lat"], b["lon"]), ia, ib)
            for ia, a in enumerate(prev)
            for ib, b in enumerate(cur)
        )
        used_a, used_b = set(), set()
        for d, ia, ib in pairs:
            if d > step_km:
                break
            if ia in used_a or ib in used_b:
                continue
            cur[ib]["track"] = prev[ia]["track"]
            used_a.add(ia)
            used_b.add(ib)
        for o in cur:
            if "track" not in o:
                o["track"] = nxt
                nxt += 1


def cyclones(msl, orog, times):
    """Sea-level pressure minima, tracked; returns a list of tracks, each a list of (time index, lat, lon, hPa)."""
    from scipy import ndimage

    ok = ((LAT >= 25) & (LAT <= 75))[:, None] & (orog < 1000.0)
    found = []
    for i in range(len(times)):
        p = ndimage.uniform_filter(msl[i].astype(np.float64), size=3, mode=("nearest", "wrap"))
        lo = (p == ndimage.minimum_filter(p, size=9, mode=("nearest", "wrap"))) & ok & (p < 1010.0)
        rr, cc = np.nonzero(lo)
        found.append([{"lat": float(LAT[r]), "lon": float(LON[c]), "p": float(msl[i, r, c])} for r, c in zip(rr, cc)])
    track(found, times, 900.0)
    tracks = {}
    for i, fs in enumerate(found):
        for f in fs:
            tracks.setdefault(f["track"], []).append((i, f["lat"], f["lon"], f["p"]))
    return [v for v in tracks.values() if len(v) >= 3]


def bombs(tracks):
    """Per cyclone track with >= 24 h: its fastest 24 h (start index, lat, lon, Bergeron) and its lowest pressure."""
    out = []
    s60 = np.sin(np.deg2rad(60.0))
    for tr in tracks:
        best = None
        for a in range(len(tr) - 2):
            i0, la, lo, p0 = tr[a]
            i2, _, _, p2 = tr[a + 2]
            if i2 - i0 != 2:  # a gap in the track
                continue
            ber = (p0 - p2) / 24.0 * s60 / np.sin(np.deg2rad(0.5 * (la + tr[a + 2][1])))
            if best is None or ber > best[3]:
                best = (i0, la, lo, ber)
        if best is not None:
            low = min(tr, key=lambda x: x[3])
            out.append({"i": best[0], "lat": best[1], "lon": best[2], "ber": best[3], "minp": low[3], "imin": low[0]})
    return out


def region_of(lat, lon):
    for name, (a, b, c, d) in REGIONS.items():
        lo = lon if lon >= c else lon + 360
        if a <= lat <= b and c <= lo <= d:
            return name
    return None


def as_arrays(bomb_list) -> dict:
    """The cyclones' fields as arrays, for vectorised matching."""
    return {k: np.array([b[k] for b in bomb_list], float) for k in ("i", "lat", "lon", "ber", "minp", "imin")}


def followed(ev, B, radius, outcome) -> bool:
    """Whether a bomb (outcome 'bomb': its fastest 24 h starts in WINDOW_H) or a low reaching DEEP_HPA within 72 h
    (outcome 'deep'), placed where it deepens fastest, comes within radius of the event."""
    if outcome == "bomb":
        dt = (B["i"] - ev["i"]) * 12
        hit = (B["ber"] >= 1.0) & (dt >= WINDOW_H[0]) & (dt <= WINDOW_H[1])
    else:
        dt = (B["imin"] - ev["i"]) * 12
        hit = (B["minp"] <= DEEP_HPA) & (dt >= 0) & (dt <= 72)
    if not hit.any():
        return False
    return bool((km(ev["lat"], ev["lon"], B["lat"][hit], B["lon"][hit]) <= radius).any())


# ── analysis ─────────────────────────────────────────────────────────────────────────────────────────────────────────
def load(paths):
    parts = [np.load(p) for p in sorted(paths)]
    times = pd.DatetimeIndex(np.concatenate([p["times"] for p in parts]))
    q = np.concatenate([p["q"].astype(np.float32) for p in parts], axis=1)
    msl = np.concatenate([p["msl"] for p in parts])
    return times, q, msl, parts[0]["orog"]


def anomalies(q, times):
    """Each layer's PV less its day-of-season normal (mean over the winters per slot and hour, then +-7 slots)."""
    slot = JB.season_slot(times)
    hour = times.hour.values // 12
    out = np.empty_like(q)
    for h in (0, 1):
        idx = [np.flatnonzero((slot == s) & (hour == h)) for s in range(152)]
        blank = np.full((q.shape[0], *q.shape[2:]), np.nan, np.float32)
        m = np.stack([np.nanmean(q[:, ix], axis=1) if len(ix) else blank for ix in idx], 1)
        sm = np.stack([np.nanmean(m[:, max(0, s - 7) : s + 8], axis=1) for s in range(152)], 1)
        for s, ix in enumerate(idx):
            out[:, ix] = q[:, ix] - sm[:, s : s + 1]
    return out


def troughs(anom, times, pct):
    """Both layers' troughs at every analysis, tracked: (thresholds, label images, objects)."""
    band = ((LAT >= 25) & (LAT <= 70))[:, None] & np.ones(LON.size, bool)
    thr = [float(np.nanpercentile(anom[k][:, band], pct)) for k in (0, 1)]
    labs = np.zeros(anom.shape, np.int16)
    objs = [[], []]
    for k in (0, 1):
        for i in range(len(times)):
            lab, ob = objects(np.nan_to_num(anom[k, i], nan=-99.0), thr[k], band)
            labs[k, i] = lab
            objs[k].append(ob)
        track(objs[k], times, STEP_KM)
    return thr, labs, objs


def events(found, times, apart):
    """The mergers, and the northern-stream troughs that never merge (at their strongest), from `troughs`."""
    thr, labs, objs = found
    byid = [{}, {}]
    for k in (0, 1):
        for i, ob in enumerate(objs[k]):
            for o in ob:
                byid[k][(o["track"], i)] = o
    mergers, merged_tracks, seen_pairs = [], set(), set()
    for i in range(2, len(times)):
        if times[i] - times[i - 2] != pd.Timedelta(hours=24):
            continue
        for a in objs[0][i]:
            ca = labs[0, i] == a["label"]
            for b in objs[1][i]:
                cb = labs[1, i] == b["label"]
                ov = (ca & cb).sum()
                if ov < OVERLAP * min(ca.sum(), cb.sum()):
                    continue
                pa, pb = byid[0].get((a["track"], i - 2)), byid[1].get((b["track"], i - 2))
                if pa is None or pb is None or (a["track"], b["track"]) in seen_pairs:
                    continue
                seen_pairs.add((a["track"], b["track"]))
                wa, wb = labs[0, i - 2] == pa["label"], labs[1, i - 2] == pb["label"]
                if (wa & wb).sum() >= OVERLAP * min(wa.sum(), wb.sum()) or km(
                    pa["lat"], pa["lon"], pb["lat"], pb["lon"]
                ) < apart:
                    continue
                rr, cc = np.nonzero(ca & cb)
                ang = np.deg2rad(LON[cc])
                lon = float(np.rad2deg(np.arctan2(np.sin(ang).mean(), np.cos(ang).mean())) % 360)
                mergers.append({"i": i, "lat": float(LAT[rr].mean()), "lon": lon})
                merged_tracks.add(a["track"])
    best = {}
    for i, ob in enumerate(objs[0]):
        for o in ob:
            if o["track"] not in merged_tracks and (o["track"] not in best or o["peak"] > best[o["track"]]["peak"]):
                best[o["track"]] = {"i": i, "lat": o["lat"], "lon": o["lon"], "peak": o["peak"]}
    life = {}
    for ob in objs[0]:
        for o in ob:
            life[o["track"]] = life.get(o["track"], 0) + 1
    control = [v for t, v in best.items() if life[t] >= 3]  # a trough seen for >= 24 h
    ntr = [len({o["track"] for ob in objs[k] for o in ob}) for k in (0, 1)]
    return mergers, control, thr, ntr


def rates(mergers, control, B, times, radius, outcome, region=None, ndraw=2000, seed=20261205):
    winter = (times.year + (times.month >= 11)).values
    sel = (lambda e: region_of(e["lat"], e["lon"]) == region) if region else (lambda e: 25 <= e["lat"] <= 70)

    def table(evs):
        rows = [(winter[e["i"]], followed(e, B, radius, outcome)) for e in evs if sel(e)]
        return pd.DataFrame(rows, columns=["w", "f"]) if rows else pd.DataFrame(columns=["w", "f"])

    m, c = table(mergers), table(control)
    if len(m) < 10 or len(c) < 10:
        return {"mergers": len(m), "control": len(c)}
    ws = np.unique(winter)
    gm, gc = m.groupby("w")["f"], c.groupby("w")["f"]
    sm, nm = gm.sum().reindex(ws, fill_value=0), gm.size().reindex(ws, fill_value=0)
    sc, nc = gc.sum().reindex(ws, fill_value=0), gc.size().reindex(ws, fill_value=0)
    pm, pc = sm.sum() / nm.sum(), sc.sum() / nc.sum()
    rng = np.random.default_rng(seed)
    boot = []
    for _ in range(ndraw):
        d = rng.choice(ws, ws.size)
        a, b = sm[d].sum() / max(nm[d].sum(), 1), sc[d].sum() / max(nc[d].sum(), 1)
        if b > 0:
            boot.append(a / b)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {"mergers": len(m), "control": len(c), "after_merger": round(float(pm), 3),
            "after_control": round(float(pc), 3), "ratio": round(float(pm / pc), 2) if pc else None,
            "ci95": [round(float(lo), 2), round(float(hi), 2)]}  # fmt: skip


def attribution(mergers, bomb_list, times, radius, nshift=29):
    """Share of bombs (25-70N) that a merger comes before (-48..+12 h of the bomb's start, within radius), and the
    same with every merger moved to another winter (same day of season and hour): the chance share."""
    winter = (times.year + (times.month >= 11)).values
    ws = np.unique(winter)
    key = {(winter[i], JB.season_slot(times[i : i + 1])[0], times[i].hour): i for i in range(len(times))}
    bl = [b for b in bomb_list if b["ber"] >= 1.0 and 25 <= b["lat"] <= 70]

    def share(ms):
        if not ms:
            return 0.0
        mi = np.array([e["i"] for e in ms], float)
        mla = np.array([e["lat"] for e in ms])
        mlo = np.array([e["lon"] for e in ms])
        hit = 0
        for b in bl:
            dt = (b["i"] - mi) * 12
            w = (dt >= WINDOW_H[0]) & (dt <= WINDOW_H[1])
            hit += bool(w.any() and (km(mla[w], mlo[w], b["lat"], b["lon"]) <= radius).any())
        return hit / max(len(bl), 1)

    real = share(mergers)
    null = []
    for s in range(1, nshift + 1):
        moved = []
        for e in mergers:
            w = winter[e["i"]]
            w2 = ws[(np.flatnonzero(ws == w)[0] + s) % ws.size]
            j = key.get((w2, JB.season_slot(times[e["i"] : e["i"] + 1])[0], times[e["i"]].hour))
            if j is not None:
                moved.append(dict(e, i=j))
        null.append(share(moved))
    return {"bombs": len(bl), "share": round(real, 3), "chance_mean": round(float(np.mean(null)), 3),
            "chance_max": round(float(np.max(null)), 3), "p": round((1 + sum(n >= real for n in null)) / (1 + nshift), 3)}  # fmt: skip


def analyse(paths, out):
    t0 = time.time()
    times, q, msl, orog = load(paths)
    print(f"{len(times)} analyses, winters {times[0]:%Y-%m} .. {times[-1]:%Y-%m}", flush=True)
    anom = anomalies(q, times)
    del q
    tracks = cyclones(msl, orog, times)
    bomb_list = bombs(tracks)
    B = as_arrays(bomb_list)
    nb = sum(b["ber"] >= 1 for b in bomb_list)
    print(f"cyclone tracks {len(tracks)}, bombs {nb} ({nb / len(np.unique(times.year + (times.month >= 11))):.1f} a "
          f"winter), sub-{DEEP_HPA:g} hPa lows {sum(b['minp'] <= DEEP_HPA for b in bomb_list)} "
          f"({time.time() - t0:.0f} s)", flush=True)  # fmt: skip
    res = {"analyses": len(times), "bombs": nb, "runs": []}
    found = {}
    for pct, radius, apart in SENS:
        if pct not in found:
            found = {
                pct: troughs(anom, times, pct)
            }  # one threshold's troughs in memory at a time; SENS keeps them together
        mergers, control, thr, ntr = events(found[pct], times, apart)
        run = {"pct": pct, "radius_km": radius, "apart_km": apart, "thresholds_pvu": [round(x, 2) for x in thr],
               "tracks": ntr, "mergers": len(mergers), "control": len(control)}  # fmt: skip
        for outcome in ("bomb", "deep"):
            run[outcome] = {"hemisphere": rates(mergers, control, B, times, radius, outcome)}
            if (pct, radius, apart) == SENS[0]:
                for r in REGIONS:
                    run[outcome][r] = rates(mergers, control, B, times, radius, outcome, region=r)
        if (pct, radius, apart) == SENS[0]:
            run["attribution"] = attribution(mergers, bomb_list, times, radius)
            months = pd.Series([times[e["i"]].month for e in mergers]).value_counts().sort_index()
            run["mergers_by_month"] = {int(k): int(v) for k, v in months.items()}
            run["mergers_by_region"] = pd.Series([region_of(e["lat"], e["lon"]) for e in mergers]).value_counts(
                dropna=False).to_dict()  # fmt: skip
        res["runs"].append(run)
        print(json.dumps(run, default=str), flush=True)
        print(f"  ({time.time() - t0:.0f} s)", flush=True)
    Path(out).write_text(json.dumps(res, indent=1, default=str))
    print(f"wrote {out}")


def superposition(paths, events_csv, out, ndraw=2000, seed=20261205):
    """The jet product's ERA5 superposition events (published thresholds, scripts/mjo/data/reference) against the same
    cyclone tracks: the bomb and deep-low rates after each event's onset, near its centre, against the same place and
    calendar time (day of season, hour) in every other winter; by region, with a 95 % interval from resampling the
    winters."""
    parts = [np.load(p) for p in sorted(paths)]
    times = pd.DatetimeIndex(np.concatenate([p["times"] for p in parts]))
    msl = np.concatenate([p["msl"] for p in parts])
    B = as_arrays(bombs(cyclones(msl, parts[0]["orog"], times)))
    del msl
    winter = (times.year + (times.month >= 11)).values
    ws = np.unique(winter)
    slot = JB.season_slot(times)
    key = {(winter[i], slot[i], times[i].hour): i for i in range(len(times))}
    at = {t: i for i, t in enumerate(times)}
    ev = pd.read_csv(events_csv, parse_dates=["onset"])
    rows = []
    for e in ev.itertuples():
        i = at.get(e.onset)
        if i is None:
            continue
        rec = {"region": e.region, "w": winter[i]}
        for outcome in ("bomb", "deep"):
            hit = followed({"i": i, "lat": e.lat, "lon": e.lon % 360}, B, RADIUS_KM, outcome)
            null = [
                followed({"i": j, "lat": e.lat, "lon": e.lon % 360}, B, RADIUS_KM, outcome)
                for w2 in ws
                if w2 != winter[i] and (j := key.get((w2, slot[i], times[i].hour))) is not None
            ]
            rec[outcome], rec[outcome + "_chance"] = float(hit), float(np.mean(null))
        rows.append(rec)
    df = pd.DataFrame(rows)
    rng = np.random.default_rng(seed)
    res = {"events": len(df), "events_in_file": len(ev), "radius_km": RADIUS_KM}
    for region, d in [("all", df), *df.groupby("region")]:
        r = {"events": len(d)}
        for outcome in ("bomb", "deep"):
            g = d.groupby("w")[[outcome, outcome + "_chance"]].sum()
            obs, exp = g[outcome].sum(), g[outcome + "_chance"].sum()
            boot = []
            for _ in range(ndraw):
                s_ = g.loc[rng.choice(g.index, g.index.size)].sum()
                if s_[outcome + "_chance"] > 0:
                    boot.append(s_[outcome] / s_[outcome + "_chance"])
            if exp == 0 or not boot:
                r[outcome] = {"after_event": round(obs / len(d), 3), "chance": 0.0}
                continue
            lo, hi = np.percentile(boot, [2.5, 97.5])
            r[outcome] = {"after_event": round(obs / len(d), 3), "chance": round(exp / len(d), 3),
                          "ratio": round(float(obs / exp), 2), "ci95": [round(float(lo), 2), round(float(hi), 2)]}  # fmt: skip
        res[region] = r
        print(region, json.dumps(r), flush=True)
    Path(out).write_text(json.dumps(res, indent=1, default=str))
    print(f"wrote {out}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fetch")
    f.add_argument("--winter", type=int, required=True)
    f.add_argument("--out", required=True)
    f.add_argument("--days", type=int)
    a = sub.add_parser("analyse")
    a.add_argument("parts", nargs="+")
    a.add_argument("--out", required=True)
    j = sub.add_parser("superposition")
    j.add_argument("parts", nargs="+")
    j.add_argument("--events", required=True)
    j.add_argument("--out", required=True)
    x = ap.parse_args()
    if x.cmd == "fetch":
        fetch(x.winter, x.out, x.days)
    elif x.cmd == "superposition":
        superposition(x.parts, x.events, x.out)
    else:
        analyse(x.parts, x.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
