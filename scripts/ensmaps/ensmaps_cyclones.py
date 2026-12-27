"""Strong extratropical cyclones in each ensemble run (ensmaps.py): every member's sea-level pressure lows tracked
through the run, the strong ones kept, matched across the members into storms, and the chance of a strong storm centre
passing nearby by day.

Inside each model's ensmaps job, from the sea-level pressure it already holds (no extra download): every member's field
at every 6-hourly step, averaged onto the common 0.5-deg grid (ensmaps.to_half; the same grid for every ensemble).
  centres   local minima over 20-85 N (lowest within 2 deg), at or below CANDIDATE hPa, not over ground above
            ensmaps.HIGH_M (sea-level pressure there is an extrapolation), closed: along each of RAYS directions the
            pressure rises DEPTH_HPA above the centre within DEPTH_KM (or the ray meets that high ground), so a dip
            along a trough is not a centre; and none within SEPARATE_KM of a deeper closed one (a double centre is one
            storm). The position refined by a parabola through the neighbouring points.
  tracks    each member's centres linked from step to step: the nearest centre to where the track was heading (its
            last move continued), within NEAR_KM of that and FAR_KM of its last position, one centre per track
            (optimal assignment); a track may skip one missing step. A track that ends is then joined to one of the
            member's that starts up to JOIN_H later (or one step before, a hand-over) within JOIN_KM of where it was
            heading and JOIN_HPA of its pressure (optimal assignment): a centre that fills briefly, or jumps as a new
            minimum takes over, is one storm, not two. The positions are then smoothed along the track
            (SMOOTH passes of a 1-2-1 filter on the sphere, the ends kept): a centre is the lowest grid point, which
            wanders inside a broad low, and the filter takes out that wobble (about 180 km a step at 0.5 deg) while
            moving a point by less than the grid's spacing. The pressures are not smoothed.
  strong    a track of at least MIN_HOURS whose centre reaches STRONG hPa or lower north of STRONG_LAT.
  storms    strong (smoothed) tracks of different members matched: two tracks are the same storm when the steps both
            hold (at least MATCH_STEPS) are at least MATCH_SHARE of each track's, and their centres at those steps lie
            on average within match_km of the steps' lead. Seeds are taken in the order of how many members have a
            matching track; a storm takes each member's closest matching track.
            Listed when at least MIN_SHARE of the members (and two) carry it. Two listed storms are then merged when
            they are one low the members place differently: their mean tracks on average within MERGE_K x match_km
            over at least MATCH_STEPS steps, and at most MERGE_BOTH of the smaller storm's members carry both at once
            (members with both are two lows, as in a double system); a member in both keeps its track nearer the
            larger storm's mean track. Lettered in the order of the deepest time.
  chance    for each day (its four steps, 06-24 UTC, as the maps' daily means) and each 5-day window: the share of
            the members complete over it with a strong centre (a strong track's centre at STRONG hPa or lower) within
            RADIUS_KM; frames msl/st/<span>.webp on the 0.5-deg grid: R 1 + percent (0 outside 20-85 N), B the
            ensemble mean's sea-level pressure (ensmaps.ENC: the contours).
The tracks and storms go to cyclones.json in the run's directory, and the manifest entry carries a `cyclones` block.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from scipy.ndimage import minimum_filter
from scipy.optimize import linear_sum_assignment

LAT_LO, LAT_HI = 20.0, 85.0
RES = 0.5  # deg: the common grid (90 N first, columns from 180 W)
CANDIDATE = 1010.0  # hPa: deepest point of a centre to be tracked
STRONG = 990.0  # hPa
STRONG_LAT = 30.0  # deg N: a centre this far south does not make a track strong (tropical cyclones)
MIN_HOURS = 24
WINDOW = 9  # points (4 deg): a centre is the lowest point within this box
SEPARATE_KM = 750.0  # one system: a second minimum this near a deeper one is part of it (a double centre)
DEPTH_HPA, DEPTH_KM, RAYS = 2.0, 750.0, 16  # a closed low: the rise along every ray, how far out it is looked for
NEAR_KM, FAR_KM = 650.0, 1100.0  # from where the track was heading; from its last position (~50 m/s for 6 h)
JOIN_H, JOIN_KM, JOIN_HPA = 18, 900.0, 15.0  # a track that ends joined to one that starts: gap, distance, pressure
STEP_H = 6
SMOOTH = 2  # passes of the 1-2-1 filter along a track
MATCH_STEPS = 3
MATCH_SHARE = 0.5  # of each track's steps held by both: a long-lived track is not the same storm as each passing one
MIN_SHARE = 0.25
MERGE_K, MERGE_BOTH = 1.5, 1 / 3  # two storms as one: mean tracks within MERGE_K x match_km, members with both at once
RADIUS_KM = 300.0
EARTH_KM = 6371.0

# the regions a storm is named by, at its deepest (the first box that holds it)
REGIONS = (
    ("Arctic", lambda la, lo: la >= 75),
    ("Mediterranean", lambda la, lo: 30 <= la <= 46 and -6 <= lo <= 36),
    ("Gulf of Alaska", lambda la, lo: la >= 50 and -160 <= lo < -130),
    ("North Pacific", lambda la, lo: lo >= 120 or lo < -125),
    ("North America", lambda la, lo: -125 <= lo < -65 and la >= 25),
    ("North Atlantic", lambda la, lo: -65 <= lo < -10),
    ("Europe", lambda la, lo: -10 <= lo < 45),
    ("Asia", lambda la, lo: 45 <= lo < 120),
)


def match_km(lead_h: float) -> float:
    """How far apart (km) two members' centres may lie on average and still be the same storm: the ensembles' tracks
    spread with lead time, by about 50 km a day."""
    return min(400.0 + 50.0 * lead_h / 24.0, 1200.0)


def km(la1, lo1, la2, lo2) -> np.ndarray:
    """Great-circle distance (km), broadcast."""
    p1, p2 = np.radians(la1), np.radians(la2)
    a = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(np.radians(lo2 - lo1) / 2) ** 2
    return 2 * EARTH_KM * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def wrap(lo: float) -> float:
    return (lo + 180.0) % 360.0 - 180.0


def region(la: float, lo: float) -> str:
    return next((name for name, inside in REGIONS if inside(la, lo)), "Northern Hemisphere")


# ── centres ───────────────────────────────────────────────────────────────────────────────────────────────────────────
ROWS = slice(round((90 - LAT_HI) / RES), round((90 - LAT_LO) / RES) + 1)
LAT = 90.0 - RES * np.arange(round(180 / RES) + 1)
LON = -180.0 + RES * np.arange(round(360 / RES))


def centres(p: np.ndarray, high: np.ndarray | None) -> np.ndarray:
    """(k, 3) lat, lon, hPa of the lows of a 0.5-deg field p (hPa, 361 x 720), deepest first."""
    band = p[ROWS]
    ok = np.isfinite(band)
    f = np.where(ok, band, np.inf)
    lo_ = minimum_filter(f, size=WINDOW, mode=("nearest", "wrap"))
    hit = ok & (f <= lo_) & (f <= CANDIDATE)
    if high is not None:
        hit &= ~high[ROWS]
    r, c = np.nonzero(hit)
    r0 = ROWS.start
    out = []
    nx = band.shape[1]
    for i, j in zip(r, c):
        v = f[i, j]
        dy = dx = 0.0
        if 0 < i < band.shape[0] - 1:  # parabola through the point and its neighbours
            a, b = f[i - 1, j], f[i + 1, j]
            den = a - 2 * v + b
            if np.isfinite(den) and den > 0:
                dy = float(np.clip(0.5 * (a - b) / den, -0.5, 0.5))
        a, b = f[i, (j - 1) % nx], f[i, (j + 1) % nx]
        den = a - 2 * v + b
        if np.isfinite(den) and den > 0:
            dx = float(np.clip(0.5 * (a - b) / den, -0.5, 0.5))
        out.append((LAT[r0 + i] - RES * dy, wrap(LON[j] + RES * dx), float(v)))
    if not out:
        return np.zeros((0, 3), np.float32)
    x = np.array(sorted(out, key=lambda t: t[2]), np.float64)
    x = x[closed(x, p if high is None else np.where(high, np.nan, p))]  # first: a dip along a trough hides nothing
    keep = np.ones(len(x), bool)
    for k in range(len(x)):  # a shallower centre near a deeper one is part of it
        if keep[k]:
            near = km(x[k, 0], x[k, 1], x[k + 1 :, 0], x[k + 1 :, 1]) < SEPARATE_KM
            keep[k + 1 :][near] = False
    return x[keep].astype(np.float32)


AZ = np.radians(np.arange(RAYS) * 360.0 / RAYS)[None, :, None]
OUT = (np.arange(50.0, DEPTH_KM + 1.0, 50.0) / EARTH_KM)[None, None, :]  # angular distances along each ray


def closed(x: np.ndarray, p: np.ndarray) -> np.ndarray:
    """(k,) bool: the centres x (k, 3) around which p (361 x 720, high ground NaN) rises DEPTH_HPA within DEPTH_KM along
    every ray; a ray that meets high ground first counts as closed (the rise there is unknown)."""
    if not len(x):
        return np.zeros(0, bool)
    la, lo = np.radians(x[:, 0])[:, None, None], np.radians(x[:, 1])[:, None, None]
    la2 = np.arcsin(np.sin(la) * np.cos(OUT) + np.cos(la) * np.sin(OUT) * np.cos(AZ))
    lo2 = lo + np.arctan2(np.sin(AZ) * np.sin(OUT) * np.cos(la), np.cos(OUT) - np.sin(la) * np.sin(la2))
    r = np.rint((90.0 - np.degrees(la2)) / RES).astype(int)
    c = np.rint((np.degrees(lo2) + 180.0) / RES).astype(int) % LON.size
    v = p[r, c] - x[:, 2, None, None]
    with np.errstate(invalid="ignore"):
        up = (v >= DEPTH_HPA) | np.isnan(v)
    return up.any(2).all(1)


# ── tracks ────────────────────────────────────────────────────────────────────────────────────────────────────────────
def link(found: dict[int, np.ndarray]) -> list[dict]:
    """One member's tracks from its centres by step: [{"t": [steps], "x": (k, 3) lat, lon, hPa}]."""
    steps = sorted(found)
    tracks: list[dict] = []
    live: list[dict] = []
    for s in steps:
        c = found[s]
        live = [t for t in live if s - t["t"][-1] <= 2 * STEP_H]  # one missing step may be skipped
        if live and len(c):
            pred = []
            for t in live:
                la, lo = t["x"][-1][0], t["x"][-1][1]
                if len(t["t"]) > 1:
                    gap = (s - t["t"][-1]) / (t["t"][-1] - t["t"][-2])
                    dla = t["x"][-1][0] - t["x"][-2][0]
                    dlo = wrap(t["x"][-1][1] - t["x"][-2][1])
                    la, lo = la + gap * dla, wrap(lo + gap * dlo)
                pred.append((la, lo))
            pred = np.array(pred)
            last = np.array([t["x"][-1][:2] for t in live])
            d_pred = km(pred[:, :1], pred[:, 1:], c[None, :, 0], c[None, :, 1])
            d_last = km(last[:, :1], last[:, 1:], c[None, :, 0], c[None, :, 1])
            ok = (d_pred <= NEAR_KM) & (d_last <= FAR_KM * (s - np.array([t["t"][-1] for t in live]))[:, None] / STEP_H)
            cost = np.where(ok, d_pred, 1e9)
            rows, cols = linear_sum_assignment(cost)
            used = set()
            for r, k in zip(rows, cols):
                if ok[r, k]:
                    live[r]["t"].append(s)
                    live[r]["x"].append(c[k])
                    used.add(k)
            fresh = [k for k in range(len(c)) if k not in used]
        else:
            fresh = list(range(len(c)))
        for k in fresh:
            t = {"t": [s], "x": [c[k]]}
            tracks.append(t)
            live.append(t)
    for t in tracks:
        t["x"] = np.array(t["x"], np.float32)
    return join(tracks)


def heading(t: dict) -> tuple[float, float]:
    """A track's move per step (dlat, dlon degrees) over its last (up to) three steps."""
    k = min(3, len(t["t"]) - 1)
    if k < 1:
        return 0.0, 0.0
    x, n = t["x"], (t["t"][-1] - t["t"][-1 - k]) / STEP_H
    return float(x[-1, 0] - x[-1 - k, 0]) / n, float(wrap(x[-1, 1] - x[-1 - k, 1])) / n


def join(tracks: list[dict]) -> list[dict]:
    """One member's tracks with those that end joined to those that start soon after near where they were heading."""
    m = len(tracks)
    cost = np.full((m, m), np.inf)
    for i, a in enumerate(tracks):
        end, (dla, dlo) = a["t"][-1], heading(a)
        for j, b in enumerate(tracks):
            gap = b["t"][0] - end
            if i == j or not -STEP_H <= gap <= JOIN_H or b["t"][-1] <= end:
                continue
            if gap > 0:  # where a was heading, at its last pressure
                la, lo, p = a["x"][-1, 0] + dla * gap / STEP_H, wrap(a["x"][-1, 1] + dlo * gap / STEP_H), a["x"][-1, 2]
            elif b["t"][0] in a["t"]:  # a hand-over: b starts while a still lives
                la, lo, p = a["x"][a["t"].index(b["t"][0])]
            else:
                continue
            d = float(km(la, lo, b["x"][0, 0], b["x"][0, 1]))
            if d <= JOIN_KM and abs(float(b["x"][0, 2]) - p) <= JOIN_HPA:
                cost[i, j] = d
    if not np.isfinite(cost).any():
        return tracks
    rows, cols = linear_sum_assignment(np.where(np.isfinite(cost), cost, 1e9))
    after = {int(i): int(j) for i, j in zip(rows, cols) if np.isfinite(cost[i, j])}
    out = []
    for first in sorted(set(range(m)) - set(after.values()), key=lambda k: tracks[k]["t"][0]):
        t, x, i, seen = list(tracks[first]["t"]), list(tracks[first]["x"]), first, {first}
        while (j := after.get(i)) is not None and j not in seen:
            seen.add(j)
            b = tracks[j]
            keep = sum(s < b["t"][0] for s in t)  # a hand-over: the newer centre from its first step
            t, x = t[:keep] + list(b["t"]), x[:keep] + list(b["x"])
            i = j
        out.append({"t": t, "x": np.array(x, np.float32)})
    return out


def unit(lat, lon) -> np.ndarray:
    """(k, 3) unit vectors of positions in degrees."""
    p, q = np.radians(lat), np.radians(lon)
    return np.stack([np.cos(p) * np.cos(q), np.cos(p) * np.sin(q), np.sin(p)], -1)


def degrees(v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Latitudes and longitudes (degrees) of vectors (k, 3), normalised."""
    v = v / np.linalg.norm(v, axis=-1, keepdims=True)
    return np.degrees(np.arcsin(np.clip(v[..., 2], -1, 1))), np.degrees(np.arctan2(v[..., 1], v[..., 0]))


def smooth(lat: np.ndarray, lon: np.ndarray, passes: int = SMOOTH) -> tuple[np.ndarray, np.ndarray]:
    """A track's positions after passes of a 1-2-1 filter on the sphere; the first and last kept."""
    v = unit(lat, lon)
    for _ in range(passes if len(v) > 2 else 0):
        v[1:-1] = (v[:-2] + 2 * v[1:-1] + v[2:]) / 4
    return degrees(v)


def smoothed(t: dict) -> dict:
    x = t["x"].copy()
    x[:, 0], x[:, 1] = smooth(x[:, 0], x[:, 1])
    return t | {"x": x}


def strong(t: dict) -> bool:
    x = t["x"]
    return t["t"][-1] - t["t"][0] >= MIN_HOURS and bool(((x[:, 2] <= STRONG) & (x[:, 0] >= STRONG_LAT)).any())


# ── storms ────────────────────────────────────────────────────────────────────────────────────────────────────────────
def track_km(a: dict, b: dict) -> tuple[float, float] | None:
    """(mean distance km, mean lead h) of two tracks over the steps both hold, or None when they share too few."""
    ia = {s: k for k, s in enumerate(a["t"])}
    both = [(ia[s], k, s) for k, s in enumerate(b["t"]) if s in ia]
    if len(both) < max(MATCH_STEPS, MATCH_SHARE * max(len(a["t"]), len(b["t"]))):
        return None
    i, j, s = (np.array(v) for v in zip(*both))
    d = km(a["x"][i, 0], a["x"][i, 1], b["x"][j, 0], b["x"][j, 1])
    return float(d.mean()), float(s.mean())


def storms(tracks: list[dict], n: int) -> list[dict]:
    """The strong tracks matched across members: [{"tracks": [index], ...}], those carried by enough members, in the
    order of their deepest time and lettered so (id)."""
    m = len(tracks)
    near = [dict() for _ in range(m)]  # track -> {other track: distance}
    for a in range(m):
        for b in range(a + 1, m):
            ta, tb = tracks[a]["t"], tracks[b]["t"]
            if tracks[a]["m"] == tracks[b]["m"] or ta[0] > tb[-1] or tb[0] > ta[-1]:
                continue
            r = track_km(tracks[a], tracks[b])
            if r is not None and r[0] <= match_km(r[1]):
                near[a][b] = near[b][a] = r[0]
    free = set(range(m))
    out = []
    while free:
        score = {a: len({tracks[b]["m"] for b in near[a] if b in free}) for a in free}
        seed = max(free, key=lambda a: (score[a], -float(tracks[a]["x"][:, 2].min())))
        pick = {tracks[seed]["m"]: (0.0, seed)}
        for b, d in near[seed].items():
            if b in free:
                mb = tracks[b]["m"]
                if mb not in pick or d < pick[mb][0]:
                    pick[mb] = (d, b)
        members = sorted(k for _, k in pick.values())
        free -= set(members)
        if len(members) >= max(2, math.ceil(MIN_SHARE * n)):
            out.append(members)
    found = merge(tracks, [summary(tracks, idx, n) for idx in out], n)
    found.sort(key=lambda x: (x["deepest"] or {"t": x["first"]})["t"])
    for k, x in enumerate(found):  # A..Z, then AA, AB, ...
        x["id"] = (chr(64 + k // 26) if k >= 26 else "") + chr(65 + k % 26)
    return found


def mean_track(S: dict) -> dict:
    """A storm's mean track as a track (track_km)."""
    m = S["mean"]
    return {"t": m["t"], "x": np.column_stack([m["lat"], m["lon"], m["p"]])}


def alike(tracks: list[dict], A: dict, B: dict) -> float | None:
    """The share of the smaller storm's members that carry both at once (two or more steps), when the two storms'
    mean tracks lie on average within MERGE_K x match_km over at least MATCH_STEPS steps; else None."""
    ma, mb = mean_track(A), mean_track(B)
    ia = {s: k for k, s in enumerate(ma["t"])}
    both = [(ia[s], k, s) for k, s in enumerate(mb["t"]) if s in ia]
    if len(both) < MATCH_STEPS:
        return None
    i, j, s = (np.array(v) for v in zip(*both))
    if km(ma["x"][i, 0], ma["x"][i, 1], mb["x"][j, 0], mb["x"][j, 1]).mean() > MERGE_K * match_km(float(s.mean())):
        return None
    ta = {tracks[k]["m"]: set(tracks[k]["t"]) for k in A["tracks"]}
    tb = {tracks[k]["m"]: set(tracks[k]["t"]) for k in B["tracks"]}
    return sum(len(ta[m] & tb[m]) >= 2 for m in ta.keys() & tb.keys()) / min(len(ta), len(tb))


def merge(tracks: list[dict], found: list[dict], n: int) -> list[dict]:
    """The storms with those that are one low merged (alike at most MERGE_BOTH), the most alike pair first."""
    found = list(found)
    while True:
        pairs = [(f, a, b) for a in range(len(found)) for b in range(a + 1, len(found))
                 if (f := alike(tracks, found[a], found[b])) is not None and f <= MERGE_BOTH]  # fmt: skip
        if not pairs:
            return found
        _, a, b = min(pairs)
        big = mean_track(max(found[a], found[b], key=lambda x: x["members"]))
        pick = {}  # member -> (km from the larger storm's mean track, track)
        for k in found[a]["tracks"] + found[b]["tracks"]:
            r = track_km(tracks[k], big)
            d = r[0] if r else math.inf
            if tracks[k]["m"] not in pick or d < pick[tracks[k]["m"]][0]:
                pick[tracks[k]["m"]] = (d, k)
        idx = sorted(k for _, k in pick.values())
        found = [x for k, x in enumerate(found) if k not in (a, b)] + [summary(tracks, idx, n)]


def summary(tracks: list[dict], idx: list[int], n: int) -> dict:
    """A storm: its members' tracks, the mean track (at the steps at least half of them hold, smoothed), the time and
    place of its deepest mean pressure, and the spread of the members' lowest pressures."""
    steps = sorted({s for k in idx for s in tracks[k]["t"]})
    mean = []
    for s in steps:
        pts = np.array([tracks[k]["x"][tracks[k]["t"].index(s)] for k in idx if s in tracks[k]["t"]])
        if len(pts) * 2 < len(idx):
            continue
        la, lo = degrees(unit(pts[:, 0], pts[:, 1]).mean(0))  # the mean of the unit vectors
        mean.append(
            [
                s,
                float(la),
                float(lo),
                float(np.median(pts[:, 2])),
                float(pts[:, 2].min()),
                float(pts[:, 2].max()),
                len(pts),
            ]
        )
    if mean:  # smoothed as the members are: the mean jumps where a member's track starts or ends
        la, lo = smooth(np.array([r[1] for r in mean]), np.array([r[2] for r in mean]))
        for r, a, b in zip(mean, la, lo):
            r[1], r[2] = float(a), float(b)
    lows = np.array([float(tracks[k]["x"][:, 2].min()) for k in idx])
    deep = min(mean, key=lambda r: r[3]) if mean else None
    return {
        "tracks": idx,
        "members": len(idx),
        "share": round(len(idx) / n, 3),
        "mean": {
            "t": [r[0] for r in mean],
            "lat": [round(r[1], 2) for r in mean],
            "lon": [round(r[2], 2) for r in mean],
            "p": [round(r[3], 1) for r in mean],
            "lo": [round(r[4], 1) for r in mean],
            "hi": [round(r[5], 1) for r in mean],
            "n": [r[6] for r in mean],
        },
        "deepest": None
        if deep is None
        else {"t": deep[0], "lat": round(deep[1], 1), "lon": round(deep[2], 1), "p": round(deep[3], 1)},
        "region": region(deep[1], deep[2]) if deep else region(*tracks[idx[0]]["x"][0, :2]),
        "low": {
            "median": round(float(np.median(lows)), 1),
            "p10": round(float(np.percentile(lows, 10)), 1),
            "p90": round(float(np.percentile(lows, 90)), 1),
            "min": round(float(lows.min()), 1),
        },
        "first": steps[0],
        "last": steps[-1],
    }


# ── chance of a strong centre nearby ─────────────────────────────────────────────────────────────────────────────────
def footprint(points: np.ndarray) -> np.ndarray:
    """(361, 720) bool: the 0.5-deg points within RADIUS_KM of any of the points (k, 2) lat, lon."""
    out = np.zeros((LAT.size, LON.size), bool)
    dlat = RADIUS_KM / 111.2
    for la, lo in points:
        r = np.flatnonzero(np.abs(LAT - la) <= dlat + RES)
        dlon = min(180.0, dlat / max(math.cos(math.radians(min(abs(la) + dlat, 89.5))), 1e-3) + RES)
        c = np.flatnonzero(np.abs(((LON - lo + 180) % 360) - 180) <= dlon)
        d = km(la, lo, LAT[r][:, None], LON[c][None, :])
        sub = out[np.ix_(r, c)]
        out[np.ix_(r, c)] = sub | (d <= RADIUS_KM)
    return out


class Capture:
    """Every member's centres at every step (put), then the tracks, storms and frames (finish). A failure is logged
    and ends the capture, never the maps."""

    def __init__(self, n: int, high50: np.ndarray | None, log):
        self.n, self.high, self.log = n, high50, log
        self.found: list[dict[int, np.ndarray]] = [dict() for _ in range(n)]
        self.error: str | None = None

    def put(self, i: int, step: int, p50: np.ndarray) -> None:
        if self.error:
            return
        try:
            self.found[i][step] = centres(p50, self.high)
        except Exception as e:  # noqa: BLE001
            self.error = f"{type(e).__name__}: {e}"
            self.log(f"::warning::cyclone tracking: {self.error}; none for this run")

    def finish(self, outdir: Path, cycle: str, init, days: list, spans: list, S: np.ndarray, done: np.ndarray,
               put_frame, mean_code, centres_out: Path | None = None, scenes=None) -> dict | None:  # fmt: skip
        """Write cyclones.json and the chance frames; the manifest's `cyclones` block (None after a failure).
        days: [(day, steps)]; spans: [(name, first day, last day)]; S, done: the members' daily mean sea-level
        pressure on the 0.5-deg grid and which are complete (ensmaps.Field); put_frame(rel, img): the run's writer;
        mean_code(v): the mean's B-channel code; centres_out: where to keep every member's centres at every step
        (member, step, lat, lon, hPa), for checks of the tracking away from the run; scenes: the members' fields
        (ensmaps_scenes.Scenes), cut along the listed storms' tracks."""
        if self.error:
            return None
        try:
            if centres_out:
                rows = [(i, s, *c) for i in range(self.n) for s, cs in self.found[i].items() for c in cs]
                centres_out.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(centres_out, x=np.array(rows, np.float32).reshape(-1, 5), members=self.n)
            return self._finish(outdir, cycle, init, days, spans, S, done, put_frame, mean_code, scenes)
        except Exception as e:  # noqa: BLE001
            self.log(f"::warning::cyclone tracking: {type(e).__name__}: {e}; none for this run")
            return None

    def _finish(self, outdir, cycle, init, days, spans, S, done, put_frame, mean_code, scenes) -> dict:
        tracks = [smoothed(t) | {"m": i} for i in range(self.n) for t in link(self.found[i]) if strong(t)]
        found = storms(tracks, self.n)
        boxes = scenes.sprites(tracks, found, put_frame) if scenes is not None else 0
        day_of = {s: k for k, (_, st) in enumerate(days) for s in st}
        hit = np.zeros((self.n, len(days)), object)  # member, day: the strong centres of the day
        for t in tracks:
            for s, x in zip(t["t"], t["x"]):
                k = day_of.get(s)
                if k is not None and x[2] <= STRONG:
                    hit[t["m"], k] = [*(hit[t["m"], k] or []), (float(x[0]), float(x[1]))]
        # the spans drawn (enough members complete over them) and, member by member, the share near a strong centre:
        # one member's footprints held at a time
        use = {}
        for name, k0, k1 in spans:
            mem = np.flatnonzero(done[:, k0 : k1 + 1].all(1))
            if mem.size >= max(2, math.ceil(0.8 * self.n)):
                use[name] = (k0, k1, set(mem.tolist()), np.zeros((LAT.size, LON.size), np.float32))
        for i in range(self.n):
            foot = {k: footprint(np.array(hit[i, k])) for k in range(len(days)) if hit[i, k]}
            for k0, k1, mem, share in use.values():
                got = [foot[k] for k in range(k0, k1 + 1) if k in foot]
                if i in mem and got:
                    np.add(share, np.logical_or.reduce(got), out=share)  # once per member, however many of the days
        drawn = []
        band = np.zeros(LAT.size, bool)
        band[ROWS] = True
        for name, (k0, k1, mem_set, share) in use.items():
            mem = np.array(sorted(mem_set))
            pct = 100.0 * share / mem.size
            r = np.where(band[:, None], np.rint(pct) + 1, 0).astype(np.uint8)
            mean = np.nanmean(S[mem, k0 : k1 + 1].mean(1), 0)
            put_frame(f"msl/st/{name}", np.dstack([r, np.zeros_like(r), mean_code(mean)]))
            drawn.append(name)
        out = {
            "model_cycle": cycle,
            "init": f"{init:%Y-%m-%dT%H}:00Z",
            "members": self.n,
            "rules": {
                "strong_hpa": STRONG,
                "strong_lat": STRONG_LAT,
                "min_hours": MIN_HOURS,
                "radius_km": RADIUS_KM,
                "lat": [LAT_LO, LAT_HI],
                "min_share": MIN_SHARE,
                "grid_deg": RES,
            },
            "tracks": [
                {
                    "m": t["m"],
                    "t": [int(s) for s in t["t"]],
                    "lat": [round(float(v), 2) for v in t["x"][:, 0]],
                    "lon": [round(float(v), 2) for v in t["x"][:, 1]],
                    "p": [round(float(v), 1) for v in t["x"][:, 2]],
                }
                | ({"sc": t["sc"]} if t.get("sc") else {})
                for t in tracks
            ],
            "storms": found,
        }
        path = outdir / "cyclones.json"
        path.write_text(json.dumps(out, separators=(",", ":")))
        self.log(
            f"  cyclones: {len(tracks)} strong tracks in {self.n} members, {len(found)} storms "
            f"({path.stat().st_size / 1e3:.0f} kB), chance frames for {len(drawn)} spans, {boxes} member maps"
        )
        return {"file": "cyclones.json", "tracks": len(tracks), "storms": len(found), "spans": drawn,
                "strong_hpa": STRONG, "radius_km": RADIUS_KM}  # fmt: skip
