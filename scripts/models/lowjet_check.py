#!/usr/bin/env python3
"""The HRRR low-level jet (lowjet.py) against the balloons in the site's sounding mirror.

For every station inside the grid with a launch at the forecast's valid time: the strongest wind up to JET_TOP above
ground, its height, whether it is a low-level jet, and the 10 m to 2,000 ft shear, from the balloon and from the
nearest column of the HRRR. Nothing is published.

    python scripts/models/lowjet_check.py --runs 2026122612:0,2026122600:12
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import io
import json
import urllib.request

import numpy as np

import lowjet as L
import models as M

MIRROR = "https://raw.githubusercontent.com/scorvec/scorvec.github.io/skewt-data"
KT = 1.943844
MIN_LEVELS = 6  # wind levels a balloon needs in the lowest JET_TOP


def get(path):
    ask = urllib.request.Request(f"{MIRROR}/{path}", headers={"User-Agent": "weather-research"})
    with urllib.request.urlopen(ask, timeout=60) as r:
        return r.read().decode()


def balloon(text):
    """a mirror CSV -> u, v, height above ground, (level, 1, 1), from the ground up; None if its low levels are sparse"""
    rows = [[float(x) if x else np.nan for x in r[4:5] + r[-2:]] for r in list(csv.reader(io.StringIO(text)))[1:]]
    z, wd, ws = np.array(rows).T
    h = z - z[0]
    ok = np.isfinite(wd) & np.isfinite(ws) & (np.diff(h, prepend=-1) > 0)
    h, wd, ws = h[ok], np.radians(wd[ok]), ws[ok]
    if h.size < 3 or h[0] > 50 or (h <= L.JET_TOP).sum() < MIN_LEVELS or h[-1] < L.DROP_TOP:
        return None
    return tuple(a[:, None, None] for a in (-ws * np.sin(wd), -ws * np.cos(wd), h))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", required=True, help="YYYYMMDDHH:lead, comma separated")
    entries = json.loads(get("manifest.json"))["entries"]
    for run in ap.parse_args().runs.split(","):
        cycle, lead = run.split(":")
        valid = dt.datetime.strptime(cycle, "%Y%m%d%H") + dt.timedelta(hours=int(lead))
        want = {k: M.IDX_WANT["hrrr"][k] for k in ("zsfc", "u10", "v10")}
        got = M.fetch_idx_fields("hrrr", M.file_url("hrrr", cycle[:8], int(cycle[8:]), int(lead)), want)
        got |= M.fetch_idx_fields("hrrr", M.nat_url(cycle[:8], int(cycle[8:]), int(lead)), L.want())
        lat, lon, _ = M.grid_latlon(got["zsfc"])
        lon = (lon + 180) % 360 - 180
        at, obs = [], []
        for e in entries.values():
            if f"{valid:%Y-%m-%d %H}:00" not in e.get("hours", []):
                continue
            d = np.hypot(lat - e["la"], (lon - e["lo"]) * np.cos(np.radians(e["la"])))
            j, i = np.unravel_index(np.argmin(d), d.shape)
            b = balloon(get(f"soundings/{e['id']}_{valid:%Y%m%d%H}.csv")) if d[j, i] < 0.05 else None
            if b:
                at.append((j, i))
                obs.append(b)
        j, i = np.array(at).T
        f = {k: M.dec(b)[j, i][None] for k, b in got.items()}
        u, v, h = (np.stack([f[f"nat:{n}:{k}"] for k in range(1, L.N_LEV + 1)]) for n in ("UGRD", "VGRD", "HGT"))
        h = h - f["zsfc"]
        um, vm, hm, jet = L.strongest(u, v, h)
        model = np.array([np.hypot(um, vm)[0] * KT, hm[0], np.hypot(*L.shear(u, v, h, f["u10"], f["v10"]))[0] * KT])
        seen, was = [], []
        for bu, bv, bh in obs:
            a, b, c, d = L.strongest(bu, bv, bh)
            seen.append([np.hypot(a, b)[0, 0] * KT, c[0, 0], np.hypot(*L.shear(bu, bv, bh, bu[0], bv[0]))[0, 0] * KT])
            was.append(d[0, 0])
        seen, was, jet = np.array(seen).T, np.array(was), jet[0]
        print(f"\n{cycle} +{lead} h, valid {valid:%d %b %HZ}: {len(obs)} balloons", flush=True)
        for name, a, b in zip(("strongest wind, kt", "its height, m", "shear, kt"), model, seen):
            print(
                f"  {name:20s} balloon {b.mean():7.1f}  HRRR less balloon {np.mean(a - b):+6.1f}, "
                f"typical miss {np.sqrt(np.mean((a - b) ** 2)):6.1f}, r {np.corrcoef(a, b)[0, 1]:.2f}"
            )
        both = was & jet
        print(f"  jets: balloon {was.sum()}, HRRR {jet.sum()}, both {both.sum()}")
        if both.any():
            gap = np.abs(model[1] - seen[1])[both]
            print(f"  height of the jets both have: median difference {np.median(gap):.0f} m")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
