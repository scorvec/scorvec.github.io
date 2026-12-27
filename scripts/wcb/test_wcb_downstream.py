#!/usr/bin/env python3
"""Offline checks of wcb_downstream.py (the prototype): the regression's slope and test against numpy's fit and a
known answer, holding the earlier flow fixed removes a response that only the earlier flow carries, the strongest
belts in order with one across the date line kept whole, a belt's window downstream of it, and the map's own test
(a real response passes, noise about one map in twenty at most, a response the earlier flow alone carries not).

    python scripts/wcb/test_wcb_downstream.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import elias as E
import wcb_downstream as D


def check(cond, msg):
    if not cond:
        raise AssertionError(msg)


def test_regress():
    rng = np.random.default_rng(5)
    n = 50
    x = rng.gamma(2.0, 3.0e5, n)  # outflow areas, km2
    y = np.column_stack([7.0e-5 * x + rng.normal(0, 5.0, n), rng.normal(0, 5.0, n)])
    slope, p = D.regress(y, x)
    want = np.polyfit(x, y[:, 0], 1)[0] * x.std(ddof=1)
    check(np.isclose(slope[0], want), f"the slope per standard deviation: {slope[0]:.3f} vs {want:.3f}")
    check(p[0] < 1e-6 and p[1] > 0.01, f"a real response passes, noise does not: {p}")


def test_controls():
    rng = np.random.default_rng(6)
    n = 50
    flow = rng.normal(0, 1, n)  # the earlier pattern
    x = 1.0e5 * (2.0 + flow + 0.5 * rng.normal(0, 1, n))  # the outflow follows the flow
    y = (20.0 * flow + rng.normal(0, 4.0, n))[:, None]  # and only the flow moves the height later
    _, p_alone = D.regress(y, x)
    _, p_held = D.regress(y, x, flow[:, None])
    check(p_alone[0] < 1e-6, f"alone, the outflow looks like a cause: p {p_alone[0]:.2g}")
    check(p_held[0] > 0.05, f"with the flow held fixed it is not: p {p_held[0]:.2g}")
    y2 = y + (15.0 * (x - x.mean()) / x.std())[:, None]  # now the outflow adds its own part
    s_held, p_held = D.regress(y2, x, flow[:, None])
    check(p_held[0] < 1e-6 and s_held[0] > 5.0, f"its own part survives: {s_held[0]:.1f} m, p {p_held[0]:.2g}")


def smooth_noise(rng, n, cells, scale=6.0):
    """Member x cell noise correlated over neighbouring cells, as a height field's."""
    k = np.exp(-0.5 * (np.arange(-15, 16) / scale) ** 2)
    raw = rng.normal(0, 1, (n, cells + k.size - 1))
    return np.stack([np.convolve(r, k / np.sqrt((k**2).sum()), "valid") for r in raw])


def test_map_p():
    rng = np.random.default_rng(8)
    n, cells = 50, 300
    x = rng.gamma(2.0, 3.0e5, n)
    bump = np.exp(-0.5 * ((np.arange(cells) - 150) / 12.0) ** 2)
    y = 10.0 * smooth_noise(rng, n, cells) + 12.0 * ((x - x.mean()) / x.std())[:, None] * bump
    share, p = D.map_p(y, x, perm=199, rng=rng)
    check(share > 0.05 and p <= 0.01, f"a real response passes: {share:.2f} of cells, p {p:.3f}")
    hits = sum(D.map_p(10.0 * smooth_noise(rng, n, cells), x, perm=99, rng=rng)[1] <= 0.05 for _ in range(200))
    check(hits <= 18, f"noise passes about one map in twenty at most: {hits} of 200")
    flow = rng.normal(0, 1, n)
    xf = 1.0e5 * (2.0 + flow + 0.5 * rng.normal(0, 1, n))
    yf = 10.0 * smooth_noise(rng, n, cells) + 25.0 * flow[:, None] * bump
    check(D.map_p(yf, xf, perm=99, rng=rng)[1] <= 0.01, "alone, the outflow seems to carry the flow's response")
    check(D.map_p(yf, xf, flow[:, None], perm=99, rng=rng)[1] > 0.05, "with the flow held fixed it does not")


def test_belts():
    share = np.zeros((E.LAT.size, E.LON.size))
    shown = np.ones(share.shape, bool)
    lat, lon = np.meshgrid(E.LAT, E.LON, indexing="ij")
    share[(np.abs(lat - 40) <= 4) & ((lon >= 172) | (lon <= -172))] = 0.6  # the Pacific: across the date line
    share[(np.abs(lat - 45) <= 4) & (np.abs(lon + 40) <= 6)] = 0.5  # the Atlantic: smaller
    share[(np.abs(lat - 60) <= 2) & (np.abs(lon + 10) <= 2)] = 0.9  # and a small one
    got = D.belts(share, shown, top=3)
    check(len(got) == 3, f"three belts: {len(got)}")
    pac, atl, small = got
    check(pac["belt"][E.LAT == 40, E.LON == 175].all() and pac["belt"][E.LAT == 40, E.LON == -175].all(), "one at 180")
    check(abs(D.east_of(pac["lon"], 180.0)) < 1.0 and abs(pac["lat"] - 40) < 0.5, f"its centre: {pac['lon']:.1f}")
    check(pac["grown"][E.LAT == 40, E.LON == -169].all(), "widened across the date line")
    check(abs(atl["lon"] + 40) < 0.5 and abs(atl["lat"] - 45) < 0.5, "the Atlantic second, then the small one")
    check(small["belt"][E.LAT == 60, E.LON == -10].all(), "the small one last")
    check(all((b["grown"] | ~b["belt"]).all() and b["grown"].sum() > b["belt"].sum() for b in got), "widened around")
    check(len(D.belts(share, shown)) == D.TOP, "TOP of them by default")
    check(D.belts(np.zeros(share.shape), shown) == [], "none without one")


def test_window_cols():
    cols = D.window_cols(D.W.Z_LON, 170.0)
    d = D.east_of(D.W.Z_LON[cols], 170.0)
    check(np.all(np.diff(d) > 0), "west to east, across the date line")
    check(d[0] == -D.UPSTREAM and d[-1] == D.DOWNSTREAM, f"from {d[0]} to {d[-1]} degrees east of the belt")


def test_leading_pcs():
    rng = np.random.default_rng(7)
    n, ny, nx = 50, D.W.Z_LAT.size, 40
    pattern = rng.normal(0, 1, (ny, nx))
    amp = rng.normal(0, 30, n)
    z = 5500.0 + amp[:, None, None] * pattern + rng.normal(0, 1, (n, ny, nx))
    pcs = D.leading_pcs(z)
    check(pcs.shape == (n, D.CONTROL), f"one score per member and pattern: {pcs.shape}")
    check(abs(np.corrcoef(pcs[:, 0], amp)[0, 1]) > 0.99, "the first pattern is the one the members differ by")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"{name}: ok")
