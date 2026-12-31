#!/usr/bin/env python3
"""hybrid.py: the map's blend is the one fitted at the reports. python scripts/aviation/test_hybrid.py"""

from concurrent.futures import ThreadPoolExecutor

import hybrid as Y  # first: it puts scripts/turbulence on the path
import expected as E  # isort: skip
import hrrr_cases as H
import hrrr_maps as M
import numpy as np
from test_hrrr_maps import air

BLEND = Y.held()
LAT, LON = Y.places(Y.US.span)


def test_halves():
    """the two models' parts add up to the whole fit"""
    n, m = len(BLEND["index"]), len(Y.FINE)
    x = E.rarity(np.random.default_rng(0).random((50, n + m)))
    whole = BLEND["weights"][0] + ((x - BLEND["mean"]) / BLEND["sd"]) @ BLEND["weights"][1:]
    parts = [b[0] + ((x[:, s] - a) / d) @ b[1:] for (a, d, b), s in zip(Y.halves(BLEND), (slice(n), slice(n, None)))]
    assert np.allclose(whole, sum(parts))


def test_fine_part():
    """a layer has the roughest of its flight levels, each as at an aircraft there"""
    raw = air()
    c = raw["zs"].shape[0] // 2 // M.THIN * M.THIN
    whole = H.air({k: v[:, None] if v.ndim == 3 else v[None] for k, v in raw.items()}, 0)
    f = {k: whole[k].astype(np.float32) for k in ("u", "v", "tke", "w", "z", "p", "theta")}
    _, half = Y.halves(BLEND)
    with ThreadPoolExecutor(2) as pool:
        got, strong = (a[:, c // M.THIN, c // M.THIN] for a in Y.fine_part(f, half, BLEND, pool))
    s = slice(c - H.HALF, c + H.HALF + 1)
    box = H.air({k: v[:, None, s, s] if v.ndim == 3 else v[None, s, s] for k, v in raw.items()}, 0)
    want, waves = np.full((2, got.size), -np.inf)
    for fl in Y.FLS:
        h = H.above_sea(box, dict(kind=2, alt=30.48 * fl))
        every = dict(zip(H.NAMES, H.measures(box, h)))
        v = np.array([every[f"{n}_max"] for n in Y.FINE])
        k = np.searchsorted(E.edges(), fl, side="right") - 1
        b = min(int(h // H.BAND), H.BANDS - 1)
        want[k] = max(want[k], E.total(v, BLEND["fine"][:, b], half))
        waves[k] = max(waves[k], E.rarity(np.interp(every["flux"], BLEND["flux"][b], E.QUANTILES, left=0.0)))
    assert np.allclose(got, want, atol=0.15), (got, want)
    assert np.allclose(strong, waves, atol=0.1), (strong, waves)


def test_wave():
    """stronger waves in the same air raise the total, and rougher air with the same waves"""
    strong = np.array([0.1, 1.0, 2.0])
    low, high = (Y.wave(np.full((5, 3), a), strong, BLEND) for a in (-3.0, 1.0))
    assert (np.diff(low) > 0).all() and (high > low).all()


def test_reached():
    """ground above 7,000 ft reaches 400 km downwind and 100 km across or against the wind, and no lower peak does"""
    ground = np.zeros((401, 401))
    ground[200, 200], ground[20, 380] = 2200.0, 2100.0
    j = np.array([200, 200, 200, 200, 233, 236, 20])
    i = np.array([330, 338, 167, 164, 200, 200, 385])
    got = Y.reached(ground, j, i, np.full(7, 20.0), np.zeros(7))
    assert list(got) == [True, False, True, False, True, False, False]
    assert list(Y.reached(ground, j, i, np.zeros(7), np.full(7, 20.0))[:6]) == [False, False, True, False, True, True]


def test_joined():
    """a valley between two parts and a hole in one are filled, open country beyond them is not"""
    high = np.zeros((LAT.size, LON.size), bool)
    high[50:250, 100:200] = high[50:250, 220:300] = True
    high[150:155, 240:245] = False
    got = Y.joined(high, 37.0)
    assert got[70:230, 100:300].all() and not got[:, :90].any() and not got[:, 310:].any()


def test_between():
    """a third of the way from one IFS hour to the next, a third of the way in value"""
    kept, Y.coarse = Y.coarse, lambda t, *_: (np.array([t / 10800.0]), np.array([0.0]), t == 10800)
    try:
        assert np.isclose(Y.between(3600, Y.US.span)[0], 1 / 3) and Y.between(3600, Y.US.span)[2]
        assert Y.between(10800, Y.US.span)[0] == 1 and not Y.between(0, Y.US.span)[2]
        asked = []
        Y.coarse = lambda t, _, ahead: asked.append((t, ahead)) or (np.zeros(1), np.zeros(1), False)
        Y.between(3600 * 7, Y.US.span, 7)
        assert asked == [(3600 * 6, 6), (3600 * 9, 9)]  # one run's hours
    finally:
        Y.coarse = kept


def test_lowest():
    """a level to spare under FL190, and every level where a summit is above it"""
    p = np.array([9e4, 7e4, 6e4, 5e4, 4e4])[:, None, None] * np.ones((1, 2, 2))
    assert Y.lowest(p) == 1
    p[:, 0, 0] = np.array([4.9e4, 4.5e4, 4e4, 3.5e4, 3e4])
    assert Y.lowest(p) == 0


def test_storms():
    """a storm reaches 52 km to the side and 1,500 m above its top; a weak updraft, an echo alone or a top under the
    flight levels does not; the storm's own cells keep their echo top"""
    updraft, top = np.zeros((300, 300)), np.zeros((300, 300))
    updraft[150, 150], top[150, 150], top[30, 30], updraft[250, 250] = 5.0, 8000.0, 12000.0, 3.0
    updraft[250, 60], top[250, 60] = 6.0, Y.CRUISE - 100
    got, tops = Y.stormy(updraft, top)
    middle = [15.24 * (a + b) for a, b in zip(E.edges()[:-1], E.edges()[1:])]
    assert [bool(q) for q in got[:, 50, 50]] == [m < 9500 for m in middle] and 0 < got[:, 50, 50].sum() < len(middle)
    assert got[0, 50, 55] and not got[0, 50, 56] and not got[:, 10, 10].any() and not got[:, 83, 83].any()
    assert middle[0] < Y.CRUISE - 100 + Y.OVER and not got[:, 83, 20].any()
    assert tops[50, 50] == 8000 and np.count_nonzero(tops) == 1


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
            print("ok", name)
