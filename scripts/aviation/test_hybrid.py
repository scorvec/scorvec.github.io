#!/usr/bin/env python3
"""hybrid.py: the map's blend is the one fitted at the reports. python scripts/aviation/test_hybrid.py"""

import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import hybrid as Y  # first: it puts scripts/turbulence on the path
import expected as E  # isort: skip
import hrrr_cases as H
import hrrr_maps as M
import numpy as np
from PIL import Image, PngImagePlugin
from test_hrrr_maps import air

BLEND = Y.held(Y.US)
LAT, LON = Y.US.lat, Y.US.lon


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
    got = Y.joined(high, Y.US)
    assert got[70:230, 100:300].all() and not got[:, :90].any() and not got[:, 310:].any()


def test_between():
    """a third of the way from one IFS hour to the next, a third of the way in value"""
    kept, Y.coarse = Y.coarse, lambda t, *_: (np.array([t / 10800.0]), np.array([0.0]), t == 10800)
    try:
        assert np.isclose(Y.between(3600, Y.US)[0], 1 / 3) and Y.between(3600, Y.US)[2]
        assert Y.between(10800, Y.US)[0] == 1 and not Y.between(0, Y.US)[2]
        asked = []
        Y.coarse = lambda t, _, ahead: asked.append((t, ahead)) or (np.zeros(1), np.zeros(1), False)
        Y.between(3600 * 7, Y.US, 7)
        assert asked == [(3600 * 6, 6), (3600 * 9, 9)]  # one run's hours
    finally:
        Y.coarse = kept


def test_areas():
    """the US map's grid; St Elias, Fairbanks and Dease Lake on Alaska's, Prince George not; each from the cell there"""
    assert (LAT.size, LON.size) == (331, 771) and np.allclose(LAT[[0, 135]], [53.5, 40.0])
    j, i, inside = Y.cells(Y.ALASKA)
    at = lambda a, b: inside[np.abs(Y.ALASKA.lat - a).argmin(), np.abs(Y.ALASKA.lon - b).argmin()]  # noqa: E731
    assert at(60.3, -140.9) and at(64.8, -147.7) and at(57.0, -130.0) and not at(54.0, -125.0)
    back = H.cell(60.3, -140.9, H.ALASKA)
    y, x = np.abs(Y.ALASKA.lat - 60.3).argmin(), np.abs(Y.ALASKA.lon + 140.9).argmin()
    assert np.allclose(M.THIN * np.array([j[y, x], i[y, x]]), back, atol=2)


def test_lowest():
    """a level to spare under FL190, and every level where a summit is above it"""
    p = np.array([9e4, 7e4, 6e4, 5e4, 4e4])[:, None, None] * np.ones((1, 2, 2))
    assert Y.lowest(p) == 1
    p[:, 0, 0] = np.array([4.9e4, 4.5e4, 4e4, 3.5e4, 3e4])
    assert Y.lowest(p) == 0


def test_second():
    """the hours of a forecast hour whose two maps are both there"""
    with tempfile.TemporaryDirectory() as d:
        for n, tags in (("us", ("2026010105", "2026010106")), ("wave", ("2026010106", "2026010107"))):
            (Path(d) / n).mkdir()
            for t in tags:
                Image.fromarray(np.full((5 * LAT.size, LON.size), 80, np.uint8)).save(Path(d) / n / f"{t}.png")
        got = E.second(Path(d), 1767247200)  # 2026-01-01 06 UTC
        assert list(got) == [0] and np.allclose(got[0][0][0], 0.1)


def test_storms():
    """a storm reaches 52 km to the side and 1,500 m above its top; a weak updraft or an echo alone does not"""
    updraft, top = np.zeros((300, 300)), np.zeros((300, 300))
    updraft[150, 150], top[150, 150], top[30, 30], updraft[250, 250] = 5.0, 8000.0, 12000.0, 3.0
    got = Y.stormy(updraft, top)
    middle = [15.24 * (a + b) for a, b in zip(E.edges()[:-1], E.edges()[1:])]
    assert [bool(q) for q in got[:, 50, 50]] == [m < 9500 for m in middle] and 0 < got[:, 50, 50].sum() < len(middle)
    assert got[0, 50, 55] and not got[0, 50, 56] and not got[:, 10, 10].any() and not got[:, 83, 83].any()


def test_wanted():
    """a map is made once, and once more when it is early and its own run is out"""
    kept, out = E.is_out, set()
    E.is_out = out.__contains__
    try:
        with tempfile.TemporaryDirectory() as d:
            assert Y.wanted(Path(d), 1767250800)  # 2026-01-01 07 UTC
            note = PngImagePlugin.PngInfo()
            note.add_text("early", "1")
            for n in Y.MAPS:
                (Path(d) / n).mkdir()
                Image.new("L", (4, 4)).save(Path(d) / n / "2026010107.png", pnginfo=note)
            out.add(1767247200)
            assert E.maps(Path(d), 1767247200) == [[1, True]] and not Y.wanted(Path(d), 1767250800)
            out.add(1767258000)
            assert Y.wanted(Path(d), 1767250800)
    finally:
        E.is_out = kept


def test_beside():
    """a report reads the picture at its place; none outside the area"""
    picture = np.zeros((5 * LAT.size, LON.size))
    y, x = np.abs(LAT - 40).argmin(), np.abs(LON + 100).argmin()
    picture[:, x - 50 : x + 50] = 1
    picture[2 * LAT.size + y, x] = 2 * E.STEPS
    share, area = Y.share(picture, Y.US)
    two = [share, share], [area, area & (LON[x] - 2 < LON)], LAT, LON
    at = lambda lon, k=2: E.beside(two, E.edges(), k, dict(lat=40.0, lon=lon, fl=320))  # noqa: E731
    assert at(-100.0) == [0.01] * 4 and at(-100.4)[0] > 0.9 and at(-100.4)[1] == 0.01
    assert at(-103.0)[1] > 0.9 and at(-103.0)[2:] == [None, None] and at(-120.0) == [] and at(10.0) == []


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
            print("ok", name)
