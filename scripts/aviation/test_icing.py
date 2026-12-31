#!/usr/bin/env python3
"""Checks of icing.py that need no network."""

from __future__ import annotations

import icing as I
import icing_check as K
import numpy as np


def test_content():
    """liquid counts only where the air is colder than freezing, cloud and rain alike, times the air's density"""
    t, p = np.array([263.15, 273.15, 283.15]), np.full(3, 7e4)
    got = I.content(np.full(3, 4e-4), np.full(3, 1e-4), t, p)
    assert np.isclose(got[0], 5e-4 * 7e4 / (287.05 * 263.15)) and got[1] == got[2] == 0
    assert 0.46e-3 < got[0] < 0.47e-3  # kg/m3: half a gram per kilogram of air at 700 hPa and -10 C


def test_potential():
    """none at freezing or where the air is dry, all of it in cold saturated air, less as the air gets very cold"""
    t = 273.15 + np.array([0.0, -1.5, -3.0, -20.0, -30.0, -40.0, -10.0, -10.0])
    humid = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.6, 0.8])
    assert np.allclose(I.potential(t, humid), [0, 0.5, 1, 1, 0.5, 0, 0, 0.5])
    assert np.isclose(I.humidity(np.array([0.00378]), np.array([273.15]), np.array([1e5]))[0], 0.992, atol=2e-3)


def test_pictures():
    """the first model that reaches a place gives it, the potential in hundredths and the water in hundredths of a
    gram per cubic metre, at least 1; a model that is not out is done without unless it is the first; a cell with no
    forecast is left to the next"""
    inside = {"a": np.array([[True, True, False, False]]), "b": np.array([[False, True, True, False]])}
    grid = np.zeros((1, 4), int), np.arange(4)[None]
    cells, read = I.L.cells, I.read
    I.L.cells = lambda area: (*grid, inside[area])
    try:
        bands = len(I.MAPS) - 2

        def model(chance, water):
            return (*[chance] * bands, water, 500 * water)  # a path as of half a kilometre of it

        I.read = lambda valid, lead, area, pool, rrfs: model(
            np.full((1, 4), 0.0 if area == "a" else 0.75), np.full((1, 4), 0.0 if area == "a" else 4.2e-4)
        )
        got = I.pictures(0, 6, [("A", "a", False), ("B", "b", True)], None)
        assert len(got) == len(I.MAPS) and all(a.tolist() == [[1, 1, 75, 0]] for a in got[:-2])
        assert got[-2].tolist() == [[1, 1, 42, 0]] and got[-1].tolist() == [[1, 1, 21, 0]]
        I.read = lambda valid, lead, area, pool, rrfs: (
            model(np.array([[np.nan, 1.0, 0.0, 0.0]]), np.array([[np.nan, 9e-3, 0.0, 0.0]]))
            if area == "a"
            else model(np.full((1, 4), 0.3), np.full((1, 4), 2e-4))
        )
        got = I.pictures(0, 6, [("A", "a", False), ("B", "b", True)], None)
        assert got[0].tolist() == [[0, 100, 30, 0]] and got[-2].tolist() == [[0, 255, 20, 0]]

        def without(valid, lead, area, pool, rrfs):
            if area == "b":
                raise RuntimeError("not out")
            return model(np.full((1, 4), 0.5), np.full((1, 4), 1e-4))

        I.read = without
        got = I.pictures(0, 6, [("A", "a", False), ("B", "b", True)], None)
        assert got[0].tolist() == [[50, 50, 0, 0]] and got[-2].tolist() == [[10, 10, 0, 0]]
        try:
            I.pictures(0, 6, [("B", "b", True), ("A", "a", False)], None)
        except RuntimeError:
            pass
        else:
            raise AssertionError("an hour without its first model")
    finally:
        I.L.cells, I.read = cells, read


def test_read():
    """a model's levels give their largest, the potential also band by band; the RRFS's under its ground count for
    nothing, and a cell without a forecast has no number"""
    kept = I.L.wanted, I.H.decode, I.C.get
    fields = {
        "cloud": [np.array([[3e-4, 3e-4, 0.0]]), np.array([[1e-4, 6e-4, 0.0]])],
        "rain": [np.zeros((1, 3)), np.zeros((1, 3))],
        "t": [np.array([[268.0, 268.0, 9999.0]]), np.array([[263.0, 263.0, 9999.0]])],
        "q": [np.array([[2.6e-3, 2.6e-3, 0.0]]), np.array([[1.5e-3, 1.5e-3, 0.0]])],
        "z": [np.full((1, 3), 300.0), np.full((1, 3), 2000.0)],
        "ps": np.array([[1.0e5, 0.98e5, 9999.0]]),
    }
    I.L.wanted = lambda *a: (
        {(n, k): ((n, k),) for n in ("cloud", "rain", "t", "q", "z") for k in (0, 1)} | {("ps", None): (("ps", None),)},
        2,
    )
    I.C.get = lambda key: key
    I.H.decode = lambda key, grid: fields[key[0]] if key[1] is None else fields[key[0]][key[1]]

    class Area:
        grid = None

    class Pool:
        map = staticmethod(lambda f, q: [f(k) for k in q])

    try:
        chance, low, mid, *_, got, path = I.read(
            0, 6, Area(), Pool(), True
        )  # levels 1000 and 975 hPa, 300 and 2,000 m up
        want = [3e-4 * 1e5 / (I.GAS * 268.0), 6e-4 * 0.975e5 / (I.GAS * 263.0)]
        assert np.allclose(got[0, :2], want) and np.isnan(got[0, 2]) and np.isnan(chance[0, 2])
        first = I.potential(np.array([268.0]), I.humidity(np.array([2.6e-3]), np.array([268.0]), np.array([1e5])))[0]
        assert 0.9 < first <= 1 and np.isclose(chance[0, 0], first) and np.isclose(low[0, 0], first)
        assert 0 < mid[0, 0] < first and np.isnan(mid[0, 2])  # the second level's, less humid, alone in its band
        second = 1e-4 * 0.975e5 / (I.GAS * 263.0)
        assert np.isclose(path[0, 0], 0.5 * (want[0] + second) * 1700.0) and np.isnan(path[0, 2])
    finally:
        I.L.wanted, I.H.decode, I.C.get = kept


def test_check():
    """a report counts by the worst intensity it names and needs a height; its layer is the levels within 2,000 ft, or
    the nearest; the area is the chance of more water under a report of icing than under one of none"""
    assert [K.rank(w) for w in ("NEG", "TRC", "LGT-MOD", "MOD-SEV", "SEV", "LGT", "")] == [0, 1, 3, 4, 4, 2, None]
    rows = [
        [0, 40.0, -100.0, 80, None, None, "", "LGT", 0, "B738", 0],
        [0, 40.0, -100.0, None, None, None, "", "MOD", 0, "", 0],
        [0, 40.0, -100.0, 50, None, None, "LGT", "", 0, "", 0],
    ]
    assert K.wanted(rows) == [(40.0, -100.0, 80, 2, "B738")]
    water = np.array([[0.1, 0.0], [0.5, 0.0], [0.9, 0.3]])
    height = np.array([[1000.0, 1000.0], [1500.0, 1500.0], [4000.0, 4000.0]])
    assert K.layer(water, height, np.array([1200.0, 9000.0])).tolist() == [0.5, 0.3]
    assert K.area(np.array([3.0, 4.0]), np.array([1.0, 2.0])) == 1
    assert K.area(np.array([1.0, 1.0]), np.array([1.0, 1.0])) == 0.5
    assert K.near(K.N.LOW[0][1].grid) == 4 and K.near(K.N.LOW[3][1]) == 1
    hours = {
        "a": [[2, 80, 0.3, 0.4, 0.9, "m"], [0, 60, 0.0, 0.1, 0.9, "m"]],
        "b": [[3, 90, 0.2, 0.2, 0.5, "m"], [0, 50, 0.05, 0.05, 0.1, "m"]],
    }
    got = K.table(hours)
    assert got["reports"] == 4 and got["by"]["none"]["layer"][:3] == [0.5, 0.5, 0.0]
    assert got["by"]["none"]["potential"] == [0.5, 0.5, 0.5, 0.5]
    assert got["area_water"][0] == 1 and got["area"][0] == 0.625


if __name__ == "__main__":
    for name, test in sorted(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name)
