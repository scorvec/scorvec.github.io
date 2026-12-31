#!/usr/bin/env python3
"""low.py: the flight categories and the wind shear under 2,000 ft. python scripts/aviation/test_low.py"""

import low as L
import numpy as np


def test_category():
    """The FAA's bounds: marginal VFR takes 3,000 ft and 5 miles themselves, IFR and low IFR stop short of theirs; the
    worse of ceiling and visibility counts, and no ceiling is VFR"""
    ft, mi = L.FOOT, L.MILE
    for ceiling, sight, want in (
        (np.inf, 10 * mi, 1),
        (3001 * ft, 5.01 * mi, 1),
        (3000 * ft, 10 * mi, 2),
        (np.inf, 5 * mi, 2),
        (1000 * ft, 3 * mi, 2),
        (999 * ft, 10 * mi, 3),
        (np.inf, 2.99 * mi, 3),
        (500 * ft, 1 * mi, 3),
        (499 * ft, 10 * mi, 4),
        (np.inf, 0.99 * mi, 4),
        (0.0, 10 * mi, 4),
        (2000 * ft, 0.5 * mi, 4),
    ):
        assert L.category(np.array([ceiling]), np.array([sight]))[0] == want, (ceiling, sight)


def column(heights, u, v=None):
    """Levels over one place."""
    shape = (len(heights), 1, 1)
    return (np.array(a, float).reshape(shape) for a in (u, v if v is not None else np.zeros(len(heights)), heights))


def test_shear():
    one = np.ones((1, 1))
    # the same wind all the way up: none
    u, v, h = column([50, 300, 700, 1500], [5, 5, 5, 5])
    assert L.shear(u, v, h, 5 * one, 0 * one)[0, 0] == 0
    # 5 m/s at 10 m, 25 m/s at 300 m and above: 20
    u, v, h = column([50, 300, 700, 1500], [8, 25, 25, 25])
    assert np.isclose(L.shear(u, v, h, 5 * one, 0 * one)[0, 0], 20)
    # a jet under the top counts even where the wind at the top is the surface wind again
    u, v, h = column([50, 300, 700, 1500], [5, 22, 5, 5])
    assert np.isclose(L.shear(u, v, h, 5 * one, 0 * one)[0, 0], 17)
    # the wind at the top itself, between the levels on either side of it: 5 + 30 x (609.6 - 500) / 200
    u, v, h = column([100, 500, 700], [5, 5, 35])
    assert np.isclose(L.shear(u, v, h, 5 * one, 0 * one)[0, 0], 30 * (L.TOP - 500) / 200)
    # what is over the top counts for nothing beyond that
    u, v, h = column([100, 600, 3000], [5, 5, 80])
    assert L.shear(u, v, h, 5 * one, 0 * one)[0, 0] < 1
    # a turning wind: 10 m/s from the west below, 10 m/s from the south above
    u, v, h = column([100, 400, 900], [10, 0, 0], [0, 10, 10])
    assert np.isclose(L.shear(u, v, h, 10 * one, 0 * one)[0, 0], 10 * np.sqrt(2))
    # levels under the ground count for nothing, as pressure levels have them
    u, v, h = column([-400, -150, 120, 380, 650], [60, 60, 5, 15, 15])
    assert np.isclose(L.shear(u, v, h, 5 * one, 0 * one)[0, 0], 10)
    # no level over the top: the highest stands for it
    u, v, h = column([100, 300, 500], [5, 9, 17])
    assert np.isclose(L.shear(u, v, h, 5 * one, 0 * one)[0, 0], 12)


def test_pictures():
    """The first model that reaches a place gives it, a model that is not out is done without unless it is the first, a
    cell a model's grid has but its forecast does not is left to the next, and the shear is in knots, at least 1"""
    inside = {"a": np.array([[True, True, False, False]]), "b": np.array([[False, True, True, False]])}
    grid = np.zeros((1, 4), int), np.arange(4)[None]
    cells, read = L.cells, L.read
    L.cells = lambda area: (*grid, inside[area])

    def model(ceiling, sight, wind):
        return lambda valid, lead, area, pool, rrfs: tuple(
            np.full((1, 4), a[area == "b"]) for a in (ceiling, sight, wind)
        )

    try:
        L.read = model((100.0, 500.0), (9e3, 9e3), (0.1, 30.0))  # low IFR and calm, then marginal and 30 m/s
        kind, knots = L.pictures(0, 6, [("A", "a", False), ("B", "b", True)], None)
        assert kind.tolist() == [[4, 4, 2, 0]] and knots.tolist() == [[1, 1, 58, 0]]

        def without(valid, lead, area, pool, rrfs):
            if area == "b":
                raise RuntimeError("not out")
            return tuple(np.full((1, 4), a) for a in (200.0, 9e3, 10.0))

        L.read = without
        kind, knots = L.pictures(0, 6, [("A", "a", False), ("B", "b", True)], None)
        assert kind.tolist() == [[3, 3, 0, 0]] and knots.tolist() == [[19, 19, 0, 0]]
        try:
            L.pictures(0, 6, [("B", "b", True), ("A", "a", False)], None)
        except RuntimeError:
            pass
        else:
            raise AssertionError("an hour without its first model")
        L.read = lambda valid, lead, area, pool, rrfs: (
            np.array([[np.nan, 200.0, 200.0, 200.0]]) if area == "a" else np.full((1, 4), 500.0),
            np.full((1, 4), 9e3),
            np.full((1, 4), 10.0),
        )
        kind, knots = L.pictures(0, 6, [("A", "a", False), ("B", "b", True)], None)
        assert kind.tolist() == [[0, 3, 2, 0]] and knots.tolist() == [[0, 19, 19, 0]]
    finally:
        L.cells, L.read = cells, read


def test_finer():
    """The 13 km grid's visibility gives way to the 3 km grid's where that reaches, at the hours it has"""
    g = L.wide((60.0, 59.88, -100.0, -99.88))
    cells, read, finer = L.cells, L.read, L.finer
    L.cells = lambda area: (np.zeros((4, 4), int), np.zeros((4, 4), int), np.ones((4, 4), bool))
    L.read = lambda valid, lead, area, pool, rrfs: (np.full((1, 1), np.inf), np.full((1, 1), 9e3), np.full((1, 1), 5.0))
    reach = np.zeros((4, 4), bool)
    reach[:, :2] = True
    try:
        L.finer = lambda valid, lead, span: (np.full((4, 4), 800.0), reach)
        kind, _ = L.pictures(0, 6, [("W", g, True)], None)
        assert (kind[:, :2] == 4).all() and (kind[:, 2:] == 1).all()
        L.finer = lambda valid, lead, span: None
        kind, _ = L.pictures(0, 7, [("W", g, True)], None)
        assert (kind == 1).all()
    finally:
        L.cells, L.read, L.finer = cells, read, finer


def test_fine_grid():
    """The 3 km grid of North America: its first cell where its files put it, its cells 3 km apart, and the map's cells
    of a 3 km model one or two apart"""
    j, i = L.H.cell(6.5, -151.5, L.FINE)
    assert abs(j) < 0.01 and abs(i) < 0.01
    j, i = L.H.cell(np.array([60.0, 60.0]), np.array([-112.0, -112.0 + 3 / 55.8]), L.FINE)  # 3 km east at 60 N
    assert abs(i[1] - i[0] - 1) < 0.01 and abs(j[1] - j[0]) < 0.01
    lat, lon = L.places((73.0, 14.0, -180.0, -50.0))
    assert lat.size == 1476 and lon.size == 3251 and lat[0] == 73 and lat[-1] == 14 and lon[-1] == -50
    rows, cols, inside = L.spots(L.H.US, (45.0, 35.0, -105.0, -90.0), 8)
    assert inside.all() and 1 <= np.diff(rows[:, 0]).min() * -1 <= 2 and np.diff(cols[0]).max() <= 2


def test_wide():
    """The RRFS's grid of North America: its middle at 55 N 113 W, its corners as its files give them, and places of
    the map inside it or not"""
    g = L.wide((73.0, 14.0, -180.0, -50.0))
    j, i = g.cell(55.0, -113.0)
    assert abs(j - (g.ny - 1) / 2) < 0.01 and abs(i - (g.nx - 1) / 2) < 0.3
    j, i = g.cell(np.array([60.0, 50.0]), np.array([-113.0, -113.0]))  # 5 degrees north and south along the middle
    assert np.allclose(j - (g.ny - 1) / 2, [5 / g.step, -5 / g.step], atol=0.01) and np.allclose(
        i, (g.nx - 1) / 2, atol=0.3
    )
    # 13 degrees east along the parallel, which lies north of the grid's own equator there
    j, i = g.cell(55.0, -100.0)
    assert abs(i - (g.nx - 1) / 2 - 68.7) < 0.5 and 5 < j - (g.ny - 1) / 2 < 8
    rows, cols, inside = L.cells(g)
    lat, lon = L.places(g.span)

    def at(a, y, x):
        return a[np.abs(lat - y).argmin(), np.abs(lon - x).argmin()]

    for y, x, want in (
        (53.5, -113.5, True),
        (45.5, -73.6, True),
        (58.8, -94.2, True),
        (19.4, -99.1, True),
        (64.2, -51.7, True),
        (20.0, -175.0, True),
        (14.5, -179.0, False),
    ):
        assert at(inside, y, x) == want, (y, x)
    assert rows.max() < g.ny and cols.max() < g.nx and rows.min() >= 0 and cols.min() >= 0


if __name__ == "__main__":
    for name, test in sorted(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name)
