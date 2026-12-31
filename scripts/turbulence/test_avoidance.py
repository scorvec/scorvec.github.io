#!/usr/bin/env python3
"""avoidance.py: the boxes and the counts. python scripts/turbulence/test_avoidance.py"""

import numpy as np

import avoidance as A
import cases as C
from gdps_turb import pressure


def test_cells():
    alt = np.array([10000.0, 10000.0, 3000.0, 10000.0])
    got = A.cells(np.array([26.0, 49.9, 40.0, 51.0]), np.array([-124.0, -65.1, -100.0, -100.0]), alt)
    assert got[2] == got[3] == -1
    k, j, i = np.unravel_index(got[:2], A.SHAPE)
    assert list(j) == [0, A.LATS.size - 1] and list(i) == [0, A.LONS.size - 1]
    p = float(pressure(alt[0])) / 100
    assert A.LEVELS[k[0]] >= p > A.LEVELS[k[0] + 1]


def test_layers_are_those_of_the_cases():
    for alt in range(6500, 13500, 100):
        pa, p = float(pressure(alt)), 100.0 * A.LEVELS
        k = int(np.clip(np.searchsorted(-p, -pa) - 1, 0, p.size - 2))
        got = A.cells(np.array([40.0]), np.array([-100.0]), np.array([float(alt)]))[0]
        assert np.unravel_index(got, A.SHAPE)[0] == k


def test_merged():
    rows = np.array([[1, 1, 1, 2], [5, 5, 5, 5], [7, 7, 8, 7], [1, 3, 0, 0]], np.uint64)
    got = A.merged(rows)
    assert got.shape[1] == 3 and sorted(got[3].tolist()) == [0, 0, 3]


def test_boxed():
    lat, lon = np.arange(10.0, 72.1, 0.25), np.arange(0.0, 360.0, 0.25)
    a = np.broadcast_to(lat[:, None] + (lon - 360) / 1000, (2, lat.size, lon.size))
    got = A.boxed(a, lat, lon, np.max)
    assert got.shape == (2, *A.SHAPE[1:])
    assert np.isclose(got[0, 0, 0], A.LATS[0] + A.BOX - 0.25 + (A.LONS[0] + A.BOX - 0.25) / 1000)


if __name__ == "__main__":
    assert C.STEP == 10800
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name)
