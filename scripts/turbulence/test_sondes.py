#!/usr/bin/env python3
"""sondes.py: a launch as the archive writes it, and the one upwind. python scripts/turbulence/test_sondes.py"""

import tempfile
from pathlib import Path

import numpy as np

import sondes as O

HEAD = "#USM00072489 2025 01 07 {hour:02d} {freed:04d} {n:4d} ncdc-gts ncdc-gts  395683 -1197953"


def made(hour=12, freed=1105, n=60):
    lines = [HEAD.format(hour=hour, freed=freed, n=n)]
    for k in range(n):
        z = 1500 + 300 * k
        p = int(101325 * np.exp(-z / 7500))
        gone = 100 * (k // 1) + 30
        high = -9999 if k == 10 else z
        lines.append(f"20 {gone:5d} {p:6d} {high:5d} {-100 - k:5d} -9999 -9999 {270:5d} {200:5d} ")
    return lines


def test_launch():
    ((at, a),) = O.launches(made())
    assert at == 1736247900  # 7 Jan 2025, 11:05Z
    assert a.shape == (60, 6) and abs(a[10, 0] - 4500) < 5
    assert np.allclose(a[:, 3], 20, atol=1e-6) and np.allclose(a[:, 4], 0, atol=1e-6)
    assert a[0, 2] == 273.15 - 10 and a[2, 5] == 150


def test_released_the_day_before():
    ((at, _),) = O.launches(made(hour=0, freed=2310))
    assert at == 1736205000  # filed under 7 Jan 00Z, released 6 Jan 23:10Z


def test_thin():
    assert O.launches(made(n=20)) == []


def test_upwind():
    with tempfile.TemporaryDirectory() as d:
        a = np.zeros((3, 6), np.float32)
        np.savez(
            Path(d) / "s.npz",
            station=np.array(["west", "east", "late"]),
            place=np.array([[40.0, -112.0], [40.0, -108.0], [40.0, -111.0]]),
            time=np.array([3600.0, 0.0, 9 * 3600.0]),
            start=np.array([0, 1, 2, 3]),
            levels=a,
        )
        up = O.Upwind(Path(d) / "s.npz")
        got = up.nearest(0, 40.0, -110.0, (1.0, 0.0))
        assert got[1] == "west" and 165 < got[2] < 175 and got[3] < 1 and got[4] == 1
        assert up.nearest(0, 40.0, -110.0, (0.0, 1.0)) is None


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name)
