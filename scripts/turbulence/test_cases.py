#!/usr/bin/env python3
"""cases.py: which messages it asks for, which hours it picks, and the distance to lightning."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cases as C


def test_wanted():
    assert C.wanted("UGRD", "250 mb", "15 hour fcst") == ("u", 250)
    assert C.wanted("UGRD", "0.01 mb", "") is None and C.wanted("UGRD", "30-0 mb above ground", "") is None
    assert C.wanted("ACPCP", "surface", "6-12 hour acc fcst") == ("conv_rain", 6)
    assert C.wanted("ACPCP", "surface", "0-12 hour acc fcst") is None
    assert C.wanted("CAPE", "180-0 mb above ground", "") is None
    assert C.wanted("PRES", "convective cloud top level", "") == ("conv_top", 0)


def test_forecast():
    for ahead in (3, 12, 24, 36):
        for h in range(0, 48, 3):
            run, lead = C.forecast(h * 3600, ahead)
            assert run.hour % 12 == 0 and ahead <= lead <= ahead + 9 and run.timestamp() / 3600 + lead == h
    assert C.wanted("ACPCP", "surface", "0-6 hour acc fcst") == ("conv_rain", 6)


def test_cloud_top():
    """a cloud as warm as 500 hPa or warmer, one halfway between two levels, one colder than all of them"""
    t, p = np.array([[260.0], [240.0], [220.0]]) * np.ones(4), np.array([50000.0, 30000.0, 20000.0])
    got = C.cloud_top(t, p, 5.67e-8 * np.array([265.0, 230.0, 240.0, 200.0]) ** 4)
    assert np.allclose(got, [50000, np.sqrt(30000 * 20000), 30000, 10000])


def test_hours():
    """An hour with an event stands for itself; the drawn ones share the rest."""
    sampled = C.STEP * np.arange(1000, 2000)
    rows = [dict(kind=0, time=C.STEP * 1500 + 600.0), dict(kind=0, time=C.STEP * 5000.0)]
    got = C.hours(rows, sampled)
    assert got[C.STEP * 1500] == 1 and C.STEP * 5000 not in got and len(got) == C.OTHERS + 1
    assert abs(sum(got.values()) - 1000) < 1e-6


def test_lightning():
    flash = np.array([[0.0, 40.0, -90.0], [9999.0, 40.0, -100.0]])
    rows = [dict(time=60.0, lat=40.0, lon=-91.0), dict(time=60.0, lat=40.0, lon=100.0), dict(time=5000.0, lat=40.0, lon=-91.0)]  # fmt: skip
    near, unseen, none = C.lightning(rows, flash, dict(east=1.0, west=1.0))
    assert 80 < near < 90 and np.isnan(unseen) and none == 9999
    assert np.isnan(C.lightning(rows[:1], flash, dict(east=0.1, west=0.0)))[0]


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
            print("ok", name)
