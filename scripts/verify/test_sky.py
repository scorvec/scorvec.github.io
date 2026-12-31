#!/usr/bin/env python3
"""sky.py on reports, pixels and forecasts whose answers are known."""

import numpy as np
import sky as S


def test_codes():
    assert S.recode(np.array([0, 1, 5, 6, 8, 12, 2]), S.WMO).tolist() == [0, 1, 2, 2, 4, 3, 9]
    f = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [1, 1, 0, 0], [1, 0, 1, 0], [0, 0, 0, 1], [0, 0, 0, 0]]).T
    assert S.flagged(*f).tolist() == [1, 2, 5, 3, 4, 0]


def test_view():
    """Under the satellite the angle is nothing and the place its own; the angle grows to a right angle at the limb."""
    x = np.linspace(-0.151, 0.151, 301)
    lat, lon, angle = S.seen_from(-75.0, x, x[::-1])
    assert abs(lat[150, 150]) < 1e-6 and abs(lon[150, 150] + 75) < 1e-6 and angle[150, 150] < 1e-6
    assert lon[150, 200] > -75 and lat[100, 150] > 0  # east is right, north is up
    assert 80 < np.nanmax(angle) <= 90.5 and np.isnan(angle[0, 0])
    # a point 30 degrees along the equator: the angle from the triangle of the Earth's centre, the point and the satellite
    k = np.nanargmin(np.abs(lon[150] + 45))
    a, d = 6378137.0, 42164160.0
    c = np.deg2rad(lon[150, k] + 75)
    want = np.rad2deg(c + np.arctan2(a * np.sin(c), d - a * np.cos(c)))
    assert abs(angle[150, k] - want) < 0.05


def test_cells():
    """A quarter of a cell's pixels cloudy; too few pixels, or a slanted view, give none."""
    lat, lon = np.full(800, 30.0), np.full(800, -90.0)
    lat[:100] = 45.0
    angle = np.full(800, 40.0)
    cloudy = np.arange(800) % 4 == 0
    got, tilt = S.in_cells(cloudy, np.ones(800, bool), lat, lon, angle)
    assert np.isfinite(got).sum() == 1 and got[40, 180] == 25 and tilt[40, 180] == 40
    assert np.isnan(S.in_cells(cloudy, np.ones(800, bool), lat, lon, angle + 30)[0]).all()


def test_counts():
    obs = np.array([2, 2, 1, 5, 0, 3, 9, 1, 6, 6])
    fcst = np.array([2, 1, 2, 2, 2, 3, 2, 0, 2, 1])
    got = S.counts(fcst, obs, np.full(10, 273.0))
    assert got[0].tolist() == [2, 1, 2]  # snow: the mixed report is a hit, the unknown one is left out
    assert got[1].tolist() == [0, 2, 2]  # rain forecast where only something wintry is known: a false alarm
    assert got[2].tolist() == [1, 0, 0]
    assert got[3].tolist() == [4, 2, 2]  # any wintry kind: the unknown wintry one is a hit for snow, a miss for rain
    assert got[4].tolist() == [1, 1, 1]  # near freezing, both with rain or snow: one right, one each way
    assert S.counts(fcst, obs, np.full(10, 290.0))[4].sum() == 0
    assert np.isclose(S.ratio(got)[0], 40)


def test_window():
    """A run is used once every model and all five days are there."""
    have = {S.run_file(m, i) for m in S.MODELS for i in ("2026110100", "2026110200")}
    have |= {f"goes-cloud_{S.verifying('2026110100', d)}.npz" for d in S.DAYS}
    assert S.runs_of(have, "cloud") == ["2026110100"] and S.runs_of(have, "type") == []
    assert S.runs_of(have - {S.run_file("GDPS", "2026110100")}, "cloud") == []
    assert len(S.needed(have)) == 9


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
            print("ok", name)
