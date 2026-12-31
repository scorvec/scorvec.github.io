#!/usr/bin/env python3
"""hrrr_cases.py: places on the grid, and the indices on levels that slope over a hill."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hrrr_cases as H

SIDE = 2 * H.HALF + 1
X = (np.arange(SIDE) - H.HALF) * H.DX


def column(hill=0.0):
    """Isothermal air at 270 K over a hill, on levels that follow it."""
    zs = np.broadcast_to(500.0 + hill * np.exp(-((X / 15e3) ** 2)), (SIDE, SIDE)).astype(float)
    s = np.linspace(0, 1, H.LEVELS + 1)[1:, None, None] ** 1.5
    z = zs + s * (16e3 - zs)
    f = dict(z=z, zs=zs, t=np.full(z.shape, 270.0), u=0.002 * z, v=np.zeros(z.shape), o=np.zeros(z.shape), tke=np.full(z.shape, 0.1))  # fmt: skip
    f |= dict(
        ps=95000 * np.exp(-H.G * (zs - 500) / (H.RD * 270)),
        gust=zs * 0 + 9,
        hpbl=zs * 0 + 800,
        **dict.fromkeys(H.STORM, zs * 0),
    )
    return {k: v[:, None] if v.ndim == 3 else v[None] for k, v in f.items()}


def test_cell():
    """The first cell, and Denver against pyproj's answer for the same grid."""
    j, i = H.cell(21.138123, -122.719528)
    assert abs(j) < 1e-6 and abs(i) < 1e-6
    from pyproj import Proj

    q = Proj(proj="lcc", lat_1=38.5, lat_2=38.5, lat_0=38.5, lon_0=-97.5, R=H.R)
    x0, y0 = q(H.US.lon, H.US.lat)
    x, y = q(-104.7, 39.8)
    assert np.allclose(H.cell(39.8, -104.7), ((y - y0) / 3000, (x - x0) / 3000), atol=1e-3)
    assert H.inside(39.8, -104.7) and not H.inside(60.0, -150.0)
    assert np.allclose(H.cell(41.612949, 185.117126, H.ALASKA), 0, atol=1e-3)
    assert np.allclose(H.cell(76.337657, 244.224263, H.ALASKA), (918, 1298), atol=1e-3)
    assert H.inside(51.18, -115.57, edge=5) and not H.inside(51.18, -115.57)
    assert H.inside(60.57, -140.4, H.ALASKA) and not H.inside(39.8, -104.7, H.ALASKA)


def test_slopes():
    """A wind that only changes with height has no deformation, however the levels slope; its Ri is N^2 / S^2."""
    for hill in (0.0, 1500.0):
        f = H.air(column(hill), 0)
        got = dict(zip((*H.NAMES, *H.EXTRA), H.measures(f, 5000.0)))
        n2 = H.G**2 * H.KAPPA / (H.RD * 270)
        assert np.isclose(-got["ri_box"], n2 / 0.002**2, rtol=0.03), got["ri_box"]
        assert np.isclose(got["vws_max"], 0.002, rtol=0.01) and got["def_max"] < 3e-6
        assert got["w_max"] == 0 and got["wsd"] == 0
        assert np.isclose(got["agl"], 4500 - hill)


def test_heights():
    """A pilot low down reads the height itself; an airliner's pressure height is found in the column."""
    f = H.air(column(), 0)
    assert H.above_sea(f, dict(kind=0, alt=2000.0)) == 2000.0
    want = np.interp(-np.log(H.pressure(9000.0)), -np.log(f["p"][:, 15, 15]), f["z"][:, 15, 15])
    assert np.isclose(H.above_sea(f, dict(kind=2, alt=9000.0)), want)


def test_waves():
    """Air as stable everywhere does not overturn, and a wave that folds it does; a flux of a wave against the wind that
    fades with height leaves its energy behind, and one that does not leaves none."""
    n2, uz = np.full((SIDE, SIDE), 1e-4), np.full((SIDE, SIDE), 5e-3)
    over, wri = H.waves(n2, uz, 0 * uz, np.mean)
    assert np.allclose(over, 0) and np.allclose(wri, -4)
    ripple = np.sin(2 * np.pi * X / 24e3)
    over, wri = H.waves(n2 * (1 + 1.1 * ripple), uz, 0 * uz, np.mean)
    assert over.max() > 1 and wri.max() > 0
    z, rho, u, v = np.arange(5) * 500.0, np.full(5, 0.4), np.full(5, 40.0), np.zeros(5)
    assert H.given_up(z, rho, u, v, np.full(5, -0.5), v) == 0
    assert np.isclose(H.given_up(z, rho, u, v, np.linspace(-0.5, 0, 5), v), (40 * 0.5 / 2000) ** (1 / 3))


def test_isentropes():
    """Still air has flat isentropes on levels that slope over a hill. A wave 300 m tall and 24 km long that keeps its
    phase with height is found at that height and slope, reaching through; one that fades within 400 m up and down
    does not reach through; one only above the aircraft spreads the surfaces by its height over their distance."""
    f = H.air(column(1500.0), 0)
    assert max(np.abs(H.isentropes(f, 9000.0))) < 2
    lift, cp = 300.0 * np.sin(2 * np.pi * X / 24e3), H.RD / H.KAPPA

    def lifted(fade):
        g = H.air(column(), 0)
        g["theta"] = g["theta"] * np.exp(-H.G / (cp * 270.0) * lift * fade(g["z"]))
        return dict(zip(H.ISEN, H.isentropes(g, 9000.0)))

    deep, thin = lifted(lambda z: 1.0), lifted(lambda z: np.exp(-(((z - 9000.0) / 400.0) ** 2)))
    n, wind = H.G / np.sqrt(cp * 270.0), 0.002 * 9000.0
    assert np.isclose(deep["isenmax"], 300, rtol=0.05) and np.isclose(deep["isen"], 300 / np.sqrt(2), rtol=0.05)
    assert np.isclose(deep["isenfr"], 300 * n / wind, rtol=0.05) and np.isclose(
        deep["isenslope"], 300 * 2 * np.pi / 24e3, rtol=0.1
    )
    assert np.isclose(deep["isendeep"], 300 / np.sqrt(2), rtol=0.05) and abs(deep["isenspread"]) < 0.01
    assert thin["isenmax"] > 150 and thin["isendeep"] < 5
    assert np.isclose(lifted(lambda z: z > 9500.0)["isenspread"], 300 / (2 * H.APART), rtol=0.1)


def test_profile():
    """Even wind and stability: the Scorer parameter is N^2 / U^2 and nothing is trapped. A wind that dies aloft breaks
    the wave under the level where it does, and there alone gives its energy up."""
    z = np.linspace(100, 16000, 60)
    theta = 290 * np.exp(1e-4 * z / H.G)
    rho, ones = 1.2 * np.exp(-z / 8000), np.ones(60)
    got = H.profile(z, rho, 20 * ones, 0 * ones, theta, -0.3 * ones, 0 * ones, 0.0, 150.0)
    assert np.allclose(got["scorer"], 0.25, rtol=0.02) and abs(got["trap"][0]) < 0.01
    assert np.allclose(got["through"][z > 1600], np.minimum(0.3 * rho, 1)[z > 1600]) and got["through"][0] == 0
    stops = np.where(z < 6000, -0.3, 0.1)
    halted = H.profile(z, rho, 20 * ones, 0 * ones, theta, stops, 0 * ones, 0.0, 150.0)["through"]
    assert halted[(z > 1600) & (z < 6000)].min() > 0 and halted[z > 6000].max() == 0
    dies = np.where(z < 8000, 20.0, np.maximum(20 - (z - 8000) * 0.01, -5))
    got = H.profile(z, rho, dies, 0 * ones, theta, -0.3 * ones, 0 * ones, 0.0, 150.0)
    at = z[got["satedr"].argmax()]
    assert 8000 < at < 10100 and got["sat"][z < 7000].max() < 1 and got["sat"][(z > 9500) & (z < 9900)].min() == 1


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
            print("ok", name)
