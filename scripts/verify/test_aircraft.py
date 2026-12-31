#!/usr/bin/env python3
"""aircraft.py on fields and reports made up: reading a field at a place, the boxes, and the day's sums."""

import numpy as np
import pandas as pd

import aircraft as A  # isort: skip


def field(f):
    """f(lat, lon, ln p) on the levels and the grid."""
    p = np.log(np.array(A.U.LEVELS, float) * 100)[:, None, None]
    return f(A.G15.lat[None, :, None], A.G15.lon[None, None, :], p) + np.zeros((len(A.U.LEVELS), *A.G15.shape))


def test_pressure():
    for feet, hpa in ((10000, 696.8), (34000, 250.0), (39000, 197.0)):
        assert abs(A.pressure(feet * 0.3048) / 100 - hpa) < 0.7


def test_at():
    lat, lon, p = np.array([40.3, -33.0, 51.2]), np.array([-104.7, 151.1, -0.4]), np.array([25000.0, 70000.0, 21000.0])
    got = A.at(field(lambda la, lo, q: 2 * la + 10 * q), lat, lon, p)
    assert np.allclose(got, 2 * lat + 10 * np.log(p))
    wave = A.at(field(lambda la, lo, q: np.cos(np.deg2rad(lo))), lat, lon, p)
    assert np.allclose(wave, np.cos(np.deg2rad(lon)), atol=2e-3)  # across the grid's seam as well
    assert np.isnan(A.at(field(lambda la, lo, q: la), lat[:1], lon[:1], np.array([95000.0]))[0])


def test_boxed():
    r = pd.DataFrame(dict(lat=[40.1, 40.2, 40.1], lon=[-100.1, -100.2, -100.1], alt=[10000.0, 10010.0, 11000.0],
                          t=[220.0, 222.0, 215.0], u=[30.0, np.nan, 40.0], v=[0.0, np.nan, 5.0]))  # fmt: skip
    b = A.boxed(r).sort_values("alt")
    assert len(b) == 2 and b["t"].iloc[0] == 221 and b["u"].iloc[0] == 30 and list(b["nw"]) == [1, 1]


def test_sums():
    """A forecast 2 K too warm and 3 m/s off; a sensor 20 K off left out."""
    n = 200
    rng = np.random.default_rng(0)
    b = pd.DataFrame(dict(lat=rng.uniform(30, 48, n), lon=rng.uniform(-120, -75, n), alt=np.full(n, 10000.0)))
    b["p"], b["t"], b["u"], b["v"] = A.pressure(b["alt"]), 225.0, 30.0, 0.0
    b.loc[0, "t"] = 245.0

    def fields(t, u):
        return {k: field(lambda la, lo, q, x=x: x) for k, x in (("t", t), ("u", u), ("v", 0.0))}

    s = A.sums(b, {("ERA5", 0): fields(225.0, 30.0), ("GFS", 24): fields(227.0, 33.0)})
    g = s[(s["model"] == "GFS") & (s["region"] == "na") & (s["nw"] > 0)].iloc[0]
    assert (g["nt"], g["nw"], g["band"]) == (n - 1, n, 4), g
    assert (
        np.isclose(g["t_e"] / g["nt"], 2) and np.isclose(g["w_e2"] / g["nw"], 9) and np.isclose(g["s_e"] / g["nw"], 3)
    )


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
            print("ok", name)
