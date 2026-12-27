#!/usr/bin/env python3
"""lowjet.py on made-up wind profiles. python scripts/models/test_lowjet.py"""

import numpy as np

import lowjet as L

H = np.array([8, 40, 90, 160, 290, 450, 620, 820, 1080, 1350, 1640, 1940, 2300, 2700, 3200, 3760], float)


def column(speed):
    """a westerly profile given by speed(height) as a 1 x 1 grid"""
    u = np.array([speed(z) for z in H])[:, None, None]
    return u, np.zeros_like(u), H[:, None, None]


def test_jet():
    u, v, h = column(lambda z: 25 * np.exp(-(((z - 450) / 400) ** 2)))
    um, _, hm, jet = L.strongest(u, v, h)
    assert um[0, 0] == 25 and hm[0, 0] == 450 and jet[0, 0]


def test_deep_storm():
    """wind that keeps rising with height is strong but is no jet"""
    u, v, h = column(lambda z: 10 + 0.01 * z)
    um, _, hm, jet = L.strongest(u, v, h)
    assert hm[0, 0] == 1940 and abs(um[0, 0] - 29.4) < 1e-9 and not jet[0, 0]


def test_drop_after_a_rise():
    """a fall that comes only after the wind has passed the maximum again does not count"""
    u, v, h = column(lambda z: 20 if z == 450 else 30 if z == 2300 else 5 if z > 2300 else 17)
    assert not L.strongest(u, v, h)[3][0, 0]


def test_weak_or_shallow():
    u, v, h = column(lambda z: 11 if z == 450 else 2)
    assert not L.strongest(u, v, h)[3][0, 0]
    u, v, h = column(lambda z: 20 if z == 40 else 8)
    assert not L.strongest(u, v, h)[3][0, 0]


def test_patches():
    jet = np.zeros((40, 40), bool)
    jet[10:30, 10:30] = True
    jet[20, 20], jet[3, 3] = False, True
    out = L.patches(jet)
    assert out[20, 20] and not out[3, 3] and abs(int(out.sum()) - 400) < 40


def test_shear():
    u, v, h = column(lambda z: 0.02 * z)
    du, dv = L.shear(u, v, h, np.full((1, 1), 2.0), np.full((1, 1), -3.0))
    assert abs(du[0, 0] - (0.02 * L.SHEAR_TOP - 2)) < 1e-9 and dv[0, 0] == 3


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
            print("ok", name)
