#!/usr/bin/env python3
"""Tests of rrfs_cases.py: python scripts/turbulence/test_rrfs_cases.py"""

import cases as C
import hrrr_cases as H
import numpy as np
import rrfs_cases as Y


def column(p):
    """An even atmosphere at pressures p (Pa): 250 K, a wind of 10 m/s and 5 m/s more every km, and a wave in w."""
    n = 2 * H.HALF + 1
    z = np.broadcast_to((7317.0 * np.log(1e5 / p))[:, None, None], (p.size, n, n)).astype(float)
    x = np.sin(2 * np.pi * np.arange(n) / 10)[None, None]
    wave = 0.5 * x * np.ones_like(z)
    return dict(u=10 + 0.005 * z + 2 * wave, v=0 * z, t=0 * z + 250, z=z, w=wave), wave


def test_levels():
    """on levels 25 hPa apart shear and flux come out as they are, and the same thinned from closer levels"""
    p = 100.0 * Y.PRESSURES
    f, wave = column(p)
    b = {k: v[:, None].astype(np.float32) for k, v in f.items()}
    got = dict(zip([*H.FIELDS, *Y.WHOLE], Y.measures(Y.air(b, 0), 10500.0)))
    close = np.exp(np.linspace(np.log(9e4), np.log(5e3), 60))
    fine = column(close)[0]
    fine |= dict(p=np.broadcast_to(close[:, None, None], fine["t"].shape), tke=np.full_like(fine["t"], np.nan))
    other = dict(zip(got, Y.measures(Y.thinned(fine), 10500.0)))
    assert abs(got["vws"] - 0.005) < 1e-5 and np.isnan(got["tke"]) and abs(got["wsd"] - wave[0].std()) < 1e-3
    assert abs(got["flux"] - 2 * wave[0].var()) < 1e-3
    assert all(np.isnan(got[k]) or abs(got[k] - other[k]) < 1e-3 for k in got)


def test_north():
    """the last cell of the northern files, and which of the Rockies they hold"""
    assert np.allclose(H.cell(63.97977, -93.711435, Y.NORTH), (1104, 1648), atol=1e-2)
    assert H.inside(52.87, -118.08, Y.NORTH) and not H.inside(51.18, -115.57, Y.NORTH)


def test_parts():
    """the levels wanted, lowest first, the ground, and nothing else"""
    text = b"1:0:d=1:HGT:725 mb:6 hour fcst:\n2:10:d=1:TMP:100 mb:x:\n3:30:d=1:TMP:75 mb:x:\n4:40:d=1:HGT:surface:x:\n5:60:d=1:UGRD:30-0 mb above ground:x:"
    was, C.get = C.get, lambda url: text
    got = Y.parts("")
    C.get = was
    assert got == [(("z", 0), (0, 9)), (("t", 25), (10, 29)), (("zs", None), (40, 59))]


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
            print("ok", name)
