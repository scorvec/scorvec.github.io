#!/usr/bin/env python3
"""filaments.py on air made up: PV is right at rest, a streamer carried along loses nothing, one that fades is seen."""

import time

import filaments as F
import indices as X
import numpy as np

LAT, LON = np.arange(20.0, 60.1, 0.5), np.arange(0.0, 360.0, 0.5)
P = 100.0 * np.array([500, 450, 400, 350, 300, 275, 250, 225, 200])
S = X.Sphere(LAT, LON)


def test_pv_at_rest():
    theta = 300 + 0.0008 * (50000 - P)
    t = (theta * (P / 1e5) ** X.KAPPA)[:, None, None] * np.ones((1, LAT.size, LON.size))
    z = 0 * t.astype(np.float32)
    a = F.layers(dict(u=z, v=z, t=t.astype(np.float32), r=z), P, S)
    want = 1e6 * X.G * S.f[:, 0] * 0.0008
    assert np.allclose(a["pv"][3][:, 0], want, rtol=0.01), (a["pv"][3][40, 0], want[40])


def made(shift, size, u=40.0):
    """Layers of a zonal wind with a streamer 150 km wide, moved `shift` degrees at each latitude."""
    th = np.linspace(300, 360, 8)[:, None, None] * np.ones((1, LAT.size, LON.size))
    off = (LON[None] - 180 - shift[:, None] + 180) % 360 - 180
    pv = 1 + size * np.exp(-((off * 111.2 * np.cos(np.radians(LAT))[:, None] / 75) ** 2))
    one = np.ones_like(th)
    return {k: v.astype(np.float32) for k, v in dict(th=th, pv=pv * one, u=u * one, v=0 * one, r=30 * one).items()}


def followed(sizes):
    per = 40.0 * 3 * 3600 / (111200 * np.cos(np.radians(LAT)))  # degrees in 3 h
    now, *before = (made(-i * per, size) for i, size in enumerate(sizes))
    return F.faded(now, before, S, 2)


def test_carried():
    """Kept: less than a tenth of the streamer seems lost, by the reading between grid points."""
    got = followed((3.0, 3.0, 3.0))
    m = (LAT > 30) & (LAT < 50)
    assert got["pvloss6"][3][m].max() < 0.35 and got["pvfade6"][3][m].max() < 0.35
    assert got["pvfil"][3][m].max() > 1.5


def test_fading():
    got = followed((1.0, 2.0, 3.0))
    row = np.argmin(abs(LAT - 40))
    assert abs(got["pvloss6"][3][row].max() - 2) < 0.35 and abs(got["pvloss3"][3][row].max() - 1) < 0.25
    assert abs(np.argmax(got["pvloss6"][3][row]) - 360) <= 1  # at 180 E, where the streamer is now
    assert got["pvdry6"][3][row].max() == got["pvfade6"][3][row].max() > 0.9


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            t = time.time()
            test()
            print("ok", name, f"{time.time() - t:.1f} s")
