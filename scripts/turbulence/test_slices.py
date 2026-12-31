#!/usr/bin/env python3
"""slices.py on air made up: the slice lies along the wind over a ridge, and its incoming air is the air put in."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import breaking_wave as B
import hrrr_cases as H
import slices as L


def patch(u=20.0, v=20.0):
    """A ridge of 1,500 m lying across a wind from the south-west, over ground at 1,000 m; N = 0.01."""
    n = 2 * L.REACH + 1
    y, x = np.meshgrid(np.arange(n) - L.REACH, np.arange(n) - L.REACH, indexing="ij")
    far = (x + y) / np.sqrt(2) * H.DX
    zs = 1000 + 1500 / (1 + (far / 12000) ** 2)
    up = np.linspace(0, 1, H.LEVELS) ** 1.5 * 19000 + 10
    z = zs + up[:, None, None]
    th = 295 * np.exp(1e-4 * z / B.G)
    ex = 1 - B.G**2 / (B.CP * 295 * 1e-4) * (1 - np.exp(-1e-4 * z / B.G))
    exs = 1 - B.G**2 / (B.CP * 295 * 1e-4) * (1 - np.exp(-1e-4 * zs / B.G))
    return dict(u=0 * z + u, v=0 * z + v, t=th * ex, z=z, zs=zs, ps=1e5 * exs ** (1 / B.KAPPA))


def test_cut():
    x, f, flow, way = L.cut(patch())
    assert np.allclose(way, 0.5**0.5)
    assert abs(flow - 28.3) < 0.1 and np.allclose(f["u"], flow, atol=0.01) and np.abs(f["v"]).max() < 0.01
    want = 1000 + 1500 / (1 + (x / 12) ** 2)
    assert np.abs(f["zs"] - want).max() < 60, np.abs(f["zs"] - want).max()


def test_incoming():
    x, f, *_ = L.cut(patch())
    (z, th, u, _), p0 = L.incoming(x, f, 1000.0, 26000.0)
    m = (z > 1500) & (z < 17000)
    assert np.abs(th - 295 * np.exp(1e-4 * z / B.G))[m].max() < 1.0 and np.allclose(u, 28.28, atol=0.02)
    want = 1e5 * (1 - B.G**2 / (B.CP * 295 * 1e-4) * (1 - np.exp(-1e-4 * 1000 / B.G))) ** (1 / B.KAPPA)
    assert abs(p0 - want) < 150, (p0, want)


def test_observed():
    """A balloon through the same air gives the same incoming air as the model's columns."""
    x, f, _, way = L.cut(patch())
    want, p0 = L.incoming(x, f, 1000.0, 26000.0)
    a = patch()
    z, p, t = a["z"][:, 0, 0], np.empty(H.LEVELS), a["t"][:, 0, 0]
    ex = 1 - B.G**2 / (B.CP * 295 * 1e-4) * (1 - np.exp(-1e-4 * z / B.G))
    p = 1e5 * ex ** (1 / B.KAPPA)
    levels = np.column_stack([z, p, t, 0 * z + 20, 0 * z + 20, z / 5])
    levels[5, 2], levels[7, 3] = np.nan, np.nan
    got, q0 = L.observed(levels, way, 1000.0, 26000.0)
    m = got[0] < 17000
    assert np.abs(got[1] - want[1])[m].max() < 1.5 and np.allclose(got[2], want[2], atol=0.1)
    assert np.abs(got[3]).max() < 0.1 and abs(p0 - q0) < 200


def test_cut_turned():
    """Turned and set aside: the wind has a part across it, and the ridge, the same everywhere, is met as before."""
    f = patch()
    _, a, flow, way = L.cut(f, 90.0)
    assert np.allclose(way, (-(0.5**0.5), 0.5**0.5)) and np.abs(a["u"]).max() < 0.01 and np.allclose(a["v"], -flow)
    assert np.ptp(a["zs"]) < 60 and np.abs(L.cut(f, 0.0, 10.0)[1]["zs"] - L.cut(f)[1]["zs"]).max() < 60


def test_changed():
    x, f, *_ = L.cut(patch())
    want, _ = L.incoming(x, f, 1000.0, 26000.0)
    rng = np.random.default_rng(1)
    many = [L.changed(L.incoming, rng)(x, f, 1000.0, 26000.0)[0] for _ in range(60)]
    off = np.array([m[2] - want[2] for m in many])
    assert 2.0 < off.std() < 3.0 and abs(off.mean()) < 0.4, (off.std(), off.mean())
    assert all((np.diff(m[1]) > 0).all() for m in many)


def test_chances():
    z = np.broadcast_to(np.linspace(0, 16000, 81)[:, None], (81, 2 * L.SIDE + 5))
    calm, rough = (dict(z=z, edr=np.where((z > 8000) & (z < 9000), e, 0)) for e in (0.0, 0.4))
    got = L.chances(np.arange(5), [calm, rough])
    assert got[L.HEIGHTS == 8500].min() == 0.5 and got[L.HEIGHTS == 6000].max() == 0


def test_run():
    """Half an hour of the slice: waves over the ridge, and the results in order."""
    hours, L.HOURS = L.HOURS, 0.5
    f = patch()
    x, along, *_ = L.cut(f)
    (near, column, ri, wind, w), _, fields = L.run(x, along, 10500.0)
    L.HOURS = hours
    assert 0 <= near <= column + 1e-6 and ri > 0.2 and 28 < wind < 80 and w > 0.2, (near, column, ri, wind, w)
    assert fields["ground"].max() > 2300 and np.isfinite(fields["u"]).all()
    got = H.above_sea(L.centre(f), dict(kind=3, alt=10668.0))
    assert abs(got - 10668) < 600, got


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
            print("ok", name)
