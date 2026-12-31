#!/usr/bin/env python3
"""indices.py on made-up air whose answers are known."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import indices as X

P = 100.0 * np.array([925, 850, 700, 600, 500, 400, 300, 250, 200, 150])
LAT, LON = np.arange(30.0, 61.0), np.arange(0.0, 360.0)
SHAPE = (P.size, LAT.size, LON.size)


def air(u=0.0, v=0.0, t=250.0, ps=1e5):
    """Isothermal air in hydrostatic balance."""
    z = np.broadcast_to((X.RD * t / X.G * np.log(1e5 / P))[:, None, None], SHAPE)
    return dict(u=np.broadcast_to(u, SHAPE) * 1.0, v=np.broadcast_to(v, SHAPE) * 1.0, t=np.full(SHAPE, t), z=z,
                ps=np.broadcast_to(ps, SHAPE[1:]) * 1.0)  # fmt: skip


def test_richardson():
    """Isothermal air has N^2 = g^2 / (cp T); with a shear of 0.01 1/s its Richardson number is 1e4 N^2."""
    f = air()
    f["u"] = 0.01 * f["z"]
    got = X.indices(f, P, LAT, LON)
    n2 = X.G**2 * X.KAPPA / (X.RD * 250.0)
    assert np.allclose(got["vws"], 0.01) and np.allclose(-got["ri"], n2 / 1e-4, rtol=1e-3)
    assert (got["tke"] < 0).all() and (got["wave"] == 0).all() and np.allclose(got["ri"], got["waveri"])


def test_solid_rotation():
    """Air turning with the Earth has no deformation or divergence."""
    got = X.indices(air(u=30.0 * np.cos(np.deg2rad(LAT))[:, None]), P, LAT, LON)
    assert got["deformation"][:, 1:-1].max() < 1e-8


def test_balance():
    """A zonal wind and the heights that balance it leave no residual; the same wind over flat heights does."""
    f = air(u=30.0 * np.cos(np.deg2rad(LAT))[:, None])
    r = np.deg2rad(LAT)
    u0 = 30.0
    phi = -(X.A * X.OMEGA * u0 + u0**2 / 2) * np.sin(r) ** 2
    ok = np.s_[:, 3:-3]
    flat = X.indices(f, P, LAT, LON)["nbe"][ok].min()
    f["z"] = f["z"] + (phi / X.G)[:, None]
    assert X.indices(f, P, LAT, LON)["nbe"][ok].max() < 0.05 * flat


def test_ellrod_knox():
    """TI1 where the flow is steady; where divergence has grown by 1e-5 1/s, 1e-6 more."""
    f = air(u=30.0 * np.cos(np.deg2rad(LAT))[:, None])
    same = X.indices(f, P, LAT, LON, f)
    assert np.allclose(same["ek"], same["ti1"]) and np.allclose(same["dvt"], 0)
    was = dict(u=f["u"], v=f["v"] - 1e-5 * X.A * np.deg2rad(LAT - 45)[:, None])
    got = X.indices(f, P, LAT, LON, was)
    assert np.allclose((got["ek"] - got["ti1"])[:, 15], 1e-6, rtol=1e-2)


def test_lighthill_ford():
    """A fast wind across weak vortices: the source is f U d(zeta)/dx."""
    k = 12
    f = air(u=30.0, v=0.5 * np.sin(k * np.deg2rad(LON)))
    got = X.indices(f, P, LAT, LON)["lhf"][0, 15]
    r, x = np.deg2rad(LAT[15]), np.deg2rad(LON)
    wave = k / (X.A * np.cos(r))
    want = -2 * X.OMEGA * np.sin(r) * 30.0 * 0.5 * wave**2 * np.sin(k * x)
    assert np.corrcoef(got, want)[0, 1] > 0.98 and 0.9 < got.std() / want.std() < 1.1


def test_wave():
    """Over a ridge the wave steepens as the air thins, and breaks where the wind turns against it; over flat ground none."""
    ps = np.full(SHAPE[1:], 1e5)
    ps[:, 100:104] = 8.8e4
    u = np.full(SHAPE, 20.0)
    got = X.indices(air(u=u, ps=ps), P, LAT, LON)["wave"][:, 15]
    assert got[-1, 102] > got[4, 102] > 0 and (got[:, 200] == 0).all()
    u[-3:] = -10.0
    assert X.indices(air(u=u, ps=ps), P, LAT, LON)["wave"][-1, 15, 102] in (0.0, 1.0)


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
            print("ok", name)
