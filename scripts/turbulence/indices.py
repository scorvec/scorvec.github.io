"""Clear-air turbulence indices from a model's winds, temperatures and heights on pressure levels.

Each is worked out for the layers between neighbouring levels. A field is (level, lat, lon), levels from the ground up,
latitudes ascending. The indices, by what they look for:

  shear          speed (m/s, the yardstick), vws (the layer's vertical wind shear, 1/s), deformation (1/s),
                 ti1 = vws x deformation and ti2 = vws x (deformation - divergence) (Ellrod & Knapp 1992)
  stability      ri = -Richardson number, tke = the layer's shear production less its loss to stratification, Dz^2 (S^2 -
                 N^2 / Ri_c) with Ri_c = 0.5 (Colson & Panofsky 1965), brown = S^2 sqrt(0.3 (zeta + f)^2 + deformation^2)
                 (Brown 1973)
  imbalance      dvt = the growth of divergence over the last hours; ek = ti1 + DVT_C x that change (Ellrod & Knox 2010),
                 ekabs = the same with its size only, ekfine = that with a tenth of the constant, which was set on
                 coarser winds whose divergence changes less; nbe = |residual of the nonlinear balance equation|, front =
                 frontogenesis on the layer; lhf = the Lighthill-Ford source of gravity waves, f V.grad(zeta) + 2 f D
                 zeta - f k.(V x grad D) - 2 dJ(u, v)/dt (Knox, McCann & Williams 2008); ulturb1-3 = the turbulent
                 energy those waves release in the layer (McCann, Knox & Williams 2012), for a wave amplitude of
                 sqrt(lhf / one of LHF_ONE): the papers fitted that constant and do not give it
  mountain waves wave = the steepness N a / U of a wave launched by the terrain below and carried up with its momentum
                 flux, 1 where it breaks (Palmer et al. 1986); waveri = -Richardson number with that wave in it
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import uniform_filter

A, G, RD, KAPPA, OMEGA = 6.371e6, 9.80665, 287.05, 0.2857, 7.2921e-5
RI_C = 0.5
DVT_C = 0.1  # 1/s, on the change of divergence between forecast hours
LHF_ONE = (3e-12, 1e-11, 3e-11)  # 1/s^3: the source whose wave would just overturn
GROUPS = dict(
    shear=("speed", "vws", "deformation", "ti1", "ti2"),
    stability=("ri", "tke", "brown"),
    imbalance=("dvt", "ek", "ekabs", "ekfine", "nbe", "front", "lhf", "ulturb1", "ulturb2", "ulturb3"),
    mountain=("wave", "waveri"),
)
NAMES = tuple(n for g in GROUPS.values() for n in g)


class Sphere:
    """Derivatives on a regular latitude-longitude grid (degrees); periodic when it goes all the way round."""

    def __init__(self, lat, lon):
        r = np.deg2rad(lat)[:, None].astype(np.float32)
        self.cos, self.tan = np.maximum(np.cos(r), 0.02), np.clip(np.tan(r), -50, 50)
        self.f = 2 * OMEGA * np.sin(r)
        self.beta = 2 * OMEGA * np.cos(r) / A
        self.dy, self.dl = (float(A * np.deg2rad(a[1] - a[0])) for a in (lat, lon))
        self.round = abs((lon[-1] - lon[0]) + (lon[1] - lon[0]) - 360) < 1e-3

    def x(self, a):
        d = 0.5 * (np.roll(a, -1, -1) - np.roll(a, 1, -1)) if self.round else np.gradient(a, axis=-1)
        return d / (self.dl * self.cos)

    def y(self, a):
        return np.gradient(a, self.dy, axis=-2)


def ground(z, p, ps):
    """The model's terrain height (m) from its surface pressure and the heights (level, ...) of the levels p."""
    lp, ls = np.log(p), np.log(ps)
    out = z[0] + (ls - lp[0]) * (z[1] - z[0]) / (lp[1] - lp[0])
    for k in range(len(p) - 1):
        m = (ps <= p[k]) & (ps > p[k + 1])
        out = np.where(m, z[k] + (ls - lp[k]) * (z[k + 1] - z[k]) / (lp[k + 1] - lp[k]), out)
    return out


def rough(h, cells=7):
    """The standard deviation of the terrain height within a box of cells."""
    h = np.maximum(h, 0.0).astype(np.float64)  # a running sum in single precision leaves a trace over flat ground
    m = uniform_filter(h, cells, mode=("nearest", "wrap"))
    var = uniform_filter(h * h, cells, mode=("nearest", "wrap")) - m * m
    return np.sqrt(np.where(var > 1.0, var, 0.0)).astype(np.float32)


def steepness(u, v, n2, rho, z, h, launch):
    """N a / U (layer, ...) of a mountain wave of height h launched in the layer `launch` above the ground: its momentum
    flux rho N U a^2 is kept on the way up, except where it breaks, which leaves what a breaking wave can carry."""
    n = np.sqrt(np.maximum(n2, 1e-6))
    k = launch[None]
    u0, v0, n0, r0 = (np.take_along_axis(a, k, 0)[0] for a in (u, v, n, rho))
    speed = np.maximum(np.hypot(u0, v0), 0.1)
    flux = r0 * n0 * speed * np.minimum(h, speed / n0) ** 2
    out = np.zeros_like(u)
    for i in range(u.shape[0]):
        along = (u[i] * u0 + v[i] * v0) / speed
        s = np.sqrt(flux * n[i] / (rho[i] * np.maximum(along, 0.5) ** 3))
        s = np.where(along <= 0.5, np.where(flux > 0, 1.0, 0.0), s)
        on = i > launch
        out[i] = np.where(on, np.minimum(s, 1.0), 0.0)
        most = np.where(along > 0.5, rho[i] * along**3 / n[i], 0.0)
        flux = np.where(on, np.minimum(flux, most), flux)
    return out


def indices(f, p, lat, lon, before=None, hours=3.0):
    """f: {u, v, t, z: (level, lat, lon), ps} on p (Pa, falling); before: {u, v} `hours` earlier -> {name: (layer, ...)}."""
    s, p = Sphere(lat, lon), p.astype(np.float32)
    u, v, t, z = (f[k].astype(np.float32) for k in "uvtz")
    theta = t * (1e5 / p[:, None, None]) ** KAPPA

    def mid(a):
        return 0.5 * (a[1:] + a[:-1])

    ux, uy, vx, vy = s.x(u), s.y(u), s.x(v), s.y(v)
    div = ux + vy - v * s.tan / A
    turn = vx - uy + u * s.tan / A
    stretch, shear = ux - vy - v * s.tan / A, vx + uy + u * s.tan / A
    dz = np.maximum(np.diff(z, axis=0), 10.0)
    um, vm = mid(u), mid(v)
    s2 = (np.diff(u, axis=0) ** 2 + np.diff(v, axis=0) ** 2) / dz**2
    n2 = G * np.diff(np.log(theta), axis=0) / dz
    ri = n2 / np.maximum(s2, 1e-8)
    de, vws = mid(np.hypot(stretch, shear)), np.sqrt(s2)
    lap = s.x(s.x(z)) + s.y(s.y(z)) - s.tan / A * s.y(z)
    bend = s.x(u * v * s.tan / A) - s.y(s.cos * u**2 * s.tan / A) / s.cos  # the grid's own curvature
    nbe = -G * lap + s.f * turn + 2 * (ux * vy - vx * uy) - s.beta * u + bend
    tm = mid(theta)
    tx, ty = s.x(tm), s.y(tm)
    grad = np.maximum(np.hypot(tx, ty), 1e-8)
    front = -(tx**2 * mid(ux) + ty**2 * mid(vy) + tx * ty * mid(vx + uy)) / grad
    out = dict(
        speed=np.hypot(um, vm),
        vws=vws,
        deformation=de,
        ti1=vws * de,
        ti2=vws * (de - mid(div)),
        ri=-ri,
        tke=dz**2 * (s2 - n2 / RI_C),
        brown=s2 * np.sqrt(0.3 * mid(turn + s.f) ** 2 + de**2),
        nbe=mid(np.abs(nbe)),
        front=front,
    )
    dx, dy, zx, zy = s.x(div), s.y(div), s.x(turn), s.y(turn)
    ut = -G * s.x(z) + s.f * v - u * ux - v * uy + u * v * s.tan / A
    vt = -G * s.y(z) - s.f * u - u * vx - v * vy - u * u * s.tan / A
    jt = s.x(ut) * vy - s.y(ut) * vx + ux * s.y(vt) - uy * s.x(vt)
    out["lhf"] = lhf = mid(s.f * (u * zx + v * zy + 2 * div * turn - u * dy + v * dx) - 2 * jt)
    for i, one in enumerate(LHF_ONE, 1):
        a = np.sqrt(np.maximum(lhf, 0.0) / one)
        sheared = s2 * (1 + a * np.sqrt(np.maximum(ri, 0.0))) ** 2 - 4 * n2  # the eddies carry heat 4 x as well
        out[f"ulturb{i}"] = np.maximum(sheared, s2 + 4 * (a - 1) * n2)
    if before is not None:
        was = s.x(before["u"]) + s.y(before["v"]) - before["v"] * s.tan / A
        grown = mid(div - was)
        ti1, size = out["ti1"], np.abs(grown)
        out |= dict(dvt=grown / (3600.0 * hours), ek=ti1 + DVT_C * grown, ekabs=ti1 + DVT_C * size)
        out["ekfine"] = ti1 + 0.1 * DVT_C * size
    h = ground(z, p, f["ps"])
    pm = np.sqrt(p[1:] * p[:-1])[:, None, None]
    launch = np.argmax(mid(z) > h + 500.0, axis=0)
    wave = steepness(um, vm, n2, pm / (RD * mid(t)), mid(z), rough(h), launch)
    out["wave"] = wave
    root = np.sqrt(np.maximum(ri, 0.0))
    out["waveri"] = -np.where(ri > 0, ri * (1 - wave) / (1 + root * wave) ** 2, ri)
    return out
