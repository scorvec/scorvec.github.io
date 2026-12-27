"""Mountain waves that grow, break and feed back on the wind below: a dry, compressible, non-linear slice across a range.

The full equations for the wind along the slice (u), the vertical motion (w), the potential temperature and the pressure
(Exner function), in heights that follow the terrain; the wind across the slice (v) is carried along, for its shear.
Third-order Runge-Kutta steps with short steps for the sound waves, implicit in the vertical (Klemp and Wilhelmson 1978,
Wicker and Skamarock 2002); 5th-order upwind advection along the slice, 3rd-order in the vertical; eddies the grid does
not hold mix as Smagorinsky and Lilly have it, less where the air is stable. The energy they take is the turbulence
forecast: EDR = its cube root. Both ends are held near the wind that comes in, and waves are absorbed below the top.

A slice: air cannot go around the mountains, so waves over a range with gaps, or in a wind along it, come out too strong.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

G, CP, RD, KAPPA = 9.80665, 1004.5, 287.04, 287.04 / 1004.5
MIX, PRANDTL = 0.18, 1.0 / 3.0  # Smagorinsky's constant; momentum's share over heat's
OFF = 0.55  # the implicit weight of the new values, above a half to damp sound
DAMP = 0.1  # of the pressure's change carried ahead, which damps sound along the slice


@dataclass
class Setup:
    """How a slice is run: steps in s, lengths in m."""

    dt: float = 4.0
    short: int = 6  # sound steps in one step, even
    top: float = 26000.0
    dz: float = 200.0
    calm: float = 17000.0  # waves are absorbed from here to the top
    calm_rate: float = 1 / 200.0
    edge: float = 40000.0  # width of the zones at both ends held near the incoming air
    edge_rate: float = 1 / 300.0
    drag: float = 0.0  # of the ground on the lowest layer; 0 = none


def _pad(q):
    """Two rows added below and above, in line with the last two."""
    a, b = 2 * q[0] - q[1], 2 * q[-1] - q[-2]
    return np.concatenate([[2 * a - q[0], a], q, [b, 2 * b - q[-1]]])


def _along(q, u, dx):
    """-u dq/dx, 5th-order upwind."""
    l1, r1, l2, r2, l3, r3 = (np.roll(q, s, axis=1) for s in (1, -1, 2, -2, 3, -3))
    return (-u * (45 * (r1 - l1) - 9 * (r2 - l2) + (r3 - l3)) + np.abs(u) * (r3 + l3 - 6 * (r2 + l2) + 15 * (r1 + l1) - 20 * q)) / (60 * dx)  # fmt: skip


def _up(q, s, dz):
    """-s dq/dzeta, 3rd-order upwind; s: the speed through the levels."""
    p = _pad(q)
    ll, l, m, r, rr = p[:-4], p[1:-3], p[2:-2], p[3:-1], p[4:]
    return (-s * (8 * (r - l) - (rr - ll)) - np.abs(s) * (rr + ll - 4 * (r + l) + 6 * m)) / (12 * dz)


def _left(q):
    return 0.5 * (q + np.roll(q, 1, axis=1))


def _right(q):
    return 0.5 * (q + np.roll(q, -1, axis=1))


class Slice:
    """The air over the terrain `ground` (m above the sea, even steps dx, level and alike at both ends). `sounding`: heights
    (m above the sea), potential temperature (K), wind along and across the slice (m/s), and the pressure (Pa) at the
    first height."""

    def __init__(self, dx, ground, sounding, p0, setup=None):
        self.s = s = setup or Setup()
        self.dx, self.time = dx, 0.0
        base = float(ground[0])
        h = np.asarray(ground, float) - base
        nz = round((s.top - base) / s.dz)
        depth, self.dz = nz * s.dz, s.dz
        face, mid = np.arange(nz + 1)[:, None] * s.dz, (np.arange(nz)[:, None] + 0.5) * s.dz
        self.jac = 1 - h / depth
        tilt = (np.roll(h, -1) - np.roll(h, 1)) / (2 * dx)
        self.zf, self.zc = base + h + face * self.jac, base + h + mid * self.jac
        self.tilt_w = tilt * (1 - face / depth)  # slope of the levels where w is
        self.jac_u = _left(self.jac[None])
        self.tilt_u = (h - np.roll(h, 1)) / dx * (1 - mid / depth)
        self._base(sounding, p0)
        weight = np.sin(0.5 * np.pi * np.clip((np.array([self.zc, self.zc]) - s.calm) / (s.top - s.calm), 0, 1))[0] ** 2
        n = h.size
        far = np.minimum(np.arange(n), n - 1 - np.arange(n)) * dx
        side = np.cos(0.5 * np.pi * np.clip(far / s.edge, 0, 1)) ** 2
        self.hold = weight * s.calm_rate + side * s.edge_rate
        self.hold_w = np.concatenate([self.hold[:1], 0.5 * (self.hold[1:] + self.hold[:-1]), self.hold[-1:]])
        self.u, self.v, self.th = self.u0.copy(), self.v0.copy(), self.th0.copy()
        self.w, self.pi = np.zeros_like(self.zf), np.zeros_like(self.zc)
        self.w[0] = self.tilt_w[0] * _right(self.u)[0]
        self.edr = np.zeros_like(self.zc)
        self.factors = {}

    def _base(self, sounding, p0):
        z, th, u, v = (np.asarray(a, float) for a in sounding)
        fine = np.arange(z[0], self.s.top + 1000, 10.0)
        air = np.interp(fine, z, th)
        ex = (p0 / 1e5) ** KAPPA - np.concatenate([[0], np.cumsum(G / CP * 20 / (air[1:] + air[:-1]))])

        def at(heights, a):
            return np.interp(heights, fine, a)

        self.th0, self.thw0 = at(self.zc, air), at(self.zf, air)
        self.ex0 = at(self.zc, ex)
        rho = 1e5 * ex ** (1 / KAPPA - 1) / (RD * air)
        self.rt, self.rtw = at(self.zc, rho * air), at(self.zf, rho * air)
        self.rtu = _left(self.rt * self.jac)
        sound = CP / (1 / KAPPA - 1) * self.ex0 * self.th0  # c^2 = cp / cv R T
        self.stiff = sound / (CP * self.rt * self.th0)
        self.u0, self.v0 = _left(np.interp(self.zc, z, u)), np.interp(self.zc, z, v)

    def _solver(self, dts):
        """The vertical sound solve's elimination, the same at every step of this length."""
        if dts not in self.factors:
            a = OFF * dts * self.stiff / (self.jac * self.dz)
            b = OFF * dts * CP * self.thw0 / (self.jac * self.dz)
            m = self.rtw.copy()
            m[[0, -1]] = 0
            low, up = -b[1:-1] * a[:-1] * m[:-2], -b[1:-1] * a[1:] * m[2:]
            diag = 1 + b[1:-1] * m[1:-1] * (a[1:] + a[:-1])
            gam, inv = np.zeros_like(diag), np.zeros_like(diag)
            inv[0] = 1 / diag[0]
            for k in range(1, len(diag)):
                gam[k] = up[k - 1] * inv[k - 1]
                inv[k] = 1 / (diag[k] - low[k] * gam[k])
            self.factors[dts] = low, gam, inv
        return self.factors[dts]

    def _through(self, u, w):
        """The speed through the levels, at their faces."""
        uc = _right(u)
        at = np.concatenate([uc[:1], 0.5 * (uc[1:] + uc[:-1]), uc[-1:]])
        s = (w - self.tilt_w * at) / self.jac
        s[[0, -1]] = 0
        return s, at

    def _mixing(self, u, v, w, th):
        """The eddies' share of the changes in u, v, w and th, and the energy they take."""
        dz = self.dz * self.jac
        uc, wc = _right(u), 0.5 * (w[1:] + w[:-1])

        def rise(q):
            return np.gradient(q, self.dz, axis=0) / self.jac

        def across(q):
            return (np.roll(q, -1, axis=1) - np.roll(q, 1, axis=1)) / (2 * self.dx)

        shear = (rise(uc) + across(wc)) ** 2 + rise(v) ** 2 + 2 * across(uc) ** 2 + 2 * ((w[1:] - w[:-1]) / dz) ** 2
        n2 = G * rise(th) / self.th0
        source = np.maximum(shear - n2 / PRANDTL, 0)
        k = np.minimum(MIX**2 * self.dx * dz * np.sqrt(source), 0.1 * dz**2 / self.s.dt)
        edr = np.cbrt(MIX**2 * self.dx * dz * source**1.5)

        def mixed(q, k, q0):
            up = 0.5 * (k[1:] + k[:-1]) * (q[1:] - q[:-1]) / dz
            flux = np.concatenate([0 * q[:1], up, 0 * q[:1]])
            d = q - q0
            side = _left(k) * (d - np.roll(d, 1, axis=1)) / self.dx
            return (flux[1:] - flux[:-1]) / dz + (np.roll(side, -1, axis=1) - side) / self.dx

        dw = mixed(wc, k, 0.0)
        return _left(mixed(uc, k, _right(self.u0))), mixed(v, k, self.v0), dw, mixed(th, k / PRANDTL, self.th0), edr

    def _slow(self, u, v, w, th, pi, mix):
        s = self.s
        su, uw = self._through(u, w)
        sc = 0.5 * (su[1:] + su[:-1])
        uc = _right(u)
        fu = _along(u, u, self.dx) + _up(u, _left(sc), self.dz) + mix[0] - _left(self.hold) * (u - self.u0)
        fv = _along(v, uc, self.dx) + _up(v, sc, self.dz) + mix[1] - self.hold * (v - self.v0)
        ft = _along(th, uc, self.dx) + _up(th, sc, self.dz) + mix[3] - self.hold * (th - self.th0)
        fw = _along(w, uw, self.dx) + _up(w, su, self.dz) - self.hold_w * w
        d = th - self.th0
        dw = 0.5 * (d[1:] + d[:-1])
        gap = CP * (pi[1:] - pi[:-1]) / (self.jac * self.dz)
        fw[1:-1] += G * dw / self.thw0[1:-1] - dw * gap + 0.5 * (mix[2][1:] + mix[2][:-1])
        fu -= CP * _left(d) * self._push(pi)
        if s.drag:
            fu[0] -= s.drag * np.hypot(u[0], _left(v)[0]) * u[0] / (self.jac_u[0] * self.dz)
        return fu, fv, fw, ft

    def _push(self, pi):
        """d(pi)/dx at even height, where u is."""
        rise = np.gradient(_left(pi), self.dz, axis=0) / self.jac_u
        return (pi - np.roll(pi, 1, axis=1)) / self.dx - self.tilt_u * rise

    def _sound(self, fu, fw, dts, n):
        """u, w and pi carried n short steps from the start of the step, under the slow changes."""
        u, w, pi, before = self.u, self.w.copy(), self.pi, self.pi
        low, gam, inv = self._solver(dts)
        thu = _left(self.th0)
        a = dts * self.stiff / self.jac
        b = dts * CP * self.thw0[1:-1] / (self.jac * self.dz)
        m = self.rtw.copy()
        m[[0, -1]] = 0
        for _ in range(n):
            u = u + dts * (fu - CP * thu * self._push(pi + DAMP * (pi - before)))
            before = pi
            uc = _right(u)
            at = np.concatenate([uc[:1], 0.5 * (uc[1:] + uc[:-1]), uc[-1:]])
            flow = self.rtu * u
            old = m * ((1 - OFF) * w - self.tilt_w * at)
            p = pi - a * ((np.roll(flow, -1, axis=1) - flow) / self.dx + (old[1:] - old[:-1]) / self.dz)
            x = w[1:-1] + dts * fw[1:-1] - b * ((1 - OFF) * (pi[1:] - pi[:-1]) + OFF * (p[1:] - p[:-1]))
            x[0] *= inv[0]
            for k in range(1, len(x)):
                x[k] = (x[k] - low[k] * x[k - 1]) * inv[k]
            for k in range(len(x) - 2, -1, -1):
                x[k] -= gam[k + 1] * x[k + 1]
            w[1:-1] = x
            w[0] = self.tilt_w[0] * uc[0]
            new = OFF * m * w
            pi = p - a * (new[1:] - new[:-1]) / self.dz
        return u, w, pi

    def step(self):
        s = self.s
        mix = self._mixing(self.u, self.v, self.w, self.th)
        self.edr = mix[4]
        now = self.u, self.v, self.w, self.th, self.pi
        for share, n in ((3, 1), (2, s.short // 2), (1, s.short)):
            fu, fv, fw, ft = self._slow(*now, mix)
            dt = s.dt / share
            u, w, pi = self._sound(fu, fw, dt / n, n)
            now = u, self.v + dt * fv, w, self.th + dt * ft, pi
        self.u, self.v, self.w, self.th, self.pi = now
        self.time += s.dt

    def run(self, seconds, each=0.0, look=None):
        """Carry the air on for so long; look(self) every `each` seconds."""
        due = self.time + each
        for _ in range(round(seconds / self.s.dt)):
            self.step()
            if look and self.time >= due - 1e-6:
                look(self)
                due += each
        if not np.isfinite(self.w).all():
            raise FloatingPointError(f"the slice blew up before {self.time:.0f} s")
        return self

    def richardson(self):
        """N^2 / shear^2 on the grid, from both winds."""
        rise = [np.gradient(q, self.dz, axis=0) / self.jac for q in (_right(self.u), self.v, self.th)]
        return G * rise[2] / self.th / np.maximum(rise[0] ** 2 + rise[1] ** 2, 1e-8)
