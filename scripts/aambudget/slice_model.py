"""A vertical slice of the atmosphere with the time stepping of semi-implicit semi-Lagrangian weather models, for asking
where the momentum goes over a hill.

Boussinesq, periodic in x, terrain-following levels z = zeta + (1 - zeta / top)^decay h(x), a rigid lid under a sponge.
Two time levels, Crank-Nicolson along the trajectory with weights (1 + eps) / 2 and (1 - eps) / 2 on its two ends,
trapezoidal trajectories, cubic Lagrange interpolation, and a flat constant-coefficient implicit operator with the
terrain's metric terms iterated. u, v and P are on full levels, b, w and W = G dzeta/dt on half levels, G = dz/dzeta:

  Du/Dt = -(P_x - P_z z_x) + f v    Dv/Dt = -f (u - U)    Dw/Dt = -P_z + b    Db/Dt = -N2 w    (G u)_x + W_zeta = 0

terrain 'path': b + N2 (z - zeta) is carried along the trajectory; 'grid': the slope wind u z_x is averaged along it.
Per unit density the momentum M = sum G u obeys dM/dt = T + (Coriolis) + (numerics), T = -sum P_s h_x being the mountain
torque of the slice. The sponge damps departures from each level's mean, so it takes nothing from M.
"""

from __future__ import annotations

import numpy as np
from numerics import cubic


class Slice:
    def __init__(self, hill, dx, dt, eps=0.0, terrain="grid", U=10.0, N=0.01, f=0.0, top=25e3, nz=100, decay=1.0,
                 sponge=15e3, sponge_time=400.0, iterations=8, diffusion=()):  # fmt: skip
        self.h, self.dx, self.dt, self.eps, self.terrain = hill, dx, dt, eps, terrain
        self.U, self.N2, self.f, self.top, self.nz, self.iterations = U, N * N, f, top, nz, iterations
        nx = self.nx = len(hill)
        self.x, self.dz = np.arange(nx) * dx, top / nz
        self.zf, self.zh = (np.arange(nz) + 0.5) * self.dz, np.arange(nz + 1) * self.dz
        self.k = 2 * np.pi * np.fft.rfftfreq(nx, dx)
        self.k[-1] = 0  # the two-grid wave has no derivative
        h, self.hx = hill[:, None], self.ddx(hill[:, None])
        flat, slope = (lambda z: (1 - z / top) ** decay), (lambda z: -decay / top * (1 - z / top) ** (decay - 1))
        self.Gf, self.Gh = 1 + slope(self.zf) * h, 1 + slope(self.zh) * h
        self.rise = flat(self.zh) * h  # z - zeta on half levels
        self.zxf, self.zxh = flat(self.zf) * self.hx, flat(self.zh) * self.hx
        self.u, self.v, self.P = np.full((nx, nz), U) / self.Gf, np.zeros((nx, nz)), np.zeros((nx, nz))
        self.b, self.W = np.zeros((nx, nz + 1)), np.zeros((nx, nz + 1))
        damp = lambda z: np.where(z > sponge, np.sin(0.5 * np.pi * (z - sponge) / (top - sponge)) ** 2, 0) / sponge_time  # noqa: E731
        self.damp_f, self.damp_h = damp(self.zf), damp(self.zh)
        self.tau = 0.5 * (1 + eps) * dt
        # explicit diffusion along the levels: (order, time in which it damps the two-grid wave by 1/e)
        order, time = diffusion or (2, np.inf)
        self.smooth = 1 / (1 + dt / time * (self.k * dx / np.pi) ** order)[:, None] if diffusion else None
        self.stiff = self.N2 + 1 / self.tau**2
        diagonal = -2 - (self.tau * self.k * self.dz) ** 2 * self.stiff
        self.pivot = np.zeros((nz - 1, len(self.k)))
        for j in range(nz - 1):
            self.pivot[j] = 1 / (diagonal - (self.pivot[j - 1] if j else 0))

    def start_steady(self, k: float, h0: float) -> None:
        """Start from the steady linear flow over a hill h0 cos(kx) too short to launch waves, which has no drag."""
        m = np.sqrt(k * k - self.N2 / self.U**2)
        crest, zeta = np.cos(k * self.x)[:, None], [self.zf[None], self.zh[None]]
        rise = [self.to_full(self.rise), self.rise]
        lift = [
            h0 * crest * np.exp(-m * (z + r)) for z, r in zip(zeta, rise)
        ]  # of the air passing full and half levels
        flow = self.Gf * (self.U + m * self.U * lift[0])
        flow += (self.U * self.top - flow.sum(1) * self.dz)[
            :, None
        ] / self.top  # the same transport through every column
        self.u, self.P = flow / self.Gf, -self.U * m * self.U * lift[0]
        self.b = -self.N2 * lift[1]
        self.W[:, 1:] = -np.cumsum(self.ddx(flow), axis=1) * self.dz
        self.W[:, -1] = 0

    def ddx(self, a):
        return np.fft.irfft(1j * self.k[:, None] * np.fft.rfft(a, axis=0), self.nx, axis=0)

    @staticmethod
    def to_full(a):
        return 0.5 * (a[:, 1:] + a[:, :-1])

    @staticmethod
    def to_half(a):
        inner = 0.5 * (a[:, 1:] + a[:, :-1])
        return np.hstack([1.5 * a[:, :1] - 0.5 * a[:, 1:2], inner, 1.5 * a[:, -1:] - 0.5 * a[:, -2:-1]])

    def pz(self, P):
        inner = (P[:, 1:] - P[:, :-1]) / self.dz / self.Gh[:, 1:-1]
        return np.hstack([2 * inner[:, :1] - inner[:, 1:2], inner, 2 * inner[:, -1:] - inner[:, -2:-1]])

    def push(self, P):
        """The horizontal pressure gradient force on full levels."""
        return -(self.ddx(P) - self.to_full(self.pz(P)) * self.zxf)

    def stencil(self, x, z, full):
        """Where the departure points sit on the grid of full or half levels."""
        gx, gz = x / self.dx, z / self.dz - (0.5 if full else 0)
        i = np.floor(gx).astype(int)
        j = np.clip(np.floor(gz).astype(int), 1, self.nz - (3 if full else 2))
        return i, cubic(gx - i), j, cubic(gz - j)

    def at(self, a, stencil):
        i, wx, j, wz = stencil
        return sum(wx[m] * sum(wz[n] * a[(i + m - 1) % self.nx, j + n - 1] for n in range(4)) for m in range(4))

    def solve(self, Fu, Fb):
        """W and P from (G u)_x + W_zeta = 0 with G u = Fu - tau P_x and P_zeta = Fb - tau stiff W."""
        k = self.k[:, None]
        fu, fb = np.fft.rfft(Fu, axis=0), np.fft.rfft(Fb, axis=0)
        y = (-1j * k * self.dz * (fu[:, 1:] - fu[:, :-1]) - self.tau * k * k * self.dz**2 * fb[:, 1:-1]).T.copy()
        for j in range(self.nz - 1):
            y[j] = (y[j] - (y[j - 1] if j else 0)) * self.pivot[j]
        for j in range(self.nz - 3, -1, -1):
            y[j] -= self.pivot[j] * y[j + 1]
        w, p = np.zeros((len(self.k), self.nz + 1), complex), np.zeros((len(self.k), self.nz), complex)
        w[1:-1, 1:-1] = y.T[1:-1]
        p[1:-1] = (-1j * k * fu - (w[:, 1:] - w[:, :-1]) / self.dz)[1:-1] / (self.tau * k[1:-1] ** 2)
        p[0, 1:] = np.cumsum(fb[0, 1:-1]) * self.dz
        return np.fft.irfft(w, self.nx, axis=0), np.fft.irfft(p, self.nx, axis=0)

    def step(self):
        dt, tau, late = self.dt, self.tau, self.dt - self.tau
        path, N2, Gf, Gh = self.terrain == "path", self.N2, self.Gf, self.Gh
        u, v, b, W, P = self.u, self.v, self.b, self.W, self.P
        uh, rate = self.to_half(u), W / Gh
        ratef = self.to_full(rate)
        # what each parcel brings from the start of the step
        old_u, old_v = u + late * (self.push(P) + self.f * v), v - late * self.f * (u - self.U)
        old_b = b - late * N2 * (rate if path else uh * self.zxh + W) + (N2 * self.rise if path else 0)
        old_w = uh * self.zxh + W + late * (b - self.pz(P))
        X, Zf, Zh = self.x[:, None], self.zf[None], self.zh[None]
        inside = lambda z: np.clip(z, 0, self.top)  # noqa: E731
        xf, zf, xh, zh = X - dt * u, inside(Zf - dt * ratef), X - dt * uh, inside(Zh - dt * rate)
        for turn in range(self.iterations):
            new_rate, new_uh = self.W / Gh, self.to_half(self.u)
            new_ratef = self.to_full(new_rate)
            for _ in range(1 if turn else 2):
                sf, sh = self.stencil(xf, zf, True), self.stencil(xh, zh, False)
                xf = X - 0.5 * dt * (self.u + self.at(u, sf))
                zf = inside(Zf - 0.5 * dt * (new_ratef + self.at(ratef, sf)))
                xh = X - 0.5 * dt * (new_uh + self.at(uh, sh))
                zh = inside(Zh - 0.5 * dt * (new_rate + self.at(rate, sh)))
                zh[:, 0], zh[:, -1] = 0, self.top
            sf, sh = self.stencil(xf, zf, True), self.stencil(xh, zh, False)
            Au, Ab, Aw = self.at(old_u, sf), self.at(old_b, sh), self.at(old_w, sh)
            if self.f:
                self.v = self.at(old_v, sf) - tau * self.f * (self.u - self.U)
                Au = Au + tau * self.f * self.v
            climb = new_uh * self.zxh
            Fu = Gf * Au + tau * ((1 - Gf) * self.ddx(self.P) + Gf * self.to_full(self.pz(self.P)) * self.zxf)
            Fb = Ab - (N2 * (self.rise + tau * (1 / Gh - 1) * self.W) if path else tau * N2 * climb)
            Fp = Fb + (Gh - 1) * self.b + (Gh * (Aw - climb) - (Gh - 1) * self.W) / tau
            self.W, self.P = self.solve(Fu, Fp)
            self.b, before = Fb - tau * N2 * self.W, self.u
            self.u = (Fu - tau * self.ddx(self.P)) / Gf
            if np.abs(self.u - before).max() < 1e-10 * self.U:
                break
        if self.smooth is not None:  # on the wind components and the buoyancy, as they stand on the levels
            w = self.to_half(self.u) * self.zxh + self.W
            self.u, self.b, w = (
                np.fft.irfft(self.smooth * np.fft.rfft(a, axis=0), self.nx, axis=0) for a in (self.u, self.b, w)
            )
            self.W = w - self.to_half(self.u) * self.zxh
            self.W[:, [0, -1]] = 0
        flow = Gf * self.u
        mean = flow.mean(0)
        self.u = (mean + (flow - mean) / (1 + dt * self.damp_f)) / Gf
        self.b, self.v = self.b / (1 + dt * self.damp_h), self.v / (1 + dt * self.damp_f)

    def surface_pressure(self):
        gradient = self.pz(self.P)
        return self.P[:, 0] - 0.5 * self.dz * self.Gh[:, 0] * (0.75 * gradient[:, 0] + 0.25 * gradient[:, 1])

    def budget(self) -> tuple:
        """(momentum, mountain torque, Coriolis force, upward momentum flux by half level, surface pressure)."""
        cell, ps = self.dx * self.dz, self.surface_pressure()
        flux = ((self.to_half(self.u) - self.U) * self.W - self.to_half(self.P) * self.zxh).sum(0) * self.dx
        coriolis = self.f * (self.Gf * self.v).sum() * cell
        return (self.Gf * self.u).sum() * cell, -(ps * self.hx[:, 0]).sum() * self.dx, coriolis, flux, ps


def run(until: float, over: float, scale: float, steady: tuple = (), **setup) -> dict:
    """Integrate to `until` seconds; the budget averaged over the last `over`, in units of `scale` (a drag, m3 s-2).
    steady: (k, h0) for start_steady."""
    s = Slice(**setup)
    if steady:
        s.start_steady(*steady)
    steps, kept = round(until / s.dt), round(over / s.dt)
    rows = []
    for i in range(steps + 1):
        if i >= steps - kept:
            rows.append(s.budget())
        if i < steps:
            s.step()
    M, T, C, F, ps = (np.array(c) for c in zip(*rows))
    mean = lambda a: 0.5 * (a[1:] + a[:-1]).mean(0)  # noqa: E731
    torque, change = mean(T) / scale, (M[-1] - M[0]) / (kept * s.dt) / scale
    return dict(
        drag=-torque,
        change=change,
        numerics=change - torque - mean(C) / scale,
        swing=T.std() / scale,
        low_wind=float((s.Gf * s.u)[:, s.zf < 500].mean() / s.U),
        flux=(-mean(F) / scale).tolist(),
        z=s.zh.tolist(),
        ps=mean(ps).tolist(),
        hill=s.h.tolist(),
    )
