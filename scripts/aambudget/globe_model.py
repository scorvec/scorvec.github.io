"""A dry global model with the time stepping of numerics.py, to try its weights on the real atmosphere: hydrostatic,
spectral, on terrain-following (sigma) levels, two-time-level semi-Lagrangian and iterated semi-implicit. Each step
weights the forces (1 + eps) / 2 at its new end and (1 - eps) / 2 at its old one, averaged along the air's path; surface
pressure is stepped on the grid.

No moisture or heating. Friction slows the lowest 30% of the air, over a day at the ground; del-4 diffusion damps the
smallest wave in two hours; the waves above 60 hPa are damped. Needs ducc0 and numba. Used by globe_runs.py.
"""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor

import ducc0
import numba
import numpy as np

SHT = ducc0.sht.experimental
A, OMEGA, G, RD, KAPPA = 6.371e6, 7.292e-5, 9.80665, 287.0, 2 / 7
T_REF = 350.0  # K, of the linear part that is solved implicitly
HADLEY = 1e18  # kg m2 s-2
POOL = ThreadPoolExecutor(int(os.environ.get("GLOBE_THREADS", "4")))


def each(job, *levels) -> np.ndarray:
    """A job done on every level, the levels side by side."""
    return np.array(list(POOL.map(job, *levels)))


@numba.njit(nogil=True, fastmath=True)
def lagrange(at, nodes, first, out):
    """Cubic weights at `at` for the four nodes from `first` on."""
    for m in range(4):
        w = 1.0
        for n in range(4):
            if n != m:
                w *= (at - nodes[first + n]) / (nodes[first + m] - nodes[first + n])
        out[m] = w


@numba.njit(nogil=True, fastmath=True)
def carry_level(fields, from_x, from_y, from_z, from_sigma, theta, sigma, out, k):
    """Fields (n, level, latitude with two rows added past each pole, longitude) at the departure points of level k,
    cubic in each direction, and linear in the top and bottom layers."""
    n_fields, n_lev, n_lat, n_lon = fields.shape
    n_lat -= 4
    wx, wy, wz = np.empty(4), np.empty(4), np.empty(4)
    spacing = 2 * np.pi / n_lon
    for j in range(n_lat):
        for i in range(n_lon):
            t = np.arccos(min(1.0, max(-1.0, from_z[k, j, i])))
            cell = np.arctan2(from_y[k, j, i], from_x[k, j, i]) % (2 * np.pi) / spacing
            i0 = int(cell)
            r = cell - i0
            wx[0] = -r * (r - 1) * (r - 2) / 6
            wx[1] = (r + 1) * (r - 1) * (r - 2) / 2
            wx[2] = -(r + 1) * r * (r - 2) / 2
            wx[3] = (r + 1) * r * (r - 1) / 6
            j0 = int((t - theta[2]) / (theta[n_lat // 2 + 3] - theta[n_lat // 2 + 2])) + 2
            j0 = min(max(j0, 1), n_lat + 1)
            while j0 > 1 and theta[j0] > t:
                j0 -= 1
            while j0 < n_lat + 1 and theta[j0 + 1] <= t:
                j0 += 1
            lagrange(t, theta, j0 - 1, wy)
            s = min(max(from_sigma[k, j, i], sigma[0]), sigma[n_lev - 1])
            k0 = min(k, n_lev - 2)
            while k0 > 0 and sigma[k0] > s:
                k0 -= 1
            while k0 < n_lev - 2 and sigma[k0 + 1] <= s:
                k0 += 1
            if k0 in (0, n_lev - 2):
                lowest, deep = k0, 2
                wz[1] = (s - sigma[k0]) / (sigma[k0 + 1] - sigma[k0])
                wz[0] = 1 - wz[1]
            else:
                lowest, deep = k0 - 1, 4
                lagrange(s, sigma, lowest, wz)
            for f in range(n_fields):
                total = 0.0
                for c in range(deep):
                    for b in range(4):
                        row = 0.0
                        for d in range(4):
                            row += wx[d] * fields[f, lowest + c, j0 - 1 + b, (i0 - 1 + d) % n_lon]
                        total += wz[c] * wy[b] * row
                out[f, k, j, i] = total


class Globe:
    """The grid, the operators and one time step. A state is a dict: vorticity, divergence, temperature and log surface
    pressure as spherical harmonics (za, Da, Ta, qa), and on the grid (u, v, T, Dg, q, and gq, the gradient of q)."""

    def __init__(self, truncation: int, n_lat: int, n_lev: int, dt: float, eps: float, iterations: int = 3):
        self.L, self.J, self.I, self.K = truncation, n_lat, 2 * n_lat, n_lev
        self.dt, self.b, self.iterations = dt, 0.5 * (1 + eps), iterations
        x, w = np.polynomial.legendre.leggauss(n_lat)
        self.mu = -x  # sine of latitude, north to south
        self.area = (w * 2 * np.pi / self.I * A**2)[:, None]  # m2 of a cell
        theta = np.arccos(self.mu)
        self.cos, self.f = np.sin(theta)[:, None], 2 * OMEGA * self.mu[:, None]
        lon, m = np.arange(self.I) * 2 * np.pi / self.I, self.mu[:, None]
        cl, sl = np.cos(lon)[None], np.sin(lon)[None]
        self.up = np.stack([self.cos * cl, self.cos * sl, m * np.ones_like(cl)])
        self.east = np.stack([-sl * np.ones_like(m), cl * np.ones_like(m), 0 * m * cl])
        self.north = np.stack([-m * cl, -m * sl, self.cos * np.ones_like(cl)])
        past = 2 * np.pi - theta
        self.theta = np.concatenate([[-theta[1], -theta[0]], theta, [past[-1], past[-2]]])
        self.levels(np.linspace(0, 1, n_lev + 1))
        degree = [np.arange(m, truncation + 1) for m in range(truncation + 1)]
        order = np.concatenate([np.full(len(d), m) for m, d in enumerate(degree)])
        self.degree = np.concatenate(degree)
        square = self.degree * (self.degree + 1.0)
        self.lap, self.root = square / A**2, np.sqrt(square)
        self.unroot = np.where(square > 0, 1 / np.where(square > 0, self.root, 1), 0)
        self.shape = dict(lmax=truncation, mmax=truncation, nthreads=1)
        self.grid_shape = dict(geometry="GL", ntheta=self.J, nphi=self.I)
        self.signs()
        implicit = self.hydrostatic @ self.warming + RD * T_REF * np.outer(np.ones(n_lev), self.d)
        bdt2 = (self.b * dt) ** 2 / A**2
        self.solver = np.array(
            [np.linalg.inv(np.eye(n_lev) + bdt2 * n * (n + 1) * implicit) for n in range(truncation + 1)]
        )
        self.diffusion = 1 / (1 + dt / 7200 * (square / (truncation * (truncation + 1))) ** 2)
        self.friction = 1 / (1 + dt * np.clip((self.sigma - 0.7) / 0.3, 0, None) / 86400)[:, None]
        sponge = 1 / (1 + dt * np.clip((0.06 - self.sigma) / 0.06, 0, None) / 10800)
        self.sponge = np.where(order[None] > 0, sponge[:, None], 1.0)  # not on the zonal mean
        # temperature is diffused as if on pressure levels: less its part that follows the terrain
        self.follows = np.where(self.sigma > 0.23, 0.19 * 288 * self.sigma**0.19, 0)[:, None]

    def levels(self, h: np.ndarray) -> None:
        """Layers thin at the ground and the top, and the vertical sums of Simmons and Burridge (1981)."""
        half = h * (0.35 + h * (1.15 - 0.5 * h))
        self.half = half / half[-1]
        self.d = np.diff(self.half)
        self.log = np.zeros(self.K)
        self.log[1:] = np.log(self.half[2:] / self.half[1:-1])
        self.alpha = np.full(self.K, np.log(2.0))
        self.alpha[1:] = 1 - self.half[1:-1] / self.d[1:] * self.log[1:]
        self.sigma = np.exp(-self.alpha) * self.half[1:]
        self.hydrostatic = RD * (np.diag(self.alpha) + np.triu(np.tile(self.log, (self.K, 1)), 1))
        below = np.tril(np.outer(self.log / self.d, self.d), -1)
        self.warming = KAPPA * T_REF * (below + np.diag(self.alpha))

    def signs(self) -> None:
        """The transforms' sign conventions for a gradient and a rotation, found from cos(colatitude)."""
        one = np.zeros((2, self.degree.size), complex)
        one[0, 1] = 1.0
        scalar = SHT.synthesis_2d(alm=one[:1], spin=0, **self.grid_shape, **self.shape)[0]
        slope, middle = -scalar[0, 0] / self.mu[0], self.J // 2
        grad = SHT.synthesis_2d(alm=one * self.root, spin=1, **self.grid_shape, **self.shape)
        turn = SHT.synthesis_2d(alm=one[::-1] * self.root, spin=1, **self.grid_shape, **self.shape)
        self.sign_grad, self.sign_turn = (float(np.sign(a * slope)) for a in (grad[0, middle, 0], turn[1, middle, 0]))

    # between the grid and the spherical harmonics

    def to_grid(self, a: np.ndarray) -> np.ndarray:
        return each(lambda x: SHT.synthesis_2d(alm=x[None], spin=0, **self.grid_shape, **self.shape)[0], a)

    def to_waves(self, g: np.ndarray) -> np.ndarray:
        return each(lambda x: SHT.analysis_2d(map=x[None], spin=0, geometry="GL", **self.shape)[0], g)

    def vector(self, waves: np.ndarray) -> np.ndarray:
        south, east = SHT.synthesis_2d(alm=waves, spin=1, **self.grid_shape, **self.shape)
        return np.stack([east, -south])

    def gradient(self, a: np.ndarray) -> np.ndarray:
        """Eastward and northward gradient."""
        up = self.sign_grad * self.root / A
        return each(lambda x: self.vector(np.stack([up * x, 0 * x])), a).transpose(1, 0, 2, 3)

    def wind(self, vorticity: np.ndarray, divergence: np.ndarray) -> np.ndarray:
        g, t = -self.sign_grad * A * self.unroot, -self.sign_turn * A * self.unroot
        return each(lambda z, d: self.vector(np.stack([g * d, t * z])), vorticity, divergence).transpose(1, 0, 2, 3)

    def turning(self, u: np.ndarray, v: np.ndarray, geometry: str = "GL") -> np.ndarray:
        """Vorticity and divergence of a wind."""

        def one(east, north):
            grad, turn = SHT.analysis_2d(map=np.stack([-north, east]), spin=1, geometry=geometry, **self.shape)
            return np.stack([-self.sign_turn * self.root * turn / A, -self.sign_grad * self.root * grad / A])

        return each(one, u, v).transpose(1, 0, 2)

    def state(self, za, Da, Ta, qa) -> dict:
        u, v = self.wind(za, Da)
        on_grid = dict(u=u, v=v, T=self.to_grid(Ta), Dg=self.to_grid(Da), q=self.to_grid(qa[None])[0])
        return dict(za=za, Da=Da, Ta=Ta, qa=qa, gq=self.gradient(qa[None])[:, 0], **on_grid)

    def terrain(self, height: np.ndarray) -> None:
        self.height = height
        self.ground = self.to_waves(G * height[None])[0]
        self.slope = self.gradient(self.ground[None])[0][0] / G  # toward the east

    # the equations

    def forces(self, s: dict) -> tuple:
        """The rates of change of wind, temperature and log surface pressure; the same less the linear part; and the
        air's motion through the levels."""
        u, v, T, (qx, qy) = s["u"], s["v"], s["T"], s["gq"]
        d, log, alpha = (a[:, None, None] for a in (self.d, self.log, self.alpha))
        along = u * qx + v * qy
        out = (s["Dg"] + along) * d
        summed = np.cumsum(out, 0)
        total = summed[-1]
        omega = along - (log * (summed - out) + alpha * out) / d  # over pressure
        phi = np.tensordot(self.hydrostatic, s["Ta"], 1)
        px, py = self.gradient(phi + self.ground[None])
        wind = np.stack([self.f * v - px - RD * T * qx, -self.f * u - py - RD * T * qy])
        heat = KAPPA * T * omega
        linear = self.gradient(phi + RD * T_REF * s["qa"][None])
        rest = (
            wind + linear,
            heat + np.tensordot(self.warming, s["Dg"], 1),
            -total + np.tensordot(self.d, s["Dg"], 1),
        )
        through = np.zeros((self.K + 1, self.J, self.I))
        through[1:] = self.half[1:, None, None] * total - summed
        through[-1] = 0
        return (wind, heat, -total), rest, 0.5 * (through[1:] + through[:-1])

    def cartesian(self, u: np.ndarray, v: np.ndarray) -> np.ndarray:
        return self.east[:, None] * u + self.north[:, None] * v

    def past_poles(self, a: np.ndarray) -> np.ndarray:
        def across(rows):
            return np.roll(rows, self.I // 2, -1)

        ends = [across(a[..., j : j + 1, :]) for j in (1, 0, self.J - 1, self.J - 2)]
        return np.concatenate([*ends[:2], a, *ends[2:]], -2)

    def carry(self, fields: np.ndarray, departure: tuple) -> np.ndarray:
        out = np.empty((len(fields), self.K, self.J, self.I))
        list(POOL.map(lambda k: carry_level(fields, *departure, self.theta, self.sigma, out, k), range(self.K)))
        return out

    def step(self, s: dict) -> tuple[dict, dict]:
        """The state a step later, and the step's angular momentum budget in Hadley; `rows` holds its momentum and
        mountain torque by latitude."""
        dt, new, old = self.dt, self.b * self.dt, (1 - self.b) * self.dt
        (wind, heat, pressure), rest, through = self.forces(s)
        here = self.cartesian(s["u"], s["v"])
        kept = self.cartesian(s["u"] + old * wind[0], s["v"] + old * wind[1])
        kept = self.past_poles(np.concatenate([kept, (s["T"] + old * heat)[None]]))
        moving = self.past_poles(np.concatenate([here, through[None]]))
        q_kept = s["q"] + old * pressure
        guess, departure = s, None
        for i in range(self.iterations):
            arriving, sinking = here, through
            if i:
                arriving = self.cartesian(guess["u"], guess["v"])
                _, rest, sinking = self.forces(guess)
            for _ in range(1 if i else 2):  # where the air came from
                mean, down = arriving, sinking
                if departure is not None:
                    left = self.carry(moving, departure)
                    mean, down = 0.5 * (arriving + left[:3]), 0.5 * (sinking + left[3])
                x = self.up[:, None] - dt / A * mean
                x /= np.sqrt((x**2).sum(0))
                departure = (*x, self.sigma[:, None, None] - dt * down)
            brought = self.carry(kept, departure)
            u = (brought[:3] * self.east[:, None]).sum(0) + new * rest[0][0]
            v = (brought[:3] * self.north[:, None]).sum(0) + new * rest[0][1]
            za, Da = self.turning(u, v)
            Ta, qa = self.to_waves(brought[3] + new * rest[1]), self.to_waves((q_kept + new * rest[2])[None])[0]
            push = Da + new * self.lap * (self.hydrostatic @ Ta + RD * T_REF * qa)
            Da = np.einsum("mkj,jm->km", self.solver[self.degree], push)
            Ta, qa = Ta - new * (self.warming @ Da), qa - new * (self.d @ Da)
            guess = self.state(za, Da, Ta, qa)
        smooth = self.diffusion * self.sponge
        Ta = (Ta - self.follows * qa) * self.diffusion + self.follows * qa
        smoothed = self.state(za * smooth, Da * smooth, Ta, qa)
        end = self.state(smoothed["za"] * self.friction, smoothed["Da"] * self.friction, Ta, qa)
        momentum = [self.momentum(x) for x in (s, guess, smoothed, end)]
        torque = 0.5 * (self.mountain_torque(s) + self.mountain_torque(guess))
        m, mountain, rows = [x.sum() for x in momentum], torque.sum(), np.stack([momentum[-1], torque])
        core, diffusion, friction = np.diff(m) / dt
        budget = dict(M=m[-1], mountain=mountain, core=core - mountain, diffusion=diffusion, friction=friction)
        return end, budget | {"rows": rows}

    def momentum(self, s: dict) -> np.ndarray:
        """The atmosphere's angular momentum along each latitude, in Hadley seconds."""
        column = np.tensordot(self.d, s["u"], 1) * A * self.cos + OMEGA * A**2 * self.cos**2
        return (column * np.exp(s["q"]) / G * self.area).sum(1) / HADLEY

    def mountain_torque(self, s: dict) -> np.ndarray:
        return -(np.exp(s["q"]) * self.slope * self.cos * A * self.area).sum(1) / HADLEY
