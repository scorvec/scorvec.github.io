"""Linear mountain waves as a two-time-level semi-implicit semi-Lagrangian scheme sees them, and Long's exact solution.

In a steady state each D/Dt becomes S = (1 - e^-ia) / (dt (b + (1 - b) e^-ia)) with a = kU dt and b = (1 + eps) / 2 the
weight on the new time, instead of ikU. eps = 0 weights both ends of the step equally; eps = 0.2 is 0.6 / 0.4. Two ways
to bring in the terrain: 'path' differences it along the trajectory, 'grid' averages the slope wind U dh/dx along it. In
the first the two disagree by S - ikU, a false source of buoyancy wherever the levels carry the terrain.

Boussinesq, uniform wind U and stability N, rotation f, per unit density. Drag > 0 slows the air.
"""

from __future__ import annotations

import numpy as np

U0, N0 = 10.0, 0.01  # m/s, 1/s


def cubic(r):
    """Cubic Lagrange weights at r in [0, 1) between the second and third of four points."""
    return (
        -r * (r - 1) * (r - 2) / 6,
        (r + 1) * (r - 1) * (r - 2) / 2,
        -(r + 1) * r * (r - 2) / 2,
        (r + 1) * r * (r - 1) / 6,
    )


def operator(k: float, U: float, dt: float, eps: float, mesh: float = 0.0, damp: float = 0.0) -> complex:
    """What the scheme makes of D/Dt for one wavenumber (dt = 0: the exact ikU). mesh: the grid length of the cubic
    interpolation to the departure points (0: none); damp: the rate at which explicit diffusion damps the wave, 1/s."""
    if not dt:
        return 1j * k * U + damp
    turn, b = np.exp(-1j * k * U * dt), 0.5 * (1 + eps)
    if mesh:
        cells = -U * dt / mesh
        whole = np.floor(cells)
        turn = sum(w * np.exp(1j * k * mesh * (whole + m - 1)) for m, w in enumerate(cubic(cells - whole)))
    return (1 - turn) / (dt * (b + (1 - b) * turn)) + damp


def wave(
    k, h, U=U0, N=N0, dt=0.0, eps=0.0, terrain="grid", decay=1.0, top=25e3, z=0.0, f=0.0, n=4001, mesh=0.0, damp=0.0
) -> tuple:
    """(drag on the hill, momentum flux at z) of a hill h cos(kx), per unit length. The levels flatten as
    (1 - z / top)^decay. The flux is that through the coordinate level z, or with rotation the Eliassen-Palm flux at a
    fixed height, whose share <v b> f / N^2 the Coriolis force on the drift under the waves balances."""
    s = operator(k, U, dt, eps, mesh, damp)

    def vertical(s):
        return np.sqrt(k * k * (1 + N * N / s**2) / (1 + f * f / s**2) + 0j)

    outward = vertical(s + 1e-7 * k * U)  # a trace of damping tells the upward wave from the downward one
    outward = outward if outward.real > 0 else -outward
    q = vertical(s)
    q = q if (q * np.conj(outward)).real > 0 else -q
    turn = 1 + f * f / s**2
    levels = np.linspace(0, top, n)
    weight = np.full(n, levels[1])
    weight[[0, -1]] /= 2
    share = (1 - levels / top) ** decay
    source = (k * k * N * N * (s - 1j * k * U) / s**2 / turn) * share * h if terrain == "path" else 0 * levels
    w0, here = 1j * k * U * h, (1 - z / top) ** decay * h
    direct, image = np.exp(-q * np.abs(z - levels)), np.exp(-q * (z + levels))
    w = w0 * np.exp(-q * z) - ((direct - image) * source * weight).sum() / (2 * q)
    wz = -q * w0 * np.exp(-q * z) + ((np.sign(z - levels) * direct - image) * source * weight).sum() / 2
    wz0 = -q * w0 - (np.exp(-q * levels) * source * weight).sum()
    p0, p, u = -s * turn * wz0 / k**2, -s * turn * wz / k**2, 1j * wz / k
    drag = 0.5 * (p0 * np.conj(1j * k * h)).real
    if f:
        return drag, -0.5 * (u * np.conj(w)).real * (1 - f * f / abs(s) ** 2)
    flux = -0.5 * (u * np.conj(w - 1j * k * U * here)).real + 0.5 * (p * np.conj(1j * k * here)).real
    return drag, flux


def ridge(a: float, dx: float, nx: int, z=3e3, U=U0, N=N0, **scheme) -> np.ndarray:
    """wave() over the bell-shaped ridge h0 / (1 + (x / a)^2) of slice_model.py, over the hydrostatic drag."""
    k = 2 * np.pi * np.arange(1, nx // 2) / (nx * dx)
    h = 2 * np.pi * a * np.exp(-k * a) / (nx * dx)
    seen = h > 1e-6 * h[0]
    each = [wave(q, g, U, N, z=z, **scheme) for q, g in zip(k[seen], h[seen])]
    return np.sum(each, axis=0) * nx * dx / (np.pi / 4 * N * U)


def long_drag(h0: float, a: float, length: float, nx=2048, U=U0, N=N0, kmax=3.0) -> float:
    """Drag of the same ridge at any height from Long's equation, its lower boundary condition met on the hill itself."""
    x = (np.arange(nx) - nx // 2) * length / nx
    h, l = h0 / (1 + (x / a) ** 2), N / U
    k = 2 * np.pi * np.arange(1, int(kmax * l * length / 2 / np.pi)) / length
    m = np.where(k < l, 1j * np.sqrt(np.maximum(l * l - k * k, 0)), -np.sqrt(np.maximum(k * k - l * l, 0)))
    each = np.exp(1j * np.outer(x, k) + np.outer(h, m))
    fit = np.linalg.lstsq(np.hstack([np.cos(l * h)[:, None], each.real, -each.imag]), h, rcond=None)[0]
    amp = fit[1 : len(k) + 1] + 1j * fit[len(k) + 1 :]
    return U * U * length / 2 * (k * m.imag * np.abs(amp) ** 2).sum() / (np.pi / 4 * N * U * h0 * h0)


def terrain_mix(dx: float, dt: float, eps: float, cut=4.0, z=10e3, U=U0, N=N0, f=1e-4) -> dict:
    """Terrain with equal drag in every octave (height spectrum k^-2), on a grid that keeps it down to cut grid lengths:
    the drag resolved, exactly and by the scheme, and what of it reaches z, as shares of the drag of all scales."""
    k = np.exp(np.linspace(np.log(1.001 * f / U), np.log(0.999 * N / U), 1200))
    step = np.gradient(np.log(k))  # h_k^2 dk with h_k = 1/k

    def total(which, **scheme):
        each = [wave(q, 1 / q, U, N, z=z, f=f, n=3, **scheme) for q in k[which]]
        return (np.array(each) * (k * step)[which][:, None]).sum(0)

    kept = k <= 2 * np.pi / (cut * dx)
    whole = total(k > 0)[0]
    exact, made = total(kept), total(kept, dt=dt, eps=eps)
    return dict(resolved=exact[0] / whole, drag=made[0] / whole, aloft=made[1] / whole)
