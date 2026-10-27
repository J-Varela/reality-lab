
import numpy as np

from reality_core.numerics.mac_grid import (
    MACGrid,
    mac_divergence,
    pressure_gradient,
)


def project_velocity(
    grid: MACGrid,
    dt: float,
    density: float = 1.0,
    tolerance: float = 1e-10,
    max_iterations: int = 10000,
) -> MACGrid:
    """Project a MAC velocity field onto divergence-free flow.

    Assumes a closed rectangular domain with zero normal
    velocity at all four boundaries.
    """

    if dt <= 0 or density <= 0:
        raise ValueError("dt and density must be positive")
    if tolerance <= 0 or max_iterations < 1:
        raise ValueError("Invalid solver controls")

    if (
        np.any(grid.u[:, [0, -1]] != 0)
        or np.any(grid.v[[0, -1], :] != 0)
    ):
        raise ValueError("Normal boundary velocities must be zero")

    # A = -div(grad), with homogeneous Neumann boundaries.
    def apply_operator(p):
        gx = np.zeros_like(grid.u)
        gy = np.zeros_like(grid.v)

        gx[:, 1:-1] = (p[:, 1:] - p[:, :-1]) / grid.dx
        gy[1:-1, :] = (p[1:, :] - p[:-1, :]) / grid.dy

        return -(
            (gx[:, 1:] - gx[:, :-1]) / grid.dx
            + (gy[1:, :] - gy[:-1, :]) / grid.dy
        )

    rhs = -(density / dt) * mac_divergence(grid)

    # Closed-domain compatibility: total divergence is zero.
    rhs -= rhs.mean()

    p = np.zeros_like(grid.pressure)
    residual = rhs.copy()
    direction = residual.copy()

    rr = float(np.sum(residual * residual))
    initial_norm = np.sqrt(rr)

    if initial_norm > 0:
        for _ in range(max_iterations):
            ad = apply_operator(direction)
            denominator = float(np.sum(direction * ad))

            if denominator <= 0:
                raise RuntimeError("Pressure operator breakdown")

            alpha = rr / denominator
            p += alpha * direction
            residual -= alpha * ad

            # Keep the solution in the zero-mean subspace.
            residual -= residual.mean()

            new_rr = float(np.sum(residual * residual))

            if np.sqrt(new_rr) <= tolerance * initial_norm:
                break

            beta = new_rr / rr
            direction = residual + beta * direction
            rr = new_rr
        else:
            raise RuntimeError("Pressure solver did not converge")

    p -= p.mean()

    projected = MACGrid(
        nx=grid.nx,
        ny=grid.ny,
        dx=grid.dx,
        dy=grid.dy,
        u=grid.u.copy(),
        v=grid.v.copy(),
        pressure=p,
    )

    dpdx, dpdy = pressure_gradient(projected)

    projected.u[:, 1:-1] -= (dt / density) * dpdx
    projected.v[1:-1, :] -= (dt / density) * dpdy

    return projected
