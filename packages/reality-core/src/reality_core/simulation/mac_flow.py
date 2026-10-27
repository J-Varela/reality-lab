import numpy as np

from reality_core.numerics.mac_grid import MACGrid
from reality_core.numerics.pressure_projection import (
    project_velocity,
)


def step_mac_flow(
    grid: MACGrid,
    viscosity: float,
    dt: float,
) -> MACGrid:
    """One diffusion-projection step for a closed 2D domain.

    All walls are stationary and use no-slip conditions.
    No nonlinear advection or external forces are included.
    """

    if not np.isfinite(viscosity) or viscosity < 0:
        raise ValueError("Viscosity must be finite and nonnegative")

    if not np.isfinite(dt) or dt <= 0:
        raise ValueError("Time step must be finite and positive")

    if dt * viscosity * (
        1 / grid.dx**2 + 1 / grid.dy**2
    ) > 0.5:
        raise ValueError("Explicit diffusion stability limit exceeded")

    u = grid.u.copy()
    v = grid.v.copy()

    # Diffusion of horizontal velocity.
    u_new = u.copy()

    u_new[1:-1, 1:-1] += viscosity * dt * (
        (u[1:-1, 2:] - 2*u[1:-1, 1:-1]
         + u[1:-1, :-2]) / grid.dx**2
        +
        (u[2:, 1:-1] - 2*u[1:-1, 1:-1]
         + u[:-2, 1:-1]) / grid.dy**2
    )

    # Diffusion of vertical velocity.
    v_new = v.copy()

    v_new[1:-1, 1:-1] += viscosity * dt * (
        (v[1:-1, 2:] - 2*v[1:-1, 1:-1]
         + v[1:-1, :-2]) / grid.dx**2
        +
        (v[2:, 1:-1] - 2*v[1:-1, 1:-1]
         + v[:-2, 1:-1]) / grid.dy**2
    )

    # No penetration through domain boundaries.
    u_new[:, 0] = 0
    u_new[:, -1] = 0
    v_new[0, :] = 0
    v_new[-1, :] = 0

    tentative = MACGrid(
        nx=grid.nx,
        ny=grid.ny,
        dx=grid.dx,
        dy=grid.dy,
        u=u_new,
        v=v_new,
        pressure=grid.pressure.copy(),
    )

    return project_velocity(tentative, dt=dt)