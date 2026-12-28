import numpy as np

from reality_core.numerics.mac_grid import MACGrid


def apply_cavity_boundaries(
    grid: MACGrid,
    lid_velocity: float = 1.0,
) -> MACGrid:
    """Apply no-penetration cavity boundary conditions.

    Tangential no-slip conditions require ghost-cell
    treatment and are not fully implemented here.
    """
    if not np.isfinite(lid_velocity):
        raise ValueError("Lid velocity must be finite")

    u = grid.u.copy()
    v = grid.v.copy()

    # No flow through left and right walls.
    u[:, 0] = 0.0
    u[:, -1] = 0.0

    # No flow through bottom and top walls.
    v[0, :] = 0.0
    v[-1, :] = 0.0

    return MACGrid(
        nx=grid.nx,
        ny=grid.ny,
        dx=grid.dx,
        dy=grid.dy,
        u=u,
        v=v,
        pressure=grid.pressure.copy(),
    )