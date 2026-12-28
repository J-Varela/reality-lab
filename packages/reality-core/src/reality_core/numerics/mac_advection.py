
import numpy as np

from reality_core.numerics.mac_grid import MACGrid


def compute_advection(
    grid: MACGrid,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute first-order upwind momentum advection on a MAC grid.

    Returns advection tendencies with the same shapes as u and v.
    Boundary tendencies remain zero.
    """
    u = grid.u
    v = grid.v
    dx = grid.dx
    dy = grid.dy

    adv_u = np.zeros_like(u)
    adv_v = np.zeros_like(v)

    # Interior horizontal velocity faces.
    uc = u[1:-1, 1:-1]

    # Interpolate vertical velocity onto horizontal faces.
    vc = 0.25 * (
        v[1:-2, :-1]
        + v[1:-2, 1:]
        + v[2:-1, :-1]
        + v[2:-1, 1:]
    )

    dudx = np.where(
        uc >= 0,
        (uc - u[1:-1, :-2]) / dx,
        (u[1:-1, 2:] - uc) / dx,
    )

    dudy = np.where(
        vc >= 0,
        (uc - u[:-2, 1:-1]) / dy,
        (u[2:, 1:-1] - uc) / dy,
    )

    adv_u[1:-1, 1:-1] = uc * dudx + vc * dudy

    # Interior vertical velocity faces.
    vc = v[1:-1, 1:-1]

    # Interpolate horizontal velocity onto vertical faces.
    uc = 0.25 * (
        u[:-1, 1:-2]
        + u[:-1, 2:-1]
        + u[1:, 1:-2]
        + u[1:, 2:-1]
    )

    dvdx = np.where(
        uc >= 0,
        (vc - v[1:-1, :-2]) / dx,
        (v[1:-1, 2:] - vc) / dx,
    )

    dvdy = np.where(
        vc >= 0,
        (vc - v[:-2, 1:-1]) / dy,
        (v[2:, 1:-1] - vc) / dy,
    )

    adv_v[1:-1, 1:-1] = uc * dvdx + vc * dvdy

    return adv_u, adv_v
