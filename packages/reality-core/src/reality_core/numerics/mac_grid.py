from dataclasses import dataclass

import numpy as np


@dataclass
class MACGrid:
    """2D staggered grid for incompressible fluid flow."""

    nx: int
    ny: int
    dx: float
    dy: float
    u: np.ndarray
    v: np.ndarray
    pressure: np.ndarray


def create_mac_grid(
    nx: int = 32,
    ny: int = 32,
    lx: float = 1.0,
    ly: float = 1.0,
) -> MACGrid:
    """Create a uniform staggered grid."""

    if nx < 2 or ny < 2:
        raise ValueError("Grid must have at least 2 cells per axis")

    if not np.isfinite([lx, ly]).all() or lx <= 0 or ly <= 0:
        raise ValueError("Domain lengths must be positive and finite")

    dx = lx / nx
    dy = ly / ny

    return MACGrid(
        nx=nx,
        ny=ny,
        dx=dx,
        dy=dy,
        u=np.zeros((ny, nx + 1)),
        v=np.zeros((ny + 1, nx)),
        pressure=np.zeros((ny, nx)),
    )


def mac_divergence(grid: MACGrid) -> np.ndarray:
    """Compute divergence at cell centers."""

    dudx = (
        grid.u[:, 1:] - grid.u[:, :-1]
    ) / grid.dx

    dvdy = (
        grid.v[1:, :] - grid.v[:-1, :]
    ) / grid.dy

    return dudx + dvdy


def pressure_gradient(
    grid: MACGrid,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute pressure gradients on interior velocity faces."""

    dpdx = (
        grid.pressure[:, 1:] - grid.pressure[:, :-1]
    ) / grid.dx

    dpdy = (
        grid.pressure[1:, :] - grid.pressure[:-1, :]
    ) / grid.dy

    return dpdx, dpdy