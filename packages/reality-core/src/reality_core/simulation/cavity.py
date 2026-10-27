from dataclasses import dataclass

import numpy as np

@dataclass
class CavityState:
    u: np.ndarray
    v: np.ndarray
    pressure: np.ndarray

def initialize_cavity(
    nx: int = 32,
    ny: int = 32,
    lid_velocity: float = 1.0,
) -> CavityState:
    """Initialize a 2D lid-driven cavity.
    
    Array axis 0 represents y.
    Array axis 1 represents x.
    """

    if nx < 3 or ny < 3:
        raise ValueError("Grid dimensions must be >=3")

    u = np.zeros((ny, nx), dtype=float)
    v = np.zeros((ny, nx), dtype=float)
    pressure = np.zeros((ny, nx), dtype=float)

    # The upper wall moves horizontally.
    # The other walls remain stationary.
    u[-1, 1:-1] = lid_velocity

    return CavityState(
        u=u,
        v=v,
        pressure=pressure,
    )


def diffuse_velocity(
    state: CavityState,
    viscosity: float,
    dt: float,
    dx: float,
    dy: float,
    lid_velocity: float = 1.0,
) -> CavityState:
    """Advance velocity using viscous diffusion only."""

    if viscosity < 0 or dt <= 0 or dx <= 0 or dy <= 0:
        raise ValueError("Invalid physical or grid parameters")

    if dt * viscosity * (1 / dx**2 + 1 / dy**2) > 0.5:
        raise ValueError("Time step exceeds diffusion stability limit")

    def laplacian(field):
        result = np.zeros_like(field)

        result[1:-1, 1:-1] = (
            (field[1:-1, 2:] - 2 * field[1:-1, 1:-1]
             + field[1:-1, :-2]) / dx**2
            +
            (field[2:, 1:-1] - 2 * field[1:-1, 1:-1]
             + field[:-2, 1:-1]) / dy**2
        )

        return result

    u = state.u + viscosity * dt * laplacian(state.u)
    v = state.v + viscosity * dt * laplacian(state.v)

    # No-slip boundary conditions.
    u[0, :] = 0
    u[:, 0] = 0
    u[:, -1] = 0
    u[-1, 1:-1] = lid_velocity

    v[0, :] = 0
    v[-1, :] = 0
    v[:, 0] = 0
    v[:, -1] = 0

    return CavityState(
        u=u,
        v=v,
        pressure=state.pressure.copy(),
    )