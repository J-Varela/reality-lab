import numpy as np


def compute_divergence(
    u: np.ndarray,
    v: np.ndarray,
    dx: float,
    dy: float,
) -> np.ndarray:
    """Compute velocity divergence on interior grid points."""

    if u.shape != v.shape or u.ndim != 2:
        raise ValueError("Velocity arrays must have matching 2D shapes")

    if min(u.shape) < 3 or dx <= 0 or dy <= 0:
        raise ValueError("Invalid grid dimensions or spacing")

    dudx = (
        u[1:-1, 2:] - u[1:-1, :-2]
    ) / (2 * dx)

    dvdy = (
        v[2:, 1:-1] - v[:-2, 1:-1]
    ) / (2 * dy)

    return dudx + dvdy