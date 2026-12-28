import numpy as np
import pytest

from reality_core.numerics.mac_grid import create_mac_grid
from reality_core.numerics.mac_boundaries import (
    apply_cavity_boundaries,
)


def test_normal_wall_velocities_are_zero():
    grid = create_mac_grid(nx=16, ny=16)

    grid.u[:] = 1.0
    grid.v[:] = 1.0

    corrected = apply_cavity_boundaries(grid)

    assert np.all(corrected.u[:, 0] == 0)
    assert np.all(corrected.u[:, -1] == 0)
    assert np.all(corrected.v[0, :] == 0)
    assert np.all(corrected.v[-1, :] == 0)


def test_boundary_application_preserves_interior():
    grid = create_mac_grid(nx=16, ny=16)
    grid.u[8, 8] = 2.0

    corrected = apply_cavity_boundaries(grid)

    assert corrected.u[8, 8] == 2.0


def test_invalid_lid_velocity():
    grid = create_mac_grid()

    with pytest.raises(ValueError):
        apply_cavity_boundaries(grid, lid_velocity=np.nan)