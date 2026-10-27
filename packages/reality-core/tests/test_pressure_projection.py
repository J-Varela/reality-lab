
import numpy as np
import pytest

from reality_core.numerics.mac_grid import (
    create_mac_grid,
    mac_divergence,
)
from reality_core.numerics.pressure_projection import (
    project_velocity,
)


def test_stationary_flow_remains_stationary():
    grid = create_mac_grid(nx=16, ny=16)

    corrected = project_velocity(grid, dt=0.01)

    assert np.allclose(corrected.u, 0)
    assert np.allclose(corrected.v, 0)
    assert np.allclose(corrected.pressure, 0)


def test_projection_reduces_divergence():
    grid = create_mac_grid(nx=16, ny=16)

    # Introduce an artificial local velocity disturbance.
    grid.u[8, 8] = 1.0
    grid.v[7, 9] = -0.5

    before = np.max(np.abs(mac_divergence(grid)))

    corrected = project_velocity(grid, dt=0.01)

    after = np.max(np.abs(mac_divergence(corrected)))

    print(f"\nBefore projection: {before:.12f}")
    print(f"After projection:  {after:.12f}")

    assert before > 0
    assert after < 1e-7


def test_projection_preserves_closed_boundaries():
    grid = create_mac_grid(nx=12, ny=12)
    grid.u[5, 5] = 1.0

    corrected = project_velocity(grid, dt=0.01)

    assert np.all(corrected.u[:, 0] == 0)
    assert np.all(corrected.u[:, -1] == 0)
    assert np.all(corrected.v[0, :] == 0)
    assert np.all(corrected.v[-1, :] == 0)


def test_projection_does_not_modify_original():
    grid = create_mac_grid(nx=12, ny=12)
    grid.u[5, 5] = 1.0

    original_u = grid.u.copy()
    original_v = grid.v.copy()

    project_velocity(grid, dt=0.01)

    assert np.array_equal(grid.u, original_u)
    assert np.array_equal(grid.v, original_v)


def test_invalid_time_step():
    grid = create_mac_grid()

    with pytest.raises(ValueError):
        project_velocity(grid, dt=0)
