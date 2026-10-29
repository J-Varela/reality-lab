import numpy as np
import pytest

from reality_core.numerics.mac_grid import (
    create_mac_grid,
    mac_divergence,
)
from reality_core.simulation.mac_flow import step_mac_flow, step_lid_driven_flow


def test_stationary_fluid_remains_stationary():
    grid = create_mac_grid(nx=16, ny=16)

    updated = step_mac_flow(grid, viscosity=0.1, dt=0.001)

    assert np.allclose(updated.u, 0)
    assert np.allclose(updated.v, 0)


def test_flow_remains_approximately_incompressible():
    grid = create_mac_grid(nx=16, ny=16)

    grid.u[8, 8] = 1.0

    for _ in range(10):
        grid = step_mac_flow(
            grid,
            viscosity=0.1,
            dt=0.001,
        )

        divergence = mac_divergence(grid)
        assert np.max(np.abs(divergence)) < 1e-7


def test_stationary_wall_normal_velocities():
    grid = create_mac_grid(nx=16, ny=16)
    grid.u[8, 8] = 1.0

    updated = step_mac_flow(grid, viscosity=0.1, dt=0.001)

    assert np.all(updated.u[:, 0] == 0)
    assert np.all(updated.u[:, -1] == 0)
    assert np.all(updated.v[0, :] == 0)
    assert np.all(updated.v[-1, :] == 0)


def test_unstable_time_step_rejected():
    grid = create_mac_grid(nx=16, ny=16)

    with pytest.raises(ValueError):
        step_mac_flow(grid, viscosity=0.1, dt=1.0)

def test_moving_lid_drives_fluid():
    grid = create_mac_grid(nx=16, ny=16)

    updated = step_lid_driven_flow(
        grid,
        viscosity=0.1,
        dt=0.001,
        lid_velocity=1.0,
    )

    # The moving top wall must transfer momentum.
    assert np.max(np.abs(updated.u)) > 0


def test_stationary_lid_keeps_still_fluid():
    grid = create_mac_grid(nx=16, ny=16)

    updated = step_lid_driven_flow(
        grid,
        viscosity=0.1,
        dt=0.001,
        lid_velocity=0.0,
    )

    assert np.allclose(updated.u, 0)
    assert np.allclose(updated.v, 0)


def test_lid_driven_flow_remains_incompressible():
    grid = create_mac_grid(nx=16, ny=16)

    for _ in range(10):
        grid = step_lid_driven_flow(
            grid,
            viscosity=0.1,
            dt=0.001,
            lid_velocity=1.0,
        )

        divergence = mac_divergence(grid)

        assert np.max(np.abs(divergence)) < 1e-7