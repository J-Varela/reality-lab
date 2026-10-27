import numpy as np
import pytest

from reality_core.numerics.mac_grid import (
    create_mac_grid,
    mac_divergence,
    pressure_gradient,
)


def test_mac_grid_shapes():
    grid = create_mac_grid(nx=16, ny=12)

    assert grid.u.shape == (12, 17)
    assert grid.v.shape == (13, 16)
    assert grid.pressure.shape == (12, 16)


def test_zero_velocity_has_zero_divergence():
    grid = create_mac_grid()

    divergence = mac_divergence(grid)

    assert np.allclose(divergence, 0)


def test_uniform_horizontal_flow():
    grid = create_mac_grid()

    grid.u[:] = 2.0

    divergence = mac_divergence(grid)

    assert np.allclose(divergence, 0)


def test_pressure_gradient():
    grid = create_mac_grid(nx=8, ny=8)

    x = (np.arange(grid.nx) + 0.5) * grid.dx
    y = (np.arange(grid.ny) + 0.5) * grid.dy

    X, Y = np.meshgrid(x, y)

    grid.pressure[:] = 2 * X + 3 * Y

    dpdx, dpdy = pressure_gradient(grid)

    assert np.allclose(dpdx, 2.0)
    assert np.allclose(dpdy, 3.0)


def test_invalid_grid():
    with pytest.raises(ValueError):
        create_mac_grid(nx=1)