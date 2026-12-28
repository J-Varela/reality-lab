
import numpy as np

from reality_core.numerics.mac_grid import create_mac_grid
from reality_core.numerics.mac_advection import compute_advection


def test_stationary_flow_has_zero_advection():
    grid = create_mac_grid(nx=16, ny=16)

    adv_u, adv_v = compute_advection(grid)

    assert np.allclose(adv_u, 0)
    assert np.allclose(adv_v, 0)


def test_uniform_flow_has_zero_interior_advection():
    grid = create_mac_grid(nx=16, ny=16)

    grid.u[:] = 1.0
    grid.v[:] = 0.0

    adv_u, adv_v = compute_advection(grid)

    assert np.allclose(adv_u, 0)
    assert np.allclose(adv_v, 0)


def test_advection_preserves_array_shapes():
    grid = create_mac_grid(nx=12, ny=10)

    adv_u, adv_v = compute_advection(grid)

    assert adv_u.shape == grid.u.shape
    assert adv_v.shape == grid.v.shape


def test_nonuniform_velocity_produces_advection():
    grid = create_mac_grid(nx=16, ny=16)

    x = np.arange(grid.nx + 1) * grid.dx

    grid.u[:] = x[None, :]

    adv_u, adv_v = compute_advection(grid)

    assert np.any(np.abs(adv_u) > 0)
    assert np.allclose(adv_v, 0)
