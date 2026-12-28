import numpy as np
import pytest

from reality_core.simulation.cavity import initialize_cavity, diffuse_velocity


def test_cavity_dimensions():
    state = initialize_cavity(nx=32, ny=32)

    assert state.u.shape == (32, 32)
    assert state.v.shape == (32, 32)
    assert state.pressure.shape == (32, 32)


def test_fluid_initially_stationary():
    state = initialize_cavity()

    assert np.all(state.u[:-1] == 0)
    assert np.all(state.v == 0)


def test_moving_lid():
    state = initialize_cavity(lid_velocity=2.0)

    assert np.all(state.u[-1, 1:-1] == 2.0)


def test_stationary_walls():
    state = initialize_cavity()

    assert np.all(state.u[0] == 0)
    assert np.all(state.u[:, 0] == 0)
    assert np.all(state.u[:, -1] == 0)


def test_invalid_grid():
    with pytest.raises(ValueError):
        initialize_cavity(nx=2)

        from reality_core.simulation.cavity import diffuse_velocity


def test_lid_momentum_diffuses_into_fluid():
    state = initialize_cavity(nx=16, ny=16)

    updated = diffuse_velocity(
        state,
        viscosity=0.1,
        dt=0.01,
        dx=1.0 / 15,
        dy=1.0 / 15,
    )

    # Fluid directly beneath the moving lid gains velocity.
    assert np.any(updated.u[-2, 1:-1] > 0)

    # Lid boundary remains fixed.
    assert np.all(updated.u[-1, 1:-1] == 1.0)

    # The original state remains unchanged.
    assert np.all(state.u[-2, :] == 0)