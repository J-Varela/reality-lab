import numpy as np

from reality_core.numerics.divergence import compute_divergence


def test_zero_velocity_has_zero_divergence():
    u = np.zeros((16, 16))
    v = np.zeros((16, 16))

    divergence = compute_divergence(u, v, 1.0, 1.0)

    assert np.allclose(divergence, 0)


def test_uniform_flow_has_zero_divergence():
    u = np.ones((16, 16))
    v = np.zeros((16, 16))

    divergence = compute_divergence(u, v, 1.0, 1.0)

    assert np.allclose(divergence, 0)


def test_expanding_field_has_positive_divergence():
    x = np.linspace(0, 1, 16)
    y = np.linspace(0, 1, 16)

    X, Y = np.meshgrid(x, y)

    divergence = compute_divergence(
        X, Y,
        dx=x[1] - x[0],
        dy=y[1] - y[0],
    )

    assert np.allclose(divergence, 2.0)


def test_rotational_field_has_zero_divergence():
    x = np.linspace(-1, 1, 16)
    y = np.linspace(-1, 1, 16)

    X, Y = np.meshgrid(x, y)

    u = -Y
    v = X

    divergence = compute_divergence(
        u, v,
        dx=x[1] - x[0],
        dy=y[1] - y[0],
    )

    assert np.allclose(divergence, 0)