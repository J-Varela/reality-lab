
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from reality_core.numerics.mac_grid import (
    create_mac_grid,
    mac_divergence,
)
from reality_core.simulation.mac_flow import step_lid_driven_flow


def main():
    nx = ny = 32
    viscosity = 0.1
    dt = 0.001
    steps = 1000

    grid = create_mac_grid(nx=nx, ny=ny)

    for _ in range(steps):
        grid = step_lid_driven_flow(
            grid,
            viscosity=viscosity,
            dt=dt,
            lid_velocity=1.0,
        )

    # Convert MAC face velocities to cell-center velocities.
    u_center = 0.5 * (grid.u[:, :-1] + grid.u[:, 1:])
    v_center = 0.5 * (grid.v[:-1, :] + grid.v[1:, :])

    speed = np.sqrt(u_center**2 + v_center**2)

    # Calculate vorticity from cell-centered velocities.
    dvdx = np.gradient(v_center, grid.dx, axis=1)
    dudy = np.gradient(u_center, grid.dy, axis=0)

    vorticity = dvdx - dudy

    print("Minimum vorticity:", np.min(vorticity))
    print("Maximum vorticity:", np.max(vorticity))

    x = (np.arange(nx) + 0.5) * grid.dx
    y = (np.arange(ny) + 0.5) * grid.dy

    divergence = mac_divergence(grid)

    print("Maximum speed:", np.max(speed))
    print("Mean speed:", np.mean(speed))
    print("Maximum absolute divergence:", np.max(np.abs(divergence)))

    fig, ax = plt.subplots(figsize=(7, 6))

    lines = ax.streamplot(
        x,
        y,
        u_center,
        v_center,
        color=speed,
        cmap="viridis",
        density=1.5,
    )

    fig.colorbar(lines.lines, ax=ax, label="Speed")

    ax.set_title("Reality Lab — Lid-Driven Cavity")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_aspect("equal")

    output = Path("experiments/fluid/cavity_streamlines.png")
    output.parent.mkdir(parents=True, exist_ok=True)

    fig.tight_layout()
    fig.savefig(output, dpi=180)
    plt.close(fig)

    print(f"Saved {output}")

    fig, ax = plt.subplots(figsize=(7, 6))

    plot = ax.contourf(
        x,
        y,
        vorticity,
        levels=40,
        cmap="RdBu_r",
    )

    fig.colorbar(plot, ax=ax, label="Vorticity")

    ax.set_title("Reality Lab — Cavity Vorticity")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_aspect("equal")

    fig.tight_layout()

    fig.savefig(
        "experiments/fluid/cavity_vorticity.png",
        dpi=180,
    )

    plt.close(fig)

    print("Saved experiments/fluid/cavity_vorticity.png")


if __name__ == "__main__":
    main()
