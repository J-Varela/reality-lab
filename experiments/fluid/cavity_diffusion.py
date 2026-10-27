import matplotlib.pyplot as plt
import numpy as np

from reality_core.numerics.divergence import compute_divergence

from reality_core.simulation.cavity import (
    diffuse_velocity,
    initialize_cavity,
)

nx = ny = 41
dx = dy = 1.0 / (nx - 1)
viscosity = 0.15
dt = 0.001
steps = 500

state = initialize_cavity(nx=nx, ny=ny)

for _ in range(steps):
    state = diffuse_velocity(
        state,
        viscosity=viscosity,
        dt=dt,
        dx=dx,
        dy=dy,
    )

x = np.linspace(0, 1, nx)
y = np.linspace(0, 1, ny)

plt.figure(figsize=(7, 5))
plt.contourf(x, y, state.u, levels=30, cmap="viridis")
plt.colorbar(label="Horizontal velocity")
plt.xlabel("x")
plt.ylabel("y")
plt.title("Lid-Driven Momentum Diffusion")
plt.tight_layout()
plt.savefig("experiments/fluid/cavity_diffusion.png", dpi=160)

print("Maximum horizontal velocity:", state.u.max())
print("Velocity at the center:", state.u[ny // 2, nx // 2])
print("Saved experiments/fluid/cavity_diffusion.png")

divergence = compute_divergence(
    state.u,
    state.v,
    dx=dx,
    dy=dy,
)

print("\nFluid divergence diagnostics")
print("Maximum absolute divergence:", np.max(np.abs(divergence)))
print("Mean absolute divergence:", np.mean(np.abs(divergence)))