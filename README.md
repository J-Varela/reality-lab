# Reality Lab

Reality Lab is an experimental scientific-computing workspace for building
simulation, optimization, and autonomous discovery systems.

The project explores a simple idea:

> Can a computer propose designs, simulate their physical behavior, evaluate the
> results, and use what it learns to search for better designs?

The project began with two-dimensional diffusion as a testbed
for autonomous discovery and has expanded into multiple areas
of computational science and engineering.

## Research Areas

| Area | Methods and capabilities |
|---|---|
| Numerical methods | Finite-difference diffusion, stability analysis, trajectory capture |
| GPU computing | NVIDIA Warp, GPU diffusion simulation, performance benchmarking |
| Scientific machine learning | RBF surrogates, ensemble modeling, adaptive optimization |
| Fluid dynamics | Staggered MAC grids, pressure projection, momentum transport |
| Thermal engineering | Thermal cloaking simulation experiments |
| Spacecraft systems | Energy accounting, battery-aware control, solar fault detection |

Reality Lab also includes a FastAPI service and a Next.js
interface for interactive diffusion simulation.

## Autonomous Discovery Loop

The current discovery workflow is:

```text
design space
    ↓
generate candidate designs
    ↓
physics simulation
    ↓
measure physical response
    ↓
calculate objective
    ↓
select promising designs
    ↓
refine the search region
    ↓
repeat

```


## Scientific ML — Surrogate Optimization

Reality Lab extends its diffusion simulator with
surrogate-assisted optimization and uncertainty-aware
ensemble search.

### Benchmark Results

We compared three strategies across 20 random seeds,
using 12 simulator evaluations per strategy.

| Strategy | Mean Best Absolute Error |
|---|---:|
| Random Search | 0.00613846 |
| RBF Surrogate | **0.00125978** |
| Ensemble Surrogate | 0.00147177 |

The RBF surrogate achieved approximately **79.5% lower
mean error** than random search in this experiment.

### Learning Curves

![Scientific ML Learning Curves](experiments/discovery/results/learning_curves.png)

The graph shows best-so-far absolute spread error
averaged across 20 random seeds.

The methods use equal simulation budgets, but their
initial sampling strategies differ. These results
do not isolate surrogate guidance from initialization.

### Reproduce the Experiment

Run from the repository root:

```bash
PYTHONPATH=packages/reality-core/src \
uv run python experiments/discovery/benchmark_learning_curves.py
```

The experiment saves a CSV and PNG to
`experiments/discovery/results/`.

## GPU-Accelerated Scientific Computing

GPU acceleration of numerical diffusion using NVIDIA Warp,
including CPU/GPU comparisons and CUDA graph replay.

See the [diffusion experiments](experiments/diffusion/).

## Thermal Cloaking

Numerical experiments investigating thermal cloaking
through simulated heat diffusion.

![Thermal cloaking comparison](experiments/thermal_cloak/results/thermal_cloak_comparison.png)

See the [thermal cloaking investigation](experiments/thermal_cloak/README.md).

## Computational Fluid Dynamics

The incompressible flow solver includes:

- Staggered marker-and-cell (MAC) grids
- Velocity divergence diagnostics
- Incompressible pressure projection
- Momentum diffusion and advection
- Boundary condition handling
- Lid-driven cavity experiments

![Lid-driven cavity streamlines](docs/figures/cavity_streamlines.png)

*Lid-driven cavity simulation using the incompressible
MAC flow solver.*

The cavity experiment achieved a maximum absolute discrete
velocity divergence of approximately 1.16e-10.

This demonstrates enforcement of the discrete incompressibility
constraint in the reported experiment. Further convergence
studies and physical benchmarks remain necessary.

Reproduce the experiment:

    MPLBACKEND=Agg uv run python experiments/fluid/cavity_streamlines.py

## Spacecraft Power Systems

Simulated spacecraft energy management and fault detection
under orbital conditions.

Capabilities include:

- Orbital sunlight and eclipse modeling
- Battery energy accounting
- Solar generation fault injection
- Hysteretic payload power management
- Causal solar underproduction detection

![Spacecraft solar generation failure simulation](docs/figures/spacecraft_solar_fault.png)

*Simulated complete solar generation loss at minute 100.
Battery-aware payload control delays battery depletion through
load shedding but cannot indefinitely sustain operation without
energy generation. Shaded regions represent orbital eclipses.*

### Fault Severity Comparison

| Remaining solar generation | Controller | Shed demand (Wh) | Unserved demand (Wh) | Final battery (Wh) |
|---|---|---:|---:|---:|
| 50% | Disabled | 0.0000 | 5.4167 | 0.0000 |
| 50% | Enabled | 14.3911 | 0.0000 | 8.9744 |
| 0% | Disabled | 0.0000 | 40.8333 | 0.0000 |
| 0% | Enabled | 31.2800 | 9.5533 | 0.0000 |

Battery-aware control trades payload operation for energy
conservation. It cannot compensate indefinitely for complete
generation loss.

Energy balance errors across these four simulations were
below 2e-12 Wh in absolute magnitude.

### Solar Health Monitoring

A separate diagnostic experiment detected a simulated 50%
solar generation fault within 10 seconds of fault onset.
No alarm occurred in the healthy seeded reference experiment.

Diagnostic-to-control integration remains future work.

See the [spacecraft investigations](experiments/spacecraft/README.md).

## Repository Structure

| Directory | Purpose |
|---|---|
| packages/reality-core/ | Numerical methods, simulation, optimization |
| services/api/ | FastAPI simulation service |
| apps/web/ | Interactive Next.js interface |
| experiments/ | Reproducible scientific investigations |

## Reproducibility and Validation

Requirements:

- Python 3.12 or newer
- uv
- Node.js 24 for web development

Python workspace:

    uv sync --locked --all-packages --dev
    uv run --no-sync pytest -q

Web application:

    npm ci --prefix apps/web
    npm run lint --prefix apps/web
    npm run build --prefix apps/web

## Running Reality Lab Locally

Install the workspace dependencies:

    uv sync --locked --all-packages --dev
    npm ci --prefix apps/web

Configure the web application's local environment if one does
not already exist:

    test -e apps/web/.env.local || cp apps/web/.env.example apps/web/.env.local

The default API address is `http://127.0.0.1:8000`.

Run both services from the repository root.

Start the FastAPI backend in one terminal:

    uv run --package reality-api uvicorn reality_api.main:app --host 127.0.0.1 --port 8000 --reload

Start the web interface in a second terminal:

    npm run dev --prefix apps/web

Open the following addresses:

- Web interface: http://localhost:3000
- API documentation: http://localhost:8000/docs

Both services must remain running to execute simulations through the web interface.

## Research Status

Reality Lab is an experimental research and engineering
workspace, not a certified scientific or engineering platform.

Numerical correctness, physical validity, uncertainty
quantification, and generalization require continued
investigation and independent validation.

## License

Released under the [MIT License](LICENSE).

## Author

Jonathan Varela
