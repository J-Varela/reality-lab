# Spacecraft power experiments

The first step toward an Autonomous Spacecraft Health Monitor is a healthy
reference trace whose behavior we can explain from conservation of energy.

From the repository root, using the existing uv environment:

```bash
PYTHONPATH=packages/reality-core/src uv run python experiments/spacecraft/power_baseline.py
```

The illustrative spacecraft has a 20 Wh battery initially holding 16 Wh,
25 W solar generation, a 5 W essential bus, and an always-enabled 8 W payload.
Each prescribed 90-minute cycle starts with 60 minutes of sunlight, then
30 minutes of eclipse. The run covers three cycles.

- Sunlight: the 12 W surplus charges the battery until it reaches 20 Wh.
- Eclipse: the 13 W load consumes 6.5 Wh, leaving 13.5 Wh (67.5%).
- Across the run: 75 Wh is available from solar, 58.5 Wh is requested by loads,
  and 19 Wh is curtailed because the battery is full. All load is supplied.

Accounting uses watt-hours and converts each interval from seconds to hours:

`final - initial = solar - requested load - curtailed energy + unserved energy`

Environmental transitions split integration intervals, so coarse time steps do
not smear sunlight across an eclipse boundary. Focused tests compare multiple
time steps against analytical results and check both full and empty batteries:

```bash
PYTHONPATH=packages/reality-core/src uv run --package reality-core --group dev pytest packages/reality-core/tests/test_spacecraft_power.py
```

The runner writes a plot and an interval-based CSV under
`data/generated/spacecraft/power_baseline/`. The CSV distinguishes interval
start/end times and battery energy from the powers applied during that interval.

This is an ideal energy-storage model with a prescribed illumination schedule.
It omits battery losses, charge/discharge rate limits, temperature dependence,
attitude effects, sensor noise, and autonomous fault handling. The parameters
are teaching examples, not measurements of an actual spacecraft.

## One solar-generation fault

```bash
PYTHONPATH=packages/reality-core/src uv run python experiments/spacecraft/solar_fault.py
```

The current comparison runs four orbital cycles. At minute 100,
available solar generation falls to zero.

Three scenarios are compared: healthy operation, an uncontrolled
solar fault, and a solar fault with battery-aware payload control.

The original experiment retained 50% of nominal solar generation.
Both fault severities are reproduced in the comparison below.

The plot is saved to `data/generated/spacecraft/solar_fault/solar_fault.png`.
Fault onset splits integration intervals, including for coarse time steps.
Tests also show that a fault injected during eclipse only changes solar
telemetry after sunlight returns. This illustrates a limit on observability:
the injection time is simulator ground truth, not a diagnosis available to a
health monitor.

## Battery-aware power management

Run the comparative solar fault experiment:

```bash
MPLBACKEND=Agg uv run python experiments/spacecraft/solar_fault.py
```

The controller uses battery state-of-charge hysteresis to manage
payload power demand.

| Scenario | Final battery (Wh) | Unserved demand (Wh) |
|---|---:|---:|
| Healthy | 13.50 | 0.00 |
| Solar fault | 0.00 | 40.83 |
| Solar fault with controller | 0.00 | 9.55 |

The controlled scenario sheds 31.28 Wh of payload demand,
reducing unserved requested demand by approximately 76.6%.
Payload commanded-on time is 34.8%.

This represents a tradeoff between payload availability and
servicing the remaining requested load. It does not restore lost
solar generation or eliminate all unserved demand.

## Fault severity comparison

```bash
uv run python experiments/spacecraft/fault_severity_comparison.py
```

All energies below are in Wh.

| Remaining solar | Controller | Shed | Unserved | Total foregone | Final battery |
|---|---|---:|---:|---:|---:|
| 50% | Off | 0.0000 | 5.4167 | 5.4167 | 0.0000 |
| 50% | On | 14.3911 | 0.0000 | 14.3911 | 8.9744 |
| 0% | Off | 0.0000 | 40.8333 | 40.8333 | 0.0000 |
| 0% | On | 31.2800 | 9.5533 | 40.8333 | 0.0000 |

Under partial solar loss, the controller trades payload operation
for battery reserves.

Under complete solar loss, it redistributes the energy deficit
between deliberate payload shedding and unserved requested demand.

The absolute energy balance error remains below 2e-12 Wh in all
four scenarios.

These results do not establish optimal control performance.

## Solar anomaly monitoring

```bash
MPLBACKEND=Agg uv run python experiments/spacecraft/solar_monitor.py
```

The monitor receives interval telemetry and a nominal solar
power prediction. A shortfall greater than 5 W must persist
during consecutive sunlight intervals totaling at least
10 seconds before an alarm is raised.

| Metric | Result |
|---|---:|
| Injected fault time | 6000 s |
| First alarm | 6010 s |
| Detection delay | 10.00 s |
| Alarm residual | -11.95 W |
| Healthy reference alarm | None |

The monitoring experiment retains 50% of nominal solar generation after the fault.

The experiment uses seeded Gaussian measurement noise and
a known nominal illumination schedule.

Eclipse, healthy readings and telemetry gaps interrupt pending
evidence. Alarm timestamps correspond to the availability of
observed telemetry rather than the hidden fault injection time.

These are illustrative thresholds and simulated results, not
operationally calibrated spacecraft fault detection settings.
A solar underproduction alarm does not identify its root cause.

The health monitor and battery controller operate independently.
Direct diagnostic-to-control integration remains future work.
