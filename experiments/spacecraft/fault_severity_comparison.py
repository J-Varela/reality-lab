"""Compare energy accounting across solar fault severities."""

import numpy as np
from reality_core.simulation.spacecraft_power import (
    PowerConfig,
    SolarGenerationFault,
    simulate_power,
)


def main() -> None:
    config = PowerConfig()

    for fraction in (0.5, 0.0):
        for controller in (False, True):
            trace = simulate_power(
                config,
                orbits=4,
                solar_fault=SolarGenerationFault(
                    starts_at_s=6000,
                    remaining_fraction=fraction,
                ),
                enable_controller=controller,
            )

            hours = np.diff(trace.time_s) / 3600
            generated = np.sum(trace.solar_power_w * hours)
            requested = np.sum(trace.load_power_w * hours)
            curtailed = trace.curtailed_energy_wh.sum()
            unserved = trace.unserved_energy_wh.sum()

            nominal = (
                config.bus_power_w + config.payload_power_w
            ) * hours.sum()

            shed = nominal - requested

            balance = (
                trace.battery_energy_wh[0]
                + generated
                - requested
                - curtailed
                + unserved
                - trace.battery_energy_wh[-1]
            )

            print(f"\nRemaining solar fraction: {fraction:.0%}")
            print(f"Controller enabled: {controller}")
            print(f"Final battery: {trace.battery_energy_wh[-1]:.4f} Wh")
            print(f"Shed demand: {shed:.4f} Wh")
            print(f"Unserved requested demand: {unserved:.4f} Wh")
            print(f"Total foregone demand: {shed + unserved:.4f} Wh")
            print(f"Energy balance error: {balance:.3e} Wh")


if __name__ == "__main__":
    main()
