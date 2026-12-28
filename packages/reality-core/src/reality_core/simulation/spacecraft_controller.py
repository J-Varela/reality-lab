"""Rule-based spacecraft power management."""

from enum import Enum
from math import isfinite


class PowerMode(Enum):
    NORMAL = "normal"
    CONSERVATION = "conservation"


def select_power_mode(
    battery_energy_wh: float,
    capacity_wh: float,
    current_mode: PowerMode,
) -> PowerMode:
    # 1. Validate capacity
    if not isfinite(capacity_wh) or capacity_wh <= 0:
        raise ValueError("Battery capacity must be finite and positive.")

    # 2. Validate energy
    if not (0 <= battery_energy_wh <= capacity_wh):
        raise ValueError("Battery energy must be between 0 and battery capacity.")

    # 3. Calculate state of charge (SOC) and determine power mode
    soc = battery_energy_wh / capacity_wh

    # 4. Apply hysteresis rules
    if soc <= 0.50:
        return PowerMode.CONSERVATION
    elif soc >= 0.70:
        return PowerMode.NORMAL
    else:
        return current_mode
