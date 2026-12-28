import pytest

from reality_core.simulation.spacecraft_controller import (
    PowerMode,
    select_power_mode,
)


def test_normal_mode_enters_conservation_at_half_capacity() -> None:
    mode = select_power_mode(
        battery_energy_wh=10.0,
        capacity_wh=20.0,
        current_mode=PowerMode.NORMAL,
    )

    assert mode is PowerMode.CONSERVATION

def test_conservation_mode_stays_active_below_recovery_threshold() -> None:
    mode = select_power_mode(
        battery_energy_wh=12.0,
        capacity_wh=20.0,
        current_mode=PowerMode.CONSERVATION,
    )

    assert mode is PowerMode.CONSERVATION

def test_normal_mode_stays_active_between_thresholds() -> None:
    mode = select_power_mode(
        battery_energy_wh=12.0,
        capacity_wh=20.0,
        current_mode=PowerMode.NORMAL,
    )

    assert mode is PowerMode.NORMAL

def test_conservation_mode_recovers_at_seventy_percent() -> None:
    mode = select_power_mode(
        battery_energy_wh=14.0,
        capacity_wh=20.0,
        current_mode=PowerMode.CONSERVATION,
    )

    assert mode is PowerMode.NORMAL

def test_zero_battery_capacity_is_rejected() -> None:
    with pytest.raises(ValueError, match="capacity"):
        select_power_mode(
            battery_energy_wh=0.0,
            capacity_wh=0.0,
            current_mode=PowerMode.NORMAL,
        )

@pytest.mark.parametrize("energy_wh", [-1.0, 21.0])
def test_invalid_battery_energy_is_rejected(energy_wh: float) -> None:
    with pytest.raises(ValueError, match="energy"):
        select_power_mode(
            battery_energy_wh=energy_wh,
            capacity_wh=20.0,
            current_mode=PowerMode.NORMAL,
        )

@pytest.mark.parametrize("capacity_wh", [float("nan"), float("inf")])
def test_nonfinite_battery_capacity_is_rejected(capacity_wh: float) -> None:
    with pytest.raises(ValueError, match="^Battery capacity"):
        select_power_mode(
            battery_energy_wh=10.0,
            capacity_wh=capacity_wh,
            current_mode=PowerMode.NORMAL,
        )

@pytest.mark.parametrize(
    "energy_wh",
    [float("nan"), float("inf"), float("-inf")],
)
def test_nonfinite_battery_energy_is_rejected(energy_wh: float) -> None:
    with pytest.raises(ValueError, match="^Battery energy"):
        select_power_mode(
            battery_energy_wh=energy_wh,
            capacity_wh=20.0,
            current_mode=PowerMode.NORMAL,
        )
