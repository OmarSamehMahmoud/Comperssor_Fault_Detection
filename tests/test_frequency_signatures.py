import math

import pytest

from compressor_ai.frequency_signatures import calculate_frequency_signatures


def by_id(result, identifier):
    return next(item for item in result["frequencies"] if item["id"] == identifier)


def test_bearing_characteristic_frequencies_use_geometry_and_measured_rpm():
    result = calculate_frequency_signatures(
        rpm=1800,
        bearing={
            "rolling_element_count": 8,
            "rolling_element_diameter_mm": 10.0,
            "pitch_diameter_mm": 50.0,
            "contact_angle_deg": 0.0,
        },
    )
    shaft = by_id(result, "shaft_rotation")["frequency_hz"]
    assert shaft == 30.0
    assert by_id(result, "bearing_ftf")["frequency_hz"] == pytest.approx(13.5)
    assert by_id(result, "bearing_bpfo")["frequency_hz"] == pytest.approx(108.0)
    assert by_id(result, "bearing_bpfi")["frequency_hz"] == pytest.approx(132.0)
    assert by_id(result, "bearing_bsf")["frequency_hz"] == pytest.approx(72.0)
    assert result["interpretation"]["fault_diagnosis"] is None


def test_passing_frequency_and_gear_mesh_use_explicit_component_inputs():
    result = calculate_frequency_signatures(
        rpm=1500,
        passing_element_count=6,
        gear_mesh={"tooth_count": 24, "shaft_rpm": 750},
    )
    assert by_id(result, "element_passing")["frequency_hz"] == pytest.approx(150.0)
    assert by_id(result, "gear_mesh")["frequency_hz"] == pytest.approx(300.0)


@pytest.mark.parametrize("rpm", [0, -1, float("nan"), float("inf")])
def test_rejects_invalid_rpm(rpm):
    with pytest.raises(ValueError):
        calculate_frequency_signatures(rpm=rpm)


@pytest.mark.parametrize(
    "bearing",
    [
        {"rolling_element_count": 0, "rolling_element_diameter_mm": 5, "pitch_diameter_mm": 20},
        {"rolling_element_count": 8, "rolling_element_diameter_mm": 20, "pitch_diameter_mm": 20},
        {"rolling_element_count": 8, "rolling_element_diameter_mm": -1, "pitch_diameter_mm": 20},
        {"rolling_element_count": 8, "rolling_element_diameter_mm": 5, "pitch_diameter_mm": 20, "contact_angle_deg": 91},
    ],
)
def test_rejects_invalid_bearing_geometry(bearing):
    with pytest.raises((ValueError, KeyError)):
        calculate_frequency_signatures(rpm=1800, bearing=bearing)


def test_rejects_invalid_passing_count_and_gear_teeth():
    with pytest.raises(ValueError):
        calculate_frequency_signatures(rpm=1800, passing_element_count=0)
    with pytest.raises(ValueError):
        calculate_frequency_signatures(rpm=1800, gear_mesh={"tooth_count": 0})


def test_result_explicitly_does_not_claim_peak_detection():
    result = calculate_frequency_signatures(rpm=1200)
    assert result["status"] == "theoretical_calculation_only"
    assert result["interpretation"]["detected_peaks"] is False
    assert "No universal peak-matching tolerance is applied." in result["limitations"]
