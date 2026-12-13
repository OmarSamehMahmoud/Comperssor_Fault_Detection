import pytest
from fastapi.testclient import TestClient

from compressor_ai.api import create_app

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
    assert by_id(result, "bearing_ftf")["frequency_hz"] == pytest.approx(12.0)
    assert by_id(result, "bearing_bpfo")["frequency_hz"] == pytest.approx(96.0)
    assert by_id(result, "bearing_bpfi")["frequency_hz"] == pytest.approx(144.0)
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


def test_frequency_calculation_api_returns_theoretical_references(tmp_path):
    client = TestClient(create_app(tmp_path))
    response = client.post(
        "/api/v1/frequency-signatures/calculate",
        json={
            "rpm": 1800,
            "bearing": {
                "rolling_element_count": 8,
                "rolling_element_diameter_mm": 10,
                "pitch_diameter_mm": 50,
                "contact_angle_deg": 0,
            },
        },
    )
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "theoretical_calculation_only"
    assert by_id(body, "bearing_bpfo")["frequency_hz"] == pytest.approx(96)
    assert body["interpretation"]["detected_peaks"] is False


def test_frequency_calculation_api_rejects_invalid_geometry(tmp_path):
    client = TestClient(create_app(tmp_path))
    response = client.post(
        "/api/v1/frequency-signatures/calculate",
        json={
            "rpm": 1800,
            "bearing": {
                "rolling_element_count": 8,
                "rolling_element_diameter_mm": 30,
                "pitch_diameter_mm": 20,
            },
        },
    )
    assert response.status_code == 422


def test_audio_frequency_comparison_matches_only_within_user_tolerance(tmp_path):
    import io

    import numpy as np
    import soundfile as sf

    sample_rate = 8000
    time = np.arange(sample_rate * 2) / sample_rate
    samples = 0.4 * np.sin(2 * np.pi * 100 * time)
    buffer = io.BytesIO()
    sf.write(buffer, samples, sample_rate, format="WAV")
    client = TestClient(create_app(tmp_path))
    response = client.post(
        "/api/v1/audio/frequency-compare",
        data={"rpm": "6000", "tolerance_hz": "2.0"},
        files={"file": ("tone.wav", buffer.getvalue(), "audio/wav")},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "research_peak_comparison_only"
    shaft = next(item for item in body["comparisons"] if item["signature_id"] == "shaft_rotation")
    assert shaft["theoretical_frequency_hz"] == pytest.approx(100)
    assert shaft["status"] == "peak_within_user_tolerance"
    assert shaft["observed_peak_hz"] == pytest.approx(100, abs=1.1)
    assert body["interpretation"]["fault_diagnosis"] is None
    assert body["interpretation"]["confirmed_faults"] == []


def test_audio_frequency_comparison_reports_no_match_outside_user_tolerance(tmp_path):
    import io

    import numpy as np
    import soundfile as sf

    sample_rate = 8000
    time = np.arange(sample_rate * 2) / sample_rate
    samples = 0.4 * np.sin(2 * np.pi * 100 * time)
    buffer = io.BytesIO()
    sf.write(buffer, samples, sample_rate, format="WAV")
    response = TestClient(create_app(tmp_path)).post(
        "/api/v1/audio/frequency-compare",
        data={"rpm": "5400", "tolerance_hz": "0.2"},
        files={"file": ("tone.wav", buffer.getvalue(), "audio/wav")},
    )
    assert response.status_code == 200
    shaft = next(item for item in response.json()["comparisons"] if item["signature_id"] == "shaft_rotation")
    assert shaft["status"] == "no_peak_within_user_tolerance"


def test_audio_frequency_comparison_rejects_invalid_tolerance(tmp_path):
    import io

    import numpy as np
    import soundfile as sf

    buffer = io.BytesIO()
    sf.write(buffer, np.zeros(16000), 8000, format="WAV")
    response = TestClient(create_app(tmp_path)).post(
        "/api/v1/audio/frequency-compare",
        data={"rpm": "1800", "tolerance_hz": "0"},
        files={"file": ("tone.wav", buffer.getvalue(), "audio/wav")},
    )
    assert response.status_code == 422
