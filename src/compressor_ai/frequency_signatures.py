"""Geometry-aware theoretical frequency calculations.

Calculated frequencies are engineering references, not detected peaks or diagnoses.
All inputs must come from verified component geometry and measured operating speed.
"""
from __future__ import annotations

import math
from typing import Any


def _positive_finite(name: str, value: float) -> float:
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise ValueError(f"{name} must be a positive finite number")
    return number


def calculate_frequency_signatures(
    *,
    rpm: float,
    bearing: dict[str, Any] | None = None,
    passing_element_count: int | None = None,
    gear_mesh: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Calculate shaft, bearing, passing-element and gear-mesh frequencies in Hz."""
    speed = _positive_finite("rpm", rpm)
    shaft_hz = speed / 60.0
    results: list[dict[str, Any]] = [{
        "id": "shaft_rotation",
        "frequency_hz": shaft_hz,
        "formula": "RPM / 60",
        "source": "measured_shaft_rpm",
        "status": "theoretical_reference",
    }]

    if bearing is not None:
        count_raw = bearing.get("rolling_element_count")
        if isinstance(count_raw, bool) or not isinstance(count_raw, int) or count_raw < 1:
            raise ValueError("rolling_element_count must be a positive integer")
        ball = _positive_finite("rolling_element_diameter_mm", bearing["rolling_element_diameter_mm"])
        pitch = _positive_finite("pitch_diameter_mm", bearing["pitch_diameter_mm"])
        angle = float(bearing.get("contact_angle_deg", 0.0))
        if not math.isfinite(angle) or not 0 <= angle <= 90:
            raise ValueError("contact_angle_deg must be finite and between 0 and 90")
        if ball >= pitch:
            raise ValueError("rolling_element_diameter_mm must be smaller than pitch_diameter_mm")
        ratio = (ball / pitch) * math.cos(math.radians(angle))
        results.extend([
            {"id": "bearing_ftf", "frequency_hz": 0.5 * shaft_hz * (1 - ratio),
             "formula": "0.5 × shaft_hz × (1 − (d/D) cos θ)", "source": "verified_bearing_geometry",
             "status": "theoretical_reference"},
            {"id": "bearing_bpfo", "frequency_hz": 0.5 * count_raw * shaft_hz * (1 - ratio),
             "formula": "n/2 × shaft_hz × (1 − (d/D) cos θ)", "source": "verified_bearing_geometry",
             "status": "theoretical_reference"},
            {"id": "bearing_bpfi", "frequency_hz": 0.5 * count_raw * shaft_hz * (1 + ratio),
             "formula": "n/2 × shaft_hz × (1 + (d/D) cos θ)", "source": "verified_bearing_geometry",
             "status": "theoretical_reference"},
            {"id": "bearing_bsf", "frequency_hz": (pitch / (2 * ball)) * shaft_hz * (1 - ratio**2),
             "formula": "D/(2d) × shaft_hz × (1 − ((d/D) cos θ)²)", "source": "verified_bearing_geometry",
             "status": "theoretical_reference"},
        ])

    if passing_element_count is not None:
        if isinstance(passing_element_count, bool) or not isinstance(passing_element_count, int) or passing_element_count < 1:
            raise ValueError("passing_element_count must be a positive integer")
        results.append({
            "id": "element_passing",
            "frequency_hz": passing_element_count * shaft_hz,
            "formula": "element_count × shaft_hz",
            "source": "verified_rotating_blade_vane_lobe_or_impeller_count_and_measured_rpm",
            "status": "theoretical_reference",
        })

    if gear_mesh is not None:
        teeth = gear_mesh.get("tooth_count")
        gear_rpm = _positive_finite("gear_mesh.shaft_rpm", gear_mesh.get("shaft_rpm", speed))
        if isinstance(teeth, bool) or not isinstance(teeth, int) or teeth < 1:
            raise ValueError("gear_mesh.tooth_count must be a positive integer")
        results.append({
            "id": "gear_mesh",
            "frequency_hz": teeth * gear_rpm / 60.0,
            "formula": "tooth_count × gear_shaft_rpm / 60",
            "source": "verified_gear_tooth_count_and_shaft_speed",
            "status": "theoretical_reference",
        })

    return {
        "status": "theoretical_calculation_only",
        "input": {"shaft_rpm": speed},
        "frequencies": results,
        "interpretation": {
            "detected_peaks": False,
            "fault_diagnosis": None,
            "message": (
                "These are theoretical component-frequency references. They are not "
                "measured spectral peaks and do not confirm a fault. Compare with audio "
                "only using an explicitly justified tolerance and verified operating context."
            ),
        },
        "limitations": [
            "Bearing formulas assume ideal rolling-element kinematics and may differ under slip, load, clearance, or installation effects.",
            "RPM must represent the shaft associated with the supplied component geometry.",
            "Gear mesh uses the supplied gear-shaft speed; no gear ratio is inferred.",
            "Passing frequency requires a verified element count for the rotating component.",
            "No universal peak-matching tolerance is applied.",
        ],
    }
