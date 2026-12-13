"""Context-matched healthy acoustic signature comparison.

Descriptive reference-envelope comparison only; no fault diagnosis.
"""
from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray


def compare_signature(features: NDArray[np.generic], feature_names: tuple[str, ...],
                      profile: dict[str, Any], context: dict[str, Any] | None) -> dict[str, Any]:
    reference, current = profile.get("reference_context", {}), context or {}
    missing_reference, missing_current, mismatches = [], [], []
    ref_rate, live_rate = reference.get("sample_rate_hz"), current.get("sample_rate_hz")
    if ref_rate is None:
        missing_reference.append("sample_rate_hz")
    elif live_rate is None:
        missing_current.append("sample_rate_hz")
    elif int(ref_rate) != int(live_rate):
        mismatches.append("sample_rate_hz")
    for field in ("microphone_type", "microphone_position"):
        expected, observed = reference.get(field), current.get(field)
        if not expected:
            missing_reference.append(field)
        elif not observed:
            missing_current.append(field)
        elif str(expected).strip().casefold() != str(observed).strip().casefold():
            mismatches.append(field)
    ref_distance, live_distance = reference.get("microphone_distance_m"), current.get("microphone_distance_m")
    if ref_distance is None:
        missing_reference.append("microphone_distance_m")
    elif live_distance is None:
        missing_current.append("microphone_distance_m")
    elif abs(float(live_distance)-float(ref_distance)) > max(0.05, float(ref_distance)*0.20):
        mismatches.append("microphone_distance_m")
    rpm_margin = max(50.0, float(reference.get("rpm_median") or 0)*0.05)
    for field, low_key, high_key, margin in (
        ("rpm", "rpm_min", "rpm_max", rpm_margin),
        ("load_percent", "load_min", "load_max", 5.0),
    ):
        low, high, observed = reference.get(low_key), reference.get(high_key), current.get(field)
        if low is None or high is None:
            missing_reference.append(field)
        elif observed is None:
            missing_current.append(field)
        elif not float(low)-margin <= float(observed) <= float(high)+margin:
            mismatches.append(field)
    if missing_reference:
        status = "insufficient_reference_context"
    elif mismatches:
        status = "context_mismatch"
    elif missing_current:
        status = "insufficient_live_context"
    else:
        status = "context_matched"
    if status != "context_matched":
        return {
            "status": status, "comparable": False,
            "missing_reference_fields": sorted(set(missing_reference)),
            "missing_live_fields": sorted(set(missing_current)),
            "mismatched_fields": sorted(set(mismatches)),
            "feature_comparisons": [],
            "interpretation": "No signature comparison was made because reference/live context is incomplete or incompatible. No fault diagnosis is made.",
        }
    matrix = np.asarray(features, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[0] == 0 or matrix.shape[1] != len(feature_names):
        raise ValueError("features do not match the signature feature schema")
    if list(feature_names) != profile.get("feature_names"):
        raise ValueError("feature names do not match the healthy signature")
    med = np.median(matrix, axis=0)
    lower = np.asarray(profile["feature_q05"], dtype=float)
    upper = np.asarray(profile["feature_q95"], dtype=float)
    comparisons = []
    for i, name in enumerate(feature_names):
        value, lo, hi = float(med[i]), float(lower[i]), float(upper[i])
        comparisons.append({
            "feature": name, "current_median": value, "reference_q05": lo,
            "reference_q95": hi, "within_reference_envelope": bool(lo <= value <= hi),
        })
    outside = [item["feature"] for item in comparisons if not item["within_reference_envelope"]]
    return {
        "status": "outside_reference_envelope" if outside else "within_reference_envelope",
        "comparable": True, "missing_reference_fields": [], "missing_live_fields": [],
        "mismatched_fields": [], "outside_features": outside,
        "feature_comparisons": comparisons,
        "interpretation": "Current feature medians were compared with the curated healthy reference envelope under matched context. Deviation is an investigation candidate, not a named fault or validated alarm.",
    }
