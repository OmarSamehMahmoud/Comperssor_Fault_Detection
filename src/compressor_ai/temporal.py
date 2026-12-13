"""Research-only temporal aggregation for sequential compressor acoustic chunks.

This module detects persistent/gradually changing deviation patterns. It does not
identify fault types and must not be used as a production safety alarm.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np


def summarize_temporal_samples(samples: Sequence[dict[str, Any]], *, window_size: int = 5) -> dict[str, Any]:
    """Summarize recent chunk scores, persistence, drift, and operating metadata."""
    if window_size < 3:
        raise ValueError("window_size must be at least 3")
    ordered = sorted(samples, key=lambda item: int(item["sequence"]))
    recent = ordered[-window_size:]
    scores = [float(item.get("decision", {}).get("max_deviation_score", 0.0)) for item in recent]
    flags = [bool(item.get("decision", {}).get("anomaly_candidate", False)) for item in recent]
    consecutive = 0
    for flagged in reversed(flags):
        if not flagged:
            break
        consecutive += 1
    flagged_count = sum(flags)
    ratio = flagged_count / len(flags) if flags else 0.0
    slope = 0.0
    if len(scores) >= 3:
        x_mean = (len(scores) - 1) / 2
        y_mean = sum(scores) / len(scores)
        denominator = sum((index - x_mean) ** 2 for index in range(len(scores)))
        slope = sum((index - x_mean) * (score - y_mean) for index, score in enumerate(scores)) / denominator
    threshold_values = [float(item.get("decision", {}).get("threshold", 0.0)) for item in recent]
    threshold = max(threshold_values, default=0.0)
    rpm_values = [float(item["rpm"]) for item in recent if item.get("rpm") is not None]
    load_values = [float(item["load_percent"]) for item in recent if item.get("load_percent") is not None]
    rpm_spread_percent = (
        (max(rpm_values) - min(rpm_values)) / max(float(np.median(rpm_values)), 1.0) * 100
        if len(rpm_values) >= 2 else None
    )
    load_spread_points = max(load_values) - min(load_values) if len(load_values) >= 2 else None
    if rpm_spread_percent is None or load_spread_points is None:
        operating_context_status = "incomplete"
    elif rpm_spread_percent > 5.0 or load_spread_points > 5.0:
        operating_context_status = "changed_during_window"
    else:
        operating_context_status = "stable_within_heuristic_tolerance"
    persistent = len(flags) >= 3 and (ratio >= 0.6 or consecutive >= 3)
    gradual_drift = len(scores) >= 3 and threshold > 0 and slope >= threshold * 0.08 and scores[-1] >= threshold * 0.7
    if operating_context_status == "changed_during_window" and (persistent or gradual_drift or any(flags)):
        state = "operating_context_changed_review"
    elif persistent:
        state = "persistent_deviation_candidate"
    elif gradual_drift:
        state = "gradual_drift_candidate"
    elif any(flags):
        state = "isolated_or_intermittent_deviation"
    else:
        state = "no_temporal_deviation_candidate"
    return {
        "status": "research_temporal_screening_only",
        "window_size": window_size,
        "observed_chunks": len(ordered),
        "analyzed_chunks": len(recent),
        "flagged_chunks": flagged_count,
        "flagged_chunk_ratio": ratio,
        "consecutive_flagged_chunks": consecutive,
        "score_slope_per_chunk": slope,
        "latest_score": scores[-1] if scores else None,
        "state": state,
        "rpm_samples": [item.get("rpm") for item in recent],
        "load_percent_samples": [item.get("load_percent") for item in recent],
        "rpm_spread_percent": rpm_spread_percent,
        "load_spread_points": load_spread_points,
        "operating_context_status": operating_context_status,
        "interpretation": "Heuristic research review candidate only; operating-condition changes and environmental noise can explain score drift. RPM/load stability is a coarse context check, not feature compensation or a matched-condition baseline. No fault diagnosis or production alarm is produced.",
    }
