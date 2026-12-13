import pandas as pd
import pytest

from compressor_ai.iitk_feature_benchmark import (
    FEATURES,
    TARGET,
    evaluate_feature_table,
)


def make_feature_rows(
    *, machines=("reciprocating_air_compressor",), sample_rate_ok=True
):
    rows = []
    labels = (
        "bearing",
        "flywheel",
        "healthy",
        "leaking_inlet_valve",
        "leaking_outlet_valve",
        "non_return_valve",
        "piston_ring",
        "rider_belt",
    )
    for class_index, label in enumerate(labels):
        for sample_index in range(5):
            row = {
                TARGET: label,
                "machine": machines[sample_index % len(machines)],
                "sample_rate_is_unverified": sample_rate_ok,
            }
            row.update(
                {feature: float(class_index + sample_index) for feature in FEATURES}
            )
            rows.append(row)
    return pd.DataFrame(rows)


def test_iitk_feature_benchmark_rejects_multiple_machines():
    frame = make_feature_rows(machines=("machine_a", "machine_b"))
    with pytest.raises(ValueError, match="single-machine"):
        evaluate_feature_table(frame, folds=2)


def test_iitk_feature_benchmark_rejects_unverified_rate_mismatch():
    frame = make_feature_rows(sample_rate_ok=False)
    with pytest.raises(ValueError, match="sample-rate provenance"):
        evaluate_feature_table(frame, folds=2)
