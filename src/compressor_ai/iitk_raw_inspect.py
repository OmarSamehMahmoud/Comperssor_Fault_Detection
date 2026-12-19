"""Inspect the IITK raw Parquet payload and summarize waveform candidates."""
from __future__ import annotations

import io
import math
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq

RAW_DATASET_URL = (
    "https://huggingface.co/datasets/EitaNis/iitk-compressor-bearing/"
    "resolve/main/raw/test.parquet"
)


def _value_counts(values: list[Any]) -> dict[str, int]:
    return dict(sorted(Counter(str(value) for value in values if value is not None).items()))


def inspect_raw_parquet(
    source: str | Path = RAW_DATASET_URL, *, sample_rows: int = 3
) -> dict[str, Any]:
    """Return schema, label balance, and bounded waveform summaries."""
    if sample_rows < 1 or sample_rows > 20:
        raise ValueError("sample_rows must be between 1 and 20")
    if isinstance(source, Path) or (
        isinstance(source, str) and not source.startswith(("http://", "https://"))
    ):
        parquet = pq.ParquetFile(str(source))
    else:
        request = urllib.request.Request(
            str(source), headers={"User-Agent": "compressor-ai-research/0.1"}
        )
        with urllib.request.urlopen(request, timeout=120) as response:
            payload = response.read()
        parquet = pq.ParquetFile(io.BytesIO(payload))

    schema = parquet.schema_arrow
    table = parquet.read()
    sample = table.slice(0, sample_rows)
    columns = []
    candidate_signal_columns = []
    signal_summaries = {}
    for field in schema:
        type_name = str(field.type)
        is_nested = any(
            token in type_name.lower()
            for token in ("list<", "fixed_size_list", "large_list")
        )
        if is_nested or "binary" in type_name.lower():
            candidate_signal_columns.append(field.name)
        examples = []
        if field.name in sample.column_names:
            for value in sample[field.name].to_pylist()[:sample_rows]:
                rendered = repr(value)
                examples.append(
                    rendered if len(rendered) <= 180 else rendered[:177] + "..."
                )
        columns.append(
            {
                "name": field.name,
                "type": type_name,
                "nullable": field.nullable,
                "sample_values": examples,
            }
        )

        if is_nested and pa_types_is_list(field.type):
            array = table[field.name].combine_chunks()
            offsets = array.offsets.to_numpy(zero_copy_only=False)
            lengths = np.diff(offsets)
            valid = array.is_valid().to_numpy(zero_copy_only=False)
            valid_lengths = lengths[valid]
            values = array.values.to_numpy(zero_copy_only=False)
            finite = np.isfinite(values)
            finite_values = values[finite]
            signal_summaries[field.name] = {
                "rows_with_signal": int(valid.sum()),
                "null_rows": int((~valid).sum()),
                "length_min": int(valid_lengths.min()) if valid_lengths.size else None,
                "length_max": int(valid_lengths.max()) if valid_lengths.size else None,
                "unique_lengths": sorted(int(x) for x in np.unique(valid_lengths)),
                "element_type": str(array.type.value_type),
                "total_samples": int(values.size),
                "finite_samples": int(finite.sum()),
                "non_finite_samples": int((~finite).sum()),
                "sample_min": float(finite_values.min()) if finite_values.size else None,
                "sample_max": float(finite_values.max()) if finite_values.size else None,
                "sample_mean": float(finite_values.mean()) if finite_values.size else None,
                "sample_rms": (
                    float(math.sqrt(np.mean(np.square(finite_values, dtype=np.float64))))
                    if finite_values.size
                    else None
                ),
            }

    label_distributions = {
        name: _value_counts(table[name].to_pylist())
        for name in ("native_fault_label", "fault_type")
        if name in table.column_names
    }
    sample_rate_distribution = (
        _value_counts(table["nominal_sample_rate_hz"].to_pylist())
        if "nominal_sample_rate_hz" in table.column_names
        else {}
    )
    return {
        "source": str(source),
        "rows": parquet.metadata.num_rows,
        "row_groups": parquet.metadata.num_row_groups,
        "columns": columns,
        "label_distributions": label_distributions,
        "sample_rate_distribution_hz": sample_rate_distribution,
        "candidate_signal_columns": candidate_signal_columns,
        "signal_summaries": signal_summaries,
        "interpretation": (
            "List-valued payloads are structurally consistent with sample arrays. "
            "Confirm units, sample rate, channel layout, and label alignment "
            "before audio training."
        ),
    }


def pa_types_is_list(data_type: Any) -> bool:
    """Return whether a PyArrow type is a variable-length list."""
    import pyarrow as pa

    return pa.types.is_list(data_type) or pa.types.is_large_list(data_type)
