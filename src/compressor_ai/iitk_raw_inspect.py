"""Inspect the IITK raw Parquet payload without assuming it contains waveforms."""
from __future__ import annotations

import io
import urllib.request
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

RAW_DATASET_URL = (
    "https://huggingface.co/datasets/EitaNis/iitk-compressor-bearing/"
    "resolve/main/raw/test.parquet"
)

def inspect_raw_parquet(source: str | Path = RAW_DATASET_URL, *, sample_rows: int = 3) -> dict[str, Any]:
    """Return Parquet schema and bounded sample summaries for manual verification."""
    if sample_rows < 1 or sample_rows > 20:
        raise ValueError("sample_rows must be between 1 and 20")
    if isinstance(source, Path) or (isinstance(source, str) and not source.startswith(("http://", "https://"))):
        parquet = pq.ParquetFile(str(source))
    else:
        request = urllib.request.Request(str(source), headers={"User-Agent": "compressor-ai-research/0.1"})
        with urllib.request.urlopen(request, timeout=120) as response:
            payload = response.read()
        parquet = pq.ParquetFile(io.BytesIO(payload))
    schema = parquet.schema_arrow
    table = parquet.read_row_group(0).slice(0, sample_rows) if parquet.metadata.num_row_groups else None
    columns = []
    candidate_signal_columns = []
    for field in schema:
        type_name = str(field.type)
        is_nested = any(token in type_name.lower() for token in ("list<", "fixed_size_list", "large_list"))
        if is_nested or "binary" in type_name.lower():
            candidate_signal_columns.append(field.name)
        examples = []
        if table is not None and field.name in table.column_names:
            for value in table[field.name].to_pylist()[:sample_rows]:
                rendered = repr(value)
                examples.append(rendered if len(rendered) <= 180 else rendered[:177] + "...")
        columns.append({
            "name": field.name,
            "type": type_name,
            "nullable": field.nullable,
            "sample_values": examples,
        })
    return {
        "source": str(source),
        "rows": parquet.metadata.num_rows,
        "row_groups": parquet.metadata.num_row_groups,
        "columns": columns,
        "candidate_signal_columns": candidate_signal_columns,
        "interpretation": "Candidate columns are structural hints only. Confirm units, sample rate, channel layout, and label alignment before audio training.",
    }