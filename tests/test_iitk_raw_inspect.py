import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from compressor_ai.iitk_raw_inspect import inspect_raw_parquet


def test_inspect_raw_parquet_reports_schema_and_list_columns(tmp_path):
    path = tmp_path / "raw.parquet"
    table = pa.table(
        {
            "recording_id": ["r1", "r2"],
            "waveform": [[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]],
            "native_fault_label": ["healthy", "bearing"],
            "nominal_sample_rate_hz": [16000.0, 16000.0],
        }
    )
    pq.write_table(table, path)

    report = inspect_raw_parquet(path, sample_rows=2)

    assert report["rows"] == 2
    assert report["row_groups"] == 1
    assert report["candidate_signal_columns"] == ["waveform"]
    assert report["columns"][1]["sample_values"][0].startswith("[0.1, 0.2, 0.3]")
    assert report["signal_summaries"]["waveform"]["unique_lengths"] == [3]
    assert report["signal_summaries"]["waveform"]["total_samples"] == 6
    assert report["label_distributions"] == {"native_fault_label": {"bearing": 1, "healthy": 1}}
    assert report["sample_rate_distribution_hz"] == {"16000.0": 2}


def test_inspect_raw_parquet_rejects_invalid_sample_count(tmp_path):
    path = tmp_path / "empty.parquet"
    pq.write_table(pa.table({"x": [1]}), path)
    with pytest.raises(ValueError, match="sample_rows"):
        inspect_raw_parquet(path, sample_rows=0)
