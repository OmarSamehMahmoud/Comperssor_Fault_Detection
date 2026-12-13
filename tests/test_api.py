import io

import numpy as np
import soundfile as sf
from fastapi.testclient import TestClient

from compressor_ai.api import create_app


def wav_bytes(duration_seconds=1.0, sample_rate=8000):
    samples = np.sin(
        2 * np.pi * 440 * np.arange(int(duration_seconds * sample_rate)) / sample_rate
    )
    stream = io.BytesIO()
    sf.write(stream, samples, sample_rate, format="WAV")
    return stream.getvalue()


def test_health_endpoint(tmp_path):
    client = TestClient(create_app(tmp_path))
    response = client.get("/api/v1/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_upload_analyze_and_persist_recording(tmp_path):
    client = TestClient(create_app(tmp_path))
    response = client.post(
        "/api/v1/audio/analyze",
        data={"compressor_family": "reciprocating", "asset_id": "compressor-001"},
        files={"file": ("recording.wav", wav_bytes(), "audio/wav")},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["decision"]["status"] == "analysis_only"
    assert body["decision"]["fault_diagnosis"] is None
    assert body["recording"]["sample_rate"] == 8000
    assert "spectral_centroid_hz" in body["features"]

    history = client.get("/api/v1/analyses")
    assert history.status_code == 200
    assert history.json()["count"] == 1

    details = client.get("/api/v1/analyses/" + body["analysis_id"])
    assert details.status_code == 200
    assert details.json()["asset_id"] == "compressor-001"
    assert (tmp_path / "recordings" / (body["analysis_id"] + ".wav")).is_file()


def test_rejects_unsupported_extension(tmp_path):
    client = TestClient(create_app(tmp_path))
    response = client.post(
        "/api/v1/audio/analyze",
        data={"compressor_family": "scroll"},
        files={"file": ("recording.exe", b"not audio", "application/octet-stream")},
    )
    assert response.status_code == 415


def test_rejects_invalid_audio_payload(tmp_path):
    client = TestClient(create_app(tmp_path))
    response = client.post(
        "/api/v1/audio/analyze",
        data={"compressor_family": "scroll"},
        files={"file": ("recording.wav", b"not audio", "audio/wav")},
    )
    assert response.status_code == 400


def test_rejects_invalid_history_limit(tmp_path):
    client = TestClient(create_app(tmp_path))
    response = client.get("/api/v1/analyses?limit=0")
    assert response.status_code == 422
