import io

import numpy as np
import pytest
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
    asset = client.post(
        "/api/v1/assets",
        json={"name": "Test compressor", "compressor_family": "reciprocating"},
    ).json()
    response = client.post(
        "/api/v1/audio/analyze",
        data={"compressor_family": "reciprocating", "asset_id": asset["id"]},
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
    assert details.json()["asset_id"] == asset["id"]
    assert (tmp_path / "recordings" / (body["analysis_id"] + ".wav")).is_file()
    asset_history = client.get("/api/v1/assets/" + asset["id"] + "/analyses")
    assert asset_history.status_code == 200
    assert asset_history.json()["count"] == 1
    recording = client.get("/api/v1/analyses/" + body["analysis_id"] + "/recording")
    assert recording.status_code == 200
    assert recording.content == wav_bytes()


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


def test_asset_registry_create_list_get_and_update(tmp_path):
    client = TestClient(create_app(tmp_path))
    created = client.post(
        "/api/v1/assets",
        json={
            "name": "Plant compressor A",
            "compressor_family": "Reciprocating",
            "manufacturer": "ACME",
            "location": "Factory 1",
        },
    )
    assert created.status_code == 201
    asset = created.json()
    assert asset["compressor_family"] == "reciprocating"
    assert client.get("/api/v1/assets").json()["count"] == 1
    assert client.get(f"/api/v1/assets/{asset['id']}").json()["name"] == "Plant compressor A"

    updated = client.patch(
        f"/api/v1/assets/{asset['id']}",
        json={"operating_status": "maintenance", "location": "Workshop"},
    )
    assert updated.status_code == 200
    assert updated.json()["operating_status"] == "maintenance"
    assert updated.json()["location"] == "Workshop"


def test_event_lifecycle_and_asset_link(tmp_path):
    client = TestClient(create_app(tmp_path))
    asset = client.post(
        "/api/v1/assets",
        json={"name": "Scroll-01", "compressor_family": "scroll"},
    ).json()

    created = client.post(
        "/api/v1/events",
        json={
            "asset_id": asset["id"],
            "title": "Unusual acoustic activity",
            "description": "Requires operator investigation.",
            "severity": "high",
        },
    )
    assert created.status_code == 201
    event = created.json()
    assert event["status"] == "open"
    assert event["asset_id"] == asset["id"]

    acknowledged = client.patch(
        f"/api/v1/events/{event['id']}",
        json={"status": "acknowledged"},
    )
    assert acknowledged.status_code == 200
    assert acknowledged.json()["status"] == "acknowledged"
    assert client.get("/api/v1/events?status=acknowledged").json()["count"] == 1

    resolved = client.patch(
        f"/api/v1/events/{event['id']}",
        json={"status": "resolved"},
    )
    assert resolved.json()["status"] == "resolved"


def test_event_rejects_unknown_asset_and_invalid_status(tmp_path):
    client = TestClient(create_app(tmp_path))
    missing_asset = client.post(
        "/api/v1/events",
        json={"asset_id": "missing", "title": "Review audio"},
    )
    assert missing_asset.status_code == 404

    invalid_status = client.get("/api/v1/events?status=closed")
    assert invalid_status.status_code == 422


def test_audio_upload_rejects_asset_family_mismatch(tmp_path):
    client = TestClient(create_app(tmp_path))
    asset = client.post(
        "/api/v1/assets",
        json={"name": "Screw compressor", "compressor_family": "rotary_screw"},
    ).json()
    response = client.post(
        "/api/v1/audio/analyze",
        data={"compressor_family": "scroll", "asset_id": asset["id"]},
        files={"file": ("recording.wav", wav_bytes(), "audio/wav")},
    )
    assert response.status_code == 422


def test_asset_analysis_history_not_found(tmp_path):
    client = TestClient(create_app(tmp_path))
    response = client.get("/api/v1/assets/missing/analyses")
    assert response.status_code == 404



def test_compressor_family_catalog_endpoint(tmp_path):
    client = TestClient(create_app(tmp_path))
    response = client.get("/api/v1/compressor-families")
    assert response.status_code == 200
    body = response.json()
    assert body["count"] >= 10
    ids = {item["id"] for item in body["items"]}
    assert {"reciprocating", "rotary_screw", "scroll", "centrifugal"} <= ids
    assert all(item["coverage"]["catalogued"] for item in body["items"])
    assert all(not item["coverage"]["field_validated"] for item in body["items"])


def test_asset_profile_fields_persist(tmp_path):
    client = TestClient(create_app(tmp_path))
    response = client.post(
        "/api/v1/assets",
        json={
            "name": "Plant screw compressor",
            "compressor_family": "rotary_screw",
            "application": "industrial_air",
            "construction": "oil_injected",
            "drive_type": "variable_speed",
            "stage_count": 2,
            "rated_speed_rpm": 3600,
            "microphone_type": "measurement_microphone",
            "microphone_position": "drive_end_bearing",
            "microphone_distance_m": 0.25,
            "sample_rate_hz": 48000,
        },
    )
    assert response.status_code == 201
    asset = response.json()
    assert asset["application"] == "industrial_air"
    assert asset["stage_count"] == 2
    assert asset["sample_rate_hz"] == 48000
    fetched = client.get("/api/v1/assets/" + asset["id"])
    assert fetched.json()["microphone_position"] == "drive_end_bearing"


def test_rejects_unknown_compressor_family(tmp_path):
    client = TestClient(create_app(tmp_path))
    response = client.post(
        "/api/v1/assets",
        json={"name": "Unknown unit", "compressor_family": "magic_compressor"},
    )
    assert response.status_code == 422



def test_score_endpoint_uses_registered_matching_baseline(tmp_path):
    import json

    from compressor_ai.registry import register_model
    from compressor_ai.training import train_healthy_baseline

    entries = []
    for index, (machine, session, frequency) in enumerate(
        [("machine-a", "session-1", 440), ("machine-a", "session-2", 441),
         ("machine-b", "session-3", 439)]
    ):
        audio_path = tmp_path / f"healthy-{index}.wav"
        sf.write(audio_path, 0.2 * np.sin(
            2 * np.pi * frequency * np.arange(16000) / 8000
        ), 8000)
        entries.append({
            "path": audio_path.name, "label": "healthy",
            "compressor_family": "reciprocating", "operating_condition": "steady",
            "machine_id": machine, "session_id": session,
        })
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"recordings": entries}), encoding="utf-8")
    artifact = tmp_path / "models" / "baseline.json"
    train_healthy_baseline(
        manifest, artifact, expected_family="reciprocating",
        expected_operating_condition="steady",
    )
    model = register_model(tmp_path / "model_registry.sqlite3", artifact)

    client = TestClient(create_app(tmp_path))
    model_listing = client.get("/api/v1/models")
    assert model_listing.status_code == 200
    listed_model = model_listing.json()["items"][0]
    assert listed_model["id"] == model["id"]
    assert listed_model["status"] == "research_unvalidated"
    assert "artifact_path" not in listed_model
    assert "artifact_sha256" not in listed_model

    asset = client.post(
        "/api/v1/assets",
        json={"name": "Baseline test asset", "compressor_family": "reciprocating"},
    ).json()
    response = client.post(
        "/api/v1/audio/score",
        data={
            "model_id": model["id"], "compressor_family": "reciprocating",
            "operating_condition": "steady", "asset_id": asset["id"],
        },
        files={"file": ("new-recording.wav", wav_bytes(), "audio/wav")},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["decision"]["status"] == "research_screening_only"
    assert body["decision"]["fault_diagnosis"] is None
    assert body["decision"]["status"] != "healthy"
    assert body["screening_id"]
    assert body["decision"]["frame_summary"]["frame_count"] >= 1

    history = client.get(f"/api/v1/assets/{asset['id']}/screenings")
    assert history.status_code == 200
    assert history.json()["count"] == 1
    detail = client.get(f"/api/v1/screenings/{body['screening_id']}")
    assert detail.status_code == 200
    assert detail.json()["asset_id"] == asset["id"]


def test_persistent_screening_generates_and_deduplicates_review_event(tmp_path, monkeypatch):
    import json

    from compressor_ai.registry import register_model
    from compressor_ai.training import train_healthy_baseline

    entries = []
    for index, (machine, session, frequency) in enumerate(
        [("machine-a", "session-1", 440), ("machine-a", "session-2", 441),
         ("machine-b", "session-3", 439)]
    ):
        audio_path = tmp_path / f"healthy-{index}.wav"
        sf.write(audio_path, 0.2 * np.sin(
            2 * np.pi * frequency * np.arange(16000) / 8000
        ), 8000)
        entries.append({
            "path": audio_path.name, "label": "healthy",
            "compressor_family": "reciprocating", "operating_condition": "steady",
            "machine_id": machine, "session_id": session,
        })
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"recordings": entries}), encoding="utf-8")
    artifact = tmp_path / "baseline.json"
    train_healthy_baseline(
        manifest, artifact, expected_family="reciprocating",
        expected_operating_condition="steady",
    )
    model = register_model(tmp_path / "model_registry.sqlite3", artifact)

    from compressor_ai import api as api_module
    original_score_audio = api_module.score_audio

    def persistent_result(audio_path, artifact_path):
        result = original_score_audio(audio_path, artifact_path)
        result["persistence_candidate"] = True
        result["frame_summary"] = {
            "frame_count": 4, "flagged_frame_count": 3,
            "flagged_frame_ratio": 0.75,
            "longest_consecutive_flagged_frames": 3,
        }
        return result

    monkeypatch.setattr(api_module, "score_audio", persistent_result)
    client = TestClient(create_app(tmp_path))
    asset = client.post(
        "/api/v1/assets",
        json={"name": "Alert test compressor", "compressor_family": "reciprocating"},
    ).json()

    def submit():
        return client.post(
            "/api/v1/audio/score",
            data={
                "model_id": model["id"], "compressor_family": "reciprocating",
                "operating_condition": "steady", "asset_id": asset["id"],
            },
            files={"file": ("recording.wav", wav_bytes(), "audio/wav")},
        )

    first = submit()
    assert first.status_code == 200
    first_event = first.json()["generated_event"]
    assert first_event["status"] == "open"
    assert first_event["occurrence_count"] == 1
    assert first_event["deduplicated"] is False

    second = submit()
    assert second.status_code == 200
    second_event = second.json()["generated_event"]
    assert second_event["id"] == first_event["id"]
    assert second_event["occurrence_count"] == 2
    assert second_event["deduplicated"] is True
    assert client.get("/api/v1/events?status=open").json()["count"] == 1


def test_resolved_alert_allows_a_new_event_for_a_later_persistent_screening(tmp_path, monkeypatch):
    import json

    from compressor_ai.registry import register_model
    from compressor_ai.training import train_healthy_baseline

    entries = []
    for index, (machine, session) in enumerate(
        [("machine-a", "session-1"), ("machine-a", "session-2"),
         ("machine-b", "session-3")]
    ):
        audio_path = tmp_path / f"healthy-{index}.wav"
        sf.write(audio_path, 0.2 * np.sin(
            2 * np.pi * 440 * np.arange(16000) / 8000
        ), 8000)
        entries.append({
            "path": audio_path.name, "label": "healthy",
            "compressor_family": "reciprocating", "operating_condition": "steady",
            "machine_id": machine, "session_id": session,
        })
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"recordings": entries}), encoding="utf-8")
    artifact = tmp_path / "baseline.json"
    train_healthy_baseline(
        manifest, artifact, expected_family="reciprocating",
        expected_operating_condition="steady",
    )
    model = register_model(tmp_path / "model_registry.sqlite3", artifact)

    from compressor_ai import api as api_module
    original_score_audio = api_module.score_audio

    def persistent_result(audio_path, artifact_path):
        result = original_score_audio(audio_path, artifact_path)
        result["persistence_candidate"] = True
        result["frame_summary"] = {"flagged_frame_ratio": 0.5,
                                   "longest_consecutive_flagged_frames": 2}
        return result

    monkeypatch.setattr(api_module, "score_audio", persistent_result)
    client = TestClient(create_app(tmp_path))
    asset = client.post(
        "/api/v1/assets",
        json={"name": "Resolved alert test", "compressor_family": "reciprocating"},
    ).json()

    def submit():
        return client.post(
            "/api/v1/audio/score",
            data={"model_id": model["id"], "compressor_family": "reciprocating",
                  "operating_condition": "steady", "asset_id": asset["id"]},
            files={"file": ("recording.wav", wav_bytes(), "audio/wav")},
        )

    first = submit().json()["generated_event"]
    client.patch(f"/api/v1/events/{first['id']}", json={"status": "resolved"})
    second = submit().json()["generated_event"]
    assert second["id"] != first["id"]
    assert second["status"] == "open"
    assert second["occurrence_count"] == 1


def test_score_endpoint_rejects_model_family_mismatch(tmp_path):
    import json

    from compressor_ai.registry import register_model
    from compressor_ai.training import train_healthy_baseline

    entries = []
    for index, (machine, session) in enumerate(
        [("machine-a", "session-1"), ("machine-a", "session-2"),
         ("machine-b", "session-3")]
    ):
        audio_path = tmp_path / f"healthy-{index}.wav"
        sf.write(audio_path, 0.2 * np.sin(
            2 * np.pi * 440 * np.arange(16000) / 8000
        ), 8000)
        entries.append({
            "path": audio_path.name, "label": "healthy",
            "compressor_family": "reciprocating", "operating_condition": "steady",
            "machine_id": machine, "session_id": session,
        })
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"recordings": entries}), encoding="utf-8")
    artifact = tmp_path / "baseline.json"
    train_healthy_baseline(
        manifest, artifact, expected_family="reciprocating",
        expected_operating_condition="steady",
    )
    model = register_model(tmp_path / "model_registry.sqlite3", artifact)

    client = TestClient(create_app(tmp_path))
    response = client.post(
        "/api/v1/audio/score",
        data={
            "model_id": model["id"], "compressor_family": "scroll",
            "operating_condition": "steady",
        },
        files={"file": ("new-recording.wav", wav_bytes(), "audio/wav")},
    )
    assert response.status_code == 422


def test_live_monitoring_session_chunk_ingest_and_stop(tmp_path):
    import json

    from compressor_ai.registry import register_model
    from compressor_ai.training import train_healthy_baseline

    entries = []
    for index, (machine, session, frequency) in enumerate(
        [("machine-a", "session-1", 440), ("machine-a", "session-2", 441),
         ("machine-b", "session-3", 439)]
    ):
        audio_path = tmp_path / f"live-healthy-{index}.wav"
        sf.write(audio_path, 0.2 * np.sin(
            2 * np.pi * frequency * np.arange(16000) / 8000
        ), 8000)
        entries.append({
            "path": audio_path.name, "label": "healthy",
            "compressor_family": "reciprocating", "operating_condition": "steady",
            "machine_id": machine, "session_id": session,
        })
    manifest = tmp_path / "live-manifest.json"
    manifest.write_text(json.dumps({"recordings": entries}), encoding="utf-8")
    artifact = tmp_path / "live-baseline.json"
    train_healthy_baseline(
        manifest, artifact, expected_family="reciprocating",
        expected_operating_condition="steady",
    )
    model = register_model(tmp_path / "model_registry.sqlite3", artifact)
    client = TestClient(create_app(tmp_path))
    asset = client.post(
        "/api/v1/assets",
        json={"name": "Live compressor", "compressor_family": "reciprocating"},
    ).json()

    created = client.post("/api/v1/live-sessions", json={
        "asset_id": asset["id"], "model_id": model["id"],
        "operating_condition": "steady", "sample_rate": 8000,
    })
    assert created.status_code == 201
    session = created.json()
    assert session["status"] == "running"
    assert session["chunk_count"] == 0

    conflict = client.post("/api/v1/live-sessions", json={
        "asset_id": asset["id"], "model_id": model["id"],
        "operating_condition": "steady", "sample_rate": 8000,
    })
    assert conflict.status_code == 409

    invalid_metadata = client.post(
        f"/api/v1/live-sessions/{session['id']}/chunks",
        data={"rpm": "0", "load_percent": "150"},
        files={"file": ("chunk.wav", wav_bytes(duration_seconds=2.0), "audio/wav")},
    )
    assert invalid_metadata.status_code == 422

    chunk = client.post(
        f"/api/v1/live-sessions/{session['id']}/chunks",
        data={"rpm": "1800", "load_percent": "65"},
        files={"file": ("chunk.wav", wav_bytes(duration_seconds=2.0), "audio/wav")},
    )
    assert chunk.status_code == 200
    chunk_body = chunk.json()
    assert chunk_body["sequence"] == 1
    assert chunk_body["rpm"] == 1800
    assert chunk_body["load_percent"] == 65
    assert chunk_body["temporal_summary"]["observed_chunks"] == 1
    assert chunk_body["decision"]["spectral_analysis"]["status"] == "descriptive_spectral_summary"
    assert chunk_body["decision"]["spectral_analysis"]["band_energy_ratio"]
    spectrogram = chunk_body["decision"]["spectrogram"]
    assert spectrogram["status"] == "descriptive_time_frequency_spectrogram"
    assert spectrogram["frequency_bin_count"] <= 48
    assert spectrogram["time_bin_count"] <= 64
    diagnostics = chunk_body["decision"]["acoustic_diagnostics"]
    assert diagnostics["status"] == "research_signal_descriptors_only"
    assert diagnostics["harmonic_analysis"]["shaft_frequency_hz"] == pytest.approx(30)
    assert diagnostics["envelope_spectrum"]["status"] == "descriptive_envelope_spectrum"
    assert diagnostics["spectral_kurtosis"]["status"] == "descriptive_spectral_kurtosis"
    assert diagnostics["fault_diagnosis"] is None
    assert chunk_body["decision"]["status"] == "research_screening_only"
    assert chunk_body["decision"]["fault_diagnosis"] is None

    detail = client.get(f"/api/v1/live-sessions/{session['id']}")
    assert detail.status_code == 200
    assert detail.json()["chunk_count"] == 1
    assert len(detail.json()["chunks"]) == 1

    stopped = client.post(f"/api/v1/live-sessions/{session['id']}/stop")
    assert stopped.status_code == 200
    assert stopped.json()["status"] == "stopped"
    after_stop = client.post(
        f"/api/v1/live-sessions/{session['id']}/chunks",
        files={"file": ("chunk.wav", wav_bytes(duration_seconds=2.0), "audio/wav")},
    )
    assert after_stop.status_code == 409


def test_live_chunk_rejects_unknown_session(tmp_path):
    client = TestClient(create_app(tmp_path))
    response = client.post("/api/v1/live-sessions/missing/chunks",
        files={"file": ("chunk.wav", wav_bytes(duration_seconds=2.0), "audio/wav")})
    assert response.status_code == 404


def test_signature_library_endpoint_exposes_research_only_guidance(tmp_path):
    client = TestClient(create_app(tmp_path))
    response = client.get("/api/v1/signature-library")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "research_hypotheses_not_validated_diagnostics"
    assert len(body["phenomena"]) >= 8
    assert body["validation_requirements"]["safety"].startswith("This reference is not a safety alarm")
    assert all("do_not_conclude" in item for item in body["candidate_hypotheses"])


def test_signature_library_can_be_filtered_by_compressor_family(tmp_path):
    client = TestClient(create_app(tmp_path))
    response = client.get("/api/v1/signature-library?family_id=reciprocating")
    assert response.status_code == 200
    body = response.json()
    assert body["family"]["family_id"] == "reciprocating"
    assert "low_frequency_pulsation" in [item["id"] for item in body["phenomena"]]
    assert len(body["phenomena"]) < 8


def test_signature_library_rejects_unknown_family(tmp_path):
    client = TestClient(create_app(tmp_path))
    response = client.get("/api/v1/signature-library?family_id=not-a-compressor")
    assert response.status_code == 404


def test_iitk_cnn_research_inference_requires_configured_model(tmp_path, monkeypatch):
    monkeypatch.delenv("COMPRESSOR_IITK_CNN_MODEL", raising=False)
    client = TestClient(create_app(tmp_path))
    response = client.post(
        "/api/v1/research/iitk-cnn/predict",
        files={"file": ("recording.wav", wav_bytes(3.2, 16000), "audio/wav")},
    )
    assert response.status_code == 503
    assert "COMPRESSOR_IITK_CNN_MODEL" in response.json()["detail"]


def test_iitk_cnn_research_inference_returns_screening_only_result(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    from compressor_ai.iitk_cnn_benchmark import CompactLogMelCNN

    model_path = tmp_path / "iitk_logmel_cnn.pt"
    classes = ["bearing", "flywheel", "healthy", "leaking_inlet_valve",
               "leaking_outlet_valve", "non_return_valve", "piston_ring", "rider_belt"]
    model = CompactLogMelCNN(class_count=len(classes))
    torch.save({
        "state_dict": model.state_dict(), "classes": classes,
        "sample_rate_hz": 16000, "sample_count": 50000,
        "architecture": "CompactLogMelCNN",
    }, model_path)
    monkeypatch.setenv("COMPRESSOR_IITK_CNN_MODEL", str(model_path))
    client = TestClient(create_app(tmp_path / "api"))
    response = client.post(
        "/api/v1/research/iitk-cnn/predict",
        files={"file": ("recording.wav", wav_bytes(3.2, 16000), "audio/wav")},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "research_screening_only"
    assert body["fault_diagnosis"] is None
    assert len(body["class_probabilities"]) == 8
    assert sum(item["probability"] for item in body["class_probabilities"]) == pytest.approx(1.0)

def test_iitk_cnn_model_loader_caches_checkpoint(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    from compressor_ai import api as api_module
    from compressor_ai.iitk_cnn_benchmark import CompactLogMelCNN

    model_path = tmp_path / "cached-iitk.pt"
    classes = ["bearing", "flywheel", "healthy", "leaking_inlet_valve",
               "leaking_outlet_valve", "non_return_valve", "piston_ring", "rider_belt"]
    model = CompactLogMelCNN(class_count=len(classes))
    torch.save({
        "state_dict": model.state_dict(), "classes": classes,
        "sample_rate_hz": 16000, "sample_count": 50000,
        "architecture": "CompactLogMelCNN",
    }, model_path)

    original_load = torch.load
    calls = 0

    def counted_load(*args, **kwargs):
        nonlocal calls
        calls += 1
        return original_load(*args, **kwargs)

    monkeypatch.setattr(torch, "load", counted_load)
    first_model, first_classes = api_module._load_iitk_cnn_model(model_path)
    second_model, second_classes = api_module._load_iitk_cnn_model(model_path)

    assert first_model is second_model
    assert first_classes == second_classes == classes
    assert calls == 1

