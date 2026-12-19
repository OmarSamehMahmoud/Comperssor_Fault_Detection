"""Local-first FastAPI service for offline compressor audio analysis."""

from __future__ import annotations

import io
import json
import os
import sqlite3
import threading
import uuid
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from fastapi import Body, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from compressor_ai.acoustic_diagnostics import analyze_acoustic_signatures
from compressor_ai.audio import frame_audio, validate_audio
from compressor_ai.features import extract_features
from compressor_ai.frequency_signatures import calculate_frequency_signatures
from compressor_ai.quality import assess_audio_quality
from compressor_ai.registry import get_model, list_models
from compressor_ai.spectral import detect_spectral_peaks, summarize_spectrogram, summarize_spectrum
from compressor_ai.temporal import summarize_temporal_samples
from compressor_ai.training import score_audio

MAX_UPLOAD_BYTES = 25 * 1024 * 1024
MAX_DURATION_SECONDS = 60.0
ALLOWED_SUFFIXES = {".wav", ".flac", ".ogg", ".aiff", ".aif"}


_IITK_CNN_CACHE_LOCK = threading.Lock()
_IITK_CNN_CACHE: dict[tuple[str, int, int], tuple[Any, list[str]]] = {}


def _load_iitk_cnn_model(model_path: Path) -> tuple[Any, list[str]]:
    """Load the optional research CNN once per artifact version.

    The cache key includes file modification time and size so replacing the
    checkpoint automatically invalidates the in-memory model.
    """
    import torch

    from compressor_ai.iitk_cnn_benchmark import CompactLogMelCNN

    stat = model_path.stat()
    cache_key = (str(model_path), stat.st_mtime_ns, stat.st_size)
    with _IITK_CNN_CACHE_LOCK:
        cached = _IITK_CNN_CACHE.get(cache_key)
        if cached is not None:
            return cached

        checkpoint = torch.load(model_path, map_location="cpu", weights_only=True)
        if not isinstance(checkpoint, dict):
            raise TypeError("Model checkpoint must be a dictionary")
        if checkpoint.get("architecture") != "CompactLogMelCNN":
            raise ValueError("Unsupported model architecture")
        if checkpoint.get("sample_rate_hz") != 16000 or checkpoint.get("sample_count") != 50000:
            raise ValueError("Model audio configuration is incompatible")
        classes = checkpoint.get("classes")
        if not isinstance(classes, list) or len(classes) != 8 or not all(
            isinstance(label, str) for label in classes
        ):
            raise ValueError("Model class metadata is invalid")
        state_dict = checkpoint.get("state_dict")
        if not isinstance(state_dict, dict):
            raise TypeError("Model state_dict is invalid")

        model = CompactLogMelCNN(class_count=len(classes))
        model.load_state_dict(state_dict, strict=True)
        model.eval()
        # Keep only the current artifact version to avoid stale model buildup.
        _IITK_CNN_CACHE.clear()
        _IITK_CNN_CACHE[cache_key] = (model, classes)
        return model, classes



class HealthResponse(BaseModel):
    status: str
    service: str
    version: str


class AssetCreate(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    compressor_family: str = Field(min_length=1, max_length=80)
    manufacturer: str | None = Field(default=None, max_length=120)
    model: str | None = Field(default=None, max_length=120)
    serial_number: str | None = Field(default=None, max_length=120)
    location: str | None = Field(default=None, max_length=200)
    operating_status: str = "active"
    application: str | None = Field(default=None, max_length=80)
    construction: str | None = Field(default=None, max_length=80)
    drive_type: str | None = Field(default=None, max_length=80)
    stage_count: int | None = Field(default=None, ge=1, le=10)
    rated_speed_rpm: float | None = Field(default=None, gt=0, le=200000)
    observed_speed_rpm: float | None = Field(default=None, gt=0, le=200000)
    microphone_type: str | None = Field(default=None, max_length=120)
    microphone_position: str | None = Field(default=None, max_length=160)
    microphone_distance_m: float | None = Field(default=None, gt=0, le=100)
    sample_rate_hz: int | None = Field(default=None, ge=8000, le=384000)


class EventCreate(BaseModel):
    asset_id: str | None = None
    analysis_id: str | None = None
    title: str = Field(min_length=1, max_length=160)
    description: str = Field(default="", max_length=2000)
    severity: str = "medium"


class FrequencyBearingGeometry(BaseModel):
    rolling_element_count: int = Field(ge=1, le=100)
    rolling_element_diameter_mm: float = Field(gt=0, le=500)
    pitch_diameter_mm: float = Field(gt=0, le=5000)
    contact_angle_deg: float = Field(default=0.0, ge=0, le=90)


class FrequencyGearGeometry(BaseModel):
    tooth_count: int = Field(ge=1, le=10000)
    shaft_rpm: float | None = Field(default=None, gt=0, le=200000)


class FrequencySignatureRequest(BaseModel):
    rpm: float = Field(gt=0, le=200000)
    bearing: FrequencyBearingGeometry | None = None
    passing_element_count: int | None = Field(default=None, ge=1, le=10000)
    gear_mesh: FrequencyGearGeometry | None = None


class EventUpdate(BaseModel):
    status: str


def _database(data_dir: Path) -> sqlite3.Connection:
    data_dir.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(data_dir / "compressor_ai.sqlite3")
    connection.row_factory = sqlite3.Row
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS analyses (
            id TEXT PRIMARY KEY,
            created_at TEXT NOT NULL,
            asset_id TEXT,
            compressor_family TEXT NOT NULL,
            original_filename TEXT NOT NULL,
            storage_filename TEXT NOT NULL,
            sample_rate INTEGER NOT NULL,
            channels INTEGER NOT NULL,
            duration_seconds REAL NOT NULL,
            feature_summary_json TEXT NOT NULL,
            quality_json TEXT NOT NULL
        )
        """
    )
    connection.execute("""CREATE TABLE IF NOT EXISTS assets (
        id TEXT PRIMARY KEY, name TEXT NOT NULL, compressor_family TEXT NOT NULL,
        manufacturer TEXT, model TEXT, serial_number TEXT, location TEXT,
        operating_status TEXT NOT NULL, created_at TEXT NOT NULL, updated_at TEXT NOT NULL
    )""")
    connection.execute("""CREATE TABLE IF NOT EXISTS events (
        id TEXT PRIMARY KEY, asset_id TEXT, analysis_id TEXT, title TEXT NOT NULL,
        description TEXT NOT NULL, severity TEXT NOT NULL, status TEXT NOT NULL,
        created_at TEXT NOT NULL, updated_at TEXT NOT NULL,
        event_key TEXT, source_screening_id TEXT,
        occurrence_count INTEGER NOT NULL DEFAULT 1, last_seen_at TEXT,
        FOREIGN KEY(asset_id) REFERENCES assets(id),
        FOREIGN KEY(analysis_id) REFERENCES analyses(id),
        FOREIGN KEY(source_screening_id) REFERENCES screenings(id)
    )""")
    event_columns = {
        "event_key": "TEXT", "source_screening_id": "TEXT",
        "occurrence_count": "INTEGER NOT NULL DEFAULT 1", "last_seen_at": "TEXT",
    }
    existing_event_columns = {
        row["name"] for row in connection.execute("PRAGMA table_info(events)").fetchall()
    }
    for column, sql_type in event_columns.items():
        if column not in existing_event_columns:
            connection.execute("ALTER TABLE events ADD COLUMN " + column + " " + sql_type)
    connection.execute(
        """CREATE UNIQUE INDEX IF NOT EXISTS idx_events_active_event_key
           ON events(event_key)
           WHERE event_key IS NOT NULL AND status != 'resolved'"""
    )
    connection.execute("""CREATE TABLE IF NOT EXISTS screenings (
        id TEXT PRIMARY KEY, created_at TEXT NOT NULL, asset_id TEXT,
        model_id TEXT NOT NULL, compressor_family TEXT NOT NULL,
        operating_condition TEXT NOT NULL, original_filename TEXT NOT NULL,
        quality_json TEXT NOT NULL, decision_json TEXT NOT NULL,
        FOREIGN KEY(asset_id) REFERENCES assets(id)
    )""")
    asset_columns = {
        "application": "TEXT", "construction": "TEXT", "drive_type": "TEXT",
        "stage_count": "INTEGER", "rated_speed_rpm": "REAL",
        "observed_speed_rpm": "REAL", "microphone_type": "TEXT",
        "microphone_position": "TEXT", "microphone_distance_m": "REAL",
        "sample_rate_hz": "INTEGER",
    }
    existing_columns = {
        row["name"] for row in connection.execute("PRAGMA table_info(assets)").fetchall()
    }
    for column, sql_type in asset_columns.items():
        if column not in existing_columns:
            connection.execute("ALTER TABLE assets ADD COLUMN " + column + " " + sql_type)
    connection.execute("""CREATE TABLE IF NOT EXISTS live_sessions (
        id TEXT PRIMARY KEY, asset_id TEXT NOT NULL, model_id TEXT NOT NULL,
        compressor_family TEXT NOT NULL, operating_condition TEXT NOT NULL,
        sample_rate INTEGER NOT NULL, status TEXT NOT NULL,
        started_at TEXT NOT NULL, stopped_at TEXT, chunk_count INTEGER NOT NULL DEFAULT 0,
        FOREIGN KEY(asset_id) REFERENCES assets(id)
    )""")
    connection.execute("""CREATE TABLE IF NOT EXISTS live_samples (
        id TEXT PRIMARY KEY, session_id TEXT NOT NULL, sequence INTEGER NOT NULL,
        created_at TEXT NOT NULL, duration_seconds REAL NOT NULL,
        quality_json TEXT NOT NULL, decision_json TEXT NOT NULL,
        rpm REAL, load_percent REAL,
        UNIQUE(session_id, sequence),
        FOREIGN KEY(session_id) REFERENCES live_sessions(id)
    )""")
    live_columns = {row["name"] for row in connection.execute("PRAGMA table_info(live_samples)").fetchall()}
    if "rpm" not in live_columns:
        connection.execute("ALTER TABLE live_samples ADD COLUMN rpm REAL")
    if "load_percent" not in live_columns:
        connection.execute("ALTER TABLE live_samples ADD COLUMN load_percent REAL")
    connection.commit()
    return connection


def _signature_library() -> dict[str, Any]:
    library_path = Path(__file__).resolve().parent / "data" / "compressor_signature_library.json"
    try:
        payload = json.loads(library_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Compressor signature library is unavailable: {exc}") from exc
    return payload


def _family_catalog() -> dict[str, Any]:
    catalog_path = Path(__file__).resolve().parent / "data" / "compressor_family_catalog.json"
    try:
        payload = json.loads(catalog_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Compressor family catalog is unavailable: {exc}") from exc
    return {item["id"]: item for item in payload.get("families", [])}


def create_app(data_dir: str | Path | None = None) -> FastAPI:
    """Create the API app; tests can inject an isolated data directory."""
    root = Path(
        data_dir or os.environ.get("COMPRESSOR_AI_DATA_DIR", "./var/compressor_ai")
    ).resolve()
    audio_dir = root / "recordings"
    audio_dir.mkdir(parents=True, exist_ok=True)
    app = FastAPI(
        title="Universal Compressor Acoustic Intelligence API",
        version="0.2.0",
        description=(
            "Local-first audio inspection and acoustic feature analysis. "
            "This endpoint does not claim a validated compressor fault diagnosis."
        ),
    )
    app.state.data_dir = root

    @app.get("/api/v1/signature-library")
    def get_signature_library(family_id: str | None = None) -> dict[str, Any]:
        """Return evidence-gated acoustic interpretation guidance, never a diagnosis."""
        library = _signature_library()
        if family_id is not None:
            family = next(
                (item for item in library["family_guidance"] if item["family_id"] == family_id),
                None,
            )
            if family is None:
                raise HTTPException(status_code=404, detail="Compressor family not found")
            return {
                "schema_version": library["schema_version"],
                "status": library["status"],
                "family": family,
                "phenomena": [
                    item for item in library["phenomena"]
                    if item["id"] in family["priority_phenomena"]
                ],
                "candidate_hypotheses": library["candidate_hypotheses"],
                "validation_requirements": library["validation_requirements"],
                "interpretation_rules": library["interpretation_rules"],
            }
        return library

    @app.post("/api/v1/frequency-signatures/calculate")
    def calculate_frequency_signature_endpoint(payload: FrequencySignatureRequest) -> dict[str, Any]:
        """Calculate theoretical component frequencies; this does not detect faults."""
        try:
            return calculate_frequency_signatures(
                rpm=payload.rpm,
                bearing=payload.bearing.model_dump() if payload.bearing else None,
                passing_element_count=payload.passing_element_count,
                gear_mesh=payload.gear_mesh.model_dump(exclude_none=True) if payload.gear_mesh else None,
            )
        except (ValueError, KeyError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc


    @app.post("/api/v1/audio/frequency-compare")
    async def compare_audio_frequency_signatures(
        file: UploadFile = File(...),  # noqa: B008
        rpm: float = Form(...),
        tolerance_hz: float = Form(...),
        bearing_geometry: str | None = Form(default=None),
        passing_element_count: int | None = Form(default=None),
        gear_geometry: str | None = Form(default=None)
    ) -> dict[str, Any]:
        """Compare theoretical references with measured audio peaks using explicit tolerance."""
        if not np.isfinite(rpm) or not 1 <= rpm <= 200000:
            raise HTTPException(status_code=422, detail="rpm must be between 1 and 200000")
        if not np.isfinite(tolerance_hz) or not 0.01 <= tolerance_hz <= 500:
            raise HTTPException(status_code=422, detail="tolerance_hz must be between 0.01 and 500 Hz")
        payload = await file.read(MAX_UPLOAD_BYTES + 1)
        if len(payload) > MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail="Audio upload exceeds 25 MiB")
        if not payload:
            raise HTTPException(status_code=400, detail="Audio upload is empty")
        try:
            samples, sample_rate = sf.read(io.BytesIO(payload), dtype="float64", always_2d=False)
            mono = validate_audio(samples, int(sample_rate))
            quality = assess_audio_quality(mono, int(sample_rate))
            if quality.status == "reject":
                raise HTTPException(status_code=422, detail={
                    "status": "insufficient_audio_quality", "quality": quality.to_dict(),
                    "message": "Recording rejected by the audio-quality gate.",
                })
            bearing = json.loads(bearing_geometry) if bearing_geometry else None
            gear = json.loads(gear_geometry) if gear_geometry else None
            if bearing is not None and not isinstance(bearing, dict):
                raise ValueError("bearing_geometry must be a JSON object")
            if gear is not None and not isinstance(gear, dict):
                raise ValueError("gear_geometry must be a JSON object")
            theoretical = calculate_frequency_signatures(
                rpm=rpm, bearing=bearing, passing_element_count=passing_element_count,
                gear_mesh=gear,
            )
            observed = detect_spectral_peaks(mono, int(sample_rate))
        except HTTPException:
            raise
        except (RuntimeError, ValueError, OSError, json.JSONDecodeError, KeyError, TypeError) as exc:
            raise HTTPException(status_code=422, detail=f"Unable to compare frequency signatures: {exc}") from exc
        peaks = observed["peaks"]
        available = list(peaks)
        comparisons = []
        for reference in theoretical["frequencies"]:
            target = reference["frequency_hz"]
            candidates = [
                (index, peak) for index, peak in enumerate(available)
                if abs(peak["frequency_hz"] - target) <= tolerance_hz
            ]
            match = min(candidates, key=lambda item: abs(item[1]["frequency_hz"] - target)) if candidates else None
            if match is not None:
                index, peak = match
                available.pop(index)
                delta = peak["frequency_hz"] - target
                match_status = "peak_within_user_tolerance"
            else:
                peak = None
                delta = None
                match_status = "no_peak_within_user_tolerance"
            comparisons.append({
                "signature_id": reference["id"],
                "theoretical_frequency_hz": target,
                "observed_peak_hz": peak["frequency_hz"] if peak else None,
                "delta_hz": delta,
                "relative_power": peak["relative_power"] if peak else None,
                "tolerance_hz": tolerance_hz,
                "status": match_status,
            })
        return {
            "status": "research_peak_comparison_only",
            "sample_rate_hz": int(sample_rate),
            "duration_seconds": float(mono.size / int(sample_rate)),
            "quality": quality.to_dict(),
            "frequency_resolution_hz": observed["frequency_resolution_hz"],
            "observed_peaks": peaks,
            "theoretical_references": theoretical["frequencies"],
            "comparisons": comparisons,
            "interpretation": {
                "fault_diagnosis": None,
                "confirmed_faults": [],
                "message": (
                    "A match means only that a ranked spectral local maximum falls within "
                    "the user-specified frequency tolerance. It does not identify or confirm "
                    "a damaged component. Consider resolution, speed variation, harmonics, "
                    "load, microphone response and independent evidence."
                ),
                "resolution_warning": (
                    "User tolerance is narrower than one FFT frequency bin; matches may be "
                    "limited by spectral resolution."
                    if tolerance_hz < observed["frequency_resolution_hz"] else None
                ),
            },
        }

    @app.get("/api/v1/compressor-families")
    def list_compressor_families() -> dict[str, Any]:
        catalog = _family_catalog()
        return {
            "items": [
                {**family, "coverage": {
                    "catalogued": True, "data_available": False,
                    "baseline_trained": False, "anomaly_evaluated": False,
                    "fault_classifier_trained": False,
                    "fault_classifier_evaluated": False, "field_validated": False,
                }}
                for family in catalog.values()
            ],
            "count": len(catalog),
            "note": "Catalog presence does not imply a trained or validated diagnostic model.",
        }

    @app.get("/api/v1/compressor-families/{family_id}")
    def get_compressor_family(family_id: str) -> dict[str, Any]:
        family = _family_catalog().get(family_id)
        if family is None:
            raise HTTPException(status_code=404, detail="Compressor family not found")
        return {
            **family,
            "coverage": {
                "catalogued": True, "data_available": False,
                "baseline_trained": False, "anomaly_evaluated": False,
                "fault_classifier_trained": False,
                "fault_classifier_evaluated": False, "field_validated": False,
            },
        }

    @app.get("/api/v1/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        return HealthResponse(
            status="ok",
            service="compressor-acoustic-intelligence",
            version=app.version,
        )

    @app.post("/api/v1/research/iitk-cnn/predict")
    async def predict_iitk_cnn(file: UploadFile = File(...)) -> dict[str, Any]:  # noqa: B008
        """Run the optional IITK single-machine CNN; never issue a fault diagnosis."""
        model_value = os.environ.get("COMPRESSOR_IITK_CNN_MODEL", "").strip()
        if not model_value:
            raise HTTPException(
                status_code=503,
                detail="IITK CNN is not configured. Set COMPRESSOR_IITK_CNN_MODEL to the trained .pt artifact.",
            )
        model_path = Path(model_value).expanduser().resolve()
        if not model_path.is_file():
            raise HTTPException(status_code=503, detail="Configured IITK CNN artifact does not exist.")
        suffix = Path(file.filename or "").suffix.lower()
        if suffix != ".wav":
            raise HTTPException(status_code=415, detail="IITK CNN research inference currently accepts WAV files only.")
        payload = await file.read(MAX_UPLOAD_BYTES + 1)
        if len(payload) > MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail="Audio upload exceeds 25 MiB")
        if not payload:
            raise HTTPException(status_code=400, detail="Uploaded audio is empty")
        try:
            samples, sample_rate = sf.read(io.BytesIO(payload), dtype="float32", always_2d=False)
            mono = validate_audio(samples, int(sample_rate))
        except (RuntimeError, ValueError, OSError) as exc:
            raise HTTPException(status_code=400, detail=f"Invalid WAV recording: {exc}") from exc
        if int(sample_rate) != 16000:
            raise HTTPException(
                status_code=422,
                detail=f"IITK CNN expects 16000 Hz audio; received {int(sample_rate)} Hz. Resample the recording first.",
            )
        required_samples = 50000
        if mono.size < required_samples:
            raise HTTPException(
                status_code=422,
                detail="IITK CNN needs at least 3.125 seconds of audio at 16 kHz.",
            )
        if not np.all(np.isfinite(mono)):
            raise HTTPException(status_code=400, detail="Audio contains non-finite samples.")
        try:
            import torch

            from compressor_ai.iitk_cnn_benchmark import extract_logmel_image

            model, classes = _load_iitk_cnn_model(model_path)
            feature_image = extract_logmel_image(mono[:required_samples], 16000)
            tensor = torch.from_numpy(feature_image[None, None, :, :])
            with torch.inference_mode():
                probabilities = torch.softmax(model(tensor), dim=1)[0].cpu().numpy()
        except ImportError as exc:
            raise HTTPException(status_code=503, detail="Install the research-cnn extra to enable IITK CNN inference.") from exc
        except (OSError, RuntimeError, ValueError, KeyError, TypeError) as exc:
            raise HTTPException(status_code=422, detail=f"Unable to load or run the IITK CNN: {exc}") from exc
        ranking = sorted(
            ({"class_name": classes[index], "probability": float(probabilities[index])}
             for index in range(len(classes))),
            key=lambda item: item["probability"],
            reverse=True,
        )
        return {
            "status": "research_screening_only",
            "model": "IITK Compact Log-Mel CNN",
            "source_dataset": "IITK single-stage reciprocating air compressor",
            "recording": {
                "filename": Path(file.filename or "recording.wav").name,
                "sample_rate_hz": int(sample_rate),
                "channels_received": 1 if np.asarray(samples).ndim == 1 else int(np.asarray(samples).shape[1]),
                "window_seconds": required_samples / 16000,
            },
            "top_prediction": ranking[0],
            "class_probabilities": ranking,
            "fault_diagnosis": None,
            "message": (
                "Exploratory classification among the eight seeded IITK recording states. "
                "This single-machine research result is not a validated fault diagnosis."
            ),
        }

    @app.post("/api/v1/audio/analyze")
    async def analyze_audio(
        file: UploadFile = File(...),  # noqa: B008
        compressor_family: str = Form(...),
        asset_id: str | None = Form(default=None),
    ) -> dict[str, Any]:
        family = compressor_family.strip().lower()
        if family not in _family_catalog():
            raise HTTPException(
                status_code=422,
                detail={"message": "Unknown compressor_family", "supported_families": sorted(_family_catalog())},
            )
        suffix = Path(file.filename or "").suffix.lower()
        if suffix not in ALLOWED_SUFFIXES:
            raise HTTPException(
                status_code=415,
                detail=f"Unsupported audio extension: {suffix or '(missing)'}",
            )

        payload = await file.read(MAX_UPLOAD_BYTES + 1)
        if len(payload) > MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail="Audio upload exceeds 25 MiB")
        if not payload:
            raise HTTPException(status_code=400, detail="Uploaded audio is empty")

        try:
            samples, sample_rate = sf.read(
                io.BytesIO(payload), dtype="float64", always_2d=False
            )
            channels = 1 if samples.ndim == 1 else int(samples.shape[1])
            mono = validate_audio(samples, int(sample_rate))
        except (RuntimeError, ValueError, OSError) as exc:
            raise HTTPException(status_code=400, detail=f"Invalid audio file: {exc}") from exc

        duration = mono.size / int(sample_rate)
        if duration > MAX_DURATION_SECONDS:
            raise HTTPException(
                status_code=413,
                detail=f"Audio duration exceeds {MAX_DURATION_SECONDS:.0f} seconds",
            )

        frame_length = min(int(sample_rate), int(mono.size))
        frames = frame_audio(mono, frame_length, max(1, frame_length // 2))
        feature_matrix, feature_names = extract_features(frames, int(sample_rate))
        feature_summary = {
            name: {
                "mean": float(np.mean(feature_matrix[:, index])),
                "max": float(np.max(feature_matrix[:, index])),
            }
            for index, name in enumerate(feature_names)
        }
        quality = {
            "peak_amplitude": float(np.max(np.abs(mono))),
            "rms": float(np.sqrt(np.mean(np.square(mono)))),
            "clipped_sample_fraction": float(np.mean(np.abs(mono) >= 0.999)),
            "near_silence_fraction": float(np.mean(np.abs(mono) < 1e-4)),
            "frame_count": int(frames.shape[0]),
        }

        if asset_id:
            with closing(_database(root)) as connection:
                asset_row = connection.execute(
                    "SELECT compressor_family FROM assets WHERE id = ?", (asset_id,)
                ).fetchone()
            if asset_row is None:
                raise HTTPException(status_code=404, detail="Asset not found")
            if asset_row["compressor_family"] != family:
                raise HTTPException(status_code=422, detail="compressor_family must match the selected asset")

        analysis_id = str(uuid.uuid4())
        storage_filename = analysis_id + suffix
        stored_path = audio_dir / storage_filename
        stored_path.write_bytes(payload)
        created_at = datetime.now(UTC).isoformat()
        with closing(_database(root)) as connection:
            connection.execute(
                """
                INSERT INTO analyses (
                    id, created_at, asset_id, compressor_family, original_filename,
                    storage_filename, sample_rate, channels, duration_seconds,
                    feature_summary_json, quality_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    analysis_id,
                    created_at,
                    asset_id,
                    family,
                    Path(file.filename or "recording").name,
                    storage_filename,
                    int(sample_rate),
                    channels,
                    float(duration),
                    json.dumps(feature_summary),
                    json.dumps(quality),
                ),
            )
            connection.commit()

        return {
            "analysis_id": analysis_id,
            "created_at": created_at,
            "asset_id": asset_id,
            "compressor_family": family,
            "recording": {
                "filename": Path(file.filename or "recording").name,
                "sample_rate": int(sample_rate),
                "channels": channels,
                "duration_seconds": float(duration),
            },
            "quality": quality,
            "features": feature_summary,
            "decision": {
                "status": "analysis_only",
                "anomaly_detected": None,
                "fault_diagnosis": None,
                "message": (
                    "Acoustic features calculated. No validated family-specific "
                    "anomaly or fault model is configured."
                ),
            },
        }

    @app.post("/api/v1/live-sessions", status_code=201)
    def start_live_session(payload: dict[str, Any] = Body(...),  # noqa: B008
    ) -> dict[str, Any]:
        required = {"asset_id", "model_id", "operating_condition", "sample_rate"}
        if set(payload) != required:
            raise HTTPException(status_code=422, detail="Provide asset_id, model_id, operating_condition, and sample_rate only")
        sample_rate = payload["sample_rate"]
        if not isinstance(sample_rate, int) or not 8000 <= sample_rate <= 96000:
            raise HTTPException(status_code=422, detail="sample_rate must be an integer from 8000 to 96000")
        condition = str(payload["operating_condition"]).strip().lower()
        if not condition:
            raise HTTPException(status_code=422, detail="operating_condition cannot be empty")
        with closing(_database(root)) as connection:
            asset = connection.execute("SELECT * FROM assets WHERE id = ?", (payload["asset_id"],)).fetchone()
            if asset is None:
                raise HTTPException(status_code=404, detail="Asset not found")
            active = connection.execute(
                "SELECT id FROM live_sessions WHERE asset_id = ? AND status = 'running'",
                (payload["asset_id"],),
            ).fetchone()
            if active:
                raise HTTPException(status_code=409, detail="This asset already has an active live session")
        try:
            model = get_model(root / "model_registry.sqlite3", str(payload["model_id"]))
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="Registered model not found") from exc
        if model["compressor_family"] != asset["compressor_family"]:
            raise HTTPException(status_code=422, detail="Model family does not match the asset")
        if model["operating_condition"] != condition:
            raise HTTPException(status_code=422, detail="Model operating condition mismatch")
        if model["status"] not in {"research_unvalidated", "eligible_for_review"}:
            raise HTTPException(status_code=409, detail="Model is not eligible for research screening")
        if not Path(model["artifact_path"]).is_file():
            raise HTTPException(status_code=409, detail="Registered model artifact is unavailable")
        session = {
            "id": str(uuid.uuid4()), "asset_id": asset["id"], "model_id": model["id"],
            "compressor_family": asset["compressor_family"], "operating_condition": condition,
            "sample_rate": sample_rate, "status": "running",
            "started_at": datetime.now(UTC).isoformat(), "stopped_at": None, "chunk_count": 0,
        }
        with closing(_database(root)) as connection:
            connection.execute(
                """INSERT INTO live_sessions (id, asset_id, model_id, compressor_family,
                   operating_condition, sample_rate, status, started_at, stopped_at, chunk_count)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, NULL, 0)""",
                (session["id"], session["asset_id"], session["model_id"],
                 session["compressor_family"], session["operating_condition"],
                 sample_rate, "running", session["started_at"]),
            )
            connection.commit()
        return session

    @app.post("/api/v1/live-sessions/{session_id}/chunks")
    async def ingest_live_chunk(
        session_id: str, file: UploadFile = File(...),  # noqa: B008
        rpm: float | None = Form(default=None),
        load_percent: float | None = Form(default=None),
    ) -> dict[str, Any]:
        if rpm is not None and (not np.isfinite(rpm) or not 1 <= rpm <= 200000):
            raise HTTPException(status_code=422, detail="rpm must be between 1 and 200000")
        if load_percent is not None and (not np.isfinite(load_percent) or not 0 <= load_percent <= 100):
            raise HTTPException(status_code=422, detail="load_percent must be between 0 and 100")
        suffix = Path(file.filename or "").suffix.lower()
        if suffix not in {".wav"}:
            raise HTTPException(status_code=415, detail="Live chunks must be WAV/PCM recordings")
        payload = await file.read(5 * 1024 * 1024 + 1)
        if len(payload) > 5 * 1024 * 1024:
            raise HTTPException(status_code=413, detail="Live chunk exceeds 5 MiB")
        if not payload:
            raise HTTPException(status_code=400, detail="Live chunk is empty")
        with closing(_database(root)) as connection:
            session = connection.execute("SELECT * FROM live_sessions WHERE id = ?", (session_id,)).fetchone()
        if session is None:
            raise HTTPException(status_code=404, detail="Live session not found")
        if session["status"] != "running":
            raise HTTPException(status_code=409, detail="Live session is not running")
        try:
            samples, sample_rate = sf.read(io.BytesIO(payload), dtype="float64", always_2d=False)
            mono = validate_audio(samples, int(sample_rate))
            quality = assess_audio_quality(mono, int(sample_rate))
        except (RuntimeError, ValueError, OSError) as exc:
            raise HTTPException(status_code=400, detail=f"Invalid live audio chunk: {exc}") from exc
        duration = mono.size / int(sample_rate)
        if int(sample_rate) != session["sample_rate"]:
            raise HTTPException(status_code=422, detail="Chunk sample rate must match the live session")
        if not 1.0 <= duration <= 10.0:
            raise HTTPException(status_code=422, detail="Each live chunk must be between 1 and 10 seconds")
        if quality.status == "reject":
            raise HTTPException(status_code=422, detail={
                "status": "insufficient_audio_quality",
                "quality": quality.to_dict(),
                "message": "Chunk rejected by the audio-quality gate; no model score was produced.",
            })
        try:
            spectral_analysis = summarize_spectrum(mono, int(sample_rate))
            spectrogram = summarize_spectrogram(mono, int(sample_rate))
            acoustic_diagnostics = analyze_acoustic_signatures(mono, int(sample_rate), rpm)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=f"Unable to summarize live spectrum: {exc}") from exc
        try:
            model = get_model(root / "model_registry.sqlite3", session["model_id"])
            temporary_path = audio_dir / (".live-" + str(uuid.uuid4()) + ".wav")
            sf.write(temporary_path, mono, int(sample_rate), format="WAV")
            with closing(_database(root)) as connection:
                asset_context_row = connection.execute(
                    "SELECT * FROM assets WHERE id = ?", (session["asset_id"],)
                ).fetchone()
            signature_context = dict(asset_context_row) if asset_context_row else {}
            signature_context.update({
                "sample_rate_hz": int(sample_rate), "rpm": rpm, "load_percent": load_percent,
            })
            try:
                result = score_audio(
                    temporary_path, Path(model["artifact_path"]), context=signature_context
                )
            finally:
                temporary_path.unlink(missing_ok=True)
        except (ValueError, OSError, KeyError) as exc:
            raise HTTPException(status_code=422, detail=f"Unable to score live chunk: {exc}") from exc
        now = datetime.now(UTC).isoformat()
        chunk_id = str(uuid.uuid4())
        decision = {
            **result, "status": "research_screening_only", "fault_diagnosis": None,
            "spectral_analysis": spectral_analysis,
            "spectrogram": spectrogram,
            "acoustic_diagnostics": acoustic_diagnostics,
            "message": "Live acoustic deviation screening only; spectral descriptors are not fault signatures and this is not a validated diagnosis or production alarm.",
        }
        with closing(_database(root)) as connection:
            connection.execute("BEGIN IMMEDIATE")
            current = connection.execute("SELECT status, chunk_count FROM live_sessions WHERE id = ?", (session_id,)).fetchone()
            if current is None or current["status"] != "running":
                connection.rollback()
                raise HTTPException(status_code=409, detail="Live session stopped before chunk was stored")
            sequence = int(current["chunk_count"]) + 1
            connection.execute(
                """INSERT INTO live_samples (id, session_id, sequence, created_at,
                   duration_seconds, quality_json, decision_json, rpm, load_percent)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (chunk_id, session_id, sequence, now, duration,
                 json.dumps(quality.to_dict()), json.dumps(decision), rpm, load_percent),
            )
            connection.execute(
                "UPDATE live_sessions SET chunk_count = ? WHERE id = ?", (sequence, session_id)
            )
            connection.commit()
            stored = connection.execute(
                """SELECT sequence, rpm, load_percent, decision_json FROM live_samples
                   WHERE session_id = ? ORDER BY sequence""", (session_id,)
            ).fetchall()
        temporal_summary = summarize_temporal_samples([
            {"sequence": item["sequence"], "rpm": item["rpm"],
             "load_percent": item["load_percent"],
             "decision": json.loads(item["decision_json"])}
            for item in stored
        ])
        return {
            "chunk_id": chunk_id, "session_id": session_id, "sequence": sequence,
            "created_at": now, "duration_seconds": duration,
            "rpm": rpm, "load_percent": load_percent,
            "quality": quality.to_dict(), "decision": decision,
            "temporal_summary": temporal_summary,
        }

    @app.post("/api/v1/live-sessions/{session_id}/stop")
    def stop_live_session(session_id: str) -> dict[str, Any]:
        now = datetime.now(UTC).isoformat()
        with closing(_database(root)) as connection:
            cursor = connection.execute(
                "UPDATE live_sessions SET status = 'stopped', stopped_at = ? WHERE id = ? AND status = 'running'",
                (now, session_id),
            )
            row = connection.execute("SELECT * FROM live_sessions WHERE id = ?", (session_id,)).fetchone()
            connection.commit()
        if row is None:
            raise HTTPException(status_code=404, detail="Live session not found")
        if cursor.rowcount == 0 and row["status"] != "stopped":
            raise HTTPException(status_code=409, detail="Live session could not be stopped")
        return dict(row)

    @app.get("/api/v1/live-sessions/{session_id}")
    def get_live_session(session_id: str) -> dict[str, Any]:
        with closing(_database(root)) as connection:
            row = connection.execute("SELECT * FROM live_sessions WHERE id = ?", (session_id,)).fetchone()
            if row is None:
                raise HTTPException(status_code=404, detail="Live session not found")
            chunks = connection.execute(
                """SELECT id, sequence, created_at, duration_seconds, quality_json, decision_json,
                          rpm, load_percent
                   FROM live_samples WHERE session_id = ? ORDER BY sequence""", (session_id,)
            ).fetchall()
        result = dict(row)
        result["chunks"] = [
            {**dict(item), "quality": json.loads(item["quality_json"]),
             "decision": json.loads(item["decision_json"])}
            for item in chunks
        ]
        result["temporal_summary"] = summarize_temporal_samples([
            {"sequence": item["sequence"], "rpm": item["rpm"],
             "load_percent": item["load_percent"], "decision": item["decision"]}
            for item in result["chunks"]
        ])
        return result

    @app.get("/api/v1/models")
    def list_registered_models() -> dict[str, Any]:
        """List safe model metadata without exposing local artifact paths or hashes."""
        models = list_models(root / "model_registry.sqlite3")
        items = [
            {
                "id": model["id"],
                "compressor_family": model["compressor_family"],
                "operating_condition": model["operating_condition"],
                "status": model["status"],
                "evaluation_status": model["evaluation_status"],
                "metrics": model["metrics"],
                "created_at": model["created_at"],
                "updated_at": model["updated_at"],
            }
            for model in models
        ]
        return {"items": items, "count": len(items)}

    @app.post("/api/v1/audio/score")
    async def score_audio_against_baseline(
        file: UploadFile = File(...),  # noqa: B008
        model_id: str = Form(...),
        compressor_family: str = Form(...),
        operating_condition: str = Form(...),
        asset_id: str | None = Form(default=None),
    ) -> dict[str, Any]:
        """Score a recording against an explicitly registered research baseline."""
        family = compressor_family.strip().lower()
        condition = operating_condition.strip().lower()
        if family not in _family_catalog():
            raise HTTPException(status_code=422, detail="Unknown compressor_family")
        suffix = Path(file.filename or "").suffix.lower()
        if suffix not in ALLOWED_SUFFIXES:
            raise HTTPException(status_code=415, detail="Unsupported audio extension")
        payload = await file.read(MAX_UPLOAD_BYTES + 1)
        if len(payload) > MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail="Audio upload exceeds 25 MiB")
        if not payload:
            raise HTTPException(status_code=400, detail="Uploaded audio is empty")
        try:
            samples, sample_rate = sf.read(
                io.BytesIO(payload), dtype="float64", always_2d=False
            )
            mono = validate_audio(samples, int(sample_rate))
            quality = assess_audio_quality(mono, int(sample_rate))
        except (RuntimeError, ValueError, OSError) as exc:
            raise HTTPException(status_code=400, detail=f"Invalid audio file: {exc}") from exc
        if mono.size / int(sample_rate) > MAX_DURATION_SECONDS:
            raise HTTPException(status_code=413, detail="Audio duration exceeds 60 seconds")
        if quality.status == "reject":
            return {
                "status": "insufficient_audio_quality",
                "quality": quality.to_dict(),
                "anomaly_candidate": None,
                "fault_diagnosis": None,
                "message": "Recording failed the audio-quality gate; no model score was produced.",
            }

        try:
            model = get_model(root / "model_registry.sqlite3", model_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="Registered model not found") from exc
        if model["compressor_family"] != family:
            raise HTTPException(status_code=422, detail="Model compressor family mismatch")
        if asset_id:
            with closing(_database(root)) as connection:
                asset_row = connection.execute(
                    "SELECT compressor_family FROM assets WHERE id = ?", (asset_id,)
                ).fetchone()
            if asset_row is None:
                raise HTTPException(status_code=404, detail="Asset not found")
            if asset_row["compressor_family"] != family:
                raise HTTPException(status_code=422, detail="compressor_family must match the selected asset")
        if model["operating_condition"] != condition:
            raise HTTPException(status_code=422, detail="Model operating condition mismatch")
        if model["status"] not in {"research_unvalidated", "eligible_for_review"}:
            raise HTTPException(status_code=409, detail="Model is not eligible for research screening")
        artifact_path = Path(model["artifact_path"])
        if not artifact_path.is_file():
            raise HTTPException(status_code=409, detail="Registered model artifact is unavailable")

        temporary_path = audio_dir / (".score-" + str(uuid.uuid4()) + suffix)
        try:
            temporary_path.write_bytes(payload)
            result = score_audio(temporary_path, artifact_path)
        except (ValueError, OSError, KeyError) as exc:
            raise HTTPException(status_code=422, detail=f"Unable to score recording: {exc}") from exc
        finally:
            temporary_path.unlink(missing_ok=True)

        decision = {
            **result,
            "status": "research_screening_only",
            "fault_diagnosis": None,
            "message": (
                "Acoustic deviation candidate only. This result is not a validated "
                "fault diagnosis or production alarm."
            ),
        }
        screening_id = str(uuid.uuid4())
        created_at = datetime.now(UTC).isoformat()
        quality_payload = quality.to_dict()
        with closing(_database(root)) as connection:
            connection.execute(
                """INSERT INTO screenings (
                    id, created_at, asset_id, model_id, compressor_family,
                    operating_condition, original_filename, quality_json, decision_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    screening_id, created_at, asset_id, model_id, family, condition,
                    Path(file.filename or "recording").name,
                    json.dumps(quality_payload), json.dumps(decision),
                ),
            )
            connection.commit()

        generated_event = None
        frame_summary = decision.get("frame_summary", {})
        if asset_id and decision.get("persistence_candidate") is True:
            event_key = f"persistent_acoustic_deviation:{asset_id}:{model_id}:{condition}"
            with closing(_database(root)) as connection:
                connection.execute("BEGIN IMMEDIATE")
                existing = connection.execute(
                    """SELECT * FROM events
                       WHERE event_key = ? AND status != 'resolved'
                       ORDER BY created_at DESC LIMIT 1""",
                    (event_key,),
                ).fetchone()
                if existing is not None:
                    connection.execute(
                        """UPDATE events SET occurrence_count = occurrence_count + 1,
                           last_seen_at = ?, source_screening_id = ?, updated_at = ?
                           WHERE id = ?""",
                        (created_at, screening_id, created_at, existing["id"]),
                    )
                    generated_event = dict(connection.execute(
                        "SELECT * FROM events WHERE id = ?", (existing["id"],)
                    ).fetchone())
                    generated_event["deduplicated"] = True
                else:
                    event_id = str(uuid.uuid4())
                    description = (
                        "Persistent acoustic deviation candidate detected by a research "
                        f"baseline. Flagged-frame ratio: {frame_summary.get('flagged_frame_ratio', 0):.3f}; "
                        f"longest consecutive flagged frames: "
                        f"{frame_summary.get('longest_consecutive_flagged_frames', 0)}. "
                        "Operator review is required. This is not a confirmed fault diagnosis."
                    )
                    connection.execute(
                        """INSERT INTO events (
                            id, asset_id, analysis_id, title, description, severity, status,
                            created_at, updated_at, event_key, source_screening_id,
                            occurrence_count, last_seen_at
                        ) VALUES (?, ?, NULL, ?, ?, 'medium', 'open', ?, ?, ?, ?, 1, ?)""",
                        (
                            event_id, asset_id, "Persistent acoustic deviation — review required",
                            description, created_at, created_at, event_key, screening_id, created_at,
                        ),
                    )
                    generated_event = dict(connection.execute(
                        "SELECT * FROM events WHERE id = ?", (event_id,)
                    ).fetchone())
                    generated_event["deduplicated"] = False
                connection.commit()

        return {
            "screening_id": screening_id,
            "created_at": created_at,
            "asset_id": asset_id,
            "model_id": model_id,
            "model_status": model["status"],
            "quality": quality_payload,
            "decision": decision,
            "generated_event": generated_event,
        }

    @app.get("/api/v1/screenings")
    def list_screenings(limit: int = 50) -> dict[str, Any]:
        if not 1 <= limit <= 200:
            raise HTTPException(status_code=422, detail="limit must be between 1 and 200")
        with closing(_database(root)) as connection:
            rows = connection.execute(
                """SELECT id, created_at, asset_id, model_id, compressor_family,
                          operating_condition, original_filename
                   FROM screenings ORDER BY created_at DESC LIMIT ?""",
                (limit,),
            ).fetchall()
        return {"items": [dict(row) for row in rows], "count": len(rows)}

    @app.get("/api/v1/screenings/{screening_id}")
    def get_screening(screening_id: str) -> dict[str, Any]:
        with closing(_database(root)) as connection:
            row = connection.execute(
                "SELECT * FROM screenings WHERE id = ?", (screening_id,)
            ).fetchone()
        if row is None:
            raise HTTPException(status_code=404, detail="Screening not found")
        result = dict(row)
        result["quality"] = json.loads(result.pop("quality_json"))
        result["decision"] = json.loads(result.pop("decision_json"))
        return result

    @app.get("/api/v1/assets/{asset_id}/screenings")
    def list_asset_screenings(asset_id: str, limit: int = 100) -> dict[str, Any]:
        if not 1 <= limit <= 200:
            raise HTTPException(status_code=422, detail="limit must be between 1 and 200")
        with closing(_database(root)) as connection:
            asset = connection.execute(
                "SELECT id FROM assets WHERE id = ?", (asset_id,)
            ).fetchone()
            if asset is None:
                raise HTTPException(status_code=404, detail="Asset not found")
            rows = connection.execute(
                """SELECT id, created_at, asset_id, model_id, compressor_family,
                          operating_condition, original_filename
                   FROM screenings WHERE asset_id = ? ORDER BY created_at DESC LIMIT ?""",
                (asset_id, limit),
            ).fetchall()
        return {"items": [dict(row) for row in rows], "count": len(rows)}

    @app.get("/api/v1/analyses")
    def list_analyses(limit: int = 50) -> dict[str, Any]:
        if not 1 <= limit <= 200:
            raise HTTPException(status_code=422, detail="limit must be between 1 and 200")
        with closing(_database(root)) as connection:
            rows = connection.execute(
                """
                SELECT id, created_at, asset_id, compressor_family, original_filename,
                       sample_rate, channels, duration_seconds
                FROM analyses ORDER BY created_at DESC LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return {"items": [dict(row) for row in rows], "count": len(rows)}

    @app.get("/api/v1/assets/{asset_id}/analyses")
    def list_asset_analyses(asset_id: str, limit: int = 100) -> dict[str, Any]:
        if not 1 <= limit <= 200:
            raise HTTPException(status_code=422, detail="limit must be between 1 and 200")
        with closing(_database(root)) as connection:
            asset = connection.execute("SELECT id FROM assets WHERE id = ?", (asset_id,)).fetchone()
            if asset is None:
                raise HTTPException(status_code=404, detail="Asset not found")
            rows = connection.execute(
                "SELECT id, created_at, asset_id, compressor_family, original_filename, sample_rate, channels, duration_seconds FROM analyses WHERE asset_id = ? ORDER BY created_at DESC LIMIT ?",
                (asset_id, limit),
            ).fetchall()
        return {"items": [dict(row) for row in rows], "count": len(rows)}

    @app.get("/api/v1/analyses/{analysis_id}")
    def get_analysis(analysis_id: str) -> dict[str, Any]:
        with closing(_database(root)) as connection:
            row = connection.execute(
                "SELECT * FROM analyses WHERE id = ?", (analysis_id,)
            ).fetchone()
        if row is None:
            raise HTTPException(status_code=404, detail="Analysis not found")
        result = dict(row)
        result["features"] = json.loads(result.pop("feature_summary_json"))
        result["quality"] = json.loads(result.pop("quality_json"))
        return result

    @app.get("/api/v1/analyses/{analysis_id}/recording")
    def get_analysis_recording(analysis_id: str) -> FileResponse:
        with closing(_database(root)) as connection:
            row = connection.execute("SELECT original_filename, storage_filename FROM analyses WHERE id = ?", (analysis_id,)).fetchone()
        if row is None:
            raise HTTPException(status_code=404, detail="Analysis not found")
        recording_path = audio_dir / row["storage_filename"]
        if not recording_path.is_file():
            raise HTTPException(status_code=404, detail="Stored recording not found")
        return FileResponse(recording_path, media_type="application/octet-stream", filename=row["original_filename"])

    @app.post("/api/v1/assets", status_code=201)
    def create_asset(payload: AssetCreate) -> dict[str, Any]:
        family = payload.compressor_family.strip().lower()
        name = payload.name.strip()
        status = payload.operating_status.strip().lower()
        if not name or not family:
            raise HTTPException(status_code=422, detail="name and compressor_family are required")
        if family not in _family_catalog():
            raise HTTPException(status_code=422, detail={"message": "Unknown compressor_family", "supported_families": sorted(_family_catalog())})
        if status not in {"active", "inactive", "maintenance"}:
            raise HTTPException(status_code=422, detail="Invalid operating_status")
        now = datetime.now(UTC).isoformat()
        asset = {
            "id": str(uuid.uuid4()), "name": name, "compressor_family": family,
            "manufacturer": payload.manufacturer, "model": payload.model,
            "serial_number": payload.serial_number, "location": payload.location,
            "operating_status": status, "application": payload.application,
            "construction": payload.construction, "drive_type": payload.drive_type,
            "stage_count": payload.stage_count, "rated_speed_rpm": payload.rated_speed_rpm,
            "observed_speed_rpm": payload.observed_speed_rpm,
            "microphone_type": payload.microphone_type,
            "microphone_position": payload.microphone_position,
            "microphone_distance_m": payload.microphone_distance_m,
            "sample_rate_hz": payload.sample_rate_hz,
            "created_at": now, "updated_at": now,
        }
        columns = ", ".join(asset)
        placeholders = ", ".join("?" for _ in asset)
        with closing(_database(root)) as connection:
            connection.execute(
                "INSERT INTO assets (" + columns + ") VALUES (" + placeholders + ")",
                tuple(asset.values()),
            )
            connection.commit()
        return asset

    @app.get("/api/v1/assets")
    def list_assets() -> dict[str, Any]:
        with closing(_database(root)) as connection:
            rows = connection.execute("SELECT * FROM assets ORDER BY created_at DESC").fetchall()
        return {"items": [dict(row) for row in rows], "count": len(rows)}

    @app.get("/api/v1/assets/{asset_id}")
    def get_asset(asset_id: str) -> dict[str, Any]:
        with closing(_database(root)) as connection:
            row = connection.execute("SELECT * FROM assets WHERE id = ?", (asset_id,)).fetchone()
        if row is None:
            raise HTTPException(status_code=404, detail="Asset not found")
        return dict(row)

    @app.patch("/api/v1/assets/{asset_id}")
    def update_asset(asset_id: str, payload: dict[str, Any] = Body(...),  # noqa: B008
    ) -> dict[str, Any]:
        allowed = {
            "name", "compressor_family", "manufacturer", "model", "serial_number",
            "location", "operating_status", "application", "construction", "drive_type",
            "stage_count", "rated_speed_rpm", "observed_speed_rpm", "microphone_type",
            "microphone_position", "microphone_distance_m", "sample_rate_hz",
        }
        if not payload or set(payload) - allowed:
            raise HTTPException(status_code=422, detail="Provide supported asset fields only")
        updates = dict(payload)
        for field in ("name", "compressor_family"):
            if field in updates:
                updates[field] = str(updates[field]).strip().lower() if field == "compressor_family" else str(updates[field]).strip()
                if not updates[field]:
                    raise HTTPException(status_code=422, detail=f"{field} cannot be empty")
        if "operating_status" in updates and updates["operating_status"] not in {"active", "inactive", "maintenance"}:
            raise HTTPException(status_code=422, detail="Invalid operating_status")
        if "compressor_family" in updates and updates["compressor_family"] not in _family_catalog():
            raise HTTPException(status_code=422, detail="Unknown compressor_family")
        updates["updated_at"] = datetime.now(UTC).isoformat()
        assignments = ", ".join(f"{key} = ?" for key in updates)
        with closing(_database(root)) as connection:
            cursor = connection.execute(f"UPDATE assets SET {assignments} WHERE id = ?", (*updates.values(), asset_id))
            connection.commit()
            row = connection.execute("SELECT * FROM assets WHERE id = ?", (asset_id,)).fetchone()
        if cursor.rowcount == 0:
            raise HTTPException(status_code=404, detail="Asset not found")
        return dict(row)

    @app.post("/api/v1/events", status_code=201)
    def create_event(payload: EventCreate) -> dict[str, Any]:
        severity = payload.severity.strip().lower()
        if severity not in {"low", "medium", "high", "critical"}:
            raise HTTPException(status_code=422, detail="Invalid severity")
        now = datetime.now(UTC).isoformat()
        event = {
            "id": str(uuid.uuid4()), "asset_id": payload.asset_id,
            "analysis_id": payload.analysis_id, "title": payload.title.strip(),
            "description": payload.description.strip(), "severity": severity,
            "status": "open", "created_at": now, "updated_at": now,
        }
        if not event["title"]:
            raise HTTPException(status_code=422, detail="title cannot be empty")
        with closing(_database(root)) as connection:
            if payload.asset_id and connection.execute("SELECT 1 FROM assets WHERE id = ?", (payload.asset_id,)).fetchone() is None:
                raise HTTPException(status_code=404, detail="Asset not found")
            if payload.analysis_id and connection.execute("SELECT 1 FROM analyses WHERE id = ?", (payload.analysis_id,)).fetchone() is None:
                raise HTTPException(status_code=404, detail="Analysis not found")
            connection.execute(
                """INSERT INTO events (
                    id, asset_id, analysis_id, title, description, severity, status,
                    created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                tuple(event[key] for key in (
                    "id", "asset_id", "analysis_id", "title", "description",
                    "severity", "status", "created_at", "updated_at"
                )),
            )
            connection.commit()
        return event

    @app.get("/api/v1/events")
    def list_events(status: str | None = None, limit: int = 100) -> dict[str, Any]:
        valid_statuses = {"open", "acknowledged", "investigating", "resolved"}
        if not 1 <= limit <= 500:
            raise HTTPException(status_code=422, detail="limit must be between 1 and 500")
        if status and status not in valid_statuses:
            raise HTTPException(status_code=422, detail="Invalid event status")
        query = "SELECT * FROM events"
        params: list[Any] = []
        if status:
            query += " WHERE status = ?"
            params.append(status)
        query += " ORDER BY created_at DESC LIMIT ?"
        params.append(limit)
        with closing(_database(root)) as connection:
            rows = connection.execute(query, params).fetchall()
        return {"items": [dict(row) for row in rows], "count": len(rows)}

    @app.patch("/api/v1/events/{event_id}")
    def update_event(event_id: str, payload: EventUpdate) -> dict[str, Any]:
        if payload.status not in {"open", "acknowledged", "investigating", "resolved"}:
            raise HTTPException(status_code=422, detail="Invalid event status")
        now = datetime.now(UTC).isoformat()
        with closing(_database(root)) as connection:
            cursor = connection.execute("UPDATE events SET status = ?, updated_at = ? WHERE id = ?", (payload.status, now, event_id))
            connection.commit()
            row = connection.execute("SELECT * FROM events WHERE id = ?", (event_id,)).fetchone()
        if cursor.rowcount == 0:
            raise HTTPException(status_code=404, detail="Event not found")
        return dict(row)

    return app


app = create_app()


def run() -> None:
    """Run the local API server."""
    import uvicorn

    uvicorn.run("compressor_ai.api:app", host="127.0.0.1", port=8000, reload=False)
