"""Local-first FastAPI service for offline compressor audio analysis."""

from __future__ import annotations

import io
import json
from contextlib import closing
import os
import sqlite3
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from pydantic import BaseModel

from compressor_ai.audio import frame_audio, validate_audio
from compressor_ai.features import extract_features

MAX_UPLOAD_BYTES = 25 * 1024 * 1024
MAX_DURATION_SECONDS = 60.0
ALLOWED_SUFFIXES = {".wav", ".flac", ".ogg", ".aiff", ".aif"}


class HealthResponse(BaseModel):
    status: str
    service: str
    version: str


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
    connection.commit()
    return connection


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

    @app.get("/api/v1/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        return HealthResponse(
            status="ok",
            service="compressor-acoustic-intelligence",
            version=app.version,
        )

    @app.post("/api/v1/audio/analyze")
    async def analyze_audio(
        file: UploadFile = File(...),
        compressor_family: str = Form(...),
        asset_id: str | None = Form(default=None),
    ) -> dict[str, Any]:
        family = compressor_family.strip().lower()
        if not family or len(family) > 80:
            raise HTTPException(status_code=422, detail="Invalid compressor_family")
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

    return app


app = create_app()


def run() -> None:
    """Run the local API server."""
    import uvicorn

    uvicorn.run("compressor_ai.api:app", host="127.0.0.1", port=8000, reload=False)
