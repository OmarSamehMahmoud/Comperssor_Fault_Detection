"""SQLite model registry with explicit non-production approval states."""
from __future__ import annotations

import json
import sqlite3
import uuid
from contextlib import closing
from pathlib import Path
from typing import Any



def _connect(database_path: str | Path) -> sqlite3.Connection:
    path = Path(database_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path)
    connection.row_factory = sqlite3.Row
    connection.execute("""
        CREATE TABLE IF NOT EXISTS models (
            id TEXT PRIMARY KEY,
            artifact_path TEXT NOT NULL,
            artifact_sha256 TEXT NOT NULL UNIQUE,
            compressor_family TEXT NOT NULL,
            operating_condition TEXT NOT NULL,
            status TEXT NOT NULL,
            evaluation_path TEXT,
            evaluation_status TEXT NOT NULL,
            metrics_json TEXT,
            created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
            updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
        )
    """)
    connection.commit()
    return connection


def register_model(database_path: str | Path, artifact_path: str | Path) -> dict[str, Any]:
    """Register an artifact without approving or activating it."""
    from compressor_ai.training import load_baseline_artifact

    artifact_file = Path(artifact_path).resolve()
    artifact = load_baseline_artifact(artifact_file)
    model_id = str(uuid.uuid4())
    with closing(_connect(database_path)) as connection:
        connection.execute(
            """INSERT INTO models (
                id, artifact_path, artifact_sha256, compressor_family,
                operating_condition, status, evaluation_status
            ) VALUES (?, ?, ?, ?, ?, 'research_unvalidated', 'not_evaluated')""",
            (model_id, str(artifact_file), artifact["artifact_sha256"],
             artifact["compressor_family"], artifact["operating_condition"]),
        )
        connection.commit()
    return get_model(database_path, model_id)


def attach_evaluation(
    database_path: str | Path, model_id: str, evaluation_path: str | Path
) -> dict[str, Any]:
    """Attach a matching holdout report; never auto-approve a model."""
    report_file = Path(evaluation_path).resolve()
    report = json.loads(report_file.read_text(encoding="utf-8"))
    with closing(_connect(database_path)) as connection:
        row = connection.execute("SELECT * FROM models WHERE id = ?", (model_id,)).fetchone()
        if row is None:
            raise KeyError("model not found")
        if report.get("model_artifact_sha256") != row["artifact_sha256"]:
            raise ValueError("evaluation report belongs to a different model artifact")
        if report.get("schema") != "compressor-ai-holdout-evaluation/v1":
            raise ValueError("unsupported evaluation report schema")
        connection.execute(
            """UPDATE models SET evaluation_path = ?, evaluation_status = ?,
               metrics_json = ?, status = ?, updated_at = CURRENT_TIMESTAMP WHERE id = ?""",
            (str(report_file), report["status"], json.dumps(report["metrics"]),
             "eligible_for_review" if report["gates"]["passed"] else "research_unvalidated",
             model_id),
        )
        connection.commit()
    return get_model(database_path, model_id)


def get_model(database_path: str | Path, model_id: str) -> dict[str, Any]:
    with closing(_connect(database_path)) as connection:
        row = connection.execute("SELECT * FROM models WHERE id = ?", (model_id,)).fetchone()
    if row is None:
        raise KeyError("model not found")
    result = dict(row)
    result["metrics"] = json.loads(result.pop("metrics_json")) if result["metrics_json"] else None
    return result


def list_models(database_path: str | Path) -> list[dict[str, Any]]:
    with closing(_connect(database_path)) as connection:
        rows = connection.execute("SELECT id FROM models ORDER BY created_at DESC, id").fetchall()
    return [get_model(database_path, row["id"]) for row in rows]
