# Dashboard operator guide

## Start the local platform

Install the project and start the API:

```powershell
python -m pip install -e ".[dev]"
compressor-api
```

In a second terminal, start the React dashboard:

```powershell
cd frontend
npm install
npm run dev
```

Open `http://127.0.0.1:5173`. The dashboard communicates with the local API through the Vite proxy. Keep the API and dashboard on the same machine; model artifacts and SQLite registries are local files.

## Register equipment

1. Select **Add asset** in the equipment register.
2. Enter the asset name and exact compressor family from the family catalog.
3. Add a location and equipment metadata where available.
4. Select the registered asset before analyzing or scoring its recordings.

The selected asset family must match the model family used for screening.

## Register a healthy baseline

Prepare a manifest with curated healthy recordings from the same compressor family and operating condition. The baseline trainer requires at least three distinct recording sessions across at least two physical machines.

```powershell
compressor-ai train-baseline --manifest .\\data\\healthy-manifest.json --output .\\var\\models\\reciprocating-steady.json --family reciprocating --condition steady
compressor-ai register --model .\\var\\models\\reciprocating-steady.json
compressor-ai list-models
```

The model registry defaults to `./var/compressor_ai/model_registry.sqlite3`. If the API uses `COMPRESSOR_AI_DATA_DIR`, run the registration command with the same data directory configured so the dashboard and API see the same registry. The model artifact path must also remain readable by the API process.

Registration does not approve a model. It remains `research_unvalidated` until an independent machine-disjoint holdout evaluation is attached; even then the highest available state is `eligible_for_review`, not production-approved.

## Run a baseline screening

1. Select the compressor asset in the Acoustic Analysis Lab.
2. In **Run anomaly screening**, choose a registered model for the same family.
3. Upload a short WAV, FLAC, OGG, or AIFF recording.
4. Submit **Score against baseline**.

The API checks the recording quality, model family, operating condition, asset family, and model status before scoring. A failed quality gate stops scoring. A successful result is stored in screening history.

## Review generated events

A screening can create a generic **Persistent acoustic deviation — review required** event only when the research baseline reports a persistence candidate and the screening is linked to a registered asset.

- Use the status filter to find open, acknowledged, investigating, or resolved events.
- Select an event to inspect its linked screening evidence.
- Acknowledge, investigate, or resolve it from the event detail panel.
- Repeated qualifying screenings for the same asset/model/condition update the active event's occurrence count instead of creating duplicate open events.
- Resolving an event allows a later qualifying screening to create a new event.

The recent screening table is a record of model scoring attempts that passed the quality gate and were persisted. The current baseline-scoring endpoint deletes its temporary uploaded audio after processing; it stores decision and quality metadata, not a replayable audio file. The separate DSP inspection endpoint stores audio recordings.

## Interpretation and safety

A deviation is not a confirmed mechanical fault. Environmental noise, microphone placement, load, RPM, and operating-condition changes can affect acoustic features. The review center is an operator workflow for research screening candidates, not a certified alarm or machine-protection system.

Before field use, validate thresholds and event behavior on representative physical machines and held-out sessions. Measure false alarms, missed anomalies, and performance by compressor family and operating condition. Keep unknown or out-of-distribution sounds unknown until supported by defensible labels and independent inspection.
