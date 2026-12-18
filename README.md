# Universal Compressor Acoustic Intelligence

An audio-first research and engineering platform for monitoring compressor health, detecting abnormal acoustic behavior, and diagnosing known fault classes when validated labeled data is available.

> **Project status: Platform foundation + dashboard preview.** Dataset management, offline acoustic inspection API, asset registry, event workflow, and an API-connected React dashboard foundation are implemented. Compressor-family AI models and live monitoring are not yet validated or production-ready. The repository is being built as a test-driven project. No claim is made that every compressor type or every fault can already be diagnosed. Models must be validated on representative recordings from the target compressor family and operating conditions.

## Project goals

- Support multiple compressor families through configurable equipment profiles.
- Capture and validate recorded or live audio.
- Extract reproducible time- and frequency-domain features.
- Detect deviations from a learned healthy acoustic baseline.
- Classify known faults only when suitable labeled training data exists.
- Flag unfamiliar sounds as **unknown / requires investigation**, rather than inventing a fault label.
- Track experiments, datasets, tests, model versions, and releases in GitHub.

## Initial supported workflow

1. Load a WAV recording.
2. Validate its sample rate, channel count, and numeric samples.
3. Split it into analysis frames.
4. Extract baseline acoustic features (RMS, peak amplitude, zero-crossing rate, spectral centroid, and spectral bandwidth).
5. Fit a robust healthy-baseline anomaly detector.
6. Score new frames and report anomaly flags for investigation.

This first implementation is a transparent signal-processing baseline. It is not a substitute for a validated compressor-specific diagnostic model.

## Repository layout

```text
.
├── .github/workflows/ci.yml
├── docs/
│   ├── ARCHITECTURE.md
│   ├── DATASET_POLICY.md
│   ├── DATASET_CATALOG.md
│   └── ROADMAP.md
├── frontend/
│   ├── src/App.tsx
│   ├── src/styles.css
│   ├── package.json
│   └── vite.config.ts
├── src/compressor_ai/
│   ├── __init__.py
│   ├── audio.py
│   ├── features.py
│   ├── anomaly.py
│   ├── datasets.py
│   └── cli.py
├── tests/
│   ├── test_audio.py
│   ├── test_features.py
│   ├── test_anomaly.py
│   ├── test_datasets.py
│   ├── test_cli.py
│   └── test_api.py
├── schemas/dataset_manifest.schema.json
├── examples/dataset_manifest.template.json
├── datasets/registry.json
├── pyproject.toml
└── README.md
```

## Quick start

Python 3.11 or 3.12 is recommended.

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
pytest
```

## Local API — first platform workflow

Install the development/platform dependencies and start the local API:

```bash
python -m pip install -e ".[dev]"
compressor-api
```

Open the interactive API documentation at `http://127.0.0.1:8000/docs`.

The first endpoint accepts a WAV/FLAC/OGG/AIFF recording at `POST /api/v1/audio/analyze`, validates it, calculates transparent acoustic features, stores the recording on disk, and persists metadata/results in SQLite. Analysis history is available at `GET /api/v1/analyses`.

Example request:

```bash
curl -X POST "http://127.0.0.1:8000/api/v1/audio/analyze" \
  -F "compressor_family=reciprocating" \
  -F "asset_id=compressor-001" \
  -F "file=@recording.wav"
```

The API currently returns `analysis_only`: it does not claim anomaly detection or named fault diagnosis because no validated compressor-specific model is configured yet. Uploads are limited to 25 MiB and 60 seconds. Data is stored under `./var/compressor_ai` by default; set `COMPRESSOR_AI_DATA_DIR` to change the location.

The platform API also provides an asset registry (`POST/GET/PATCH /api/v1/assets`), asset-linked recording history (`GET /api/v1/assets/{asset_id}/analyses`), recording playback (`GET /api/v1/analyses/{analysis_id}/recording`), and an event inbox (`POST/GET/PATCH /api/v1/events`). Events support `open`, `acknowledged`, `investigating`, and `resolved` states, with `low`, `medium`, `high`, and `critical` severity. Events can link to an asset and/or a stored analysis; they represent investigation workflow and do not imply a confirmed fault.

## Web dashboard preview\n\nThe React + TypeScript dashboard is in `frontend/`. Start the backend in one terminal with `compressor-api`, then in another terminal run:\n\n```bash\ncd frontend\nnpm install\nnpm run dev\n```\n\nOpen `http://127.0.0.1:5173`. Vite proxies `/api` requests to the local FastAPI service on port 8000. The dashboard reads real API data and includes asset registration, event status updates, audio upload/inspection, extracted DSP feature summaries, audio playback, and per-asset recording history; it does not use fabricated fleet metrics.\n\n## Dataset and validation principles

- Keep original recordings immutable and record their provenance, equipment type, operating state, microphone, distance, sample rate, and fault-label evidence.
- Split data by recording session / physical machine where possible; do not randomly split adjacent frames from the same recording across train and test.
- Keep an explicit unknown / out-of-distribution outcome.
- Report per-class precision, recall, F1, confusion matrix, false-alarm rate, and missed-detection rate.
- Do not call a fault diagnosis confirmed based on audio alone unless the label is supported by inspection or independent measurements.

See [Product Blueprint](docs/PRODUCT_BLUEPRINT.md) for the complete platform design, [Upstream Reuse Plan](docs/UPSTREAM_REUSE.md) for the repositories being adapted, [Architecture](docs/ARCHITECTURE.md), [Dataset Policy](docs/DATASET_POLICY.md), and [Roadmap](docs/ROADMAP.md).

## Dataset Manager

The first dataset-management tools are available after installation:

```bash
compressor-dataset inspect ./data/my_dataset --output ./reports/inspection.json
compressor-dataset split ./data/manifest.json --output ./data/manifest.split.json --seed 42
```

Inspection reports audio duration, sample-rate/channel distributions, and unreadable files. Manifest records preserve provenance, compressor family, pseudonymized machine/session IDs, condition labels, license, and optional checksums. The splitter keeps all recordings from one physical machine together and requires at least three machine groups. See [Dataset Policy](docs/DATASET_POLICY.md), the [dataset catalog](docs/DATASET_CATALOG.md), the [source registry](datasets/registry.json), and the [manifest template](examples/dataset_manifest.template.json).

This tooling organizes and audits data; it does not certify labels, validate dataset licenses, or prove model performance.

## Development and quality gates

Every change should be committed to this repository. GitHub Actions runs the automated test suite on pushes and pull requests. Hardware-in-the-loop tests and real-compressor validation will be documented separately from synthetic unit tests.

## License

License to be selected before public redistribution of code or datasets. Dataset licenses and attribution requirements must be respected independently.


## Healthy-baseline research workbench

A curated healthy-only baseline trainer is available in `compressor_ai.training`. It requires explicit healthy labels, one compressor family and operating condition, at least three distinct sessions, and at least two machines. It records source SHA-256 hashes and writes an integrity-checked JSON artifact. Artifacts remain `research_unvalidated`; scoring reports acoustic deviation only and never names a fault. Independent holdout evaluation grouped by machine and session is required before operational use.

Install and run the trainer from the repository environment:

```powershell
python -m pip install -e ".[dev]"
compressor-ai train-baseline --manifest .\\data\\healthy-manifest.json --output .\\var\\models\\reciprocating-steady.json --family reciprocating --condition steady
compressor-ai score --audio .\\data\\inspection.wav --model .\\var\\models\\reciprocating-steady.json
```


## Model evaluation and registry

Evaluate only on recordings from machines excluded from baseline training. The holdout manifest must contain both `healthy` and `abnormal` labels, matching compressor family and operating condition. The evaluation threshold is fixed by the model artifact; the holdout is not used for threshold tuning.

```powershell
compressor-ai evaluate --manifest .\\data\\holdout-manifest.json --model .\\var\\models\\baseline.json --output .\\var\\reports\\baseline-evaluation.json
compressor-ai register --model .\\var\\models\\baseline.json
compressor-ai list-models
compressor-ai attach-evaluation --model-id <MODEL_ID> --report .\\var\\reports\\baseline-evaluation.json
```

The SQLite registry defaults to `./var/compressor_ai/model_registry.sqlite3`. Evaluation gates default to 90% sensitivity and specificity. Passing both gates changes the registry status to `eligible_for_review`, never to approved or production. Evaluation is binary deviation screening only and is not named fault diagnosis or proof of field validity.


## Universal compressor and fault coverage model

The platform's equipment-family catalog and acoustic fault taxonomy are documented in [Compressor Family Catalog](docs/COMPRESSOR_FAMILY_CATALOG.md) and [Fault Taxonomy](docs/FAULT_TAXONOMY.md). The machine-readable family and inference-outcome catalog is [schemas/compressor_family_catalog.json](schemas/compressor_family_catalog.json).

The catalog covers reciprocating, rotary screw, rotary vane, scroll, centrifugal, axial, diaphragm, liquid-ring, Roots/lobe, and explicitly unsupported/other mechanisms. Cataloguing a family does not mean a validated model exists for it. Each family and operating condition advances through separate data, baseline, evaluation, diagnosis, and field-validation states.

The inference contract distinguishes healthy-like, known abnormal, unknown abnormal, out-of-distribution, insufficient audio quality, insufficient context, and inconclusive outcomes. Unknown abnormal sounds must remain unknown until supported by new labeled evidence; the system must not force them into the nearest known fault class.


## Asset profiles and dataset validation

The API exposes `GET /api/v1/compressor-families` and family detail endpoints. Asset profiles capture application, construction, drive, stage count, speed, microphone type/position/distance and sample rate. See [Asset Profiles and Dataset Ingestion](docs/ASSET_PROFILES_AND_INGESTION.md).

Validate a manifest before training:

```powershell
compressor-dataset validate .\\datasets\\my_dataset\\manifest.json
compressor-dataset validate .\\datasets\\my_dataset\\manifest.json --dataset-root .\\datasets\\my_dataset --verify-files
```

Manifest validation checks required metadata, supported family IDs, explicit license values and (when requested) file presence and checksums. It does not independently prove label correctness or license rights; those remain source-audit requirements.


### Context-matched healthy acoustic signatures

For signature comparison (in addition to baseline deviation screening), start from [`examples/healthy_signature_manifest.template.json`](examples/healthy_signature_manifest.template.json). Replace every audio path and pseudonymous machine/session ID with verified recordings. Keep compressor family and operating condition consistent, and record the same microphone type/position/distance plus measured RPM and numeric load percentage on every recording. The WAV sample rate is read from the audio files. Train with the same `compressor-ai train-baseline` command shown above. The live dashboard will compare against the healthy feature envelope only when the live asset profile and current RPM/load values match the recorded context; otherwise it reports why comparison is unavailable.


## Compressor acoustic signature reference library

The platform exposes `GET /api/v1/signature-library` and the family-filtered form `GET /api/v1/signature-library?family_id=reciprocating`. The dashboard's Signature Library groups descriptive observations, possible physical mechanisms, required machine metadata, independent corroboration, and explicit limitations.

The library deliberately does **not** map a single feature to a fault label. Bearing, valve/process, rotor interaction, flow/leakage, looseness, and electrical/drive items are candidate hypotheses only. Geometry-specific frequencies require verified OEM/bearing data and measured speed. The current RPM harmonic profile is not tachometer-based order tracking. Unknown or context-mismatched sounds must remain unknown or inconclusive.

Catalog entries are engineering hypotheses, not field-validated diagnostic rules. Do not use this library for protective trips, safety decisions, or maintenance release decisions.


## Geometry-aware theoretical frequency calculator

The API exposes `POST /api/v1/frequency-signatures/calculate` for shaft rotation, rolling-element bearing characteristic frequencies (FTF/BPFO/BPFI/BSF), rotating-element passing frequency, and gear-mesh frequency. Calculations require measured RPM and verified component geometry/counts; missing geometry is never guessed. Results are theoretical references only, not detected audio peaks or confirmed fault diagnoses. The API applies no universal peak-matching tolerance. See [Geometry-Aware Frequency Signatures](docs/GEOMETRY_AWARE_FREQUENCIES.md).


The dashboard also supports recording-to-reference frequency comparison using explicitly user-supplied tolerance and verified component geometry. Matches are ranked spectral-peak proximity only, not fault confirmation. See [comparison workflow documentation](docs/GEOMETRY_AWARE_FREQUENCIES.md).


## IITK Log-Mel CNN research screening

The compact CPU-only CNN is an exploratory eight-state classifier trained on the IITK single-stage reciprocating air-compressor recordings. It is exposed separately from the general-purpose baseline registry and does not create production alarms or confirmed fault diagnoses.

Download the `iitk-logmel-cnn` artifact from the successful GitHub Actions run, extract `iitk_logmel_cnn.pt`, then configure the local API (PowerShell):

```powershell
python -m pip install -e ".[research-cnn,platform]"
$env:COMPRESSOR_IITK_CNN_MODEL = (Resolve-Path ".\\artifacts\\iitk_cnn\\iitk_logmel_cnn.pt").Path
uvicorn compressor_ai.api:run --host 127.0.0.1 --port 8000
```

Open the dashboard and use **Eight-state Log-Mel CNN screening**. The API endpoint is `POST /api/v1/research/iitk-cnn/predict` with a WAV `file` field. It requires 16 kHz audio with at least 3.125 seconds; the first 3.125-second window is evaluated. The response includes all eight class probabilities and is always marked `research_screening_only`.

This dataset contains recordings from one physical compressor, with seeded fault conditions and no independent machine/session split. The CNN probabilities are not calibrated field confidence, and this experiment does not establish generalization to unseen machines, compressor families, microphone placements, or operating conditions. Do not use it for protective trips or maintenance decisions.


## DCASE AirCompressor benchmark

A reproducible, manually triggered healthy-only anomaly-screening experiment is available for the DCASE 2024 AirCompressor subset. It downloads and checksum-verifies the official training/evaluation archives, joins anonymized test recordings to the official ground-truth labels, and exports a research model plus recording-level metrics. See [DCASE AirCompressor Benchmark](docs/DCASE_AIR_COMPRESSOR_BENCHMARK.md). This is a classical baseline for one air-compressor use case, not a universal compressor fault classifier. Dataset licensing is CC BY-NC-SA 4.0; do not redistribute the archives.
