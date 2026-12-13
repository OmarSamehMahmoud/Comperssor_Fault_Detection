# Universal Compressor Acoustic Intelligence — Product Blueprint

## 1. Product vision

A local-first industrial platform that monitors multiple compressor assets using acoustic recordings, detects abnormal operating sounds, provides evidence-backed fault suggestions where training data supports them, and records maintenance outcomes to improve future models.

The product is audio-first. Additional sensors (vibration, current, pressure, temperature) can be integrated later as optional evidence channels; they are not prerequisites for the first release.

## 2. Who uses the platform

- **Administrator:** manages sites, users, assets, devices, model versions, and retention policies.
- **Reliability / maintenance engineer:** reviews anomaly events, diagnoses, trends, and maintenance reports.
- **Operator:** monitors live asset status, acknowledges alerts, and adds operating context.
- **ML / data engineer:** imports datasets, manages experiments, evaluates models, and promotes approved versions.

## 3. Main product modules

### A. Asset and equipment registry
- Sites, areas, lines, assets, compressor family, type, manufacturer, model, serial alias, and operating profile.
- Compressor families: reciprocating/piston, rotary screw, scroll, centrifugal, rotary vane, diaphragm, axial, and other configurable families.
- Operating context: speed/RPM, load, pressure, temperature, duty cycle, start/stop state, and microphone position.
- Equipment family is metadata, not proof that one universal model can diagnose every family.

### B. Audio acquisition
- Upload WAV/FLAC recordings for offline analysis.
- Live microphone capture on the host PC.
- Network audio agents can submit recordings or short audio segments through an authenticated API.
- Device registry, heartbeat, calibration metadata, sample-rate validation, and recording/session IDs.
- Recording controls, retention policy, and optional event-triggered capture.

### C. Audio processing
- Quality checks: clipping, silence, corrupted audio, sample-rate mismatch, channel count, and background-noise indicators.
- Standardized framing/windowing and resampling where required.
- Time-domain, frequency-domain, MFCC, and log-Mel representations.
- Preserve original recordings and store derived features with pipeline/version metadata.

### D. AI inference — two separate decisions
1. **Anomaly detection:** Is this sound unlike the healthy baseline for this asset/family and operating state?
2. **Fault diagnosis:** If abnormal, does a validated model recognize a known fault class?

The inference result must support: healthy, anomaly, known-fault suggestion, unknown/unrecognized, and insufficient-audio-quality. Confidence must be calibrated and accompanied by evidence. Never convert an anomaly score into a named fault without a validated diagnosis model.

### E. Event and alert management
- Event severity, score, timestamps, asset, recording reference, model version, and explanation.
- Alert rules, acknowledgement, assignment, notes, and resolution.
- Suppression/de-duplication to prevent alert storms.
- Maintenance outcome and confirmed root-cause fields for feedback.

### F. Dashboard and reporting
- Fleet overview and asset health states.
- Asset detail with recent audio, waveform, spectrogram, anomaly timeline, and operating context.
- Event inbox with filters and review workflow.
- Model and data-quality status.
- Reports: daily/weekly summaries, recurring anomalies, false alarms, confirmed faults, and maintenance history.
- Export CSV/PDF after the core event workflow is stable.

### G. Dataset and model operations
- Dataset registry, provenance, license review, checksums, and leakage-safe splits.
- Experiment configurations, metrics, confusion matrices, ROC/PR curves, and per-family evaluation.
- Model registry with version, supported compressor families, supported labels, thresholds, training commit, dataset manifest hash, and evaluation report.
- Approval gate before promoting a model to production.
- Rollback to a previously approved model.

## 4. Target architecture

```text
[Microphone / USB Mic / Network Audio Agent]
                    |
                    v
          [Audio Ingestion API]
                    |
                    v
        [Quality Gate + Recording Store]
                    |
                    v
       [Preprocessing / Feature Pipeline]
                    |
          +---------+----------+
          |                    |
          v                    v
 [Healthy Baseline Model] [Known-Fault Model]
          |                    |
          +---------+----------+
                    |
                    v
      [Open-Set / Decision & Evidence Layer]
                    |
          +---------+----------+
          |                    |
          v                    v
 [Event + Alert Service] [Model / Data Registry]
          |
          v
 [FastAPI Backend + Database]
          |
          v
 [Web Dashboard / Reports / Operator Workflow]
```

The diagram is logical. The first deployment is a modular monolith on one Windows/Linux PC, not a premature microservice cluster.

## 5. Recommended implementation stack

- **Core DSP and ML:** Python, NumPy, SciPy, SoundFile; add PyTorch and librosa in the ML extra when the first model experiment is ready.
- **Backend:** FastAPI with typed request/response schemas.
- **Database:** SQLite for single-PC MVP; PostgreSQL adapter for multi-user/site deployment.
- **Audio storage:** filesystem/object-store abstraction; database stores metadata and paths, not large WAV blobs.
- **Background jobs:** in-process task queue for MVP; a separate worker only when sustained live workloads require it.
- **Frontend:** React + TypeScript dashboard for the product UI; keep API independent of the UI.
- **Realtime updates:** WebSocket/SSE for live asset status and event notifications.
- **Packaging:** Windows installer/start scripts first, then Linux service deployment.
- **Observability:** structured logs, health endpoints, model/data version stamps, and audit trail.

## 6. Security and reliability requirements

- Local-first operation with no cloud dependency for inference.
- API authentication and role-based permissions before multi-user release.
- Validate file type, size, duration, and audio decoder errors on upload.
- Never execute uploaded files; store recordings outside the web root.
- Configurable retention, backup/restore, audit logs, and explicit data deletion.
- Model promotion requires evaluation evidence and an operator-approved release.

## 7. Delivery milestones

### M0 — Foundation and dataset management
Completed foundation and initial dataset manager; continue tightening manifest validation, license-aware import, and CI.

### M1 — Offline analysis MVP
Upload/inspect/analyze a recording, display quality metrics and acoustic features, and store analysis history. No named diagnosis claim until a compressor-specific model is validated.

### M2 — AI model workbench
Benchmark classical models, log-Mel CNN, healthy-only autoencoder, and embedding-based models using the same group-safe splits. Produce reproducible reports.

### M3 — Compressor diagnosis
Add fault taxonomy and family-specific diagnosis only for labels backed by reliable data and maintenance evidence. Add open-set rejection and calibration.

### M4 — Live monitoring
Microphone and network-agent capture, streaming windows, event persistence, alert acknowledgement, and device health.

### M5 — Full product
Fleet dashboard, users/roles, reporting, model registry/promotion, packaging, backup/restore, and field validation.

## 8. Acceptance criteria

A release is not considered production-ready unless:
- Automated tests and lint pass in GitHub Actions.
- Upload and live capture reject invalid or unsafe inputs.
- Each result records asset, operating context, pipeline version, and model version.
- Unknown sounds remain unknown instead of being mislabeled.
- Evaluation uses machine/session-separated holdouts and reports false alarms and missed detections.
- No performance claim is made outside the compressor families, operating states, and recording conditions actually evaluated.
- A real-compressor pilot is documented separately from synthetic tests.
