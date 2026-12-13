# Roadmap

## Phase 0 — Repository foundation
- [x] Initialize project documentation and Python package.
- [x] Add audio validation and framing.
- [x] Add baseline acoustic features.
- [x] Add robust healthy-baseline anomaly detector.
- [x] Add unit tests and GitHub Actions CI.
- [x] Confirm CI on Python 3.11 and 3.12; fix lint failure.

## Phase 1 — Dataset ingestion
- [x] Dataset metadata manifest schema and template.
- [x] Dataset manifest validation CLI for family IDs, source/license metadata, and optional file/checksum verification.\n- [ ] Source-specific reproducible import adapters with dataset attribution.
- [x] Audio dataset inspection reports (duration, sample rate, channels, and file errors).
- [x] Deterministic machine-group train / validation / test split tooling.

## Phase 2 — Compressor-family baselines
- [ ] Air-compressor baseline using verified public recordings.
- [ ] Refrigeration / HVAC compressor data audit.
- [ ] Healthy-only anomaly models per compressor family and operating state.
- [ ] Evaluation reports and reproducible experiment configs.

## Phase 3 — Known fault diagnosis
- [x] Evidence-backed candidate fault taxonomy with unknown/open-set outcomes (not yet validated as diagnoses).
- [ ] Family-specific supervised classifiers where labeled data is sufficient.
- [ ] Open-set rejection and confidence calibration.
- [ ] Confusion matrices and per-class metrics.

## Phase 4 — Live monitoring
- [ ] Microphone capture abstraction.
- [ ] Live inference service and buffering.
- [ ] Recording / session management.
- [ ] Event storage and alert rules.

## Phase 5 — Product
- [ ] Web dashboard and multi-machine inventory.
- [ ] Health trends and maintenance reports.
- [ ] Packaging, installation guide, and operator documentation.
- [ ] Hardware-in-the-loop and field validation.

A roadmap item is complete only when its code, tests, documentation, and evidence are committed to GitHub.


Phase 1 progress: the initial Dataset Manager is implemented and covered by unit tests. Platform progress: the API, SQLite asset/event workflow, and first API-connected dashboard screens are now in the repository. CI must pass both Python test matrices and the frontend production build before this platform increment is considered verified. Reproducible source-specific import adapters, license verification, and richer class-balance reporting remain open.

## Platform delivery track

- [x] Define the full local-first product blueprint and module boundaries.
- [x] Audit previously discussed upstream repositories and document safe reuse decisions.
- [x] First offline analysis API: upload, validate, extract acoustic features, and persist metadata/results in SQLite.
- [x] Initial asset registry and event workflow API with SQLite persistence and lifecycle tests.
- [x] React + TypeScript fleet overview, asset registration, event inbox, status updates, acoustic upload/inspection, extracted feature summaries, audio playback, and per-asset recording history; detailed asset trends, waveform visualization, and UI tests remain.
- [ ] Live microphone capture and streaming analysis.
- [ ] Model registry, experiment tracking, approval, and rollback.
- [ ] User roles, audit log, backup/restore, and packaged deployment.

The platform track runs alongside the scientific validation track. A working UI or API does not imply that compressor fault models are scientifically validated.


### Healthy-baseline research workbench
- [x] Curated healthy-only training with strict family and operating-condition matching.
- [x] Multi-session and multi-machine provenance checks.
- [x] JSON artifacts with source hashes and artifact integrity verification.
- [x] Research-only deviation scoring; no named fault outputs or production approval.
- [ ] Independent holdout evaluation by machine/session before deployment.


### Model registry and holdout evaluation
- [x] Machine-disjoint holdout evaluation for healthy-vs-abnormal acoustic screening.
- [x] Fixed-threshold metrics: sensitivity, specificity, precision, F1, and balanced accuracy.
- [x] SQLite model registry with artifact identity and evaluation provenance.
- [x] Passing evaluation moves a model to `eligible_for_review` only; manual approval remains required.
- [ ] Human approval workflow, signed audit trail, rollback, and field validation.


### Universal compressor coverage foundation
- [x] Compressor mechanism family catalog and machine-readable family identifiers.
- [x] Candidate fault taxonomy spanning mechanical, flow/process, lubrication, electrical, thermal, leakage, drive, and control-related acoustic conditions.
- [x] Explicit unknown, out-of-distribution, insufficient-quality, insufficient-context, and inconclusive outcomes.
- [x] Implement asset profile validation, catalog endpoints, and family IDs in the API.\n- [ ] Implement family/condition-aware model routing to evaluated artifacts.
- [ ] Add family-specific datasets and independently evaluated models; catalog coverage alone is not model coverage.


### Asset profile and ingestion increment
- [x] Extend asset records with application, construction, drive, stage, speed, microphone placement, distance, and sample-rate metadata.
- [x] Add backward-compatible SQLite column migration for existing asset databases.
- [x] Expose compressor family catalog and family detail API endpoints with explicit non-validated coverage states.
- [x] Reject unknown compressor family IDs at asset registration and audio analysis boundaries.
- [x] Add manifest CLI validation for known family IDs and placeholder/unverified licenses; optionally verify audio paths and SHA-256.
- [x] Extend manifest schema with acquisition and operating-context fields.
- [ ] Add source-specific dataset importers only after source structure, labels, and license are independently verified.
