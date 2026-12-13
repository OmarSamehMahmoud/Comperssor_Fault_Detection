# Roadmap

## Phase 0 — Repository foundation
- [x] Initialize project documentation and Python package.
- [x] Add audio validation and framing.
- [x] Add baseline acoustic features.
- [x] Add robust healthy-baseline anomaly detector.
- [x] Add unit tests and GitHub Actions CI.
- [ ] Confirm first CI run and fix any environment-specific failures.

## Phase 1 — Dataset ingestion
- [ ] Dataset registry and metadata manifest schema.
- [ ] Reproducible import scripts with license checks.
- [ ] Dataset inspection reports (duration, sample rate, channels, class balance).
- [ ] Leakage-safe train / validation / test split tooling.

## Phase 2 — Compressor-family baselines
- [ ] Air-compressor baseline using verified public recordings.
- [ ] Refrigeration / HVAC compressor data audit.
- [ ] Healthy-only anomaly models per compressor family and operating state.
- [ ] Evaluation reports and reproducible experiment configs.

## Phase 3 — Known fault diagnosis
- [ ] Evidence-backed fault taxonomy.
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
