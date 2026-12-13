# Universal Compressor Acoustic Intelligence

An audio-first research and engineering platform for monitoring compressor health, detecting abnormal acoustic behavior, and diagnosing known fault classes when validated labeled data is available.

> **Project status: Foundation / Phase 0.** This repository is being built as a test-driven project. No claim is made that every compressor type or every fault can already be diagnosed. Models must be validated on representative recordings from the target compressor family and operating conditions.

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
│   └── ROADMAP.md
├── src/compressor_ai/
│   ├── __init__.py
│   ├── audio.py
│   ├── features.py
│   └── anomaly.py
├── tests/
│   ├── test_audio.py
│   ├── test_features.py
│   └── test_anomaly.py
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

## Dataset and validation principles

- Keep original recordings immutable and record their provenance, equipment type, operating state, microphone, distance, sample rate, and fault-label evidence.
- Split data by recording session / physical machine where possible; do not randomly split adjacent frames from the same recording across train and test.
- Keep an explicit unknown / out-of-distribution outcome.
- Report per-class precision, recall, F1, confusion matrix, false-alarm rate, and missed-detection rate.
- Do not call a fault diagnosis confirmed based on audio alone unless the label is supported by inspection or independent measurements.

See [Architecture](docs/ARCHITECTURE.md), [Dataset Policy](docs/DATASET_POLICY.md), and [Roadmap](docs/ROADMAP.md).

## Development and quality gates

Every change should be committed to this repository. GitHub Actions runs the automated test suite on pushes and pull requests. Hardware-in-the-loop tests and real-compressor validation will be documented separately from synthetic unit tests.

## License

License to be selected before public redistribution of code or datasets. Dataset licenses and attribution requirements must be respected independently.
