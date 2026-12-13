# System Architecture

## Design principles

1. Detect before diagnosing: anomaly detection asks whether audio differs from a healthy reference; a fault classifier assigns a fault only when validated labels support it.
2. Equipment-aware: compressor family, make/model, speed, load, pressure, operating phase, microphone, distance, and room context are model metadata.
3. Unknown is valid: unseen acoustic patterns must be surfaced as unknown / investigate, not forced into a known fault class.
4. Evidence and reproducibility: dataset versions, splits, models, thresholds, and evaluations must be traceable to Git commits or releases.
5. Audio has limits: some faults require vibration, current, pressure, temperature, or physical inspection for confirmation.

## Processing pipeline

Audio source -> validation -> framing -> feature extraction -> anomaly scoring -> known-fault classification (when available) -> decision fusion -> event/report.

## Planned model tiers

- Tier 0: signal-quality checks and transparent acoustic features.
- Tier 1: healthy-baseline anomaly detection (robust statistics, then autoencoder).
- Tier 2: compressor-family-specific supervised fault classifiers.
- Tier 3: open-set / unknown-sound detection and calibrated confidence.
- Tier 4: temporal trend analysis and severity estimation, validated against maintenance findings.

## Evaluation

Use machine/session-level splits to avoid leakage between adjacent windows. Report per-family and per-operating-state metrics, including false alarms per operating hour where possible. Synthetic-only tests are not evidence of real-world diagnostic performance.
