# DCASE AirCompressor Benchmark — First Run Results

**Run:** [GitHub Actions run 49119384785](https://github.com/OmarSamehMahmoud/Comperssor_Fault_Detection/actions/runs/49119384785)  
**Pipeline commit:** `aa31c472534c3b7857b554fd94d654c77dc739a3`  
**Status:** `research_unvalidated` — benchmark executed successfully; baseline performance is not acceptable for operational use.

## Dataset and execution

- 1,000 official normal training recordings.
- 200 official evaluation recordings (100 normal, 100 anomalous).
- Both archives passed the configured MD5 checks.
- Evaluation filenames were joined to the official ground-truth CSV.
- Training used normal recordings only. Evaluation labels were not used to select the threshold.
- One-second overlapping frames; five hand-crafted features; robust median/MAD scoring.
- Recording score: maximum frame-level deviation.
- Decision threshold: 95th percentile of training-normal recording scores.

## Measured results

| Metric | Result |
|---|---:|
| ROC-AUC | 0.37835 |
| Precision | 0.6000 |
| Recall / Sensitivity | 0.0900 |
| Specificity | 0.9400 |
| F1 | 0.1565 |
| Accuracy | 0.5150 |
| True negatives | 94 |
| False positives | 6 |
| False negatives | 91 |
| True positives | 9 |

The threshold is conservative: it catches only 9 of the 100 anomalous evaluation recordings. The low ROC-AUC also shows that the current score ranking is poor; this is not merely a threshold-selection problem. The baseline must not be presented as a reliable anomaly detector.

## Engineering interpretation

1. The five global frame features (RMS, peak, zero-crossing rate, spectral centroid, spectral bandwidth) do not capture enough machine-specific acoustic structure for this evaluation.
2. Maximum-over-frames aggregation is sensitive to isolated transients and may discard useful temporal context.
3. The dataset contains source/target domain variation. A single pooled healthy reference may confuse operating-condition or noise changes with machine condition.
4. The current experiment is one air-compressor-with-air-blow-gun use case. It does not establish coverage of reciprocating, screw, scroll, centrifugal, or other compressor families.
5. The model detects deviation only; it does not classify bearing, valve, piston, leakage, or other named fault types.

## Next experiment (not yet implemented)

- Add a stronger log-mel time-frequency representation and compare it against the current five-feature baseline.
- Evaluate robust temporal pooling (for example, upper quantiles and segment-level statistics) instead of relying only on the maximum frame score.
- Report source/target-domain metrics separately wherever the dataset metadata supports a valid grouping.
- Add a reproducible comparison with an established DCASE anomalous-sound-detection baseline.
- Keep the evaluation labels sealed from all fitting and threshold selection. Use the official evaluator for the official metrics and document every split and threshold rule.
- Only after the benchmark improves, test on additional compressor families and machine/session-disjoint recordings.

## Artifact

The run uploaded `dcase_air_compressor_model.json` and `dcase_air_compressor_report.json` as the GitHub Actions artifact `dcase-air-compressor-research-results` (retained for 30 days from 2026-12-13).

This report records the first experiment; it is not a production qualification or a claim of generalization.
