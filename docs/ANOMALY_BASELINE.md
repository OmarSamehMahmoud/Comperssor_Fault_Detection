# Robust Acoustic Anomaly Baseline

The first model baseline uses median absolute deviation (MAD) statistics. It is
intended for engineering experiments and must not be presented as a validated
compressor diagnostic.

## Workflow

1. Select verified reference recordings believed to represent normal operation.
2. Run audio quality checks, framing, and acoustic feature extraction.
3. Fit `RobustBaselineDetector` on reference feature rows only.
4. Score new frames and inspect the contributing feature deviations.
5. Aggregate frame scores at recording level only after defining and validating
   an aggregation policy on a separate validation set.

## Output semantics

- `within_baseline`: no feature exceeds the configured robust-z threshold.
- `unknown_abnormal`: at least one feature differs strongly from the reference.

Neither status proves a machine is healthy or faulty. An anomaly may result from
ambient noise, changed load/speed, microphone movement, gain, or a true machine
change. The detector deliberately never emits a named mechanical fault.

## Example

```python
from compressor_ai.audio import load_audio, frame_audio
from compressor_ai.features import extract_features
from compressor_ai.anomaly import RobustBaselineDetector

reference = load_audio("reference.wav")
frames = frame_audio(reference.samples, reference.sample_rate, reference.sample_rate // 2)
features, names = extract_features(frames, reference.sample_rate)

detector = RobustBaselineDetector(threshold=4.5).fit(features, names)
detector.save("models/reference_baseline.json")

candidate = load_audio("candidate.wav")
candidate_frames = frame_audio(
    candidate.samples, candidate.sample_rate, candidate.sample_rate // 2
)
candidate_features, _ = extract_features(candidate_frames, candidate.sample_rate)
for result in detector.analyze(candidate_features):
    print(result.to_dict())
```

## Evaluation requirements

- Split by physical machine and acquisition session; never leak overlapping
  frames from one recording across train/validation/test.
- Keep compressor family, speed, load, microphone type/position/distance, and
  environment in the experiment metadata.
- Use family/asset-context-specific baselines unless cross-family comparability
  is demonstrated.
- Set the threshold using validation recordings, not the final test set.
- Report false alarm rate, missed anomaly rate, precision/recall where labels
  are defensible, and performance by machine/session.
- Validate separately against environmental noise. This baseline alone cannot
  distinguish noise anomalies from mechanical anomalies.
