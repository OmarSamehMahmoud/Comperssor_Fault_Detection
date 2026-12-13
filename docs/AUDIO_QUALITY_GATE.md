# Audio Recording Quality Gate

The quality gate runs before feature extraction or model inference. It answers
whether a recording is technically usable; it does **not** classify compressor
health or identify a mechanical fault.

## Metrics

- Duration and RMS level.
- Absolute peak and fraction of samples at/above the clipping threshold.
- Mean signal value (DC offset).
- Explicit flags for short recordings, near-silence, clipping, and DC offset.

## Status semantics

- `pass`: no configured quality flags.
- `review`: audio may be usable, but an operator should inspect the recording.
- `reject`: too short or effectively silent for the configured analysis.

Defaults assume normalized floating-point audio. Tune them against the actual
microphone, mounting position, gain, and operating environment. Do not compare
raw RMS values across installations without calibration.

## Example

```python
from compressor_ai.audio import load_audio
from compressor_ai.quality import assess_audio_quality

recording = load_audio("recording.wav")
report = assess_audio_quality(recording.samples, recording.sample_rate)
print(report.to_dict())
```

A rejected or review-required recording must not be interpreted as a healthy or
faulty compressor. Preserve its quality report with the analysis record.
