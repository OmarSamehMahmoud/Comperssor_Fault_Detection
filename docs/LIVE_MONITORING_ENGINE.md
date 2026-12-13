# Live Monitoring Engine — Chunk Ingestion API

## Scope

The API now supports a persistent live-monitoring session that accepts sequential WAV/PCM chunks. Each accepted chunk passes the audio-quality gate and is scored against the session's registered healthy-baseline model. The session records sequence numbers, timestamps, duration, quality results, and research-screening output.

The dashboard includes browser microphone capture and sends chunks to this API. A USB microphone or audio interface can be selected through the browser/operating system. Capture requires localhost or HTTPS and explicit browser permission. Optional RPM/load values can be updated while capture is running; the current values are attached to the next uploaded audio chunk. This is not a certified industrial monitoring/alarm system.

## Start the API

```powershell
python -m pip install -e ".[dev]"
compressor-api
```

## Session lifecycle

1. Register a compressor asset and train/register a healthy baseline for the same compressor family and operating condition.
2. Start a session:

```http
POST /api/v1/live-sessions
Content-Type: application/json

{
  "asset_id": "<asset-id>",
  "model_id": "<registered-model-id>",
  "operating_condition": "steady",
  "sample_rate": 16000
}
```

3. Send sequential WAV chunks:

```http
POST /api/v1/live-sessions/<session-id>/chunks
Content-Type: multipart/form-data

file=<chunk.wav>
```

Each chunk must be mono-convertible audio, WAV format, match the declared sample rate, and be 1–10 seconds long. The request limit is 5 MiB. Sequence numbers are assigned transactionally by the server. Chunks failing the quality gate are rejected and are not scored. Optional multipart fields `rpm` (1–200000) and `load_percent` (0–100) attach measured operating context to that chunk; these values are not inferred from audio.

For every accepted chunk, the API also calculates a descriptive short-time power spectrum: spectral centroid, 85% rolloff, flatness, frequency resolution, and normalized energy across available bands (20–100 Hz, 100–500 Hz, 0.5–2 kHz, 2–5 kHz, 5–10 kHz, 10–20 kHz). Bands above Nyquist are omitted. The dashboard displays the latest window's band energy profile. These are signal descriptors, not fault signatures.

4. Inspect the session and its chunk history:

```http
GET /api/v1/live-sessions/<session-id>
```

5. Stop the session:

```http
POST /api/v1/live-sessions/<session-id>/stop
```

Only one running session is permitted per asset. A stopped session cannot accept more chunks. Start a new session for a later monitoring period.

## Safety and interpretation

- The selected model must match the asset's compressor family and operating condition.
- Only models with the current research-screening eligible statuses can start a session.
- Every chunk is evaluated independently against the registered baseline; a separate research-only temporal aggregator summarizes recent chunk scores. It also reports whether RPM/load stayed within coarse heuristic tolerances over the recent window (RPM spread up to 5%; load spread up to 5 percentage points).
- RPM/load stability is only a context-quality indicator. If RPM spread exceeds 5% or load spread exceeds 5 percentage points in the recent window while a deviation candidate is present, the temporal state becomes `operating_context_changed_review` rather than a persistent/gradual candidate. These are provisional heuristics, not validated thresholds.
- The model does not normalize spectral features for speed/load and does not yet compare against dedicated RPM/load-binned baselines. If operating context changes, treat the acoustic comparison as confounded and collect comparable-condition baselines.
- Results are research screening outputs. A deviation is not a named mechanical fault, proof of damage, or production safety alarm.
- Unknown sounds must remain unknown/anomalous candidates; do not map them to a named fault without labeled, representative, independently evaluated data.
- Microphone position, distance, gain, sample rate, speed, load, and environmental noise can change the measured features. Record and control these conditions during data collection.
- Validate false-alarm and missed-detection rates on machine/session-disjoint field data before operational use.


## Bounded time-frequency spectrogram

Each accepted live chunk includes a compact STFT-based spectrogram in
`decision.spectrogram`. A Hann window and 50% hop are used; the power matrix is
reduced to at most 48 frequency rows × 64 time columns. Values are normalized
within the current chunk to a 60 dB log-power display range, so the heatmap is
useful for visual inspection but is not an absolute-level comparison between
chunks. The dashboard renders frequency low-to-high vertically and time
left-to-right. Silent chunks return a zero-valued map with an
`insufficient_spectral_energy` status.

This is descriptive DSP, not acoustic signature learning and not a fault
classifier. A learned reference signature must be trained only from verified
healthy recordings, with independent machines/sessions and matched RPM/load,
microphone, and operating condition. Until that reference dataset and its
evaluation protocol exist, the platform must not label a pattern as a named
fault.


## Healthy acoustic signature comparison

Training stores a descriptive feature envelope (5th, 50th, and 95th
percentiles) plus acquisition/operating context available in the curated
manifest: sample rate, microphone type/position/distance, RPM range, and load
range. Training rejects mixed sample rates and conflicting microphone types or
positions. Missing metadata stays missing; it is never fabricated.

Live scoring compares current feature medians with that envelope only when
reference and live contexts are compatible. The gate checks sample rate,
microphone identity/position/distance, RPM, and load. Missing context yields
`insufficient_reference_context` or `insufficient_live_context`; incompatible
metadata yields `context_mismatch`. A comparable result is
`within_reference_envelope` or `outside_reference_envelope`.

An outside-envelope result indicates a difference from curated healthy
recordings. It does not identify a fault or establish a validated alarm. These
percentiles are descriptive envelopes, not validated probabilistic bounds.


### Training-manifest context fields

For a usable context-matched signature, include these fields on every healthy
recording entry: `microphone_type`, `microphone_position`,
`microphone_distance_m`, numeric `rpm`, and numeric `load` (or
`load_percent`). The recorded WAV sample rate is captured automatically.
If any required field is missing or inconsistent, the resulting artifact remains
valid for baseline screening but signature matching will explicitly be unavailable.


A ready-to-edit manifest is provided at `examples/healthy_signature_manifest.template.json`. Its example values are placeholders, not real compressor measurements or training data. Replace all paths and metadata before running training.


## Advanced acoustic signal descriptors

Accepted live chunks now include `decision.acoustic_diagnostics`:

- **Harmonic analysis:** finds spectral peaks near integer multiples of supplied RPM/60. RPM is an input measurement; no compressor mechanism, cylinder count, or fault frequency is assumed.
- **Envelope spectrum:** band-pass filters a configurable high-frequency carrier band (default 500 Hz to the lower of 5 kHz or 90% of Nyquist), computes the Hilbert envelope, then reports modulation peaks.
- **Spectral kurtosis:** estimates excess kurtosis per frequency bin across short-time power spectra and reports the strongest bins. This can highlight intermittent/non-Gaussian energy, but is sensitive to operating context and noise.
- **Shaft-order profile:** reports peaks by integer multiples of average shaft frequency. This is a fixed-speed FFT estimate, **not true tachometer-based order tracking**: it does not resample by shaft angle or compensate for speed variation.

All outputs are descriptive research signals. They do not identify a bearing, valve, piston, winding, lubrication, leakage, or other named fault. Validate with synchronized tachometer/vibration references, controlled seeded-fault experiments, and machine/session-disjoint field data before drawing diagnostic conclusions.


## Compressor acoustic signature reference library

The local `/api/v1/signature-library` endpoint serves the packaged, versioned `compressor_signature_library.json` reference. Add `?family_id=<catalog-family-id>` to receive family-specific mechanism focus, required acquisition metadata, and relevant phenomena.

Each phenomenon includes:
- the measured descriptors it relates to;
- possible physical mechanisms (not fault labels);
- operating and acquisition context required for interpretation;
- independent measurements or inspections needed for corroboration;
- limitations and common confounders.

Candidate hypotheses include bearing impact, valve/process pulsation, rotor interaction, flow/leakage, mechanical looseness, and electrical/drive excitation. These are not automatically inferred from the audio. For example, bearing characteristic frequencies require verified bearing geometry and measured shaft speed; a generic envelope peak is insufficient.

The library is a research reference. It does not contain universal thresholds, does not validate a fault classifier, and must not be used as a safety alarm or protective trip criterion.
