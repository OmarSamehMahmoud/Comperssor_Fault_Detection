# Public Audio Dataset Catalog

This catalog records candidate sources for research and benchmarking. It does **not** mean that files have been downloaded, labels independently verified, or a model trained.

## Recommended order

1. **IIT Kanpur Air Compressor Health State Dataset** — first candidate for supervised experiments because it is explicitly a reciprocating air compressor and its eight operating states are named.
2. **Zenodo Industrial Machine Audio Anomaly Dataset (2024, v2)** — candidate for compressor anomaly-detection experiments. The record describes one real air compressor and fourteen unhealthy states, but the public landing page labels the recordings by anomaly IDs rather than a verified mechanical fault taxonomy.
3. **MIMII (Hitachi)** — useful only as an auxiliary industrial-sound benchmark for noise robustness and general anomaly-detection research. It contains pumps, valves, fans, and slide rails, not compressor recordings.

## Source records

### 1. IIT Kanpur — Air Compressor Health State Dataset

- Official source: https://www.iitk.ac.in/idea/datasets/
- Equipment: single-stage reciprocating air compressor.
- Equipment details published by the source: 5 HP induction motor, 415 V, 50 Hz, 1440 rpm.
- States: healthy, leakage inlet valve (LIV), leakage outlet valve (LOV), non-return valve (NRV), piston ring, flywheel, rider belt, and bearing.
- The official page says faults were seeded into the compressor and requests citation of Verma et al., *Intelligent Condition Based Monitoring using Acoustic Signals for Air Compressors*, IEEE Transactions on Reliability, 2016.
- The MathWorks dataset documentation describes 1,800 mono WAV recordings, 16 kHz, 3.125 seconds each, 225 recordings per state: https://www.mathworks.com/help/signal/ug/data-sets-for-signal-processing.html
- **License status: review required.** The IITK landing page does not state a clear machine-readable license for the audio archive. MathWorks documents a license.txt inside its distributed archive. Inspect that exact file and retain its terms before using or redistributing the files. Do not assume the source page's footer is the dataset license.
- A Hugging Face companion copy is available at https://huggingface.co/datasets/EitaNis/iitk-compressor-bearing. Its `benchmark/test.parquet` configuration contains 1,800 rows of engineered, gain-invariant spectral/statistical features and labels; it is **not raw WAV audio** and cannot train waveform, Log-Mel, or end-to-end audio models. The separate `raw` configuration publishes only a `test` split: `raw/test.parquet` is 32.3 MB and contains 320 rows (40 per each of the eight native labels), not a training split. A real download and Parquet inspection in GitHub Actions verified an `acoustic` column with type `list<float>`, 50,000 samples in every row, no null rows, and no non-finite samples. Each row is 3.125 seconds at its recorded 16,000 Hz rate. The source WAV paths are preserved. The separate `benchmark/test.parquet` contains 1,800 engineered-feature rows (225 per state); it is not raw audio and cannot be used to train waveform or Log-Mel models. Do not treat either Parquet test split as a training set.
- Inspect the published raw Parquet file with `compressor-dataset iitk-raw-inspect` (or pass `--source .\\raw\\test.parquet` after downloading). The command reports schema, bounded sample values, label balance, sample-rate distribution, list-payload lengths, and basic signal statistics. These structural and numerical summaries still do not independently establish physical units, microphone channel layout, or the disputed acquisition sample rate.
- The Hugging Face card describes the archive's included `license.txt` as a BSD-2-Clause-style redistribution grant with copyright/attribution conditions. The CI archive-audit job now downloads the official MathWorks ZIP and captures the exact `license.txt` text, folder counts, WAV headers, and archive SHA-256; review that report before relying on the license for redistribution.
- The official MathWorks archive separately documents 1,800 mono WAV files (225 per state), sampled at 16 kHz for 3.125 seconds. The repository now audits the archive's exact `license.txt`, all eight folder counts, and every WAV header in CI before any supervised training. The raw Hugging Face Parquet test split is reserved for evaluation only. The repository includes an exploratory feature-table benchmark command: `pip install -e ".[research-tabular]"` then `compressor-dataset iitk-feature-benchmark`. It compares ExtraTrees, Random Forest, and RBF-SVM using stratified cross-validation and reports Macro-F1, balanced accuracy, per-class metrics, and confusion matrices. Because only one physical machine is represented and session IDs are absent, these are exploratory within-dataset scores, not independent-machine performance.
- Intended use: first supervised benchmark after archive license, provenance, and recording/session grouping are checked.

### 2. Zenodo — Sound Database of Industrial Machine for Audio Anomaly Detection

- Record: https://zenodo.org/records/12685116
- DOI: https://doi.org/10.5281/zenodo.12685116
- Version reviewed: v2, published 2024-07-01.
- Equipment: audio from an air compressor operating in a natural industrial environment; the record describes real machine recordings and fourteen unhealthy states.
- Data: the landing page lists WAV files and approximately 1.1 GB of files for this version.
- License: **not verified from the currently accessible record metadata**. Do not infer CC BY 4.0 from Zenodo's default license policy. Confirm the exact record rights and any archive-level terms before use.
- Label caveat: the landing page exposes normal_id_* and anomaly_id_* filenames, but does not map each anomaly ID to a confirmed mechanical fault. A related 2025 study describes mixing industrial grinding, squealing, and banging noises with healthy compressor sounds at varied SNR. Preserve these as acoustic anomaly/noise examples, not confirmed internal compressor failures.
- Intended use: healthy-vs-anomalous detection and open-set evaluation; not named-fault diagnosis until labels are independently mapped.

### 3. DCASE 2024 — AirCompressor subset

- Evaluation record: https://zenodo.org/records/11363076
- Additional training record: https://zenodo.org/records/11259435
- Equipment categories include AirCompressor alongside eight other machine types.
- Labels: normal/anomalous machine sounds; these are not named mechanical fault diagnoses.
- License: CC BY-NC-SA 4.0, explicitly stated by the Zenodo records. This is non-commercial research data; do not use it in a commercial product or distribute a model trained on it commercially without obtaining separate permission or confirming an applicable rights basis.
- Intended use: non-commercial anomaly-detection research and domain-generalization experiments after the AirCompressor subset and file structure are verified.

## 4. Hitachi — MIMII Dataset

- Record: https://zenodo.org/records/3384388
- DOI: https://doi.org/10.5281/zenodo.3384388
- Equipment: industrial valves, pumps, fans, and slide rails; the dataset contains normal and anomalous sounds, recorded with an eight-channel microphone array at 16 kHz.
- License: Creative Commons Attribution-ShareAlike 4.0 International (CC BY-SA 4.0), as stated by Zenodo.
- Scale: the Zenodo record lists approximately 100.2 GB of files.
- Intended use: auxiliary experiments for background-noise robustness, general anomaly detection, and transfer learning. It is **not compressor-specific** and must not be used to claim compressor fault classification performance.
- Baseline: https://github.com/MIMII-hitachi/mimii_baseline/

## Ingestion gates

Before any source is imported into a training run:

1. Record the exact source URL, version/record ID, access date, citation, and license.
2. Review any archive-level license or terms; a landing-page license is not a substitute for terms inside a third-party archive.
3. Keep original files outside Git history. Store only manifests, metadata, scripts, and small permitted examples in this repository.
4. Compute SHA-256 for every imported recording and preserve the source-relative filename.
5. Determine whether labels identify a verified mechanical fault, a generic anomaly, or an unknown state. Never convert an anomaly ID into a fault name by guessing.
6. Establish physical-machine and recording-session identifiers. If those identifiers are unavailable, document the limitation and do not claim a leakage-proof test split.
7. Keep each physical machine entirely within one train, validation, or test split. Report class balance and group counts after splitting.

## First supervised raw-audio baseline

The repository now contains `compressor-dataset iitk-audio-benchmark`. It reads the official 1,800 WAV recordings (not the 320-row Parquet test split), validates mono 16 kHz / 50,000-frame files, extracts 64-band Log-Mel summaries (mean, standard deviation, 10th and 90th percentiles), and trains an RBF-SVM for the eight source-folder states. It reports a stratified holdout grouped by exact WAV SHA-256, 5-fold grouped macro-F1 on the training partition, balanced accuracy, per-class precision/recall/F1, and a confusion matrix. The grouped split prevents exact byte-identical WAV files crossing partitions, but it is still exploratory: there is one physical compressor and no session IDs, so it cannot establish performance on unseen machines or independent sessions. The generated model and report are CI artifacts, not committed raw data.

Run after reviewing the archive license:

```bash
pip install -e ".[research-audio]"
compressor-dataset iitk-audio-benchmark \\
  --dataset-root ./AirCompressorDataset \\
  --output-dir ./artifacts/iitk_audio \\
  --license "IITK Air Compressor Dataset license.txt (BSD-2-Clause-style)" \\
  --license-reviewed
```

## First IITK Log-Mel run — grouped evaluation result

The official-archive training run completed on all 1,800 WAV recordings. The benchmark now uses stratified grouping by exact WAV SHA-256 for both the 20% holdout and the 5-fold training cross-validation. The audit found 1,800 unique file hashes and zero byte-identical duplicate recordings. The resulting split contained 1,440 training recordings and 360 test recordings (45 per class).

The 64-band Log-Mel summary + RBF-SVM produced:
- Accuracy: **0.9972**
- Balanced accuracy: **0.9972**
- Macro-F1: **0.9972**
- Grouped 5-fold training CV Macro-F1: **1.0000 ± 0.0000**
- Test errors: **1 of 360 recordings** (one non-return-valve sample was classified as leaking-inlet-valve; the other 359 were correct)

The model and JSON report are available in the `iitk-logmel-audio-baseline` artifact from CI run #461: https://github.com/OmarSamehMahmoud/Comperssor_Fault_Detection/actions/runs/49170996540/artifacts/16700301453

**Interpretation warning:** exact-hash grouping prevents byte-identical recordings from crossing partitions, but it does not detect near-duplicates or shared acquisition sessions. All recordings still come from one physical compressor, with no published session IDs or microphone-position metadata. Near-duplicate audio content has not yet been screened, so the one-sample error and high scores should be independently reproduced. These scores therefore remain exploratory within-dataset results; they do not establish generalization to independent sessions, unseen compressors, other compressor families, or field installations. Obtain independently recorded machines and session metadata before treating this as validated diagnostic performance.

## Current decision

The IITK archive is the preferred first named-fault compressor benchmark, subject to checking its archive license and provenance. The Zenodo 2024 air-compressor record is useful for acoustic anomaly/noise detection, but its anomaly IDs are not named internal faults and its exact license must be verified. DCASE 2024 AirCompressor subsets are non-commercial research candidates only. MIMII is auxiliary only. The official IITK archive is downloaded transiently by the CI audit/training workflow; raw recordings are not committed to the repository or redistributed by it.
