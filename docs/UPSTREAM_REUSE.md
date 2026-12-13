# Upstream Repository Reuse and Adaptation Plan

This project uses selected public repositories as engineering references. It does not blindly merge their datasets, labels, trained weights, or code. Each upstream source must pass code-quality, compatibility, provenance, and license review before code is copied or adapted.

## Repositories reviewed

| Repository | Useful contribution | What must change for compressor use | Reuse decision |
|---|---|---|---|
| [AbdullahSa03/acoustic-engine-fault-detection](https://github.com/AbdullahSa03/acoustic-engine-fault-detection) | FFT/amplitude spectrum, OpenL3/VGGish/Wav2Vec embeddings, feature/model comparison, noise augmentation. | Replace electric-engine labels and IDMT-ISA dataset with compressor-family data. Re-run all experiments with machine/session-level splits. | Research reference for feature-extractor and benchmark adapters. Repository currently has no declared license; do not copy source code or weights until clarified. |
| [adityakumar45127/EchoSense-AI-Audio-Based-Predictive-Maintenance-Using-CNN-Autoencoder](https://github.com/adityakumar45127/EchoSense-AI-Audio-Based-Predictive-Maintenance-Using-CNN-Autoencoder) | Mel-spectrogram pipeline, supervised CNN + healthy-only autoencoder, Streamlit inference dashboard, REST API concept. | Its demonstrated data is MIMII fan audio, not compressor audio. Rebuild the training pipeline around compressor manifests and treat unknown faults as anomaly/unknown. Re-evaluate thresholds and metrics. | Architecture and experiment reference. No declared license found in repository metadata; no code/weight copying until permission/license is clear. |
| [MuhammadSarimUmer/Pump-Acoustic-Anomaly-Detection](https://github.com/MuhammadSarimUmer/Pump-Acoustic-Anomaly-Detection) | Compare handcrafted acoustic features / classical ML against deep learning for pump anomaly detection. | Pump is not a compressor. Use only as a methodological comparison; retrain and validate on compressor recordings. | Research reference; repository metadata currently shows no declared license. |
| [julianromero02/audio-pump-anomaly-detection](https://github.com/julianromero02/audio-pump-anomaly-detection) | Pump acoustic preprocessing and anomaly-research ideas. | Confirm data origin, file contents, dependencies, and evaluation protocol. Replace pump-specific assumptions with compressor equipment profiles. | Review candidate only. Repository is large and metadata currently shows no declared license; do not import wholesale. |
| [gabozan/echosense](https://github.com/gabozan/echosense) | End-to-end acoustic monitoring structure: microphone capture, edge service, FastAPI, data ingestion, dashboard, and telemetry. | Replace campus/environmental sound classes with compressor monitoring, industrial asset inventory, event history, and maintenance workflows. | Architecture reference; inspect individual components and license before any code reuse. |

## Adaptation principles

1. Reuse ideas and independently implement compatible modules first. Do not copy model checkpoints or dataset artifacts.
2. Keep upstream attribution and exact commit/version records for any code that is later imported.
3. Verify the source repository license before copying any source file. A public GitHub repository is not automatically open-source.
4. Do not reuse published accuracy numbers as compressor performance claims.
5. Keep machine IDs, sessions, operating states, and compressor family metadata in every experiment.
6. Train distinct family-aware models where evidence supports them; use an explicit unknown/anomaly outcome for unsupported families or faults.

## Target model portfolio

- Signal-quality gate: clipping, silence, duration, sample-rate and channel checks.
- Classical baseline: RMS, peak, ZCR, spectral statistics, MFCC/log-Mel, and calibrated classical models.
- Learned embeddings: evaluate OpenL3 or other audio encoders only after dependency, license, and domain validation.
- Healthy-only anomaly detection: autoencoder and/or embedding-distance model per compressor family and operating state.
- Supervised diagnosis: CNN/CRNN or embedding + classifier for named fault classes with reliable labels.
- Open-set gate: reject low-confidence or out-of-distribution examples as unknown; never force a fault label.
- Model comparison: all candidates evaluated on the same machine/session-separated benchmark.

## Current implementation status

The repository currently contains an explainable signal-feature baseline and a robust healthy-baseline detector. The above model portfolio is a plan, not a claim that those models have already been trained or validated.
