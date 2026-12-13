# DCASE 2024 AirCompressor benchmark

This is the first reproducible public-data experiment for the acoustic anomaly-screening path. It is intentionally limited to the DCASE **AirCompressor** machine type (described by the dataset authors as an air compressor with an air blow gun). It is not a dataset for all compressor designs.

## Data sources

- Training: [Zenodo record 11259435](https://zenodo.org/records/11259435), file `eval_data_AirCompressor_train.zip`, expected MD5 `70990359b788d61af1267da176ae0832`.
- Evaluation audio: [Zenodo record 11363076](https://zenodo.org/records/11363076), file `eval_data_AirCompressor_test.zip`, expected MD5 `5a4a326e864592be0e7125676dec46f8`.
- Evaluation labels: [official DCASE 2024 evaluator ground truth](https://github.com/nttcslab/dcase2024_task2_evaluator/blob/main/ground_truth_data/ground_truth_AirCompressor_section_00_test.csv).

The training archive contains 990 normal source-domain recordings and 10 normal target-domain recordings. The official evaluation audio contains 200 anonymized recordings; its filenames do **not** contain normal/anomaly labels. The pipeline therefore joins the files to the separate official ground-truth CSV by filename. It must never infer test labels from the WAV filename.

The recordings are single-channel audio clips (approximately 6–10 seconds). This aligns with the project's one-microphone workflow, but does not prove performance with the project's eventual microphone, mounting, room, or compressor population.

The Zenodo training dataset is licensed CC BY-NC-SA 4.0. Respect attribution, non-commercial, and share-alike requirements. Do not commit the archives or redistribute them from this repository.

## Run locally

Install the project, then run:

```powershell
python -m pip install -e .
python scripts/dcase_air_compressor.py --download
```

The script downloads the two archives, verifies their published MD5 checksums, extracts them safely, downloads the official ground-truth CSV, trains the healthy-only robust baseline, and evaluates it on the official 200-recording test set. Outputs are written to `artifacts/dcase2024/`:

- `dcase_air_compressor_model.json`
- `dcase_air_compressor_report.json`

A manual GitHub Actions workflow is available at **Actions → DCASE AirCompressor Research Benchmark → Run workflow**. It uploads the same outputs as a 30-day workflow artifact. Dataset audio is not uploaded.

## Method and interpretation

- Training uses normal recordings only.
- Features are RMS, peak amplitude, zero-crossing rate, spectral centroid, and spectral bandwidth.
- A robust median/MAD detector is fitted to training frames.
- One maximum frame-deviation score is produced per original recording. Frames are not split between train and test or counted as independent test samples.
- The decision threshold is calibrated from the 95th percentile of training-normal recording scores. Evaluation labels are not used to tune the threshold.
- The report includes recording-level ROC-AUC, precision, sensitivity/recall, specificity, F1, accuracy, and a confusion matrix.

**Important limitations:** this is a transparent classical baseline, not a deep-learning model. It screens for acoustic deviation; it does not identify named mechanical faults. The DCASE source/target domains are recording domains, not proof of distinct physical machines. The result must not be described as machine-disjoint generalization, validated field performance, or production readiness. A later real-world phase must collect healthy and independently confirmed fault recordings from multiple physical compressors, with one microphone and controlled operating-condition metadata.


## Log-mel autoencoder comparison

The optional research extra installs PyTorch:

```powershell
python -m pip install -e ".[research]"
python scripts/dcase_logmel_autoencoder.py --download
```

This experiment implements a DCASE-shaped MLP autoencoder using 128-bin log-mel power features, five-frame concatenation (640 input dimensions), and a 128-128-8 bottleneck architecture. The model is trained only on normal recordings and scored using mean reconstruction MSE per original recording. The decision threshold is calibrated from the 95th percentile of training-normal recording scores.

The implementation is inspired by the published DCASE baseline recipe but is independently implemented, not a verbatim port of the organizers' code. Its report and `dcase_logmel_autoencoder.pt` checkpoint are separate from the classical baseline.

Two scoring modes are evaluated side by side:

- **Simple AE (MSE):** mean reconstruction MSE across the five-frame windows of each original recording.
- **Selective Mahalanobis:** compute reconstruction residuals after training; estimate separate regularized 128 × 128 mel-bin residual covariance matrices from normal source- and target-domain recordings; aggregate each recording's residual vectors across all five-frame contexts, compute the DCASE pairwise-mean Mahalanobis score (equivalent to the quadratic form of the mean residual vector), then use the lower source/target score. The precision matrices are saved in `dcase_logmel_mahalanobis_precision.npz`.

Both thresholds are calibrated using the 95th percentile of training-normal recording scores. Evaluation labels are used only for final metrics, never for fitting the model, covariance matrices, or thresholds. The target-domain covariance is estimated from only ten normal recordings in this dataset, so its stability must be treated cautiously. The initial experimental implementation used a 5 × 5 temporal covariance and did not match the official baseline's 128-bin mel-axis covariance layout or recording-level score aggregation; its metrics are superseded and must not be used as the corrected result. The corrected benchmark completed on 2026-12-13 using separate 128 × 128 source/target covariance matrices. Results on the 200-recording evaluation set: Simple AE (MSE) ROC-AUC 0.4555, precision 0.2500, recall 0.0300, specificity 0.9100, F1 0.0536, accuracy 0.4700 (TN=91, FP=9, FN=97, TP=3); Selective Mahalanobis ROC-AUC 0.5114, precision 0.2273, recall 0.0500, specificity 0.8300, F1 0.0820, accuracy 0.4400 (TN=83, FP=17, FN=95, TP=5). The classical robust baseline remains ROC-AUC 0.37835, recall 0.09, specificity 0.94. These results show only modest ranking performance and poor recall at the training-normal 95th-percentile thresholds; none of the methods is suitable for field deployment or fault diagnosis. The source/target labels identify DCASE recording domains, not verified physical compressor identities.

Compare ROC-AUC and the same recording-level classification metrics without tuning on evaluation labels. See the [official DCASE Task 2 baseline description](https://dcase.community/challenge2024/task-first-shot-unsupervised-anomalous-sound-detection-for-machine-condition-monitoring) and [2024 challenge paper](https://zenodo.org/records/13871309).
