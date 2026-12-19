# Dataset and Recording Policy

## Required metadata

For each recording, capture:

- compressor family and exact make/model when known;
- pseudonymized machine identifier, operating state, RPM, load, pressure, and settings;
- verified condition / fault label, inspection evidence, and label confidence;
- microphone model, placement, distance, orientation, gain, sample rate, bit depth, and recording date;
- room / ambient noise notes and whether other machines were operating.

## Data handling

- Preserve original recordings; store derived and filtered versions separately.
- Do not commit large raw audio files, private recordings, or proprietary factory data without explicit permission.
- Use GitHub Releases or approved dataset hosting for distributable artifacts, with checksums and license/attribution.
- Keep a manifest (CSV/JSON) linking sample IDs to metadata and split assignment without exposing sensitive identifiers.
- Respect original dataset licenses and research-use restrictions.

## Train / validation / test split

Split by physical machine and recording session where feasible. Adjacent windows from one recording must not be distributed across train and test. Keep a final untouched test set.

## Label quality

Use labels such as healthy, a verified named fault, unknown, and uncertain. A sound anomaly is not automatically a confirmed mechanical fault. Record how labels were established (inspection, teardown, maintenance report, sensor evidence).


## Dataset Manager

The repository provides a JSON manifest schema at `schemas/dataset_manifest.schema.json` and a copyable template at `examples/dataset_manifest.template.json`.

Install the project in editable mode, then use:

```bash
# Inspect audio files without loading full recordings into memory
compressor-dataset inspect ./data/my_dataset --output ./reports/dataset-inspection.json

# Assign whole physical machines to reproducible splits
compressor-dataset split ./data/manifest.json --output ./data/manifest.split.json --seed 42
```

The Python API is available from `compressor_ai.datasets`:

- `inspect_dataset(root)` reports readable audio count, duration, sample-rate/channel distributions, and file errors.
- `inspect_audio(path)` reads file metadata through libsndfile.
- `sha256_file(path)` computes a streaming SHA-256 checksum.
- `validate_record(record)`, `load_manifest(path)`, and `save_manifest(records, path)` validate and manage JSON manifests. Use `load_manifest(path, dataset_root=root, verify_files=True)` to verify every referenced file and any recorded SHA-256 checksum.
- `assign_group_splits(records, seed=42)` keeps every recording from a physical `machine_id` in one split.

The splitter requires at least three distinct machine IDs and defaults to 70/15/15. It is deterministic for a fixed input order and seed, but it is a simple group-aware baseline rather than a stratified optimizer. Inspect class balance after splitting, especially for small datasets. Never use adjacent windows from a recording as independent split groups.

The inspection command does not infer compressor type, health, or fault labels. Populate labels only from documented evidence. A placeholder license in the template must be replaced with the exact verified license and attribution before redistribution.


## IIT Kanpur air-compressor import

The repository includes a guarded importer for the public IIT Kanpur single-stage reciprocating air-compressor archive. The importer expects the eight source folders: `Healthy`, `LIV`, `LOV`, `NRV`, `Piston`, `Flywheel`, `Riderbelt`, and `Bearing`. It validates either the original mono / 50 kHz / 5-second recording format or the MathWorks mono / 16 kHz / 3.125-second resampled format, computes SHA-256 for every recording, and creates a manifest with the source's seeded-state labels.

Before importing, obtain the archive from the official source, read its included `license.txt`, and verify that your intended use is permitted. The importer intentionally requires an explicit license identifier and operator confirmation; it does not guess the license or grant usage rights.

After reviewing the archive license, run:

```powershell
compressor-dataset import-iitk .\AirCompressorDataset --output .\datasets\iitk\manifest.json --license "EXACT_LICENSE_IDENTIFIER" --license-reviewed
compressor-dataset validate .\datasets\iitk\manifest.json --dataset-root .\AirCompressorDataset --verify-files
```

The source describes one physical compressor. All imported records therefore share one machine identifier. This dataset cannot provide a machine-disjoint train/validation/test split by itself, and a random recording split must not be presented as evidence of generalization to unseen machines. The public description also does not provide per-record session IDs or microphone placement, so those fields remain explicitly unknown. The seven folder labels are seeded operating states from the source, not independent maintenance/teardown reports for each file.


The official IIT Kanpur page links to the original archive and cites the Verma et al. (2016) paper. MathWorks documents a resampled 16 kHz / 3.125-second copy of the same 1,800-recording dataset. The importer accepts these two documented audio signatures but records the actual sample rate and frame count; it does not silently resample files. The CI audit downloads the official archive, verifies all 1,800 WAV headers and 225 files per class, captures the exact license text, and gates training on the expected BSD-style attribution/redistribution conditions.

For an initial supervised audio baseline, install `.[research-audio]` and run `compressor-dataset iitk-audio-benchmark` against the extracted official archive. The baseline uses 64-band Log-Mel statistics and an RBF-SVM over the eight source labels. Evaluation groups byte-identical WAV files by SHA-256 across the holdout and training-fold cross-validation. This still remains exploratory because all samples come from one physical compressor and session IDs are not published; exact-hash grouping cannot prevent near-duplicate or session leakage. Do not describe its scores as cross-machine generalization or deployment validation.


## IITK Hugging Face feature-table limitation

The companion dataset at https://huggingface.co/datasets/EitaNis/iitk-compressor-bearing publishes a `benchmark/test.parquet` table with 1,800 labelled rows of engineered spectral/statistical descriptors. This table is not the original waveform files and may only support a separately reported tabular-feature benchmark. The repository also exposes a distinct `raw/test.parquet` file (32.3 MB), but its schema and payload have not yet been independently inspected; do not treat it as raw audio until verified. Neither Parquet file should be passed to the WAV importer.

A 2026 follow-up study explains the apparent sample-rate discrepancy: the original 50 kHz / 5-second recordings were downsampled to 16 kHz with anti-alias filtering, yielding 50,000 samples over 3.125 seconds. The importer records 16 kHz as the actual rate of the distributed resampled WAVs and retains a provenance note distinguishing it from the original acquisition rate. Use 16 kHz for analysis of those WAV files; use 50 kHz only for the original 250,000-frame recordings. Cite Roy et al. (2026), DOI: https://doi.org/10.36001/IJPHM.2026.v17i1.4585.
