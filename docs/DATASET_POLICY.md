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
