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
