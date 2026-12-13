# Asset Profiles and Dataset Ingestion

## Asset profile API

List the supported mechanism families:

```http
GET /api/v1/compressor-families
```

Register an asset using a catalog family identifier (not a free-form display name):

```json
{
  "name": "Plant compressor A",
  "compressor_family": "rotary_screw",
  "manufacturer": "Example OEM",
  "model": "Model X",
  "application": "industrial_air",
  "construction": "oil_injected",
  "drive_type": "variable_speed",
  "stage_count": 2,
  "rated_speed_rpm": 3600,
  "microphone_type": "measurement_microphone",
  "microphone_position": "drive_end_bearing",
  "microphone_distance_m": 0.25,
  "sample_rate_hz": 48000
}
```

Fields are optional unless the API schema says otherwise. Collect speed, load, pressure, microphone position and ambient-noise notes whenever possible: the same machine can sound different at different operating points.

The API migrates existing SQLite asset tables by adding the profile columns. Existing assets are retained. Family IDs are validated against the machine-readable family catalog.

## Dataset manifest validation

Each immutable source recording gets one manifest row. Keep source attribution and license information, use pseudonymous machine/session identifiers, and record compressor family, operating state, fault label evidence, acquisition details and SHA-256.

Validate manifest metadata and family identifiers:

```powershell
compressor-dataset validate .\datasets\my_dataset\manifest.json
```

Also verify every referenced audio file and any supplied checksum:

```powershell
compressor-dataset validate .\datasets\my_dataset\manifest.json --dataset-root .\datasets\my_dataset --verify-files
```

Only use datasets after verifying their actual license and permitted use. A placeholder license is rejected. A valid manifest does not imply that the dataset labels are correct or that a model is validated.

## Split discipline

Use machine-disjoint splits, not random audio-window splits. Keep recordings from the same physical machine in one split; where machine identifiers are unavailable, use the most conservative available group such as a recording session and explicitly document the limitation. Do not allow near-duplicate clips or adjacent windows from the same source recording to leak across train, validation and test.

## Current scientific boundary

The API currently registers assets and exposes family metadata. It does not yet route inference to trained family-specific models. The coverage flags are deliberately false until datasets, baselines, independent evaluation, and field evidence exist. No named diagnosis should be emitted by the acoustic feature endpoint.
