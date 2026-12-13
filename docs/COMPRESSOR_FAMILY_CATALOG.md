# Universal Compressor Family Catalog

This catalog defines the equipment families used by the platform's profile and model-routing layer. It is a taxonomy, not a claim that one acoustic model can diagnose every listed machine.

## Supported family identifiers

| ID | Family | Common examples | Acoustic monitoring notes |
|---|---|---|---|
| reciprocating | Reciprocating / piston | Industrial piston, refrigeration, hermetic refrigerator, reciprocating HVAC | Pulsation and cyclic impacts; operating speed and load strongly affect signatures. |
| rotary_screw | Rotary screw | Oil-injected and oil-free screw compressors | Rotor mesh, bearing, gear and oil-system noise; compare at matched load/speed. |
| rotary_vane | Rotary vane | Sliding-vane air and refrigeration compressors | Vane contact, slot wear, lubrication and pulsation signatures. |
| scroll | Scroll | HVAC, heat-pump and refrigeration scroll compressors | Orbiting/fixed scroll contact, bearing and drive signatures; inverter speed matters. |
| centrifugal | Centrifugal | Process, HVAC and large industrial compressors | Flow-related broadband noise, surge/stall signatures and high-speed bearing/gear noise. |
| axial | Axial | Specialized process and turbomachinery stages | Blade-pass and aerodynamic signatures; requires suitable bandwidth and installation. |
| diaphragm | Diaphragm | Gas, chemical and high-purity service | Diaphragm cycling, valve impacts and leakage-related changes. |
| liquid_ring | Liquid ring | Vacuum and process gas service | Liquid-ring interaction, cavitation-like noise, seal and bearing signatures. |
| roots_lobe | Roots / lobe | Positive-displacement blowers and compressor packages | Lobe-pass, timing-gear, bearing and pulsation signatures. |
| dynamic_other | Other dynamic compressor | Mixed-flow and other specialized designs | Must be profiled and validated before assigning a family model. |
| positive_displacement_other | Other positive-displacement compressor | Specialized mechanisms not listed above | Use unknown-family baseline until a validated profile exists. |

## Independent equipment attributes

Family alone is not enough to select a diagnostic model. Each asset should also record, when known:

- Application: air, refrigeration, HVAC, process gas, vacuum, automotive.
- Construction: hermetic, semi-hermetic, open-drive, packaged.
- Drive: fixed-speed, variable-speed / inverter, belt, direct, gearbox.
- Stage count: single-stage or multi-stage.
- Rated and observed speed, load/pressure range, capacity and operating mode.
- Microphone type, mounting position, distance, orientation and sample rate.
- Ambient noise, enclosure state and nearby equipment.

The application and construction fields are descriptors; they do not replace the mechanism family identifier.

## Model routing policy

1. Resolve the asset's mechanism family and operating condition.
2. Select only a model whose metadata matches that family, supported condition and audio acquisition profile.
3. Run family/condition healthy-baseline anomaly screening.
4. Run a known-fault classifier only if an eligible, independently evaluated classifier exists.
5. If the sound is outside the training distribution or confidence is insufficient, return `unknown_abnormal` / `requires_investigation`; never force the nearest known fault.
6. If family or operating condition is missing, return `insufficient_context` or use a clearly marked generic screening model.

## Coverage states

- `catalogued`: family is represented in the equipment catalog.
- `data_available`: relevant recordings have been registered.
- `baseline_trained`: a healthy baseline artifact exists.
- `anomaly_evaluated`: independent holdout evaluation passed the configured gates.
- `fault_classifier_trained`: labeled fault model exists.
- `fault_classifier_evaluated`: per-class evaluation passed review.
- `field_validated`: validated on representative real assets and documented operating conditions.

A catalog entry is not evidence of model coverage. The dashboard and API must expose these states separately.


## Unclassified equipment

Use `unclassified_compressor` when a source confirms that a recording is from a compressor but does not provide enough information to identify its mechanism. This identifier is for metadata and anomaly research only; it must not be routed to a family-specific fault classifier.
