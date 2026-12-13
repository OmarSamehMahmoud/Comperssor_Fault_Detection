# Compressor Fault and Abnormal-Sound Taxonomy

The platform separates (A) acoustic anomaly detection from (B) named fault diagnosis. An abnormal sound is evidence that something changed; it is not, by itself, proof of a specific mechanical or electrical failure.

## 1. Candidate fault groups

| Group ID | Candidate condition | Possible acoustic manifestations | Important limitation |
|---|---|---|---|
| bearing_damage | Rolling-element bearing damage / wear | Tonal or impulsive components, modulation, rising high-frequency energy | Confirmation may require vibration, temperature or teardown. |
| bearing_lubrication | Bearing lubrication starvation / degradation | Squeal, friction noise, changing high-frequency content | Similar signatures can arise from other rubbing contacts. |
| rotor_contact | Rotor, piston, vane or scroll contact / rubbing | Scraping, cyclic rubbing, metallic contact | Mechanism-specific; never share a classifier blindly across families. |
| shaft_misalignment | Shaft / coupling misalignment | Rotational harmonics, periodic modulation, vibration-coupled sound | Acoustic evidence alone is not definitive. |
| rotor_imbalance | Rotating assembly imbalance | Rotation-related tonal modulation and vibration-coupled sound | Requires speed context; confirm with vibration where possible. |
| looseness | Mechanical looseness / structural resonance | Rattling, impacts, resonant bands | Installation and enclosure can create similar sounds. |
| valve_fault | Suction / discharge / check valve fault | Abnormal impacts, leakage hiss, altered pulsation | Especially relevant to reciprocating and diaphragm machines. |
| leakage | Gas / air / refrigerant leak | Hiss or broadband turbulent noise | Refrigerant leak detection requires approved leak-sensing methods; audio is not a safety detector. |
| flow_restriction | Blockage / restriction / abnormal flow | Changed flow noise, tonal components, pulsation | Needs pressure/flow context to distinguish causes. |
| surge_stall | Surge / rotating stall / unstable flow | Low-frequency oscillation, bursts, fluctuating broadband noise | Primarily relevant to dynamic compressors; use process measurements. |
| cavitation_like | Cavitation / liquid ingestion / liquid-ring disturbance | Broadband crackling / irregular impacts | Acoustic similarity is not confirmation of cavitation. |
| gear_damage | Gear / timing gear wear or damage | Gear-mesh tones, sidebands, periodic impacts | Requires gearbox and speed metadata. |
| belt_coupling | Belt, pulley or coupling degradation | Squeal, chirp, slap, periodic impacts | Check drive architecture before diagnosis. |
| motor_electrical | Motor electrical / electromagnetic abnormality | Hum, tonal sidebands, speed/load-dependent components | Audio-only diagnosis is low-confidence; current/voltage tests are recommended. |
| motor_bearing | Motor bearing condition | Similar to bearing-related acoustic patterns | Separate motor bearing from compressor-element bearing only with supporting evidence. |
| overheating | Overheating / thermal stress | Sometimes increased friction, fan noise or changed operating sound | Temperature sensor is required for reliable thermal diagnosis. |
| lubrication_system | Oil pump / oil circulation / oil starvation issue | Pump noise, friction and secondary contact noise | Oil pressure/temperature data materially improves diagnosis. |
| mounting_resonance | Mounting, foundation or enclosure resonance | Narrow resonant peaks, amplified harmonics | May be an installation issue rather than an internal compressor fault. |
| abnormal_start_stop | Abnormal start, stop or cycling behavior | Unusual transient, delayed build-up, repeated short cycles | Needs state/event context and often controller logs. |
| foreign_object | Foreign object / debris / contamination | Irregular impacts, scraping, rattling | Requires inspection; do not infer object identity from audio. |

## 2. Unknown and open-set sound outcomes

The inference contract must support these outcomes independently of known fault labels:

- `healthy_like`: within the validated healthy envelope for the selected family and operating condition.
- `known_abnormal`: abnormal and similar to a validated known-fault class.
- `unknown_abnormal`: abnormal but not sufficiently similar to any validated known-fault class.
- `out_of_distribution`: audio/context differs materially from the training domain.
- `insufficient_audio_quality`: clipping, silence, low signal-to-noise ratio, unsupported format or inadequate duration.
- `insufficient_context`: family, operating condition or acquisition metadata required by the selected model is missing.
- `inconclusive`: evidence is mixed or confidence is below the decision threshold.

Never map `unknown_abnormal` to a guessed named fault.

## 3. Evidence levels

- Level 0 — Acoustic observation: measured sound/features changed.
- Level 1 — Anomaly: validated detector flags deviation from a matched healthy baseline.
- Level 2 — Candidate diagnosis: validated classifier proposes a known fault with calibrated confidence.
- Level 3 — Confirmed diagnosis: independent inspection or corroborating measurements support the fault.

The UI must label candidate diagnoses as candidates until independently confirmed.

## 4. Required evaluation

For anomaly detection, report sensitivity/recall, specificity, false alarms per operating hour, event-level detection delay, and performance by compressor family and operating condition.

For known-fault classification, report per-class precision, recall, F1, confusion matrix, calibration, and the unknown-rejection rate. Report machine/session-separated holdouts; do not split adjacent windows from one recording across train and test.

Evaluate noise robustness, microphone changes, distance/placement, speed/load changes, start-up/shutdown transients, and domain shift.

## 5. Safety boundary

The system is an inspection and maintenance decision-support tool. It must not replace pressure protection, gas/refrigerant leak detectors, electrical protection, temperature trips, vibration protection, or manufacturer safety procedures. Audio alerts must not be presented as certified safety alarms.
