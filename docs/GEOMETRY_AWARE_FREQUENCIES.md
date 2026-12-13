# Geometry-Aware Frequency Signatures

The `POST /api/v1/frequency-signatures/calculate` endpoint calculates theoretical reference frequencies from measured shaft speed and explicitly supplied component geometry.

Supported calculations:
- Shaft rotation: RPM / 60.
- Rolling-element bearing FTF, BPFO, BPFI and BSF from rolling-element count, rolling-element diameter, pitch diameter, contact angle and associated shaft RPM.
- Blade/vane/lobe/impeller passing from a verified rotating-element count and shaft RPM.
- Gear mesh from verified tooth count and the gear shaft RPM.

Example request:

```json
{
  "rpm": 1800,
  "bearing": {
    "rolling_element_count": 8,
    "rolling_element_diameter_mm": 10.0,
    "pitch_diameter_mm": 50.0,
    "contact_angle_deg": 0.0
  },
  "passing_element_count": 6,
  "gear_mesh": {"tooth_count": 24, "shaft_rpm": 900}
}
```

All returned values are theoretical references in Hz. They are not peaks detected in an audio recording and cannot confirm bearing damage, gear damage, or another fault. No generic frequency, tolerance, gear ratio, or missing geometry is inferred. RPM must correspond to the shaft associated with the supplied geometry. Real components can deviate from ideal formulas due to slip, load, clearance, installation and speed variation. Any comparison against measured spectra needs documented context and an explicitly justified tolerance; the API intentionally applies no universal peak-matching threshold.

This feature is research/engineering support only, not a validated diagnosis, protective alarm, or trip function.
