# Industrial review alerts

## Purpose

The alert engine turns a persistent acoustic-deviation *candidate* into a human-review event. It does not diagnose a mechanical fault, certify machine health, or create a production safety alarm.

## Automatic event rule

A screening creates an event only when all of the following are true:

1. The audio passes the screening quality gate.
2. A registered baseline matches the compressor family and operating condition.
3. The request is linked to a registered asset using `asset_id`.
4. The baseline result sets `persistence_candidate` to `true`.

The event title is deliberately generic: **Persistent acoustic deviation — review required**. The description includes the flagged-frame ratio and longest consecutive flagged-frame run when those values are present. It does not assign a fault label.

## Deduplication and lifecycle

The deduplication key is the combination of asset, model, and operating condition. If a matching event is still open, acknowledged, or investigating, another qualifying screening updates that event's `occurrence_count`, `last_seen_at`, and `source_screening_id` instead of creating a duplicate. The response indicates whether the event was deduplicated.

When an event is resolved, a later qualifying screening can create a new event. Events remain reviewable through the existing lifecycle:

- `open`
- `acknowledged`
- `investigating`
- `resolved`

## API

- `POST /api/v1/audio/score`: returns `generated_event` when an event is created or updated; otherwise it is `null`.
- `GET /api/v1/events`: lists events; optional `status` and `limit` filters.
- `PATCH /api/v1/events/{event_id}`: changes the review status.
- `GET /api/v1/screenings/{screening_id}`: retrieves the screening evidence linked by `source_screening_id`.

## Operational limitations

- A persistence candidate is a research screening signal, not a validated alarm threshold.
- Deduplication is intentionally event-state based; it does not implement a time-based cooldown or automatic escalation.
- An event is generated only for screenings linked to an asset. Unassigned recordings remain screening results and do not create asset alerts.
- Environmental noise, microphone movement, load changes, speed changes, and installation differences can cause acoustic deviations. These must be controlled and evaluated before field deployment.
- Operators must review the evidence and operating context. Do not interpret an event as a confirmed bearing, valve, lubrication, or other fault.
- Production deployment requires machine/session-disjoint validation, false-alarm and missed-event analysis, site acceptance testing, and a documented operator response procedure.
