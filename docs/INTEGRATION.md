# Integration contract — v0.2.0

Current implemented paths:

- Engineering fixture: independent demo website → standalone SDK → local Node.js HTTP receiver (memory only).
- Research mode: independent demo website → standalone SDK → Python SQLite backend → frozen V2.2 session evidence plus separate statistical temporal coordination evidence → live dashboard.

The research mode is enabled only with `python -m research_engine.server --research-demo` or `npm run start:live`. The dashboard never silently falls back to fixture values when the live backend fails. The CSV audit is local, independent and does not train or run a model.

Production architecture: not implemented. The current Python service is a loopback research prototype, not a production deployment.

The selected research architecture is:

```text
SDK → SQLite ingestion → fingerprint extraction → frozen V2.2 ML evidence
                              └──────────────→ statistical temporal evidence → complete-link candidates
```

ML evidence is session-level. Statistical evidence is cross-session. A statistical candidate is allowed even when the ML result is `Human`; hard-gating and soft fusion remain experimental comparisons in the validation artifacts.

Proposed future read endpoints (not currently served):

| Endpoint | Purpose |
|---|---|
| GET /api/v1/summary | Counts, active sessions, candidate groups |
| GET /api/v1/sessions | Filtered, paginated sessions and predicted class |
| GET /api/v1/sessions/{id}/fingerprint | Feature values, units, schema version and missingness |
| GET /api/v1/groups | Predicted candidate groups with evidence |
| GET /api/v1/groups/{id}/similarity | Pairwise scores and window |
| GET /api/v1/evaluation | Validated evaluation metrics and provenance |
| GET /api/v1/performance | Measured latency, CPU, memory and sample count |
| GET /api/v1/stream | Optional server-sent events |

Use Human, Individual bot, Coordinated bot and Observing as dashboard display values; observing is an operational state, not an additional ML ground-truth class. Ground truth is separate experimental metadata. A result should include timestamp, model version, evidence window, score interpretation, feature availability and data provenance. Never mix synthetic and actual metrics. Missing evidence must remain unavailable, not zero. Group IDs in dashboard are predicted identifiers, not training inputs. No real participant data or raw key values should be sent to the engineering receiver. Measure actual end-to-end latency separately from processing time.
