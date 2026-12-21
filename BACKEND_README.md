# Local research inference backend

This repository now contains the explicitly enabled final research-mode adapter. It keeps frozen V2.2 session-level ML evidence separate from the statistically evaluated temporal coordination detector. Production detection remains disabled.

Install the research dependencies and run the service locally:

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -m research_engine.server --port 8010 --research-demo
```

The server binds to `127.0.0.1` only, verifies the trusted SHA-256 metadata, and loads the frozen model once at startup. It has no cloud dependency and does not accept uploaded model files. Implemented routes are `GET /api/health`, `GET /api/model/info`, `POST /api/events`, `POST /api/detect/session`, `POST /api/detect/batch`, `GET /api/sessions`, `GET /api/sessions/{session_id}`, `GET /api/coordination/candidates`, `GET /api/statistics`, `GET /api/research/coordination`, and `GET /api/research/sessions/{session_id}`. The research routes return HTTP 403 unless `--research-demo` is explicitly supplied. `/api/events` accepts either an array or `{ "events": [...] }`; events are validated atomically, duplicate EventIDs are idempotent, and conflicting IDs are rejected. Batch detection extracts all eligible fingerprints and invokes the model once for the batch. Missing or incomplete sessions return `Inconclusive`.

## Research-mode semantics

The live research snapshot uses the frozen final candidate policy from `validation/hybrid_refinement/candidate_freeze.json`: ISO-clock eligibility, a 100 ms timestamp-bucket candidate index, a 0.85 statistical threshold and complete-link grouping. Candidate discovery is telemetry-only and does not read labels, group IDs or task metadata.

The V2.2 model remains the session-level behavioural evidence source. A `Human` or `Individual Bot` ML result never suppresses a statistical temporal candidate. The dashboard labels ML output and coordination evidence separately; neither is presented as ground truth, a calibrated probability or an automatic enforcement decision.

The service uses a local SQLite file under `models/` for the demonstration stream. Events, fingerprints, model versions, processing timestamps, latency, and detection results survive restart. That store contains live local demo events, not historical research participants. `npm run start:live` starts the dashboard, demo website and Python service with research mode enabled.

The primary session response is the frozen V2.2 model. Coordination group IDs and pair evidence are supporting, unconfirmed statistical signals. A `Coordinated Bot` class prediction does not prove a coordinated group. Scores are uncalibrated internal model scores, not real-world probabilities. Final independent validation reports are served by the local dashboard from `validation/final_independent_01`; they are historical measurements and are never mixed into live counts.
