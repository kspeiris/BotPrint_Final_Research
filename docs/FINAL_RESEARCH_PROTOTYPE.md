# Final research prototype integration

The local prototype has three distinct evidence paths:

1. The consent-first SDK sends behavioural events to the loopback Python service.
2. The frozen V2.2 model produces session-level Human-versus-Bot behavioural evidence.
3. The statistical temporal engine analyses comparable sessions across the shared ISO clock.

The third path is not gated by the second. This reflects the final independent validation finding that V2.2 produced no coordinated-session predictions on the final workload. The dashboard therefore shows ML outcome, temporal score, candidate group and evidence availability as separate fields.

## Start and verify

```sh
npm run build
npm run start:live
```

The launcher binds only to loopback:

- Dashboard: `http://127.0.0.1:5173`
- Consent-first SDK demo: `http://127.0.0.1:5174`
- Python research service: `http://127.0.0.1:8010`

Research mode is opt-in:

```sh
./.venv/bin/python -m research_engine.server --port 8010 --research-demo
curl http://127.0.0.1:8010/api/health
curl http://127.0.0.1:8010/api/research/coordination
```

Without `--research-demo`, the normal ML and telemetry routes remain available but research routes return `403`. This prevents an accidentally enabled experimental detector from being mistaken for production behaviour.

## Frozen policy

The adapter validates the candidate freeze and policy metadata at startup. The current research operating point is:

- ISO timestamp clock audit required for both sessions;
- 100 ms timestamp-bucket candidate index;
- statistical temporal score threshold `0.85`;
- complete-link graph grouping;
- ML is supporting session evidence, not a mandatory gate;
- production mode is `false`.

No model is retrained, no historical dataset is changed, and live predictions are not used as ground-truth labels.

## Final measurements

The final fresh independent validation contains 240 automated sessions, 15,057
real SDK events and 28,680 unrestricted pairs. Candidate B recall and F1 were
both `0.0000`; Candidate C recall/F1 were `0.1246`/`0.0564`; the statistical
temporal comparator recall/F1 were `0.0957`/`0.1692`. No candidate satisfied
the frozen promotion criteria. These are research measurements, not production
guarantees. Genuine-human generalisation remains unavailable.

The dashboard's Model evaluation and Performance pages load these saved JSON reports, while Overview, Live sessions, Coordination, Fingerprints and SDK integration use the current local SQLite backend when live mode is selected.

## Tests

```sh
./.venv/bin/python -m unittest discover -s tests/research_engine -v
npm test
python dashboard/tests/live_integration.py
python dashboard/tests/live_all_pages.py
python scripts/coordination_demo.py --output benchmarks/dashboard/coordination_demo_latest --backend-port 8011 --group-size 3
```

The browser integration command requires Playwright Chromium and the three local services. It must be run against a clean local-only environment. The Node receiver on port 8000 is not the research backend.

## Dashboard provenance and coordination demonstration

The complete live-page audit is documented in
[`DASHBOARD_AUDIT.md`](DASHBOARD_AUDIT.md), with metric-level source mappings
in [`DASHBOARD_DATA_PROVENANCE.json`](DASHBOARD_DATA_PROVENANCE.json). The
isolated multi-page Chromium demonstration is documented in
[`COORDINATION_DEMO.md`](COORDINATION_DEMO.md).
