# BotPrint dashboard audit

Audit date: 2026-12-21

This audit covers the live research-console mode after the UI restoration. The
original fixture dashboard remains available through `Show original demo` and
is deliberately labelled `DEMO DATA`. Live mode is selected with `View live
data` and reads only from the loopback Python service and the saved report
artifacts listed in `DASHBOARD_DATA_PROVENANCE.json`.

## Page matrix

| Page | Live source | What is displayed | State | Verification |
|---|---|---|---|---|
| Overview | `/api/health`, `/api/statistics`, `/api/model/info`, `/api/sessions`, `/api/research/coordination` | Actual session/event/detection counts, independent ML outcomes, model checksum, recent sessions and coordination status | Complete | Chromium screenshot and live API run |
| Live sessions | `/api/sessions`, `/api/research/sessions/<id>` | Searchable real sessions, event counts, ML outcome, candidate group and a full-ID detail drawer | Complete | Chromium route audit and drawer implementation |
| Bot detection | `/api/statistics`, `/api/sessions` | Frozen V2.2 session-level outcomes and explicit separation from statistical evidence | Complete | Chromium screenshot and source review |
| Coordination | `/api/research/coordination` | Candidate discovery, threshold, 100 ms index, complete-link groups, accepted edges and actual graph | Complete | Chromium screenshot; no graph is rendered when no accepted group exists |
| Fingerprints | `/api/sessions`, `/api/research/sessions/<id>` | The four measured V2.2 interval inputs, units, missing-data policy and evidence availability | Complete | Chromium route audit and source review |
| Model evaluation | Phase 4C consolidated saved report | Candidate A/B/C and statistical comparator full-universe metrics, frozen B gates and explicit no-promotion decision | Complete | Phase 5 report adapter plus Chromium screenshot |
| System performance | Phase 4C consolidated benchmark report | B/C indexed versus exhaustive medians, pair counts, model sizes and traced allocation | Complete | Phase 5 report adapter plus Chromium screenshot |
| Dataset quality | Saved data-quality, V1, V3 and final reports plus `/api/statistics` | Separate dataset inventory, quality counts and current local observation counts | Complete | Report loading plus Chromium screenshot |
| SDK integration | `/api/health`, `/api/statistics`, `/api/research/coordination` | Loopback endpoint, consent-first SDK path, acknowledged telemetry and research configuration | Complete | Chromium screenshot and live-stack run |

## Important interpretation notes

* The local SQLite database is a demonstration store. It is not merged with
  historical validation databases and is not treated as participant data.
* Live ML outputs remain session-level behavioural evidence. They do not become
  coordination labels or ground truth.
* The current local database may contain no accepted groups. That is a valid
  completed analysis state, not a missing chart. The UI reports the analysis
  status and reason instead of fabricating a graph.
* Historical saved workloads remain separate. The final research consolidation
  uses the Phase 4C fresh snapshot: 240 automated sessions, 15,057 events and
  28,680 unrestricted pairs. No candidate qualified under the frozen gates.
* The frozen operating point remains statistical threshold `0.85`, timestamp
  index tolerance `100 ms`, complete-link grouping, and production disabled.

## Browser evidence

The all-pages audit generated these live-mode screenshots:

* `benchmarks/dashboard/live_overview.png`
* `benchmarks/dashboard/live_sessions.png`
* `benchmarks/dashboard/live_detections.png`
* `benchmarks/dashboard/live_coordination.png`
* `benchmarks/dashboard/live_fingerprints.png`
* `benchmarks/dashboard/live_models.png`
* `benchmarks/dashboard/live_performance.png`
* `benchmarks/dashboard/live_dataset.png`
* `benchmarks/dashboard/live_sdk.png`
* `benchmarks/dashboard/live_mobile_overview.png`

The machine-readable result is
`benchmarks/dashboard/LIVE_ALL_PAGES_REPORT.json`. The run checked all nine
headings, page content, colour-theme switching, fixture/live switching and
mobile horizontal overflow. It recorded no Playwright page errors or failed
requests.

## Audit command

With the local stack running:

```sh
python dashboard/tests/live_all_pages.py
```

The audit does not modify model files or historical datasets.
