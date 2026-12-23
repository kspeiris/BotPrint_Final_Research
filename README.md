# BotPrint

**A local research prototype for web behavioural fingerprinting and coordination-aware bot analysis.**

BotPrint brings together a consent-first browser SDK, a loopback Python research service, a local SQLite store, a statistical temporal coordination comparator, and a monitoring dashboard. The repository preserves the research trail from feature recovery through final independent validation.

> **Research status:** the software path is operational as a local demonstration. No detector passed the frozen Phase 4C promotion criteria. The prototype is not production-ready, genuine-human generalisation is unverified, and no output is an enforcement decision.

## What the system contains

| Area | Responsibility | Current status |
| --- | --- | --- |
| Browser collection | Standalone SDK collects consented interaction metadata in the local demo | Implemented for an engineering demonstration |
| Feature generation | Normalizes event timing into the four inputs used by the frozen V2.2 session model | Implemented; missing values remain unavailable |
| Session ML | Produces session-level behavioural evidence using the preserved V2.2 model | Runs locally; independent human generalisation is unavailable |
| Coordination analysis | Compares sessions with a timestamp-indexed statistical temporal method | Experimental comparator; no candidate was promoted |
| Monitoring | Shows live local telemetry, saved research measurements, and separate fixture screens | Implemented with explicit provenance states |

The original online collector and live Google Sheet are outside this repository’s runtime path and remain unchanged. Local demonstration events are not research-participant data.

## Architecture

```mermaid
flowchart LR
    Person[Local browser user] -->|affirmative consent| SDK[Standalone BotPrint SDK]
    SDK -->|event batches| API[Python research service<br/>127.0.0.1:8010]
    API -->|validated events and detections| DB[(Local SQLite)]
    DB --> FP[Behavioural fingerprint]
    FP --> ML[Frozen V2.2 session model<br/>behavioural evidence]
    DB --> TEMP[Statistical temporal analysis<br/>cross-session evidence]
    ML --> OUT[Separate, provisional evidence]
    TEMP --> OUT
    OUT --> DASH[Research dashboard<br/>127.0.0.1:5173]
    FIX[Clearly labelled fictional fixtures] --> DASH
    REPORTS[Saved research reports] --> DASH
    DEMO[Independent consent-first demo<br/>127.0.0.1:5174] --> SDK
```

The Node receiver on port `8000` serves the demo page’s SDK bundle and an isolated in-memory SDK contract fixture. In the live research demonstration, SDK event batches are sent to the Python service on port `8010`, where they are validated and persisted in SQLite. The dashboard does not silently replace unavailable backend values with fixture predictions.

### Evidence boundaries

```mermaid
flowchart TB
    subgraph Live[Actual local demonstration path]
        EVT[SDK event metadata] --> STORE[SQLite events]
        STORE --> SESSION[Session-level V2.2 output]
        STORE --> COORD[Statistical temporal candidate evidence]
        SESSION --> LIVEUI[Dashboard live mode]
        COORD --> LIVEUI
    end
    subgraph Saved[Historical research evidence]
        PHASE[Phase 1–5 reports and measurements] --> REPORTUI[Read-only research pages]
    end
    subgraph Demo[Fictional interface fixtures]
        FX[Illustrative values and groups] --> DEMOUI[Demo mode]
    end
    LIVEUI -. never treated as ground truth .-> LABEL[No malicious-intent label]
    REPORTUI -->|separate from current local sessions| DASHBOARD[Research console]
    DEMOUI --> DASHBOARD
```

The ML result describes an individual session. Temporal analysis describes evidence across sessions. Similarity, a model class, a candidate group, and malicious intent are not interchangeable claims. Candidate IDs and model scores are not ground truth or calibrated probabilities.

## Run the complete local application

### macOS or Linux

Requirements: Node.js 18 or later and Python 3.12. The project has no npm package dependencies.

```bash
cd /path/to/BotPrint
python3.12 -m venv .venv
./.venv/bin/python -m pip install --upgrade pip
./.venv/bin/python -m pip install -r requirements.txt
npm run build
npm run start:live
```

Keep the terminal open. `start:live` starts each missing service and reuses an already healthy local service. Press `Ctrl+C` to stop services started by that launcher. If a port is occupied by an unrelated or unhealthy process, inspect and stop it before retrying.

### Windows PowerShell

```powershell
cd C:\path\to\BotPrint
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
$env:BOTPRINT_PYTHON = "$PWD\.venv\Scripts\python.exe"
npm run build
npm run start:live
```

### Local URLs

| Service | Address | Purpose |
| --- | --- | --- |
| Research dashboard | [http://localhost:5173](http://localhost:5173) | Nine-page research console; starts in clearly labelled fixture mode |
| SDK demo website | [http://localhost:5174](http://localhost:5174) | Independent consent-first collection lab |
| Python backend health | [http://127.0.0.1:8010/api/health](http://127.0.0.1:8010/api/health) | Model and backend readiness |
| Model metadata | [http://127.0.0.1:8010/api/model/info](http://127.0.0.1:8010/api/model/info) | Frozen local model details and checksum status |
| SDK bundle endpoint | [http://127.0.0.1:8010/sdk/botprint.js](http://127.0.0.1:8010/sdk/botprint.js) | Bundle used by the Python-backed research demo |
| Node SDK receiver | [http://127.0.0.1:8000/health](http://127.0.0.1:8000/health) | Local in-memory engineering receiver readiness |

The services bind to loopback. Do not expose them to a network or deploy them publicly.

### Try one local session

1. Open the SDK demo and read its consent notice.
2. Select consent and start a session. Use fictional content only; the SDK records permitted event metadata and key timing, not typed text values.
3. Move, click, scroll, navigate, and finish the session. Wait for the save acknowledgement.
4. Open the dashboard and choose **View live data**. The live pages show local SQLite telemetry, frozen session-model results, and statistical candidate evidence separately.
5. Return to **Demo mode** to inspect the independent fictional fixture screens and graphs.

## Dashboard and interaction design

The research console uses a persistent workspace sidebar, page breadcrumbs, a shared status strip, responsive metric cards, and focused panels for tables and graphs. Dark and light themes are available. Keyboard focus is visible, the navigation collapses on small screens, charts have text alternatives, and reduced-motion preferences are respected.

| Section | What it shows |
| --- | --- |
| Overview | Summary cards, traffic chart, classification distribution, and recent outcomes |
| Live sessions | Persisted local sessions and event-level detail |
| Bot detection | Session-level model outputs and their evidence |
| Coordination | Cross-session temporal analysis, pair evidence, and candidate groups |
| Fingerprints | Four available V2.2 interval inputs and their provenance |
| Model evaluation | Frozen Phase 4C comparison, including failed promotion gates |
| Performance | Measured indexed and exhaustive workload timings with limits |
| Dataset quality | Cohort counts, provenance, and unavailable evidence states |
| SDK integration | Local endpoint, integration flow, and actual telemetry counts |

The fixture mode is marked **Demo data**; live mode is marked **Live local**. A disconnect or missing measurement is displayed as unavailable rather than replaced with a fictional value.

## Research findings and final decision

Phase 5 consolidates the project through independent Phase 4C validation. The full interpretation and source tables are in the [Phase 5 final report](experiments/feature_expansion/phase_5/PHASE_5_FINAL_RESEARCH_REPORT.md).

| Evidence | Result | Interpretation |
| --- | --- | --- |
| Phase 4B common grouped out-of-fold development cohort | Candidate B: 8,791 pairs, F1 0.7856, recall 0.8733, FPR 0.0124. Candidate C: F1 0.6851, recall 0.7833, FPR 0.0178. | Development-only model evidence; not the final detector result. |
| Phase 4C fresh controlled workload | 240 automated sessions, 15,057 accepted events, 28,680 unordered pairs, 345 positive pairs, 28,335 negative pairs, and no genuine-human sessions. | Independent controlled automation workload; no human-generalisation result. |
| Candidate B, exhaustive | TP 0, FP 0, FN 345; recall 0, F1 0, FPR 0. | No positive edges were accepted; zero FPR is not a successful detector result. |
| Candidate C, exhaustive | TP 43, FP 1,136; recall 0.1246, F1 0.0564, FPR 0.0401. | Did not meet frozen promotion criteria. |
| Statistical temporal comparator | TP 33, FP 12; recall 0.0957, F1 0.1692, FPR 0.0004. | Comparator evidence on this workload; not a universal superiority claim or an ML replacement. |
| Indexed candidate discovery | 885 of 28,680 pairs retained; 96.91% search reduction, with all positive candidate pairs retained on this workload. | Candidate discovery recall is distinct from final detector recall. |

**Final decision: no corrected coordination candidate was promoted.** ML remains in the prototype as session-level behavioural evidence, alongside a separate statistical temporal comparator. Genuine-human validation, production accuracy, malicious-intent ground truth, and production scalability remain unavailable.

## Data handling and safety

- Collection starts only after an affirmative consent action in the demo.
- The SDK records behavioural metadata such as timing, movement, clicks, scrolls, and allowlisted logical screen transitions. It does not send raw typed text, passwords, full keystrokes, cookies, or raw URLs.
- Local session and event identifiers support the demonstration flow. They are not research-participant labels and are not used as persistent cross-visit tracking IDs.
- The Python backend persists local demonstration events and detections to a SQLite file under the ignored `models/` directory. No production retention or deletion system is implemented.
- Do not upload participant files, historical CSVs, or model files through the app. Do not merge local demonstration telemetry into the research dataset or live Google Sheet.
- Model artifacts are kept in [models/](models/README.md); local databases and generated experiment outputs remain ignored.
- BotPrint-Selenium is a separate local checkout and is not started or modified by the root launcher.

## Repository map

```text
dashboard/                    Nine-page responsive research console
sdk/                          Standalone SDK source, build, and contract tests
demo-website/                 Separate consent-first SDK integration lab
local-receiver/               Loopback bundle server and bounded in-memory fixture
research_engine/              Python API, persistence, fingerprinting, ML, coordination
models/                       Frozen model files and checksums; no runtime database
validation/                   Earlier development and independent validation evidence
experiments/feature_expansion/ Phase 1–5 recovery, experiments, reports, notebooks, figures
audits/                       Final local application verification and startup guide
docs/                         SDK, integration, provenance, research, and testing notes
benchmarks/                   Local workload benchmark methods and results
```

Root ZIP handoff bundles were removed from the current tree to avoid repeated source snapshots and database or row-level exports embedded in report bundles. Canonical phase reports and source remain in their project paths, and frozen model files are versioned individually. Earlier bundle versions remain available in Git history; local databases and generated row-level files are not part of the working tree release.

## Development and verification

Build the SDK and dashboard:

```bash
npm run build
```

Run the JavaScript regression suite and Python research-engine suite:

```bash
npm test
./.venv/bin/python -m unittest discover -s tests/research_engine -v
```

Browser integration commands require the local services and Playwright Chromium. See [docs/TESTING.md](docs/TESTING.md) for the full verification workflow, and [the final application audit](audits/final_application_verification/FINAL_APPLICATION_AUDIT_REPORT.md) for the recorded results and external-collector limitation.

Further documentation:

- [Final prototype architecture and policy](docs/FINAL_RESEARCH_PROTOTYPE.md)
- [Backend service contract](BACKEND_README.md)
- [SDK API and event schema](docs/SDK.md)
- [Dashboard live integration](DASHBOARD_LIVE_README.md)
- [Dataset and feature recovery](experiments/feature_expansion/README.md)
- [Phase 4C independent validation](experiments/feature_expansion/phase_4c/PHASE_4C_INDEPENDENT_VALIDATION_REPORT.md)
- [Final local startup guide](audits/final_application_verification/FINAL_STARTUP_GUIDE.md)
