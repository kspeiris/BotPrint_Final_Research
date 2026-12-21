# Local benchmark

Run from the project root after `npm run build` and installing `requirements.txt` plus Playwright Chromium:

```sh
.venv/bin/python -m research_engine.benchmark_e2e --counts 5,10,20
```

The runner checks `BOTPRINT_BACKEND` (default `http://127.0.0.1:8010`) and `BOTPRINT_DEMO` (default `http://localhost:5174`). It starts missing services on default ports and terminates only its own children. Existing healthy services are reused; when reuse occurs, their SQLite database may contain earlier test sessions. For a clean run, leave the ports free. Use `--reuse-only` to prevent startup. Output goes to `benchmarks/local`; override with `--output PATH`. The runner's own backend uses `benchmarks/local/benchmark.sqlite`, separate from research datasets. No typed content is stored in these reports.

Each isolated browser context consents, clicks navigation controls more than three times, and types fictional text in the approved textarea. The script checks delivery acknowledgements, classifications, eligibility and the batch candidate endpoint. Similar and dissimilar indicate timing workloads, not ground truth labels. Candidate scores are supporting evidence only.

The JSON report holds all observed session outcomes; CSV has one row per browser session; PNG plots measured batch latency. Bundle sizes are from the actual SDK build. Brotli is `null` if the optional Python `brotli` package is unavailable. Browser timing measures headless Chromium and includes scheduling noise. The batch HTTP timing includes feature extraction, inference and persistence; it does not claim separate stage timings. Browser heap size is reported only if Chromium exposes it.

Standalone checks:

```sh
.venv/bin/python -m unittest discover -s tests/research_engine -v
npm test
.venv/bin/python sdk/tests/browser_integration.py
.venv/bin/python sdk/tests/multi_session_integration.py --counts 5,10,20
.venv/bin/python sdk/tests/browser_performance.py
```

Standalone browser scripts require healthy demo and backend services. The complete runner handles startup for the benchmark.
