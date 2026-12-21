# BotPrint — Research Prototype v0.2.0

**Lightweight Web Behavioural Fingerprinting Framework for Coordinated Bot Detection**

Local monorepo with the original nine-page dashboard, a standalone consent-first browser SDK, an independent integration demo website, a loopback Python/SQLite research backend and a temporary Node event receiver. The existing online research collector is not modified. The final local research mode keeps frozen V2.2 session ML evidence separate from the statistically evaluated temporal coordination detector; production detection remains disabled.

## Start everything

Install Node.js 18 or later. No npm install or internet connection is needed. Extract the archive and open a terminal in the BotPrint root:

```sh
npm run build
npm run start:live
```

On Windows, double-click `start.bat` instead. Keep the terminal open. URLs:

- Dashboard: http://localhost:5173
- SDK integration and live research telemetry: http://localhost:5173/#sdk
- Demo website: http://localhost:5174
- Python research backend: http://127.0.0.1:8010
- SDK script: http://127.0.0.1:8010/sdk/botprint.js

### Try the integration

Open the demo website, read the consent notice, tick the box, start a session, move the mouse, click controls, scroll, visit the typing lab and type fictional text, and switch screens. Click Finish & save and wait for acknowledgement. Open the dashboard SDK Integration page and click Refresh telemetry. Actual SQLite counts, frozen V2.2 ML evidence and statistical coordination groups remain separate. Ctrl+C stops the local services.

### Development

```sh
npm test
npm run build
```

Run the live dashboard audit and the isolated real-browser coordination
demonstration with the local stack running:

```sh
python dashboard/tests/live_all_pages.py
./.venv/bin/python scripts/coordination_demo.py --output benchmarks/dashboard/coordination_demo_latest --backend-port 8011 --group-size 3
```

The audit screenshots and machine-readable result are under
`benchmarks/dashboard/`. The coordination command uses a temporary SQLite
database and does not modify historical validation artifacts. See
[`docs/DASHBOARD_AUDIT.md`](docs/DASHBOARD_AUDIT.md),
[`docs/DASHBOARD_DATA_PROVENANCE.json`](docs/DASHBOARD_DATA_PROVENANCE.json)
and [`docs/COORDINATION_DEMO.md`](docs/COORDINATION_DEMO.md).

`cd dashboard && npm start` runs only the original dashboard if desired. Run `node local-receiver/server.mjs` after `node sdk/build.mjs` to run only the SDK server and demo. Ports must be free; stop the old dashboard process before launching all services.

## Layout

```
BotPrint/
  dashboard/        # nine-page local console + actual SDK telemetry panel
  sdk/              # original standalone source, build, bundle, declarations, tests
  local-receiver/   # Node HTTP receiver and bounded in-memory store, tests
  demo-website/     # independent consent-first integration lab
  docs/             # SDK contract, future integration, testing
  package.json      # project-level start/test/build
  start.mjs         # cross-platform launcher
  start.bat         # Windows launcher
  AGENTS.md
```

See [docs/SDK.md](docs/SDK.md) for the full SDK contract and [docs/FINAL_RESEARCH_PROTOTYPE.md](docs/FINAL_RESEARCH_PROTOTYPE.md) for the final local architecture, frozen policy and verification commands. The SDK starts only on localhost, with a new session on each explicit start and no persistent tracking identifier. Existing production data, Google Sheets and research labels are untouched. Live values come only from the local backend; saved validation reports are clearly marked historical. Do not use this prototype for additional participant data until it has been reconciled with the approved research collection protocol. No secrets or participant files are included.

Implementation: native JavaScript, CSS, SVG, Node.js built-ins and the local Python research engine. The standalone bundle is readable, not minified. The final validation reports are measurements from an automated bot workload; genuine-human generalization and production scalability are not established.

# BotPrint_Final_Research
