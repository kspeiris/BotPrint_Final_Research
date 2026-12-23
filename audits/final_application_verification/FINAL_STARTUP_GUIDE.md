# BotPrint local startup guide

Run each service in a separate Terminal window. All services are loopback-only. Use an isolated database for a demo or audit run.

```bash
cd /Users/kavindup/Projects/BotPrint
source .venv/bin/activate

# Terminal 1 — Python Research Backend
python -m research_engine.server --port 8010 --db /private/tmp/botprint-live.sqlite --research-demo

# Terminal 2 — Monitoring Dashboard
cd /Users/kavindup/Projects/BotPrint
node dashboard/server.mjs

# Terminal 3 — Local SDK receiver and consent-first demo website
cd /Users/kavindup/Projects/BotPrint
node local-receiver/server.mjs

# Optional Terminal 4 — BotPrint-Selenium collection application
cd /Users/kavindup/Projects/BotPrint
npm run dev --prefix BotPrint-Selenium -- --host 127.0.0.1 --port 5175
```

Open: dashboard `http://127.0.0.1:5173`, demo `http://127.0.0.1:5174`, receiver health `http://127.0.0.1:8000/health`, backend health `http://127.0.0.1:8010/api/health`, and Selenium app `http://127.0.0.1:5175`.

Verification commands:

```bash
cd /Users/kavindup/Projects/BotPrint
source .venv/bin/activate
npm test
npm run build
npm run build --prefix BotPrint-Selenium
python dashboard/tests/live_all_pages.py
python dashboard/tests/live_integration.py
python scripts/coordination_demo.py --help
python scripts/coordination_demo.py --output /private/tmp/botprint-coordination-demo --backend-port 8011 --group-size 3
python -m unittest discover -s tests/research_engine -v
```

For a safe clean run, stop previous local listeners first and use a new `/private/tmp` database path. Do not point smoke tests at the historical Phase 4C database or the live Google Sheet.
