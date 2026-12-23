# Final local demonstration guide

Run from the repository root:

```bash
npm test
npm run build
npm run start:live
```

In another terminal, while `start:live` remains running:

```bash
curl -s http://127.0.0.1:8010/api/health
curl -s http://127.0.0.1:8010/api/model/info
.venv/bin/python dashboard/tests/live_all_pages.py
.venv/bin/python dashboard/tests/live_integration.py
.venv/bin/python scripts/coordination_demo.py --output /tmp/botprint-coordination-demo --backend-port 8010 --group-size 3
```

The services bind to loopback. The coordination command creates a functional local demonstration using three fresh Chromium sessions. Its candidate group output must be described as demonstration evidence only; it is not an independent validation result and must not be used as ground truth.
