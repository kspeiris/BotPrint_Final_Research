# Dashboard live integration check

Executed locally in headless Chromium against the loopback Python V2.2 backend, dashboard server and SDK demo. The managed launcher started all three services and stopped its own child processes after the test.

- A consented SDK browser session delivered events and received the frozen model's `Individual Bot` output. This is a functional model output, not a correctness label.
- The dashboard connected to the backend, displayed the new session, rendered its detail drawer and four interval feature labels, loaded the coordination page, and loaded the saved refined performance report (including the actual 10,895 byte SDK size).
- `POST /api/detect/batch` returned the tested session. The browser test did not establish a confirmed coordinated group.
- Python research tests: 33/33 passed. Node tests: 15/15 passed. Dashboard and SDK static build passed.
- Frozen model SHA-256 remains `06dbd82677b13b664720e3b65bbdc3e6d2c3bc525399ea1034d44b91ab8baeaf`.

The screenshot `live_dashboard.png` captures the research performance page backed by the saved report. The dashboard uses live local SQLite state for session pages and read-only saved reports for research pages. It does not expose historical participant records through live API endpoints.

Remaining limitations: the research report pages currently show structured JSON rather than dedicated thesis charts; candidate group IDs are transient model evidence and cannot be treated as confirmed coordination; the browser test covers one SDK session and a single-ID batch, while the separate multi-session benchmark covers larger batch functionality.
