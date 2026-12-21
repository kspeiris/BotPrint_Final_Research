# Standalone BotPrint SDK 0.1.0

For the verified local research backend, configure `endpoint: 'http://localhost:8010/api/events'`. It accepts the SDK's UTC ISO timestamps and lifecycle/navigation event types, acknowledges stable `EventID` values, persists events in SQLite and runs frozen session-level ML inference on completed sessions. The `/api/v1/events` endpoint remains a separate in-memory engineering receiver fixture.

## Scope and safety

A framework-independent, dependency-free IIFE for **authorised local research testing**. It collects permitted behavioural event metadata; it does not fingerprint devices, classify bots, compute the 40 planned features, detect coordination, authenticate users or block traffic. It is independent of the existing online React/Google Sheets collector, whose fixes and validation are still pending. This collector is an independently implemented prototype, not a copy of CynoGuard or a migration of the online tracker. It must not be used for final participant data until its feature units, sampling, lifecycle and schema have been validated against the fixed research collector and the consent protocol.

## Run

Node.js 18+, Python 3.12 and a modern browser. From the BotPrint root, `npm run build` builds the SDK and `npm run start:live` starts the dashboard, demo and Python research backend. Dashboard `http://localhost:5173/#sdk`, demo `http://localhost:5174`, backend `http://localhost:8010`. All servers bind to 127.0.0.1. Use HTTP localhost/127.0.0.1 (secure-context exception). The Python service uses the repository virtual environment and SQLite.

## Embed on another authorised local page

```html
<script src="http://localhost:8000/sdk/botprint.js" data-site-id="demo-website" defer></script>
<script src="./your-consent-and-navigation.js" defer></script>
```

The script does not start on load. In your page script, call `window.BotPrint.start({ consent: true, pages: ['home','catalog','practice'], initialPage: 'home' })` **only after an actual affirmative consent action**. On meaningful screen changes call `window.BotPrint.navigate('catalog')`. Do not supply user IDs, personal data or raw URLs as logical screen IDs. IDs are fixed allowlisted application names (letters, digits, underscore or hyphen; 1–64 characters). To record approved fictional typing only, use `<textarea data-botprint-typing="true" autocomplete="off"></textarea>` or an explicitly typed `<input type="text" ...>` with the same attribute. Put `data-botprint-ignore` on sensitive sections; no raw content is sent by the SDK. In the explicit finish action call `await window.BotPrint.finish()` and show success only after it resolves. On refusal/withdrawal, stop collection using `window.BotPrint.withdraw()`; existing accepted events remain in receiver memory until restart. Do not use this lab as a participant consent/withdrawal management system.

For another local origin, start with environment variable `BOTPRINT_EXTRA_ORIGINS` set to a comma-separated list of exact origins, e.g. `http://localhost:5500`. The receiver allows the built-in demo ports by default. The site ID is a public label, **not** an authentication credential. For a different dashboard port set `PORT` and `BOTPRINT_DASHBOARD_ORIGINS` (exact origins). `RECEIVER_PORT` and `DEMO_PORT` also supported; change dashboard host and example links accordingly. Keep services local and use only your own controlled pages.

## Public API

| Method | Contract |
|---|---|
| `start(options)` | Requires consent true, configured site ID, allowlisted screens. Returns a new in-memory session status. Throws on active/ending session. |
| `navigate(screenId)` | Explicit logical navigation event; same screen is a no-op. |
| `flush()` | Sends pending batches and waits for acknowledgement. Rejects if transport fails. |
| `finish()` | Removes listeners, queues one end marker, flushes and waits for all acknowledgements; repeat call is safe. Retry on failure. |
| `withdraw()` | Removes listeners and discards unsent queue. Cannot undo already accepted or in-flight events. |
| `getStatus()` | Snapshot: session ID, status, screen, delivered, queued, dropped, error. |
| `botprint:status` | Custom window event on lifecycle/transport state changes. |

Configuration defaults: mouse sampling interval 50 ms, flush interval 2 s, batch size 50, maximum queue 1,000 events. Bounds are checked. Event IDs are cryptographically random UUIDs. Retries use the original event IDs and timestamps. One batch is in flight at a time; background failures have bounded backoff and explicit flush can retry. Buffer reserves a slot for the final event; overflow increments the drop count rather than evicting old events. Session end totals count attempted permitted interactions, which can exceed stored events if drops occur. Do not treat a dropped or incomplete session as a fully observed session.

## Versioned event schema

Every event has `EventID`, `SessionID`, `SiteID`, `CollectorVersion`, `SchemaVersion`, `EventSequence`, `EventType`, `Timestamp` (UTC ISO 8601), `ElapsedMs` (monotonic document-relative session time in ms), `IdleMs` (time since last successfully buffered interaction in ms), and `Page` (logical screen). Receiver adds `ServerReceivedAt`. Sequence increases for each buffered event. No UserType, BotType, experiment IDs or labels are generated or used for classification. `null` intervals are unavailable, not zero.

| EventType | Event-specific fields / units |
|---|---|
| session_start | common fields only |
| mousemove | X, Y, DX, DY (CSS px); Speed (px/s); Acceleration (px/s², signed). First sample has no preceding displacement; its speed/acceleration/deltas are zero placeholders. Exclude that first sample when calculating movement rates. |
| click | X, Y (CSS px); ClickIntervalMs; ClickCount |
| scroll | ScrollDelta (signed CSS px), ScrollSpeed (absolute px/s), ScrollCount; viewport vertical scroll only |
| keypress | KeyCategory (printable/correction/special), InterKeyIntervalMs, TypingCount; keydown timing only on explicit fictional text fields, no key values |
| navigation | PreviousPage, NavigationCount; Page is destination |
| visibility | Visibility (hidden/visible) |
| session_end | SessionDurationMs, TotalMouseSamples, TotalClicks, TotalScrolls, TotalTypingEvents, TotalNavigations, DroppedEvents |

Raw `Value`, `Detail`, URLs, input contents, passwords, full keystrokes, hardware IDs, user agents and cookies are not collected by the SDK. The receiver rejects unexpected event fields. Mouse/click/timing and logical screen data remain potentially sensitive research metadata; only collect with consent. Use approved screen names, and exclude sensitive areas. Some old collector fields are deliberately omitted. The exported schema overlaps but is not identical to the original Excel `Events` sheet: do not append these test events to that dataset or silently pool different collector versions. New schema `botprint.events.v1` is independent of the proposed online collector V2 migration.

## Limitations and research implications

- In-memory session and queue only: a refresh/full navigation creates a new session (new explicit consent/start). Logical SPA navigation stays in one session. No persistent identifiers or cross-reload session recovery. Unexpected closure is best-effort flushing, never a fabricated session end. The receiver marks unfinished sessions inactive after 60 seconds; this is a heuristic, not verified termination.
- Desktop mouse, click, viewport scroll, explicit keydown timing and logical screens only. No mobile touch, IME composition or nested scroll collectors. Missing dwell time, full active/idle segmentation and feature extraction are future work. Sampling and units must be benchmarked and reconciled with the research collector. Browser clocks and client events are untrusted.
- The Node receiver is a bounded in-memory engineering fixture (50,000 events). The Python research backend is the SQLite-backed local path used by `npm run start:live`; its live session results are local engineering observations, not participant data. No authentication, production security or data retention process exists. Do not expose either service to a network or deploy publicly.
- Dashboard live mode displays actual local acknowledgements, frozen V2.2 session evidence and separate statistical temporal candidate evidence. It never substitutes fixture predictions when the research backend is unavailable.
- Readable standalone build is about 11 KB (uncompressed); `npm run build` copies the dependency-free IIFE to `sdk/dist/botprint.js`. No minifier/bundler needed. This is not an overhead or latency benchmark. SDK has optional TypeScript declarations in `sdk/botprint.d.ts`.

## Receiver API

- `GET /health` — local readiness.
- `GET /sdk/botprint.js` — embeddable script.
- `POST /api/v1/events` — `{schema: 'botprint.events.v1', events: [...]}`; validates strict event schema, sequence, size, origin, session lifecycle and exact duplicate IDs; returns acknowledged IDs and counts. JSON only. Errors reject the batch atomically.
- `GET /api/v1/telemetry` — actual event/session counts, latest sessions, type counts.
- `GET /api/v1/export` — actual in-memory JSON export. Keep local.

The research prototype integration is implemented, but it remains experimental. The final validation workload contains no genuine human observations; do not claim human generalization or production readiness. The Node receiver remains available for isolated SDK contract tests and must not be treated as the research backend.
