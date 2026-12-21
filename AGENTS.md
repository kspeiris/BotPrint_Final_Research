# BotPrint agent instructions
- Preserve the five research objectives: collection, fingerprint generation, coordination-aware similarity, lightweight ML, and monitoring.
- This release implements the dashboard, local consent-first standalone SDK, independent demo and temporary in-memory receiver. Keep the existing data collection application and live Google Sheet unchanged. Do not treat local test events as research participant data.
- Keep fixture values clearly distinct from actual measurements and predictions. Never infer ground-truth labels from prediction outputs.
- Do not introduce actual typed content, persistent tracking IDs, credentials or participant files. Do not transmit imported CSVs.
- Use 40 planned features as specified in the BotPrint implementation note; document feature definitions, units and missing data policy before connecting the engine.
- Prefer modular, tested changes. Preserve accessible and responsive UI. Use explicit unavailable/observing states rather than fabricated predictions.
- Local demo only; bind services to loopback. Do not deploy or change external services without authorization.
- Keep actual SDK telemetry separate from fixture predictions. Add the final FastAPI/SQLite and research-engine adapter later; do not silently fall back to demo data when real integration fails.
