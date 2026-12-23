# Final architecture decision

Retain a lightweight hybrid research prototype, with strict separation of evidence roles:

1. The standalone consent-first SDK collects mouse, click, keyboard, scroll and navigation events without sending typed content.
2. The local SQLite backend validates, acknowledges, persists and normalises events.
3. The fingerprinting engine produces session-level behavioural features and the existing frozen V2.2 model provides session-level ML evidence.
4. The statistical temporal engine independently indexes timestamps, calculates cross-session evidence and applies complete-link grouping.
5. The dashboard displays the two evidence streams, provenance, live state and explicit unavailable/observing states.

Candidate A/B/C are preserved as experimental artefacts. No pair model or hybrid fusion policy is promoted. Phase 4C evidence is sufficient to reject promotion under the frozen gates, not to reject ML as a research component.
