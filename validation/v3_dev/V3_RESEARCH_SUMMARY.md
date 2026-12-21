# BotPrint V3 research summary

V3 is an experimental temporal and relational engine. It is separate from the V2.2 production service. The V2.2 model, dashboard, SDK and historical datasets were preserved.

Validation V1 was used as development data because it is the only controlled temporal workload currently available. Group aware folds keep all sessions from a matched experimental pair together. The source manifest labels, group identifiers, seeds and synchronization checkpoints are used for split construction and evaluation only. They are excluded from pair features.

The pair feature registry covers session overlap, event-time alignment at 25, 50 and 100 ms, lag-aware timing, event sequence similarity, navigation sequence similarity, interval distance and relative click timing. Features use the SDK ISO Timestamp values after a same-host clock audit, with ElapsedMs as a fallback, plus raw event types. No experimental checkpoint ID or ground-truth group enters the model.

The comparison includes temporal-only, behavioural-only and combined logistic pair models. The graph policy uses mutual top-three neighbours to reduce transitive merging. The supplied `model_metadata.json` describes a provisional development artifact and marks production use as disabled.

A fresh held-out workload is now available under `validation/v3_fresh`. It contains 120 new automated sessions across varied task sequences and timing profiles. The frozen development policy reached direct pairwise precision 76.47%, recall 10.83% and F1 18.98% on that workload. Group co-membership precision was 77.27%, recall 14.17% and F1 23.94%. V2.2 coordinated recall was 0%, while the graph-derived V3 session recall was 38.33% with six independent sessions included in candidate groups.

The fresh workload has no genuine human observations, so it does not establish Human versus Bot performance. Synchronization remained measurable, with median click spread 316.5 ms for independent groups and 81.5 ms for coordinated groups. The low recall shows that the current provisional policy is conservative and does not solve coordination detection. The V3 artifact remains experimental and is not enabled in the backend.
