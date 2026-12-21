# BotPrint final hybrid refinement study

This phase preserves the V2.2 ML model and current statistical and hybrid artifacts. It investigates session-level false alarms, ML contribution, graph policy, statistical eligibility and timestamp-indexed candidate discovery. It does not train another complex model and does not modify the live dashboard or backend.

Unavailable temporal evidence now produces zero hybrid evidence. ML bot evidence cannot establish a coordination relationship by itself. The candidate index is benchmarked against exhaustive pairs and known development truth only for recall measurement.

V1 and V3 Fresh remain development workloads. The candidate configurations are frozen for a future independent validation protocol, with production disabled. No final independent accuracy claim is made.

## Development findings

- In the V1-to-Fresh direction, statistical-only direct-pair F1 was 0.757 and soft hybrid (weight 0.7) was 0.753. In the Fresh-to-V1 direction they were 0.959 and 0.963 respectively.
- Constant-bot and shuffled-ML controls were nearly the same as the real soft hybrid. This means the current development workloads do not demonstrate incremental ML information for cross-session coordination; ML is retained as session-level supporting evidence and must be tested on untouched data.
- Density filtering at 0.66 reduced the V1-to-Fresh session F1 to 0.625, compared with 0.797 for connected components and 0.771 for complete-link. It is frozen only as a conservative comparison candidate, not as a claimed improvement.
- The timestamp index reduced exhaustive pair comparisons by 92.4%–97.1% at 50–200 ms tolerances while retaining 1.0 development candidate recall. Recall here is a benchmark measurement against development truth, not a final performance claim.

The untouched-data execution plan is `FINAL_VALIDATION_PROTOCOL.md`. It requires coordinated groups of varied sizes, similar-paced independent sessions, timestamp-shuffled controls and a separate genuine-human workload. Thresholds and candidate policies must not be retuned after the final data are opened.
