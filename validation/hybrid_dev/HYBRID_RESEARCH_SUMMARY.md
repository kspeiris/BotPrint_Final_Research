# BotPrint Hybrid Machine Learning and Statistical Coordination Study

This experimental study preserves the frozen V2.2 machine learning model and adds V3.1 statistical temporal coordination evidence. It compares ML-only, statistical-only, hard-gated hybrid and soft-evidence hybrid architectures. The live backend and dashboard are unchanged.

The ML component supplies session-level Human-versus-Bot evidence. The statistical component supplies cross-session temporal and grouping evidence. Hard gating requires both sessions to have ML bot evidence. Soft fusion uses 70% statistical edge evidence and 30% minimum session ML bot evidence, so statistical evidence remains available when the ML classifier is uncertain.

In both development workloads, frozen V2.2 classified all 240 controlled sessions as `Individual Bot` and produced zero coordinated session predictions. Hard gating therefore removed zero statistical edges in this run. This does not demonstrate that gating is safe for humans or unseen workloads. It shows that the current ML output supplies bot support while failing to identify coordination itself.

For V1 train to Fresh test, statistical-only direct pair F1 was 0.757 and soft hybrid direct pair F1 was 0.753. Statistical group co-membership F1 was 0.633 and soft hybrid group F1 was 0.675. For Fresh train to V1 test, statistical-only direct pair F1 was 0.959 and soft hybrid direct pair F1 was 0.963. These are development diagnostics with a strong workload asymmetry, so they do not establish hybrid superiority.

Validation V1 and V3 Fresh are development workloads. They contain controlled automated sessions and no genuine human observations. Their results must not be presented as final independent accuracy. The hybrid policy metadata is marked `production_enabled: false`.

The result tables in `hybrid_comparison.json` separate direct pair edges, group co-membership and session membership. `fusion_failure_analysis.json` records whether ML evidence can suppress statistical relationships. `hybrid_performance.json` records ML inference, statistical feature and fusion timings.

No architecture was selected for production. The hybrid policy metadata is retained for reproducibility with `production_enabled: false`.
