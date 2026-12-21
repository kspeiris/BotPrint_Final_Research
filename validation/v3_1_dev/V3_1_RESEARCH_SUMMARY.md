# BotPrint V3.1 research summary

V3.1 adds explicit clock eligibility, symmetric one-to-one event matching, chance-adjusted multi-scale synchronization, literal millisecond lag statistics, explicit missingness, and privacy-safe Page path comparison. It is implemented in `research_engine/v31.py` and remains separate from the live service.

Validation V1 and V3 Fresh were combined as development data. Cross-workload diagnostics train on V1 and evaluate on Fresh, train on Fresh and evaluate on V1, and use group-aware folds over both workloads. The manifest labels, groups, seeds, task variants and checkpoints are excluded from feature extraction.

The V1 to Fresh logistic diagnostic uses the corrected features. Its 0.5 operating point is recorded in `model_comparison.json` and its graph policy variants are in `graph_policy_comparison.json`. The graph analysis reports raw pair edges, retained edges, group co-membership and session membership separately.

On the V1 to Fresh diagnostic, the corrected combined logistic model reached PR AUC 0.278 at pair level. At threshold 0.5, pair precision was 76.47%, recall was 10.83% and F1 was 18.98%. The threshold graph policy reached pair precision 78.26%, recall 15.00% and F1 25.17%, with session precision 75.86%, recall 36.67% and F1 49.44%. The Fresh to V1 direction performed much better, which exposes workload asymmetry and prevents treating the development result as a stable generalization estimate.

There are no genuine human observations in either controlled workload. The V3.1 candidate is a provisional development artifact with `production_enabled: false`. The next step requires review of the proposed independent test protocol, followed by a new untouched workload with varied tasks, jitter, delayed actions, unrelated concurrent groups, negative controls and genuine human data where Human versus Bot evaluation is required.

No V3.1 candidate was selected for production. The current artifact is retained for reproducibility and further review only.
