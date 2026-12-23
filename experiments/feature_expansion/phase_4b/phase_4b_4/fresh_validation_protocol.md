# BotPrint Phase 4C Fresh Independent Validation Protocol

## Status and scope

This protocol is preregistered before any new browser sessions are collected. It is frozen for fresh independent evaluation only. Phase 4B development data, the locked 420-session cohort and earlier Phase 4 observations are not used for fitting, threshold tuning, feature selection or acceptance criteria changes.

## Hypotheses

H1: corrected genuine-F12 Candidate B will discriminate coordinated from independently operating automated sessions at the pair level better than the minimal F12 Candidate C on identical eligible pairs.

H2: Candidate B's timestamp-indexed mode will retain at least 95% of its exhaustive coordinated-pair recall while reducing the pair search workload.

H3: cross-session statistical temporal evidence and session-level behavioural ML evidence provide distinct information; statistical-only, ML-only and any explicitly frozen hybrid will be compared without assuming that a hybrid is superior.

## Primary comparison and metrics

Primary architecture: Candidate B exhaustive. Primary pair metrics: positive recall, positive F1, false-positive rate, balanced accuracy and prediction coverage among eligible pairs. Secondary metrics: precision, PR-AUC, latency, peak traced allocation, candidate-discovery recall, group purity and group completeness. Candidate B indexed is compared with B exhaustive on the same sessions and labels. Candidate A is the restored F38 contract reference; C is the compact F12 baseline; the frozen statistical detector is evaluated with its existing threshold and clock policy.

## Planned workload

The practical target is 240 new automated browser sessions, subject to feasibility; it is not a statistical power calculation. Use balanced independent-bot and coordinated-bot workloads across Fast, Random and Mimic profiles. Use coordination groups of sizes 3, 5 and 10 where feasible, synchronous and jittered coordination, and hard negatives consisting of independently operating sessions with similar profiles or accidental temporal overlap. Use new run IDs, session IDs, seeds and workload identifiers. Do not shift timestamps artificially.

Ground truth must come from the experimental controller's predeclared assignment and coordination schedule, not from detector timestamps, extracted features, or predictions. If genuine-human observations are unavailable, conclusions are explicitly restricted to automated-session coordination discrimination; no human-generalisation claim is allowed.

## Data-quality and eligibility gates

Reject or mark unavailable sessions with malformed event identity, missing lifecycle, invalid/nonmonotonic timestamps, nonfinite required F12/F38 measurements, duplicate controller identity, or failed SDK delivery. Coordination scoring requires both endpoints to be clock-eligible under the frozen detector rule. No silent fallback to fixture data is permitted.

## Acceptance criteria frozen before collection

Candidate B exhaustive qualifies for further promotion only if it has pair-level positive recall >= 0.80, positive F1 >= 0.70, FPR <= 0.05, eligible prediction coverage >= 0.90, and at least 80% group completeness and 80% mean group purity on labelled coordinated groups. These are research acceptance gates, not production guarantees.

Candidate B indexed must retain >= 0.95 of B exhaustive positive recall and may not lose more than 0.05 absolute F1. Its measured full-pipeline median must be reported against exhaustive; search-space reduction alone is not a speedup claim. Candidate C, A, and statistical-only are compared descriptively against the same gates. If statistical detection outperforms B, that result is reported rather than overridden. If ML performs better but fails computational criteria, it does not qualify for the lightweight objective. If all architectures fail, the correct decision is no promoted architecture.

The acceptance criteria cannot be changed after Phase 4C observations are opened. A failed or unavailable candidate is reported as failed/abstaining, never silently replaced.

## Failure handling and grouping

Keep connected-components and complete-link grouping policies explicit. Report pair-level and group-level failures separately. Never infer labels from a detector output. Preserve raw observations and controller labels separately from derived predictions. Do not tune thresholds, class weights, index tolerance, fusion weights or group policies on Phase 4C data.

## Computational boundaries

Measure raw event preparation, required feature extraction, pair discovery, pair transformation, model inference, threshold/result construction, group construction, and observed end-to-end processing separately. Use the same workload and frozen artefact for exhaustive and indexed modes. Do not sum stage medians and call the sum an observed end-to-end measurement.

## Candidate promotion rule

Only a candidate that passes all declared pair, false-positive, coverage, group, robustness and computational gates may be described as qualifying for a later research prototype decision. No candidate is production-ready by this protocol. Fresh validation is a separate phase and is not executed by Phase 4B.4.
