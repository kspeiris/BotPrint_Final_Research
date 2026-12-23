# Phase 3 Coordination Report

## Execution

- Finalization runtime: 28.01 seconds; expensive grouped evaluation was completed in the runner pass.
- Development sessions: 299; unrestricted pairs: 44551; positive same-group pairs: 300.
- Temporal clock-eligible pair rows: 8791.
- Selected candidate: **D_F12_behavior_pair_ML / logistic_regression** (F12); final inner-CV threshold 0.90.
- Validation lock: not accessed; fresh independent validation was not performed.

## Measured direct pair results

- Statistical temporal baseline: balanced accuracy 0.9827, positive F1 0.9058, FPR 0.0280, eligible pairs 2441.
- F04 behavioural pair ML (decision tree): balanced accuracy 0.9561, positive F1 0.6675, FPR 0.0312, pairs 8791.
- F12 behavioural pair ML (selected logistic regression): balanced accuracy 0.9522, positive F1 0.7786, FPR 0.0157, pairs 8791.
- F38 behavioural pair ML (random forest): balanced accuracy 0.9051, positive F1 0.7822, FPR 0.0098, pairs 8791.
- Temporal-only ML: balanced accuracy 0.9849, positive F1 0.9851, FPR 0.0203, pairs 596.
- Combined F38 + temporal + OOF session evidence: balanced accuracy 0.9916, positive F1 0.9917, FPR 0.0135, pairs 596. This is a narrow same-run eligible cohort and is not directly comparable with the 8,791-pair behavioural cohort.

## Findings and research-question answers

1. Expanded behaviour did not establish a general improvement over the compact candidates: F12 was selected on the coverage-aware balanced-accuracy/positive-F1 policy, while F38 RF had lower balanced accuracy on the same complete-case workload.
2. Mouse speed did not show an independent benefit in the selected pair study; the F38-minus-mouse-speed logistic row was weaker than F38 and F12 on the reported cohort.
3. Removing acceleration was not worse than the full expanded candidate in the earlier Phase 2B evidence, and Phase 3 does not support treating acceleration as necessary.
4. Removing scrolling produced a lower false-positive rate than F38 in the pair ML rows but did not exceed the selected F12 trade-off.
5. Behavioural similarity alone was weak: the direct F04 and F38 similarity rules had positive F1 0.3355 and 0.2808 respectively, so similarity is not coordination proof.
6. OOF session ML evidence improved the temporal-plus-session rule's precision/FPR trade-off on its eligible cohort, but it was supporting evidence and not a coordination label.
7. The combined architecture scored highest only on the narrow 596-pair temporal-eligible cohort; the result cannot establish that hybrid detection outperforms the statistical baseline on the unrestricted workload.
8. Selected-candidate group discovery produced connected-component purity 0.7090 and completeness 0.9867; complete-link purity 0.7687 and completeness 0.8267. Both had incorrect merges, so no grouping method is validated.
9. Candidate indexing retained all 300 true positive pairs (recall 1.0000) while reducing 44,551 exhaustive pairs to 523 candidates (98.8261% reduction). Selected predicted edges had candidate recall 0.6797.
10. Measured costs are in computational_performance.csv: 30-session/435-pair F38 extraction, indexed discovery and selected-model inference are reported with traced peak allocation; the selected serialized model is 6,235 bytes.
11. F12 is the compact candidate with the best measured coverage-aware trade-off in this development study; it is not a production recommendation.
12. Advance only the frozen experimental F12 pair candidate to fresh validation, alongside the statistical temporal baseline for a pre-registered comparison.
13. Absolute temporal evidence is limited to same-run sessions with valid monotonic ISO timestamps and lifecycle markers. No timestamp shifting was used; cross-run or otherwise ineligible temporal comparisons are unavailable.

## Limitations

The Phase 2B cohort contains one nine-session matched group rather than the planned ten-session group. This is retained and disclosed. Coordinated sessions from different ground-truth coordination groups are negative pair examples. Pair features are symmetric and missing measurements remain missing.

This is a development-cohort study. It does not validate unseen human generalisation, real-world prevalence or malicious intent. The frozen V2.2 model, datasets, backend, SDK, dashboard and prior phase artefacts remain unchanged.
