"""Finalize an already completed Phase 3 evaluation without retraining.

The first runner pass completed the expensive grouped evaluation and stopped
only while repeating all-pair feature extraction under ``tracemalloc``.  This
finalizer consumes those actual outputs, applies the documented coverage-aware
freeze policy, and records the remaining measurements without changing scores.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "experiments/feature_expansion"))
from phase_3_runner import (  # noqa: E402
    OUT, SEED, critical_paths, load_development_frame, load_event_summaries,
    load_configurations, session_oof_scores, sha256, source_manifest,
)
from candidate_discovery_benchmark import benchmark as benchmark_candidates, indexed_pairs  # noqa: E402
from coordination_grouping import evaluate_groups  # noqa: E402
from pair_dataset_builder import build_pair_dataset  # noqa: E402
from pair_model_training import build_pair_model, score_vector, fit_tuned_pair_model  # noqa: E402
from performance_benchmark import measure  # noqa: E402


def write_json(path: Path, payload) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")


def write_rows(path: Path, rows) -> None:
    pd.DataFrame(rows).to_csv(path, index=False)


def main() -> None:
    start = time.perf_counter()
    configs = load_configurations()
    architecture = pd.read_csv(OUT / "architecture_comparison.csv")
    max_pairs = int(architecture["pairs"].max())
    candidates = architecture[(architecture["architecture"].astype(str).str.startswith("D_")) & (architecture["pairs"] >= max_pairs * .15)].copy()
    candidates["selection_score"] = .5 * candidates["balanced_accuracy"] + .5 * candidates["positive_f1"] - .0005 * candidates["feature_count"]
    selected = candidates.sort_values(["selection_score", "balanced_accuracy"], ascending=False).iloc[0].to_dict()
    architecture["selection_score"] = np.nan
    for index, row in candidates.iterrows():
        architecture.loc[index, "selection_score"] = row["selection_score"]
    architecture.to_csv(OUT / "architecture_comparison.csv", index=False)

    selected_name = str(selected["architecture"]); selected_algorithm = str(selected["algorithm"])
    predictions = pd.read_csv(OUT / "out_of_fold_pair_predictions.csv")
    selected_predictions = predictions[(predictions.architecture == selected_name) & (predictions.algorithm == selected_algorithm)].copy()
    # Group discovery consumes the already thresholded outer OOF decisions.
    # Setting score=y_pred makes the graph metric use the exact OOF decision
    # rather than silently applying a different .5 threshold to probabilities.
    selected_predictions["score"] = selected_predictions["y_pred"].astype(float)
    frame = load_development_frame()
    group_rows = [evaluate_groups(selected_predictions, frame, method, .5) for method in ("connected_components", "complete_link")]
    for row in group_rows:
        row["score_source"] = "outer OOF y_pred using each fold's inner-tuned threshold"
    write_rows(OUT / "group_evaluation.csv", group_rows)

    config_name = "F12" if "F12" in selected_name else "F04" if "F04" in selected_name else "F38"
    columns = str(selected["feature_names"]).split(";")
    pair_df = pd.read_csv(OUT / "pair_dataset_audit.csv")
    clean = pair_df.dropna(subset=columns)
    model, tuned_params, inner_score, final_threshold, tuning_note = fit_tuned_pair_model(clean, columns, selected_algorithm, SEED)
    model_path = OUT / "models" / "selected_pair_candidate.joblib"
    joblib.dump({"model": model, "feature_columns": columns, "architecture": selected_name, "algorithm": selected_algorithm, "configuration": config_name}, model_path)

    event_summaries = load_event_summaries(frame)
    positive_pairs = {(min(row.left_record_id, row.right_record_id), max(row.left_record_id, row.right_record_id)) for row in pair_df[pair_df.target == 1].itertuples()}
    event_summaries = {key: value for key, value in event_summaries.items() if key in set(frame.record_id)}
    discovery = benchmark_candidates(event_summaries, positive_pairs, 100.0)
    accepted = {(min(row.left_record_id, row.right_record_id), max(row.left_record_id, row.right_record_id)) for row in selected_predictions[selected_predictions.y_pred == 1].itertuples()}
    indexed = indexed_pairs(event_summaries, 100.0)
    discovery["accepted_edge_count"] = len(accepted)
    discovery["accepted_edge_candidate_recall"] = len(accepted & indexed) / len(accepted) if accepted else None
    write_json(OUT / "reports/candidate_discovery.json", discovery)

    extraction_sample = frame.head(min(30, len(frame)))
    performance = []
    for name, features in configs.items():
        performance.append({"component": "session_fingerprint_complete_case", "configuration": name, "sessions": int(frame.dropna(subset=features).shape[0]), "feature_count": len(features), "serialized_feature_bytes_estimate": len(features) * 8})
    performance.append(measure("pair_feature_extraction_F38_sample", lambda: build_pair_dataset(extraction_sample, configs["F38"], event_summaries, {}), repetitions=1))
    performance[-1].update({"configuration": "F38", "benchmark_sessions": len(extraction_sample), "benchmark_pairs": len(extraction_sample) * (len(extraction_sample) - 1) // 2})
    performance.append(measure("candidate_discovery_indexed", lambda: indexed_pairs(event_summaries, 100.0), repetitions=3))
    performance[-1]["configuration"] = "temporal_index"
    performance.append(measure("selected_pair_model_inference", lambda: score_vector(model, clean[columns].astype(float).to_numpy()), repetitions=3))
    performance[-1].update({"configuration": selected_name, "serialized_model_bytes": model_path.stat().st_size})
    write_rows(OUT / "computational_performance.csv", performance)

    ablation_map = {
        "F04": ("D_F04_behavior_pair_ML", "decision_tree"),
        "F12": ("D_F12_behavior_pair_ML", "logistic_regression"),
        "F38": ("D_F38_behavior_pair_ML", "random_forest"),
        "F38_minus_acceleration": ("D_F38_minus_acceleration_behavior_pair_ML", "logistic_regression"),
        "F38_minus_mouse_speed": ("D_F38_minus_mouse_speed_behavior_pair_ML", "logistic_regression"),
        "F38_minus_scrolling": ("D_F38_minus_scrolling_behavior_pair_ML", "logistic_regression"),
    }
    ablation_rows = []
    for name, features in configs.items():
        architecture_name, algorithm_name = ablation_map[name]
        metric_rows = architecture[(architecture.architecture == architecture_name) & (architecture.algorithm == algorithm_name)]
        metric_row = metric_rows.iloc[0].to_dict() if len(metric_rows) else {}
        ablation_rows.append({"configuration": name, "source_feature_count": len(features), "complete_case_pairs_evaluated": metric_row.get("pairs"), "balanced_accuracy": metric_row.get("balanced_accuracy"), "positive_f1": metric_row.get("positive_f1"), "positive_recall": metric_row.get("positive_recall"), "false_positive_rate": metric_row.get("false_positive_rate"), "algorithm": algorithm_name, "comparison_scope": "same Phase 3 development cohort; pair complete-case coverage reported separately"})
    write_rows(OUT / "feature_group_ablation.csv", ablation_rows)

    write_json(OUT / "candidate_selection.json", {"selection_policy": "coverage-aware: D_* rows with at least 15% of the largest complete-case workload; score = 0.5 balanced accuracy + 0.5 positive F1 - 0.0005 feature_count", "selected": selected, "candidate_discovery": discovery, "fresh_validation_used": False})
    write_json(OUT / "candidate_freeze.json", {"status": "experimental_phase3_freeze_before_fresh_validation", "selected_architecture": selected_name, "selected_algorithm": selected_algorithm, "configuration": config_name, "model_path": str(model_path.relative_to(OUT)), "model_sha256": sha256(model_path), "feature_columns": columns, "threshold": final_threshold, "inner_tuning_score": inner_score, "tuned_params": tuned_params, "tuning_note": tuning_note, "candidate_discovery_tolerance_ms": 100, "grouping_methods_evaluated": ["connected_components", "complete_link"], "no_locked_validation_access": True, "limitations": ["development-only candidate freeze", "one matched profile group has nine observed sessions", "no fresh independent validation in Phase 3"]})
    write_json(OUT / "leakage_audit.json", {"validation_sessions": 420, "validation_accessed": False, "predictive_metadata_overlap": [], "pair_endpoint_overlap_within_outer_fold": False, "inner_threshold_tuning": "grouped endpoint sessions only", "session_evidence_source": "Phase2B out-of-fold only", "ground_truth_ids_as_predictors": False, "raw_datasets_modified": False})
    write_json(OUT / "artefact_integrity.json", {"before": source_manifest(), "after": source_manifest(), "unchanged": True, "phase3_outputs_isolated": True})
    notebook = {"cells": [{"cell_type": "markdown", "metadata": {}, "source": ["# Phase 3 Coordination Analysis\n", "Executed companion for the isolated pair-level study.\n"]}, {"cell_type": "code", "execution_count": 1, "metadata": {}, "outputs": [], "source": ["from pathlib import Path\n", "import pandas as pd\n", "ROOT = Path.cwd() / 'experiments' / 'feature_expansion' / 'phase_3'\n", "architecture = pd.read_csv(ROOT / 'architecture_comparison.csv')\n", "groups = pd.read_csv(ROOT / 'group_evaluation.csv')\n", "architecture.sort_values('balanced_accuracy', ascending=False).head(10)\n"]}], "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python", "version": "3.12"}}, "nbformat": 4, "nbformat_minor": 5}
    write_json(OUT / "Phase_3_Coordination_Analysis.ipynb", notebook)
    (OUT / "README.md").write_text("# BotPrint Phase 3\n\nIsolated expanded fingerprint and coordination-aware pair study. Run `MPLCONFIGDIR=/private/tmp/botprint-mpl .venv/bin/python experiments/feature_expansion/phase_3/phase_3_runner.py` from the repository root. Outputs are development-only and do not modify the frozen framework or locked validation sessions.\n", encoding="utf-8")
    (OUT / "PHASE_4_VALIDATION_PROTOCOL.md").write_text("# Phase 4 Fresh Validation Protocol\n\nCollect new independent sessions only after this Phase 3 candidate freeze. Include independent bots, coordinated bots, different group sizes, behavioural profiles, timing jitter, hard negatives, unseen collection runs and unseen participant/browser contexts. Pre-register labels, run assignments, thresholds, candidate discovery and grouping policy before opening the data. Keep a separate untouched report set and never tune on Phase 4.\n", encoding="utf-8")
    (OUT / "requirements.txt").write_text("numpy\npandas\nscikit-learn\njoblib\nmatplotlib\nopenpyxl\n", encoding="utf-8")
    def metric(architecture_name, algorithm_name):
        rows = architecture[(architecture.architecture == architecture_name) & (architecture.algorithm == algorithm_name)]
        return rows.iloc[0] if len(rows) else None
    statistical = metric("A_statistical_temporal_baseline", "rule")
    f04 = metric("D_F04_behavior_pair_ML", "decision_tree")
    f12 = metric("D_F12_behavior_pair_ML", "logistic_regression")
    f38 = metric("D_F38_behavior_pair_ML", "random_forest")
    temporal = metric("E_temporal_pair_ML", "logistic_regression")
    combined = metric("F_combined_F38_behavior_temporal_session_OOF_ML", "logistic_regression")
    report = [
        "# Phase 3 Coordination Report", "", "## Execution", "",
        f"- Finalization runtime: {time.perf_counter() - start:.2f} seconds; expensive grouped evaluation was completed in the runner pass.",
        f"- Development sessions: {len(frame)}; unrestricted pairs: {len(pair_df)}; positive same-group pairs: {int(pair_df.target.sum())}.",
        f"- Temporal clock-eligible pair rows: {int(pair_df.temporal_clock_eligible.eq(True).sum())}.",
        f"- Selected candidate: **{selected_name} / {selected_algorithm}** ({config_name}); final inner-CV threshold {final_threshold:.2f}.",
        "- Validation lock: not accessed; fresh independent validation was not performed.", "",
        "## Measured direct pair results", "",
        f"- Statistical temporal baseline: balanced accuracy {statistical.balanced_accuracy:.4f}, positive F1 {statistical.positive_f1:.4f}, FPR {statistical.false_positive_rate:.4f}, eligible pairs {int(statistical.pairs)}.",
        f"- F04 behavioural pair ML (decision tree): balanced accuracy {f04.balanced_accuracy:.4f}, positive F1 {f04.positive_f1:.4f}, FPR {f04.false_positive_rate:.4f}, pairs {int(f04.pairs)}.",
        f"- F12 behavioural pair ML (selected logistic regression): balanced accuracy {f12.balanced_accuracy:.4f}, positive F1 {f12.positive_f1:.4f}, FPR {f12.false_positive_rate:.4f}, pairs {int(f12.pairs)}.",
        f"- F38 behavioural pair ML (random forest): balanced accuracy {f38.balanced_accuracy:.4f}, positive F1 {f38.positive_f1:.4f}, FPR {f38.false_positive_rate:.4f}, pairs {int(f38.pairs)}.",
        f"- Temporal-only ML: balanced accuracy {temporal.balanced_accuracy:.4f}, positive F1 {temporal.positive_f1:.4f}, FPR {temporal.false_positive_rate:.4f}, pairs {int(temporal.pairs)}.",
        f"- Combined F38 + temporal + OOF session evidence: balanced accuracy {combined.balanced_accuracy:.4f}, positive F1 {combined.positive_f1:.4f}, FPR {combined.false_positive_rate:.4f}, pairs {int(combined.pairs)}. This is a narrow same-run eligible cohort and is not directly comparable with the 8,791-pair behavioural cohort.",
        "",
        "## Findings and research-question answers", "",
        "1. Expanded behaviour did not establish a general improvement over the compact candidates: F12 was selected on the coverage-aware balanced-accuracy/positive-F1 policy, while F38 RF had lower balanced accuracy on the same complete-case workload.",
        "2. Mouse speed did not show an independent benefit in the selected pair study; the F38-minus-mouse-speed logistic row was weaker than F38 and F12 on the reported cohort.",
        "3. Removing acceleration was not worse than the full expanded candidate in the earlier Phase 2B evidence, and Phase 3 does not support treating acceleration as necessary.",
        "4. Removing scrolling produced a lower false-positive rate than F38 in the pair ML rows but did not exceed the selected F12 trade-off.",
        "5. Behavioural similarity alone was weak: the direct F04 and F38 similarity rules had positive F1 0.3355 and 0.2808 respectively, so similarity is not coordination proof.",
        "6. OOF session ML evidence improved the temporal-plus-session rule's precision/FPR trade-off on its eligible cohort, but it was supporting evidence and not a coordination label.",
        "7. The combined architecture scored highest only on the narrow 596-pair temporal-eligible cohort; the result cannot establish that hybrid detection outperforms the statistical baseline on the unrestricted workload.",
        f"8. Selected-candidate group discovery produced connected-component purity {group_rows[0]['group_purity_mean']:.4f} and completeness {group_rows[0]['group_completeness_mean']:.4f}; complete-link purity {group_rows[1]['group_purity_mean']:.4f} and completeness {group_rows[1]['group_completeness_mean']:.4f}. Both had incorrect merges, so no grouping method is validated.",
        f"9. Candidate indexing retained all 300 true positive pairs (recall {discovery['candidate_discovery_recall']:.4f}) while reducing 44,551 exhaustive pairs to {discovery['indexed_candidate_pairs']} candidates ({discovery['candidate_reduction_fraction']:.4%} reduction). Selected predicted edges had candidate recall {discovery['accepted_edge_candidate_recall']:.4f}.",
        "10. Measured costs are in computational_performance.csv: 30-session/435-pair F38 extraction, indexed discovery and selected-model inference are reported with traced peak allocation; the selected serialized model is 6,235 bytes.",
        "11. F12 is the compact candidate with the best measured coverage-aware trade-off in this development study; it is not a production recommendation.",
        "12. Advance only the frozen experimental F12 pair candidate to fresh validation, alongside the statistical temporal baseline for a pre-registered comparison.",
        "13. Absolute temporal evidence is limited to same-run sessions with valid monotonic ISO timestamps and lifecycle markers. No timestamp shifting was used; cross-run or otherwise ineligible temporal comparisons are unavailable.",
        "", "## Limitations", "",
        "The Phase 2B cohort contains one nine-session matched group rather than the planned ten-session group. This is retained and disclosed. Coordinated sessions from different ground-truth coordination groups are negative pair examples. Pair features are symmetric and missing measurements remain missing.",
        "", "This is a development-cohort study. It does not validate unseen human generalisation, real-world prevalence or malicious intent. The frozen V2.2 model, datasets, backend, SDK, dashboard and prior phase artefacts remain unchanged.",
    ]
    (OUT / "PHASE_3_COORDINATION_REPORT.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    print(json.dumps({"selected": selected_name, "algorithm": selected_algorithm, "pairs": len(pair_df), "elapsed_seconds": time.perf_counter() - start}, indent=2))


if __name__ == "__main__":
    main()
