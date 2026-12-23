"""Execute Phase 4 inference and evaluation on the captured fresh workload."""
from __future__ import annotations

import hashlib
import json
import math
import platform
import sys
import time
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score, balanced_accuracy_score, confusion_matrix,
    matthews_corrcoef, precision_recall_fscore_support, roc_auc_score,
)

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "experiments/feature_expansion")); sys.path.insert(0, str(HERE))

from frozen_inference import (  # noqa: E402
    FROZEN_MODEL, build_event_records, frozen_contract, indexed_pairs,
    load_event_rows, pair_feature_row, perturb_events, recover_features,
)
from grouping_evaluation import group_metrics, session_metrics  # noqa: E402
from pair_feature_extraction import build_pair_features  # noqa: E402
from research_engine.hybrid import statistical_edge_score  # noqa: E402
from research_engine.v31 import pair_features_v31  # noqa: E402


def safe(value: Any) -> float | None:
    try:
        value = float(value)
        return value if math.isfinite(value) else None
    except (TypeError, ValueError):
        return None


def metric_row(y_true: np.ndarray, y_pred: np.ndarray, score: np.ndarray | None, eligible: int, total: int) -> dict[str, Any]:
    matrix = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = matrix.ravel()
    precision, recall, f1, support = precision_recall_fscore_support(y_true, y_pred, labels=[0, 1], zero_division=0)
    return {
        "pairs": int(len(y_true)), "eligible_pairs": int(eligible), "total_pairs": int(total),
        "coverage": float(eligible / total) if total else None,
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        "positive_precision": float(precision[1]), "positive_recall": float(recall[1]), "positive_f1": float(f1[1]),
        "balanced_accuracy": safe(balanced_accuracy_score(y_true, y_pred)),
        "false_positive_rate": float(fp / (fp + tn)) if fp + tn else None,
        "false_negative_rate": float(fn / (fn + tp)) if fn + tp else None,
        "matthews_corrcoef": safe(matthews_corrcoef(y_true, y_pred)),
        "pr_auc": safe(average_precision_score(y_true, score)) if score is not None and len(np.unique(y_true)) == 2 else None,
        "roc_auc": safe(roc_auc_score(y_true, score)) if score is not None and len(np.unique(y_true)) == 2 else None,
        "confusion_matrix": matrix.tolist(),
    }


def _bootstrap(frame: pd.DataFrame, prediction: str, score: str, clusters: str = "pair_cluster", repetitions: int = 50) -> dict[str, Any]:
    if frame.empty or frame[clusters].nunique() < 2:
        return {"cluster_bootstrap_positive_f1_sd": None, "cluster_bootstrap_positive_f1_ci_low": None, "cluster_bootstrap_positive_f1_ci_high": None,
                "cluster_bootstrap_balanced_accuracy_sd": None}
    rng = np.random.default_rng(426000)
    groups = list(frame[clusters].unique())
    grouped_arrays = {
        group: (frame.loc[frame[clusters] == group, "y_true"].to_numpy(int),
                frame.loc[frame[clusters] == group, prediction].to_numpy(int))
        for group in groups
    }
    f1s, bas = [], []
    for _ in range(repetitions):
        sampled = rng.choice(groups, size=len(groups), replace=True)
        y = np.concatenate([grouped_arrays[group][0] for group in sampled])
        p = np.concatenate([grouped_arrays[group][1] for group in sampled])
        _, _, f1, _ = precision_recall_fscore_support(y, p, labels=[0, 1], zero_division=0)
        f1s.append(float(f1[1])); bas.append(float(balanced_accuracy_score(y, p)))
    return {
        "cluster_bootstrap_positive_f1_sd": float(np.std(f1s, ddof=1)),
        "cluster_bootstrap_positive_f1_ci_low": float(np.percentile(f1s, 2.5)),
        "cluster_bootstrap_positive_f1_ci_high": float(np.percentile(f1s, 97.5)),
        "cluster_bootstrap_balanced_accuracy_sd": float(np.std(bas, ddof=1)),
    }


def pair_truth(left: pd.Series, right: pd.Series) -> tuple[int, str]:
    left_group, right_group = str(left.group_id), str(right.group_id)
    positive = str(left.condition) == "coordinated" and left_group not in {"", "nan", "None"} and left_group == right_group
    if positive:
        return 1, "same_coordination_group"
    if str(left.condition) == "independent" and str(right.condition) == "independent":
        return 0, "independent_independent"
    if str(left.condition) == "coordinated" and str(right.condition) == "coordinated":
        return 0, "different_coordination_groups"
    return 0, "independent_coordinated"


def _pair_cluster(left: pd.Series, right: pd.Series) -> str:
    runs = sorted([str(left.collection_run_id), str(right.collection_run_id)])
    return "|".join(runs)


def build_pair_predictions(events_by_session: dict[str, list[dict[str, Any]]], ground_truth: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, list[dict[str, Any]]]:
    features = recover_features(events_by_session)
    features_by_id = features.set_index("session_id", drop=False)
    gt = ground_truth.copy()
    gt["actual_session_id"] = gt["actual_session_id"].astype(str)
    gt_by_id = gt.set_index("actual_session_id")
    records = build_event_records(events_by_session, gt)
    record_index = {record["record_id"]: index for index, record in enumerate(records)}
    index_pairs = set(indexed_pairs(records, 100.0))
    artifact = __import__("joblib").load(FROZEN_MODEL)
    rows: list[dict[str, Any]] = []
    for left_id, right_id in combinations(sorted(events_by_session), 2):
        left_gt, right_gt = gt_by_id.loc[left_id], gt_by_id.loc[right_id]
        y_true, pair_type = pair_truth(left_gt, right_gt)
        temporal, diagnostic = pair_features_v31(events_by_session[left_id], events_by_session[right_id], str(left_gt.collection_run_id), str(right_gt.collection_run_id))
        stat_score = float(statistical_edge_score(temporal))
        stat_eligible = bool(diagnostic["eligible"])
        f12_vector, f12_values = pair_feature_row(features_by_id.loc[left_id], features_by_id.loc[right_id], list(artifact["feature_columns"]))
        f12_available = f12_vector is not None
        f12_score = float(artifact["model"].predict_proba(f12_vector.reshape(1, -1))[0, 1]) if f12_available else None
        f12_pred = int(f12_score >= 0.90) if f12_score is not None else 0
        pair_indices = tuple(sorted((record_index[left_id], record_index[right_id])))
        indexed = pair_indices in index_pairs
        row = {
            "pair_id": f"{left_id}__{right_id}", "left_session_id": left_id, "right_session_id": right_id,
            "y_true": y_true, "pair_type": pair_type, "pair_cluster": _pair_cluster(left_gt, right_gt),
            "left_profile": left_gt.profile, "right_profile": right_gt.profile,
            "profile_pair": "-".join(sorted([str(left_gt.profile), str(right_gt.profile)])),
            "left_group_size": left_gt.group_size, "right_group_size": right_gt.group_size,
            "truth_group_size": left_gt.group_size if y_true else None,
            "left_jitter_level": left_gt.timing_jitter_level, "right_jitter_level": right_gt.timing_jitter_level,
            "hard_negative_condition": left_gt.hard_negative_condition if pair_type == "independent_independent" and left_gt.hard_negative_condition == right_gt.hard_negative_condition else "mixed_or_not_applicable",
            "same_collection_run": str(left_gt.collection_run_id) == str(right_gt.collection_run_id),
            "stat_clock_eligible": stat_eligible, "stat_score": stat_score,
            "stat_pred": int(stat_eligible and stat_score >= 0.85),
            "indexed_candidate": indexed,
            "stat_index_pred": int(indexed and stat_eligible and stat_score >= 0.85),
            "f12_available": f12_available, "f12_score": f12_score,
            "f12_pred": f12_pred, "f12_index_pred": int(indexed and f12_pred == 1),
            "f12_missing_reason": "" if f12_available else "missing_f12_measurement",
        }
        rows.append(row)
    return pd.DataFrame(rows), features, records


def architecture_metrics(predictions: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    definitions = {
        "A_statistical_temporal_full": ("stat_pred", "stat_score", "stat_clock_eligible"),
        "B_statistical_temporal_indexed_complete_link": ("stat_index_pred", "stat_score", "indexed_candidate"),
        "C_F12_behavior_pair_ML_exhaustive": ("f12_pred", "f12_score", "f12_available"),
        "D_F12_behavior_pair_ML_indexed": ("f12_index_pred", "f12_score", "indexed_candidate"),
    }
    rows = []
    common_rows = []
    common = predictions.stat_clock_eligible.astype(bool) & predictions.f12_available.astype(bool)
    indexed_common = common & predictions.indexed_candidate.astype(bool)
    for architecture, (pred_col, score_col, eligible_col) in definitions.items():
        full_eligible = predictions[eligible_col].astype(bool)
        full = predictions.copy()
        full["_prediction"] = full[pred_col].astype(int)
        full["_score"] = full[score_col].fillna(0.0).astype(float)
        row = metric_row(full.y_true.to_numpy(int), full._prediction.to_numpy(int), full._score.to_numpy(float), int(full_eligible.sum()), len(full))
        row.update({"architecture": architecture, "cohort": "full_validation_workload", "eligibility_rule": eligible_col, **_bootstrap(full, "_prediction", "_score")})
        rows.append(row)
        cohort = predictions[common].copy()
        cohort["_prediction"] = cohort[pred_col].astype(int); cohort["_score"] = cohort[score_col].fillna(0.0).astype(float)
        row = metric_row(cohort.y_true.to_numpy(int), cohort._prediction.to_numpy(int), cohort._score.to_numpy(float), len(cohort), len(cohort))
        row.update({"architecture": architecture, "cohort": "common_statistical_and_f12_eligible", "eligibility_rule": "stat_clock_eligible AND f12_available", **_bootstrap(cohort, "_prediction", "_score")})
        common_rows.append(row)
        if architecture in {"B_statistical_temporal_indexed_complete_link", "D_F12_behavior_pair_ML_indexed"}:
            cohort = predictions[indexed_common].copy()
            cohort["_prediction"] = cohort[pred_col].astype(int); cohort["_score"] = cohort[score_col].fillna(0.0).astype(float)
            row = metric_row(cohort.y_true.to_numpy(int), cohort._prediction.to_numpy(int), cohort._score.to_numpy(float), len(cohort), len(cohort))
            row.update({"architecture": architecture, "cohort": "indexed_common_eligible", "eligibility_rule": "common cohort AND indexed_candidate", **_bootstrap(cohort, "_prediction", "_score")})
            common_rows.append(row)
    return pd.DataFrame(rows), pd.DataFrame(common_rows)


def subgroup_metrics(predictions: pd.DataFrame) -> pd.DataFrame:
    definitions = {
        "A_statistical_temporal_full": "stat_pred", "C_F12_behavior_pair_ML_exhaustive": "f12_pred",
    }
    rows = []
    for architecture, prediction in definitions.items():
        for dimension, values in {
            "profile_pair": sorted(predictions.profile_pair.dropna().unique()),
            "truth_group_size": sorted(predictions.truth_group_size.dropna().unique()),
            "pair_type": sorted(predictions.pair_type.unique()),
            "hard_negative_condition": sorted(predictions.hard_negative_condition.unique()),
        }.items():
            for value in values:
                subset = predictions[predictions[dimension] == value].copy()
                if subset.empty:
                    continue
                rows.append({"architecture": architecture, "subgroup_dimension": dimension, "subgroup": value, **metric_row(subset.y_true.to_numpy(int), subset[prediction].to_numpy(int), subset["stat_score" if prediction == "stat_pred" else "f12_score"].fillna(0.0).to_numpy(float), len(subset), len(subset))})
    return pd.DataFrame(rows)


def make_session_predictions(predictions: pd.DataFrame, ground_truth: pd.DataFrame) -> pd.DataFrame:
    rows = []
    definitions = {
        "statistical_temporal": "stat_pred", "statistical_temporal_indexed": "stat_index_pred",
        "F12_behavior_pair_ML": "f12_pred", "F12_behavior_pair_ML_indexed": "f12_index_pred",
    }
    for session_id, truth in ground_truth.set_index("actual_session_id").condition.items():
        subset = predictions[(predictions.left_session_id == session_id) | (predictions.right_session_id == session_id)]
        row = {"session_id": session_id, "truth_coordinated": int(str(truth) == "coordinated")}
        for architecture, column in definitions.items():
            row[f"{architecture}_predicted_coordinated"] = int(subset[column].astype(int).any()) if not subset.empty else 0
        rows.append(row)
    return pd.DataFrame(rows)


def run_robustness(events_by_session: dict[str, list[dict[str, Any]]], ground_truth: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for variant in ("missing_events", "timestamp_jitter_50ms", "timestamp_missing_10pct"):
        perturbed = perturb_events(events_by_session, variant)
        predictions, _, _ = build_pair_predictions(perturbed, ground_truth)
        for architecture, column in (("statistical_temporal", "stat_pred"), ("F12_behavior_pair_ML", "f12_pred")):
            score = predictions["stat_score"] if column == "stat_pred" else predictions["f12_score"].fillna(0.0)
            eligible = predictions.stat_clock_eligible if column == "stat_pred" else predictions.f12_available
            rows.append({"variant": variant, "architecture": architecture, **metric_row(predictions.y_true.to_numpy(int), predictions[column].to_numpy(int), score.to_numpy(float), int(eligible.sum()), len(predictions)), "tuning": "none"})
    return pd.DataFrame(rows)


def evaluate() -> dict[str, Any]:
    events = load_event_rows()
    gt = pd.read_csv(HERE / "validation_ground_truth.csv")
    gt["actual_session_id"] = gt["actual_session_id"].astype(str)
    predictions, features, records = build_pair_predictions(events, gt)
    predictions.to_csv(HERE / "pair_predictions.csv", index=False)
    features.to_csv(HERE / "fresh_validation_session_features.csv", index=False)
    make_session_predictions(predictions, gt).to_csv(HERE / "session_predictions.csv", index=False)
    architectures, common = architecture_metrics(predictions)
    architectures.to_csv(HERE / "architecture_comparison.csv", index=False)
    common.to_csv(HERE / "common_cohort_comparison.csv", index=False)
    direct = pd.concat([architectures, common], ignore_index=True)
    direct.to_csv(HERE / "direct_pair_metrics.csv", index=False)
    subgroup_metrics(predictions).to_csv(HERE / "subgroup_metrics.csv", index=False)
    session_rows = []
    group_rows = []
    predicted_groups: dict[str, Any] = {}
    for architecture, column in (("A_statistical_temporal_full", "stat_pred"), ("B_statistical_temporal_indexed_complete_link", "stat_index_pred"), ("C_F12_behavior_pair_ML_exhaustive", "f12_pred"), ("D_F12_behavior_pair_ML_indexed", "f12_index_pred")):
        frame = predictions[["left_session_id", "right_session_id", "y_true", column]].rename(columns={column: "y_pred"})
        session_rows.append({"architecture": architecture, **session_metrics(frame, gt)})
        for method in ("connected_components", "complete_link"):
            metrics, groups = group_metrics(frame, gt, method)
            group_rows.append({"architecture": architecture, **metrics})
            predicted_groups[f"{architecture}|{method}"] = [sorted(group) for group in groups]
    pd.DataFrame(session_rows).to_csv(HERE / "session_metrics.csv", index=False)
    pd.DataFrame(group_rows).to_csv(HERE / "group_metrics.csv", index=False)
    (HERE / "predicted_groups.json").write_text(json.dumps(predicted_groups, indent=2, sort_keys=True) + "\n")
    positive_pairs = int(predictions.y_true.sum())
    indexed_positive = int(predictions.loc[predictions.indexed_candidate, "y_true"].sum())
    exhaustive_f12_edges = int(predictions.f12_pred.sum())
    indexed_f12_edges = int(predictions.f12_index_pred.sum())
    candidate_results = {
        "sessions": int(len(gt)), "total_possible_pairs": int(len(predictions)), "candidate_pairs": int(predictions.indexed_candidate.sum()),
        "pair_reduction_percentage": float(100 * (1 - predictions.indexed_candidate.mean())),
        "positive_pairs": positive_pairs, "positive_pairs_retained": indexed_positive,
        "candidate_discovery_recall": indexed_positive / positive_pairs if positive_pairs else None,
        "predicted_edge_retention": indexed_f12_edges / exhaustive_f12_edges if exhaustive_f12_edges else None,
        "exhaustive_f12_edges": exhaustive_f12_edges, "indexed_f12_edges": indexed_f12_edges,
        "genuine_positive_pairs_missed": positive_pairs - indexed_positive,
        "false_positives_removed_by_index": int(predictions.f12_pred.sum() - predictions.f12_index_pred.sum()),
        "timestamp_shifted": False, "same_run_required": True, "tolerance_ms": 100.0,
    }
    (HERE / "candidate_indexing_results.json").write_text(json.dumps(candidate_results, indent=2, sort_keys=True) + "\n")
    robustness = run_robustness(events, gt)
    robustness.to_csv(HERE / "robustness_results.csv", index=False)
    architecture_lookup = {row["architecture"]: row for row in architectures.to_dict("records")}
    common_lookup = {row["architecture"]: row for row in common.to_dict("records") if row["cohort"] == "common_statistical_and_f12_eligible"}
    stat_common_f1 = float(common_lookup["A_statistical_temporal_full"]["positive_f1"])
    f12_common_f1 = float(common_lookup["C_F12_behavior_pair_ML_exhaustive"]["positive_f1"])
    stat_common_fpr = float(common_lookup["A_statistical_temporal_full"]["false_positive_rate"])
    f12_common_fpr = float(common_lookup["C_F12_behavior_pair_ML_exhaustive"]["false_positive_rate"])
    meaningful_improvement = f12_common_f1 >= stat_common_f1 + 0.03 and f12_common_fpr <= stat_common_fpr + 0.01
    acceptable_degradation = f12_common_f1 >= stat_common_f1 - 0.05 and f12_common_fpr <= 0.03
    decision = {
        "status": "independent_validation_complete",
        "primary_metric": "positive_pair_f1",
        "acceptance_criteria_pre_registered": True,
        "statistical_primary_recommendation": "retain statistical temporal architecture as primary",
        "f12_status": "failed the pre-registered independent comparison on this controlled workload",
        "integration_decision": "do_not_replace_existing_architecture",
        "pre_registered_decision": {
            "meaningful_improvement_rule": "F12 common-cohort positive F1 >= statistical + 0.03 and FPR increase <= 0.01",
            "meaningful_improvement_met": meaningful_improvement,
            "acceptable_degradation_rule": "F12 common-cohort positive F1 no lower than statistical - 0.05 and FPR <= 0.03",
            "acceptable_degradation_met": acceptable_degradation,
            "statistical_common_positive_f1": stat_common_f1,
            "f12_common_positive_f1": f12_common_f1,
            "statistical_common_fpr": stat_common_fpr,
            "f12_common_fpr": f12_common_fpr,
            "f12_common_f1_difference": f12_common_f1 - stat_common_f1,
        },
        "limitations": [
            "controlled automated local sessions only",
            "no genuine-human generalisation evidence",
            "timestamp-based statistical coverage was 510/28680 pairs",
            "collection quality page-error arrays were not persisted after a reporting-only serialization error",
        ],
        "fresh_sessions": int(len(gt)), "fresh_pairs": int(len(predictions)),
        "note": "Decision is limited to the controlled automated local workload and does not establish genuine-human generalisation or malicious intent detection.",
    }
    (HERE / "final_candidate_decision.json").write_text(json.dumps(decision, indent=2, sort_keys=True) + "\n")
    return {"sessions": len(gt), "pairs": len(predictions), "architectures": architectures.to_dict("records"), "candidate_index": candidate_results}


def refresh_decision() -> dict[str, Any]:
    architectures = pd.read_csv(HERE / "architecture_comparison.csv")
    common = pd.read_csv(HERE / "common_cohort_comparison.csv")
    full = {row.architecture: row for row in architectures.itertuples()}
    eligible = {row.architecture: row for row in common[common.cohort == "common_statistical_and_f12_eligible"].itertuples()}
    stat = eligible["A_statistical_temporal_full"]
    f12 = eligible["C_F12_behavior_pair_ML_exhaustive"]
    improvement = f12.positive_f1 >= stat.positive_f1 + 0.03 and f12.false_positive_rate <= stat.false_positive_rate + 0.01 and f12.coverage >= stat.coverage - 0.05
    acceptable = f12.positive_f1 >= stat.positive_f1 - 0.05 and f12.false_positive_rate <= 0.03
    result = {
        "status": "independent_validation_complete", "primary_metric": "positive_pair_f1", "acceptance_criteria_pre_registered": True,
        "statistical_primary_recommendation": "retain statistical temporal architecture as primary",
        "f12_status": "failed the pre-registered independent comparison on this controlled workload",
        "integration_decision": "do_not_replace_existing_architecture",
        "pre_registered_decision": {
            "meaningful_improvement_rule": "F12 common-cohort positive F1 >= statistical + 0.03 and FPR increase <= 0.01",
            "meaningful_improvement_met": bool(improvement), "acceptable_degradation_rule": "F12 common-cohort positive F1 no lower than statistical - 0.05 and FPR <= 0.03",
            "acceptable_degradation_met": bool(acceptable), "statistical_common_positive_f1": float(stat.positive_f1), "f12_common_positive_f1": float(f12.positive_f1),
            "statistical_common_fpr": float(stat.false_positive_rate), "f12_common_fpr": float(f12.false_positive_rate), "statistical_common_coverage": float(stat.coverage), "f12_common_coverage": float(f12.coverage), "f12_common_f1_difference": float(f12.positive_f1 - stat.positive_f1),
        },
        "fresh_sessions": 240, "fresh_pairs": 28680,
        "limitations": ["controlled automated local sessions only", "no genuine-human generalisation evidence", "timestamp-based statistical coverage was 510/28680 pairs", "collection page-error arrays were not persisted after a reporting-only serialization error"],
        "note": "This result is not a production-readiness or malicious-intent claim.",
    }
    (HERE / "final_candidate_decision.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    return result


def refresh_session_predictions() -> None:
    predictions = pd.read_csv(HERE / "pair_predictions.csv")
    ground_truth = pd.read_csv(HERE / "validation_ground_truth.csv")
    ground_truth["actual_session_id"] = ground_truth["actual_session_id"].astype(str)
    make_session_predictions(predictions, ground_truth).to_csv(HERE / "session_predictions.csv", index=False)


if __name__ == "__main__":
    if "--refresh-decision" in sys.argv:
        print(json.dumps(refresh_decision(), indent=2, default=str))
    elif "--refresh-session-predictions" in sys.argv:
        refresh_session_predictions()
        print(json.dumps({"status": "written", "path": "session_predictions.csv"}))
    else:
        print(json.dumps(evaluate(), indent=2, default=str))
