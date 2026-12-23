"""Evaluate all frozen Phase 4C architectures on the immutable fresh snapshot."""
from __future__ import annotations

import itertools
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, balanced_accuracy_score, confusion_matrix, f1_score, matthews_corrcoef, precision_score, recall_score, roc_auc_score

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
P4B = ROOT / "experiments/feature_expansion/phase_4b"
P3 = ROOT / "experiments/feature_expansion/phase_3"
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(P4B)); sys.path.insert(0, str(ROOT / "experiments/feature_expansion")); sys.path.insert(0, str(ROOT))

from canonical_feature_transform import CONTRACTS, transform_pair  # noqa: E402
from feature_recovery import recover_session  # noqa: E402
from final_candidate_inference import FinalCandidateInference  # noqa: E402
from phase4b3_common import batch_transform, selective_f12  # noqa: E402
from research_engine.candidate_index import discover_temporal_candidates, exhaustive_pairs  # noqa: E402
from research_engine.hybrid import complete_link_groups, statistical_edge_score  # noqa: E402
from research_engine.v31 import PAIR_FEATURES_V31, pair_matrix_v31_for_pairs  # noqa: E402

EVENTS_PATH = HERE / "data/raw_sdk_events.jsonl"
GROUND_TRUTH_PATH = HERE / "validation_ground_truth.csv"
OUT = HERE
TOLERANCE_MS = 100.0


def load_snapshot() -> tuple[dict[str, list[dict[str, Any]]], pd.DataFrame]:
    events: dict[str, list[dict[str, Any]]] = defaultdict(list)
    with EVENTS_PATH.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                event = json.loads(line)
                events[str(event["SessionID"])].append(event)
    truth = pd.read_csv(GROUND_TRUTH_PATH, keep_default_na=False)
    truth["actual_session_id"] = truth["actual_session_id"].astype(str)
    truth = truth[truth["completed"].astype(str).str.lower().eq("true")].copy()
    if len(events) != len(truth):
        raise RuntimeError(f"raw event session count {len(events)} does not match completed truth rows {len(truth)}")
    missing = set(truth.actual_session_id) - set(events)
    if missing: raise RuntimeError(f"missing raw events for session IDs: {sorted(missing)[:3]}")
    return dict(events), truth.reset_index(drop=True)


def safe(value: Any) -> float | None:
    try:
        return float(value) if np.isfinite(float(value)) else None
    except (TypeError, ValueError): return None


def pair_truth(left: pd.Series, right: pd.Series) -> tuple[int, str]:
    if left.condition == "coordinated" and right.condition == "coordinated" and left.group_id and left.group_id == right.group_id:
        return 1, "same_coordination_group"
    if left.condition == "independent" and right.condition == "independent":
        category = "independent_independent"
    elif left.condition != right.condition:
        category = "independent_coordinated"
    else:
        category = "different_coordination_groups"
    return 0, category


def metric_row(y_true: np.ndarray, prediction: np.ndarray, scores: np.ndarray | None, eligible: int, universe: int, unavailable: int = 0) -> dict[str, Any]:
    matrix = confusion_matrix(y_true, prediction, labels=[0, 1]); tn, fp, fn, tp = [int(x) for x in matrix.ravel()]
    positive = int(y_true.sum()); negatives = int(len(y_true) - positive)
    result: dict[str, Any] = {
        "pairs": int(len(y_true)), "eligible_pairs": int(eligible), "universe_pairs": int(universe),
        "eligible_coverage": float(eligible / universe) if universe else None,
        "unavailable_predictions": int(unavailable), "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "positive_precision": float(precision_score(y_true, prediction, zero_division=0)),
        "positive_recall": float(recall_score(y_true, prediction, zero_division=0)),
        "positive_f1": float(f1_score(y_true, prediction, zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, prediction)),
        "false_positive_rate": float(fp / (fp + tn)) if fp + tn else None,
        "false_negative_rate": float(fn / (fn + tp)) if fn + tp else None,
        "matthews_corrcoef": float(matthews_corrcoef(y_true, prediction)) if len(np.unique(y_true)) > 1 else None,
        "pr_auc": None, "roc_auc": None,
    }
    if scores is not None and len(scores) and len(np.unique(y_true)) > 1:
        try: result["pr_auc"] = float(average_precision_score(y_true, scores)); result["roc_auc"] = float(roc_auc_score(y_true, scores))
        except ValueError: pass
    return result


def build_endpoints(events: dict[str, list[dict[str, Any]]], truth: pd.DataFrame) -> tuple[list[str], list[dict[str, Any]], dict[str, dict[str, Any]], dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    ids = sorted(truth.actual_session_id.astype(str))
    f12: dict[str, dict[str, Any]] = {}; f38: dict[str, dict[str, Any]] = {}; summaries: dict[str, dict[str, Any]] = {}
    for sid in ids:
        rows = events[sid]
        f12[sid] = selective_f12(rows)
        f38[sid] = recover_session(rows, dataset="phase4c_fresh", collector="V4", source="phase4c_sdk")
        f38[sid]["session_id"] = sid
        # This is an observable workload identifier, not controller truth.
        f12[sid]["session_id"] = sid
        f12[sid]["workload"] = "phase4c-fresh"
        summaries[sid] = {"events": rows, "workload": "phase4c-fresh"}
    return ids, [summaries[sid] for sid in ids], f12, f38, summaries


def score_behavioural(candidate: str, endpoints: dict[str, dict[str, Any]], ids: list[str], pairs: list[tuple[int, int]], matrix: np.ndarray, truth_by_id: dict[str, pd.Series], discovery: set[tuple[str, str]] | None) -> list[dict[str, Any]]:
    if candidate in {"B_genuine_F12", "C_minimal_abs"}:
        inference = FinalCandidateInference(candidate)
        key = "B" if candidate.startswith("B") else "C"
        model = inference.model; threshold = inference.threshold; feature_columns = inference.columns
    else:
        artifact = joblib.load(P3 / "models/selected_pair_candidate.joblib")
        model = artifact["model"]; threshold = 0.90; key = "A"; feature_columns = artifact["feature_columns"]
    complete = np.isfinite(matrix).all(axis=1)
    probabilities = np.full(len(pairs), np.nan, dtype=float)
    if complete.any():
        classes = np.asarray(model.classes_); positive_index = int(np.flatnonzero(classes == 1)[0])
        probabilities[complete] = model.predict_proba(pd.DataFrame(matrix[complete], columns=feature_columns))[:, positive_index]
    rows: list[dict[str, Any]] = []
    for index, (left_index, right_index) in enumerate(pairs):
        left_id, right_id = ids[left_index], ids[right_index]
        left_truth, right_truth = truth_by_id[left_id], truth_by_id[right_id]
        y_true, category = pair_truth(left_truth, right_truth)
        pair_id = "__".join(sorted((left_id, right_id)))
        in_index = discovery is None or (min(left_id, right_id), max(left_id, right_id)) in discovery
        scored = bool(in_index and complete[index])
        probability = float(probabilities[index]) if scored else None
        prediction = int(scored and probability >= threshold)
        rows.append({
            "candidate": candidate, "mode": "indexed" if discovery is not None else "exhaustive",
            "pair_id": pair_id, "left_session_id": left_id, "right_session_id": right_id,
            "left_profile": left_truth.profile, "right_profile": right_truth.profile,
            "left_condition": left_truth.condition, "right_condition": right_truth.condition,
            "left_group_id": left_truth.group_id, "right_group_id": right_truth.group_id,
            "left_timing_condition": left_truth.timing_condition, "right_timing_condition": right_truth.timing_condition,
            "pair_category": category, "y_true": y_true, "score": probability, "threshold": threshold,
            "prediction": prediction, "eligible": scored, "candidate_discovered": bool(in_index),
            "unavailable_reason": "missing_or_nonfinite_pair_inputs" if in_index and not complete[index] else ("excluded_by_timestamp_index" if not in_index else ""),
        })
    return rows


def score_statistical(ids: list[str], records: list[dict[str, Any]], truth_by_id: dict[str, pd.Series], pairs: list[tuple[int, int]], discovery: set[tuple[str, str]] | None) -> list[dict[str, Any]]:
    matrix, extracted, diagnostics = pair_matrix_v31_for_pairs(records, pairs)
    scores = np.asarray([statistical_edge_score(dict(zip(PAIR_FEATURES_V31, row))) if diag["eligible"] else np.nan for row, diag in zip(matrix, diagnostics)], dtype=float)
    rows: list[dict[str, Any]] = []
    for index, (left_index, right_index) in enumerate(extracted):
        left_id, right_id = ids[left_index], ids[right_index]
        left_truth, right_truth = truth_by_id[left_id], truth_by_id[right_id]
        y_true, category = pair_truth(left_truth, right_truth)
        pair_id = "__".join(sorted((left_id, right_id)))
        discovered = discovery is None or (min(left_id, right_id), max(left_id, right_id)) in discovery
        eligible = bool(discovered and diagnostics[index]["eligible"])
        score = float(scores[index]) if eligible else None
        prediction = int(eligible and score >= 0.85)
        rows.append({
            "candidate": "statistical_temporal", "mode": "indexed" if discovery is not None else "exhaustive",
            "pair_id": pair_id, "left_session_id": left_id, "right_session_id": right_id,
            "left_profile": left_truth.profile, "right_profile": right_truth.profile,
            "left_condition": left_truth.condition, "right_condition": right_truth.condition,
            "left_group_id": left_truth.group_id, "right_group_id": right_truth.group_id,
            "left_timing_condition": left_truth.timing_condition, "right_timing_condition": right_truth.timing_condition,
            "pair_category": category, "y_true": y_true, "score": score, "threshold": 0.85,
            "prediction": prediction, "eligible": eligible, "candidate_discovered": bool(discovered),
            "unavailable_reason": "incomparable_or_unverified_clock" if discovered and not diagnostics[index]["eligible"] else ("excluded_by_timestamp_index" if not discovered else ""),
        })
    return rows


def session_metrics(rows: list[dict[str, Any]], truth: pd.DataFrame) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    ids = sorted(truth.actual_session_id.astype(str)); actual = {str(row.actual_session_id): int(row.condition == "coordinated") for row in truth.itertuples()}; predicted = {sid: 0 for sid in ids}
    for row in rows:
        if row["prediction"]: predicted[row["left_session_id"]] = 1; predicted[row["right_session_id"]] = 1
    y_true = np.asarray([actual[sid] for sid in ids]); y_pred = np.asarray([predicted[sid] for sid in ids])
    per = [{"session_id": sid, "truth_coordinated": int(actual[sid]), "predicted_coordinated": int(predicted[sid]), "candidate": rows[0]["candidate"], "mode": rows[0]["mode"]} for sid in ids]
    matrix = confusion_matrix(y_true, y_pred, labels=[0, 1]); tn, fp, fn, tp = [int(x) for x in matrix.ravel()]
    return {"sessions": len(ids), "coordinated_sessions": int(y_true.sum()), "predicted_coordinated_sessions": int(y_pred.sum()), "tp": tp, "fp": fp, "tn": tn, "fn": fn, "precision": float(precision_score(y_true, y_pred, zero_division=0)), "recall": float(recall_score(y_true, y_pred, zero_division=0)), "f1": float(f1_score(y_true, y_pred, zero_division=0)), "false_positive_rate": float(fp / (fp + tn)) if fp + tn else 0.0, "false_negative_rate": float(fn / (fn + tp)) if fn + tp else 0.0}, per


def grouping_metrics(rows: list[dict[str, Any]], truth: pd.DataFrame, method: str) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    ids = sorted(truth.actual_session_id.astype(str)); accepted = [(row["left_session_id"], row["right_session_id"], float(row["score"] or 0.0)) for row in rows if row["prediction"]]
    if method == "complete_link":
        indexed_groups = complete_link_groups([(ids.index(left), ids.index(right), score) for left, right, score in accepted], len(ids))
        predicted = [[ids[index] for index in group] for group in indexed_groups]
    else:
        predicted = _connected(accepted)
    predicted_sets = [set(group) for group in predicted]
    truth_groups: dict[str, set[str]] = defaultdict(set)
    for row in truth.itertuples():
        if row.condition == "coordinated": truth_groups[str(row.group_id)].add(str(row.actual_session_id))
    purities = []; completeness = []; merges = 0; false_assignments = 0; exact = 0
    for group in predicted_sets:
        overlaps = sorted((len(group & target) for target in truth_groups.values()), reverse=True)
        purities.append(overlaps[0] / len(group) if overlaps else 0.0); merges += int(sum(value > 0 for value in overlaps) > 1); false_assignments += len(group - set().union(*truth_groups.values()))
    for target in truth_groups.values():
        overlap = max((len(target & group) for group in predicted_sets), default=0); completeness.append(overlap / len(target)); exact += int(any(group == target for group in predicted_sets))
    truth_pairs = {(min(a, b), max(a, b)) for target in truth_groups.values() for a, b in itertools.combinations(sorted(target), 2)}
    pred_pairs = {(min(a, b), max(a, b)) for group in predicted_sets for a, b in itertools.combinations(sorted(group), 2)}
    tp, fp, fn = len(truth_pairs & pred_pairs), len(pred_pairs - truth_pairs), len(truth_pairs - pred_pairs)
    group_rows = [{"candidate": rows[0]["candidate"], "mode": rows[0]["mode"], "group_policy": method, "predicted_group_id": f"{rows[0]['candidate']}-{rows[0]['mode']}-{method}-{index + 1:03d}", "member_session_ids": "|".join(sorted(group)), "member_count": len(group), "truth_group_ids": "|".join(sorted({str(row.actual_session_id) for row in truth.itertuples() if str(row.actual_session_id) in group and row.condition == 'coordinated'}))} for index, group in enumerate(predicted_sets)]
    result = {"candidate": rows[0]["candidate"], "mode": rows[0]["mode"], "group_policy": method, "truth_groups": len(truth_groups), "predicted_groups": len(predicted_sets), "exact_group_recovery": exact, "group_purity": float(np.mean(purities)) if purities else 0.0, "group_completeness": float(np.mean(completeness)) if completeness else 0.0, "false_merges": merges, "false_splits": sum(1 for target in truth_groups.values() if not any(target <= group for group in predicted_sets)), "incorrect_independent_assignments": false_assignments, "missed_coordinated_groups": sum(1 for target in truth_groups.values() if not any(target & group for group in predicted_sets)), "pairwise_group_precision": tp / (tp + fp) if tp + fp else 0.0, "pairwise_group_recall": tp / (tp + fn) if tp + fn else 0.0, "pairwise_group_f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0, "predicted_group_sizes": [len(group) for group in predicted_sets]}
    return result, group_rows


def _connected(accepted: list[tuple[str, str, float]]) -> list[list[str]]:
    adjacency: dict[str, set[str]] = defaultdict(set)
    for left, right, _ in accepted: adjacency[left].add(right); adjacency[right].add(left)
    groups = []; unseen = set(adjacency)
    while unseen:
        root = unseen.pop(); group = {root}; stack = [root]
        while stack:
            current = stack.pop()
            for neighbour in adjacency[current] - group: group.add(neighbour); unseen.discard(neighbour); stack.append(neighbour)
        groups.append(sorted(group))
    return groups


def evaluate() -> dict[str, Any]:
    events, truth = load_snapshot(); ids, records, f12, f38, summaries = build_endpoints(events, truth)
    truth_by_id = {str(row.actual_session_id): row for row in truth.itertuples()}
    all_pairs = list(itertools.combinations(range(len(ids)), 2)); pair_count = len(all_pairs)
    session_index = {sid: index for index, sid in enumerate(ids)}
    indexed_index_pairs = discover_temporal_candidates(records, TOLERANCE_MS)
    indexed_ids = {(min(ids[left], ids[right]), max(ids[left], ids[right])) for left, right in indexed_index_pairs}
    f12_endpoints = [f12[sid] for sid in ids]; f38_endpoints = [f38[sid] for sid in ids]
    b_matrix = batch_transform(f12_endpoints, all_pairs, CONTRACTS["B"]); c_matrix = batch_transform(f12_endpoints, all_pairs, CONTRACTS["C"]); a_matrix = batch_transform(f38_endpoints, all_pairs, CONTRACTS["A"])
    rows: list[dict[str, Any]] = []
    for candidate, matrix in (("A_F38_restored", a_matrix), ("B_genuine_F12", b_matrix), ("C_minimal_abs", c_matrix)):
        rows.extend(score_behavioural(candidate, f38 if candidate.startswith("A") else f12, ids, all_pairs, matrix, truth_by_id, None))
        rows.extend(score_behavioural(candidate, f38 if candidate.startswith("A") else f12, ids, all_pairs, matrix, truth_by_id, indexed_ids) if candidate.startswith("B") or candidate.startswith("C") else [])
    rows.extend(score_statistical(ids, records, truth_by_id, all_pairs, None))
    # Keep indexed statistical predictions on the full pair universe so that
    # excluded pairs are explicit negatives/missed detections rather than
    # disappearing from the evaluation table.
    rows.extend(score_statistical(ids, records, truth_by_id, all_pairs, indexed_ids))
    pair_frame = pd.DataFrame(rows); pair_frame.to_csv(OUT / "validation_pair_predictions.csv", index=False)
    architecture_rows = []; common_rows = []; session_rows = []; session_prediction_rows = []; group_rows = []; group_metric_rows = []
    for (candidate, mode), group in pair_frame.groupby(["candidate", "mode"], sort=True):
        y = group.y_true.to_numpy(int); pred = group.prediction.to_numpy(int); eligible = int(group.eligible.sum()); score_mask = group.score.notna().to_numpy(); scores = group.loc[score_mask, "score"].to_numpy(float) if score_mask.any() else None; y_score = group.loc[score_mask, "y_true"].to_numpy(int) if score_mask.any() else None
        metrics = metric_row(y, pred, scores if scores is not None and y_score is not None and len(np.unique(y_score)) > 1 else None, eligible, pair_count, int(((group.candidate_discovered) & (~group.eligible)).sum()))
        positive_ids = set(pair_frame.loc[(pair_frame["candidate"] == candidate) & (pair_frame["y_true"] == 1), "pair_id"])
        discovered_positive = set(group.loc[(group.y_true == 1) & (group.candidate_discovered), "pair_id"])
        accepted = set(group.loc[group.prediction == 1, "pair_id"])
        exhaustive = pair_frame[(pair_frame["candidate"] == candidate) & (pair_frame["mode"] == "exhaustive")]
        exhaustive_accepted = set(exhaustive.loc[exhaustive.prediction == 1, "pair_id"])
        metrics.update({"candidate": candidate, "mode": mode, "candidate_pairs": int(group.candidate_discovered.sum()), "candidate_discovery_coverage": float(group.candidate_discovered.mean()), "positive_candidate_recall": len(discovered_positive) / len(positive_ids) if positive_ids else None, "accepted_edge_retention_vs_exhaustive": len(accepted & exhaustive_accepted) / len(exhaustive_accepted) if exhaustive_accepted else 1.0, "excluded_pairs": int((~group.candidate_discovered).sum()), "positive_pairs_excluded": int(((group.y_true == 1) & (~group.candidate_discovered)).sum())})
        architecture_rows.append(metrics)
        sm, sp = session_metrics(group.to_dict("records"), truth); sm.update({"candidate": candidate, "mode": mode}); session_rows.append(sm); session_prediction_rows.extend(sp)
        for method in ("connected_components", "complete_link"):
            gm, gr = grouping_metrics(group.to_dict("records"), truth, method); group_metric_rows.append(gm); group_rows.extend(gr)
    common_architectures = ["statistical_temporal", "B_genuine_F12", "C_minimal_abs", "A_F38_restored"]
    lookup = {}
    for candidate in common_architectures:
        sub = pair_frame[(pair_frame["candidate"] == candidate) & (pair_frame["mode"] == "exhaustive")]
        lookup[candidate] = sub.set_index("pair_id")
    common_ids = set.intersection(*(set(frame.index) for frame in lookup.values()))
    for candidate in common_architectures:
        sub = lookup[candidate].loc[sorted(common_ids)].reset_index(); y = sub.y_true.to_numpy(int); pred = sub.prediction.to_numpy(int); scores = sub.score.to_numpy(float); metrics = metric_row(y, pred, scores, int(sub.eligible.sum()), len(common_ids)); common_rows.append({"candidate": candidate, "mode": "exhaustive", "cohort": "common_all_exhaustive", **metrics})
    architecture = pd.DataFrame(architecture_rows); architecture.to_csv(OUT / "architecture_comparison.csv", index=False)
    common = pd.DataFrame(common_rows); common.to_csv(OUT / "common_cohort_comparison.csv", index=False)
    pair_results = architecture.melt(id_vars=["candidate", "mode"], value_vars=["positive_precision", "positive_recall", "positive_f1", "balanced_accuracy", "false_positive_rate", "pr_auc", "roc_auc", "eligible_coverage"], var_name="metric", value_name="value"); pair_results.to_csv(OUT / "pair_level_results.csv", index=False)
    pd.DataFrame(session_rows).to_csv(OUT / "session_level_results.csv", index=False); pd.DataFrame(session_prediction_rows).to_csv(OUT / "validation_session_predictions.csv", index=False)
    pd.DataFrame(group_metric_rows).to_csv(OUT / "group_level_results.csv", index=False); pd.DataFrame(group_rows).to_csv(OUT / "validation_group_predictions.csv", index=False)
    pair_frame.assign(profile_pair=pair_frame.left_profile.astype(str) + "__" + pair_frame.right_profile.astype(str)).groupby(["candidate", "mode", "profile_pair", "pair_category"], as_index=False).apply(lambda x: pd.Series({"pairs": len(x), "positive_f1": f1_score(x.y_true, x.prediction, zero_division=0), "recall": recall_score(x.y_true, x.prediction, zero_division=0), "fpr": ((x.y_true.eq(0) & x.prediction.eq(1)).sum() / max(1, (x.y_true.eq(0)).sum()))})).reset_index(drop=True).to_csv(OUT / "profile_level_results.csv", index=False)
    pair_frame.groupby(["candidate", "mode", "left_timing_condition", "right_timing_condition"], as_index=False).apply(lambda x: pd.Series({"pairs": len(x), "positive_f1": f1_score(x.y_true, x.prediction, zero_division=0), "recall": recall_score(x.y_true, x.prediction, zero_division=0), "fpr": ((x.y_true.eq(0) & x.prediction.eq(1)).sum() / max(1, (x.y_true.eq(0)).sum()))})).reset_index(drop=True).to_csv(OUT / "timing_condition_results.csv", index=False)
    pair_frame[pair_frame.y_true == 0].groupby(["candidate", "mode", "pair_category"], as_index=False).apply(lambda x: pd.Series({"negative_pairs": len(x), "false_positive_count": int(x.prediction.sum()), "false_positive_rate": float(x.prediction.mean())})).reset_index(drop=True).to_csv(OUT / "negative_pair_category_results.csv", index=False)
    indexing_rows = []
    for candidate in ("statistical_temporal", "B_genuine_F12", "C_minimal_abs"):
        exhaustive = architecture[(architecture["candidate"] == candidate) & (architecture["mode"] == "exhaustive")].iloc[0]
        indexed = architecture[(architecture["candidate"] == candidate) & (architecture["mode"] == "indexed")].iloc[0]
        indexing_rows.append({"candidate": candidate, "unrestricted_pairs": pair_count, "indexed_candidate_pairs": int(indexed.candidate_pairs), "search_space_reduction": float(1 - indexed.candidate_pairs / pair_count), "positive_candidate_recall": indexed.positive_candidate_recall, "accepted_edge_retention": indexed.accepted_edge_retention_vs_exhaustive, "positive_pairs_excluded": indexed.positive_pairs_excluded, "exhaustive_f1": exhaustive.positive_f1, "indexed_f1": indexed.positive_f1, "f1_difference": indexed.positive_f1 - exhaustive.positive_f1})
    pd.DataFrame(indexing_rows).to_csv(OUT / "indexing_comparison.csv", index=False)
    gates = []
    b = architecture[(architecture["candidate"] == "B_genuine_F12") & (architecture["mode"] == "exhaustive")].iloc[0]; bi = architecture[(architecture["candidate"] == "B_genuine_F12") & (architecture["mode"] == "indexed")].iloc[0]
    for name, value, threshold, operator in (("B_positive_recall", b.positive_recall, 0.80, ">="), ("B_positive_f1", b.positive_f1, 0.70, ">="), ("B_fpr", b.false_positive_rate, 0.05, "<="), ("B_eligible_coverage", b.eligible_coverage, 0.90, ">="), ("B_indexed_recall_retention", bi.positive_recall / b.positive_recall if b.positive_recall else 0.0, 0.95, ">="), ("B_indexed_f1_loss", b.positive_f1 - bi.positive_f1, 0.05, "<=")):
        passed = value >= threshold if operator == ">=" else value <= threshold; gates.append({"gate": name, "actual": float(value), "required": threshold, "operator": operator, "passed": bool(passed), "supporting_architecture": "B_genuine_F12", "scope": "pair-level fresh validation"})
    b_group = next((row for row in group_metric_rows if row["candidate"] == "B_genuine_F12" and row["mode"] == "exhaustive" and row["group_policy"] == "complete_link"), None) or {"group_completeness": 0.0, "group_purity": 0.0}
    for name, value, threshold in (("B_group_completeness", b_group["group_completeness"], 0.80), ("B_mean_group_purity", b_group["group_purity"], 0.80)):
        gates.append({"gate": name, "actual": float(value), "required": threshold, "operator": ">=", "passed": bool(value >= threshold), "supporting_architecture": "B_genuine_F12/complete_link", "scope": "group-level fresh validation"})
    pd.DataFrame(gates).to_csv(OUT / "acceptance_gate_results.csv", index=False)
    feature_names = [name for name in f12[ids[0]] if name != "session_id" and name != "workload"]
    pd.DataFrame({
        "feature": feature_names,
        "available_sessions": [sum(safe(f12[sid].get(feature)) is not None for sid in ids) for feature in feature_names],
        "total_sessions": len(ids),
    }).to_csv(OUT / "feature_availability.csv", index=False)
    result = {"status": "PASS", "sessions": len(ids), "unrestricted_pairs": pair_count, "positive_pair_count": int(sum(pair_truth(truth_by_id[ids[left]], truth_by_id[ids[right]])[0] for left, right in all_pairs)), "indexed_candidate_pairs": len(indexed_ids), "architectures": architecture.to_dict("records"), "common_cohort_pairs": len(common_ids)}
    (OUT / "reports/evaluation_summary.json").write_text(json.dumps(result, indent=2, sort_keys=True, default=str) + "\n")
    return result


if __name__ == "__main__":
    print(json.dumps(evaluate(), indent=2, default=str))
