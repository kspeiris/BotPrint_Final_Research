"""V3.1 development diagnostics using Validation V1 and V3 Fresh.

Both workloads are development data in this phase. The script never changes
the live backend and writes all outputs below validation/v3_1_dev.
"""
from __future__ import annotations

import csv
import hashlib
import json
import platform
import sqlite3
import statistics
import tracemalloc
import time
from itertools import combinations
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve
from sklearn.model_selection import StratifiedGroupKFold

from research_engine.v31 import (PAIR_FEATURES_V31, classifier, graph_components, pair_matrix_v31,
                                 pair_truth)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "validation" / "v3_1_dev"
MODEL_DIR = ROOT / "models" / "research_v3_1"
WORKLOADS = (("v1", ROOT / "validation" / "v1"), ("fresh", ROOT / "validation" / "v3_fresh"))
MODEL_NAMES = ("logistic", "random_forest", "extra_trees", "histogram_gradient_boosting", "svm")


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False, default=str) + "\n")


def load_workload(name, base):
    manifest = json.loads((base / "manifest.json").read_text())
    db = sqlite3.connect(f"file:{base / 'events.sqlite'}?mode=ro", uri=True)
    rows = []
    for item in manifest:
        session_id = item.get("sid") or item.get("session_id")
        events = [json.loads(raw) for (raw,) in db.execute(
            "SELECT payload FROM events WHERE session_id=? ORDER BY rowid", (session_id,))]
        rows.append({
            "session_id": session_id,
            "true_class": item.get("truth") or item.get("true_class"),
            "profile": item.get("profile") or item.get("behaviour_profile"),
            "task_variant": item.get("task_variant", "unknown"),
            "experimental_group_id": item.get("group") or item.get("experimental_group_id"),
            "matched_pair_id": str(item.get("pair") or item.get("matched_pair_id")),
            "workload": name,
            "events": events,
        })
    db.close()
    return rows


def grouped_pair_data(records):
    """Create pairs only inside a comparable workload clock."""
    matrices, labels, pairs = [], [], []
    offsets = {}
    for workload in sorted({row["workload"] for row in records}):
        subset = [row for row in records if row["workload"] == workload]
        matrix, local_pairs, _ = pair_matrix_v31(subset)
        local_y = pair_truth(subset, local_pairs)
        offset = len(matrices)
        matrices.extend(matrix.tolist())
        labels.extend(local_y.tolist())
        pairs.extend([(subset[i]["session_id"], subset[j]["session_id"], workload) for i, j in local_pairs])
        offsets[workload] = {"sessions": len(subset), "pairs": len(local_pairs), "matrix_offset": offset}
    return np.asarray(matrices, dtype=float), np.asarray(labels, dtype=int), pairs, offsets


def feature_columns(variant):
    if variant == "temporal":
        return [i for i, name in enumerate(PAIR_FEATURES_V31)
                if "sync" in name or "lag" in name or name in ("overlap_fraction", "absolute_clock_eligible")]
    if variant == "behavioural":
        return [i for i, name in enumerate(PAIR_FEATURES_V31)
                if name in ("behavioural_distance_log", "behavioural_missing", "relative_click_timing_similarity", "relative_event_sequence_similarity", "navigation_path_similarity")]
    return list(range(len(PAIR_FEATURES_V31)))


def metric(y, score, threshold):
    predicted = np.asarray(score) >= threshold
    y = np.asarray(y)
    tp = int(np.sum(predicted & (y == 1)))
    fp = int(np.sum(predicted & (y == 0)))
    fn = int(np.sum(~predicted & (y == 1)))
    tn = int(np.sum(~predicted & (y == 0)))
    return {"threshold": float(threshold), "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "precision": tp / (tp + fp) if tp + fp else None,
            "recall": tp / (tp + fn) if tp + fn else None,
            "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None,
            "false_positive_rate": fp / (fp + tn) if fp + tn else None,
            "false_negative_rate": fn / (fn + tp) if fn + tp else None,
            "coverage": float(np.mean(predicted | ~predicted)), "pairs": len(y)}


def threshold_report(y, scores):
    return [metric(y, scores, threshold) for threshold in (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8)]


def graph_metrics(records, pair_ids, scores, threshold, policy, top_k=3):
    index = {row["session_id"]: i for i, row in enumerate(records)}
    numeric_pairs = [(index[a], index[b]) for a, b, _ in pair_ids]
    edges = [(i, j, float(score)) for (i, j), score in zip(numeric_pairs, scores) if score >= threshold]
    groups, retained = graph_components(edges, len(records), policy=policy, top_k=top_k)
    actual, predicted = [], []
    for i, j in combinations(range(len(records)), 2):
        actual_value = int(records[i]["true_class"] == records[j]["true_class"] == "Coordinated Bot"
                           and records[i]["experimental_group_id"]
                           and records[i]["experimental_group_id"] == records[j]["experimental_group_id"])
        predicted_value = int(any(i in group and j in group for group in groups))
        actual.append(actual_value); predicted.append(predicted_value)
    tp = sum(a == 1 and b == 1 for a, b in zip(actual, predicted))
    fp = sum(a == 0 and b == 1 for a, b in zip(actual, predicted))
    fn = sum(a == 1 and b == 0 for a, b in zip(actual, predicted))
    tn = sum(a == 0 and b == 0 for a, b in zip(actual, predicted))
    members = {member for group in groups for member in group}
    session_actual = [row["true_class"] == "Coordinated Bot" for row in records]
    session_tp = sum(i in members and truth for i, truth in enumerate(session_actual))
    session_fp = sum(i in members and not truth for i, truth in enumerate(session_actual))
    session_fn = sum(i not in members and truth for i, truth in enumerate(session_actual))
    return {"policy": policy, "top_k": top_k, "threshold": threshold, "raw_edges": len(edges), "retained_edges": len(retained),
            "groups": len(groups), "group_sizes": [len(group) for group in groups], "session_members": len(members),
            "pairwise": {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "precision": tp / (tp + fp) if tp + fp else None,
                         "recall": tp / (tp + fn) if tp + fn else None, "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None,
                         "false_positive_rate": fp / (fp + tn) if fp + tn else None},
            "session": {"tp": session_tp, "fp": session_fp, "fn": session_fn,
                        "precision": session_tp / (session_tp + session_fp) if session_tp + session_fp else None,
                        "recall": session_tp / (session_tp + session_fn) if session_tp + session_fn else None,
                        "f1": 2 * session_tp / (2 * session_tp + session_fp + session_fn) if 2 * session_tp + session_fp + session_fn else None}}


def fit_and_score(name, train_x, train_y, test_x):
    model = classifier(name)
    model.fit(train_x, train_y)
    return model, model.predict_proba(test_x)[:, 1]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    v1 = load_workload(*WORKLOADS[0])
    fresh = load_workload(*WORKLOADS[1])
    all_records = v1 + fresh
    train_x, train_y, train_pairs, train_info = grouped_pair_data(v1)
    fresh_x, fresh_y, fresh_pairs, fresh_info = grouped_pair_data(fresh)
    write_json(OUT / "data_feasibility_audit.json", {
        "workloads": {"v1": train_info, "fresh": fresh_info},
        "total_sessions": len(all_records), "total_events": sum(len(row["events"]) for row in all_records),
        "clock_policy": "Only same-workload pairs use absolute ISO timestamps. Cross-workload pairs are excluded from pair construction.",
        "missing_human_data": True,
        "ground_truth_excluded": ["true_class", "experimental_group_id", "matched_pair_id", "profile", "task_variant"],
        "limitations": ["Both workloads are controlled automated sessions", "V1 and Fresh are development data in V3.1", "No final untouched test workload has been collected"]})
    with (OUT / "feature_registry.csv").open("w", newline="") as handle:
        registry = [
            ("overlap_fraction", "shared absolute ISO observation window / union window", "fraction", "2 sessions", "zero when clocks are ineligible", "O(n)"),
            ("click_sync_25_chance_adjusted", "symmetric one-to-one click matches within 25 ms adjusted by uniform chance expectation", "score", "2 clicks per session", "0 when ineligible", "O(n log n)"),
            ("click_sync_50_chance_adjusted", "same as above at 50 ms", "score", "2 clicks per session", "0 when ineligible", "O(n log n)"),
            ("click_sync_100_chance_adjusted", "same as above at 100 ms", "score", "2 clicks per session", "0 when ineligible", "O(n log n)"),
            ("click_sync_200_chance_adjusted", "same as above at 200 ms", "score", "2 clicks per session", "0 when ineligible", "O(n log n)"),
            ("keypress_sync_100_chance_adjusted", "symmetric one-to-one keypress matches within 100 ms adjusted by chance", "score", "2 keypresses per session", "0 when ineligible", "O(n log n)"),
            ("click_offset_consistency", "exp(-median absolute matched offset / 100 ms)", "score", "2 matched clicks", "0 when no matches", "O(n log n)"),
            ("click_median_lag_ms", "median left Timestamp minus right Timestamp over matched clicks", "milliseconds", "2 matched clicks", "0 when no matches", "O(n log n)"),
            ("click_lag_mad_ms", "median absolute deviation of matched click offsets", "milliseconds", "2 matched clicks", "0 when no matches", "O(n log n)"),
            ("relative_click_timing_similarity", "one minus mean difference after each sequence is normalized to [0,1]", "score", "2 clicks per session", "0 when insufficient", "O(n)"),
            ("relative_event_sequence_similarity", "normalized longest common subsequence of event types", "score", "2 events per session", "0 when insufficient", "O(n²)"),
            ("navigation_path_similarity", "normalized longest common subsequence of privacy-safe Page values", "score", "2 route values", "0 when unavailable", "O(n²)"),
            ("behavioural_distance_log", "Euclidean distance between log click and key interval summaries", "log milliseconds", "2 click and 2 key intervals per session", "0 plus missing flag", "O(n)"),
            ("behavioural_missing", "indicator that an interval vector is incomplete", "binary", "none", "explicit 1", "O(1)"),
            ("absolute_clock_eligible", "both sessions pass ISO clock audit and share workload", "binary", "complete lifecycle", "0", "O(1)"),
        ]
        writer = csv.DictWriter(handle, fieldnames=["feature", "formula", "unit", "minimum_observations", "missing_policy", "complexity"])
        writer.writeheader(); writer.writerows(dict(zip(writer.fieldnames, row)) for row in registry)

    comparisons = []
    for variant in ("temporal", "behavioural", "combined"):
        cols = feature_columns(variant)
        for name in MODEL_NAMES:
            model, scores = fit_and_score(name, train_x[:, cols], train_y, fresh_x[:, cols])
            comparisons.append({"train": "v1", "test": "fresh", "variant": variant, "model": name,
                                "features": [PAIR_FEATURES_V31[i] for i in cols],
                                "average_precision": float(average_precision_score(fresh_y, scores)),
                                "operating_points": threshold_report(fresh_y, scores),
                                "train_threshold": threshold_report(train_y, model.predict_proba(train_x[:, cols])[:, 1])})
            reverse_model, reverse_scores = fit_and_score(name, fresh_x[:, cols], fresh_y, train_x[:, cols])
            comparisons.append({"train": "fresh", "test": "v1", "variant": variant, "model": name,
                                "features": [PAIR_FEATURES_V31[i] for i in cols],
                                "average_precision": float(average_precision_score(train_y, reverse_scores)),
                                "operating_points": threshold_report(train_y, reverse_scores),
                                "train_threshold": threshold_report(fresh_y, reverse_model.predict_proba(fresh_x[:, cols])[:, 1])})

    # Group-aware combined folds are the main model-selection diagnostic.
    labels = np.asarray([int(row["true_class"] == "Coordinated Bot") for row in all_records])
    fold_groups = np.asarray([f"{row['workload']}:{row['matched_pair_id']}" for row in all_records])
    folds = []
    for fold, (train_idx, test_idx) in enumerate(StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=83).split(all_records, labels, fold_groups), 1):
        train_records = [all_records[i] for i in train_idx]
        test_records = [all_records[i] for i in test_idx]
        tx, ty, _, _ = grouped_pair_data(train_records)
        vx, vy, _, _ = grouped_pair_data(test_records)
        item = {"fold": fold, "train_sessions": len(train_records), "test_sessions": len(test_records), "models": {}}
        for name in MODEL_NAMES:
            model, scores = fit_and_score(name, tx, ty, vx)
            item["models"][name] = {"average_precision": float(average_precision_score(vy, scores)),
                                    "operating_points": threshold_report(vy, scores)}
        folds.append(item)
    write_json(OUT / "model_comparison.json", {"baselines": {
                                                    "v2_2_fresh": json.loads((ROOT / "validation" / "v3_fresh" / "reports" / "fresh_evaluation.json").read_text())["v2_2_baseline"],
                                                    "v3_fresh": json.loads((ROOT / "validation" / "v3_fresh" / "reports" / "fresh_evaluation.json").read_text())["v3_pairwise_edges"]},
                                                "cross_workload_comparisons": comparisons,
                                                "combined_group_aware_folds": folds,
                                                "warning": "All results are development diagnostics. V1 and V3 Fresh are not final untouched data."})
    write_json(OUT / "threshold_sensitivity.json", {"operating_points": [row for row in comparisons
                                                                          if row["train"] == "v1" and row["test"] == "fresh" and row["variant"] == "combined" and row["model"] == "logistic"]})
    write_json(OUT / "ablation.json", {"feature_variants": [row for row in comparisons
                                                               if row["train"] == "v1" and row["test"] == "fresh"],
                                       "graph_variants": "See graph_policy_comparison.json"})
    write_json(OUT / "candidate_selection.json", {
        "selected": False,
        "artifact": "models/research_v3_1/v3_1_pair_logistic_development.joblib",
        "reason": "Cross-workload performance is asymmetric and no final untouched test set exists",
        "required_before_production": ["review proposed final test protocol", "collect new untouched workloads", "evaluate genuine human observations", "reassess recall and group fragmentation"]})

    # Train the provisional combined logistic candidate on both development workloads.
    combined_x, combined_y, combined_pairs, _ = grouped_pair_data(all_records)
    candidate = classifier("logistic").fit(combined_x, combined_y)
    artifact_path = MODEL_DIR / "v3_1_pair_logistic_development.joblib"
    joblib.dump({"model": candidate, "feature_order": list(PAIR_FEATURES_V31), "thresholds": [0.3, 0.5, 0.7],
                 "version": "v3.1-development-provisional", "production_enabled": False,
                 "clock_policy": "absolute ISO timestamps only for same-workload verified pairs"}, artifact_path)
    write_json(MODEL_DIR / "model_metadata.json", {"version": "v3.1-development-provisional",
                                                   "feature_order": list(PAIR_FEATURES_V31),
                                                   "sha256": hashlib.sha256(artifact_path.read_bytes()).hexdigest(),
                                                   "training_scope": "Validation V1 and V3 Fresh development data",
                                                   "production_enabled": False})

    # Graph policy analysis uses a cross-workload held-out diagnostic model.
    combined_model, fresh_scores = fit_and_score("logistic", train_x, train_y, fresh_x)
    graph_rows = []
    for threshold in (0.3, 0.5, 0.7):
        for policy in ("threshold", "connected", "mutual_top_k"):
            for top_k in (1, 3, 5):
                graph_rows.append(graph_metrics(fresh, fresh_pairs, fresh_scores, threshold, policy, top_k))
    write_json(OUT / "graph_policy_comparison.json", {"train": "v1", "test": "fresh", "rows": graph_rows,
                                                       "scope": "fresh held-out diagnostic for a V1-trained provisional model"})

    positive, negative = fresh_scores[fresh_y == 1], fresh_scores[fresh_y == 0]
    threshold = 0.5
    false_negative = fresh_x[(fresh_y == 1) & (fresh_scores < threshold)]
    false_positive = fresh_x[(fresh_y == 0) & (fresh_scores >= threshold)]
    write_json(OUT / "failure_analysis.json", {
        "train": "v1", "test": "fresh", "positive_score": {"n": len(positive), "median": float(np.median(positive)), "quartiles": np.percentile(positive, [25, 75]).tolist()},
        "negative_score": {"n": len(negative), "median": float(np.median(negative)), "quartiles": np.percentile(negative, [25, 75]).tolist()},
        "false_negative_feature_medians": np.median(false_negative, axis=0).tolist() if len(false_negative) else None,
        "false_positive_feature_medians": np.median(false_positive, axis=0).tolist() if len(false_positive) else None,
        "features": list(PAIR_FEATURES_V31), "threshold": threshold,
        "interpretation": "Score overlap and missing/clock eligibility require further workload variation. These are diagnostic distributions, not causal attribution."})

    perf = []
    for count in (20, 40, 60, 80, 100, 120, 240):
        subset = all_records[:count]
        tracemalloc.start()
        start = time.perf_counter(); matrix, _, _ = pair_matrix_v31(subset)
        feature_ms = (time.perf_counter() - start) * 1000
        _, peak_bytes = tracemalloc.get_traced_memory(); tracemalloc.stop()
        start = time.perf_counter(); candidate.predict_proba(matrix); score_ms = (time.perf_counter() - start) * 1000
        start = time.perf_counter(); graph_components([(i, j, 0.8) for i, j in combinations(range(count), 2)], count, "connected"); graph_ms = (time.perf_counter() - start) * 1000
        perf.append({"sessions": count, "pairs": len(matrix), "feature_extraction_ms": feature_ms, "pair_scoring_ms": score_ms,
                     "graph_ms": graph_ms, "peak_traced_feature_memory_bytes": peak_bytes})
    write_json(OUT / "performance.json", {"measurements": perf, "complexity": "O(n²) pair generation with O(k log k) matching per event type",
                                           "memory": "pair matrix scales with number of comparable session pairs", "candidate_pruning": "not enabled"})

    # Precision-recall figure for the cross-workload logistic diagnostic.
    precision, recall, _ = precision_recall_curve(fresh_y, fresh_scores)
    fig, ax = plt.subplots(figsize=(6, 4)); ax.plot(recall, precision, label="V1 train → Fresh test")
    ax.set(xlabel="Recall", ylabel="Precision", title="V3.1 development precision-recall curve"); ax.legend(); fig.tight_layout()
    fig.savefig(OUT / "precision_recall.png", dpi=180); plt.close(fig)
    graph = [row for row in graph_rows if row["policy"] == "threshold" and row["threshold"] == 0.5][0]
    (OUT / "V3_1_RESEARCH_SUMMARY.md").write_text(f"""# BotPrint V3.1 research summary

V3.1 adds explicit clock eligibility, symmetric one-to-one event matching, chance-adjusted multi-scale synchronization, literal millisecond lag statistics, explicit missingness, and privacy-safe Page path comparison. It is implemented in `research_engine/v31.py` and remains separate from the live service.

Validation V1 and V3 Fresh were combined as development data. Cross-workload diagnostics train on V1 and evaluate on Fresh, train on Fresh and evaluate on V1, and use group-aware folds over both workloads. The manifest labels, groups, seeds, task variants and checkpoints are excluded from feature extraction.

The V1 to Fresh logistic diagnostic uses the corrected features. Its 0.5 operating point is recorded in `model_comparison.json` and its graph policy variants are in `graph_policy_comparison.json`. The graph analysis reports raw pair edges, retained edges, group co-membership and session membership separately.

There are no genuine human observations in either controlled workload. The V3.1 candidate is a provisional development artifact with `production_enabled: false`. The next step requires review of the proposed independent test protocol, followed by a new untouched workload with varied tasks, jitter, delayed actions, unrelated concurrent groups, negative controls and genuine human data where Human versus Bot evaluation is required.
""")
    print(json.dumps({"v1_sessions": len(v1), "fresh_sessions": len(fresh), "feature_count": len(PAIR_FEATURES_V31),
                      "candidate": str(artifact_path), "fresh_logistic_pr_auc": float(average_precision_score(fresh_y, fresh_scores)),
                      "fresh_graph_at_0_5": graph}))


if __name__ == "__main__":
    main()
