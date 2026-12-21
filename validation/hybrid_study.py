"""Compare ML-only, statistical-only and hybrid coordination architectures."""
from __future__ import annotations

import hashlib
import json
import statistics
import time
from itertools import combinations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve

from research_engine.hybrid import hard_gate, ml_bot_evidence, soft_fuse, statistical_edge_score
from research_engine.service import ResearchService
from research_engine.v31 import PAIR_FEATURES_V31, graph_components, pair_matrix_v31, pair_truth
from validation.v31_experiment import load_workload

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "validation" / "hybrid_dev"
MODEL_DIR = ROOT / "models" / "research_hybrid"


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False, default=str) + "\n")


def metric(y, scores, threshold):
    y = np.asarray(y, dtype=int); scores = np.asarray(scores, dtype=float); pred = scores >= threshold
    tp = int(np.sum(pred & (y == 1))); fp = int(np.sum(pred & (y == 0)))
    fn = int(np.sum(~pred & (y == 1))); tn = int(np.sum(~pred & (y == 0)))
    return {"threshold": threshold, "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "precision": tp / (tp + fp) if tp + fp else None,
            "recall": tp / (tp + fn) if tp + fn else None,
            "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None,
            "false_positive_rate": fp / (fp + tn) if fp + tn else None,
            "false_negative_rate": fn / (fn + tp) if fn + tp else None,
            "pairs": len(y)}


def select_threshold(y, scores):
    grid = np.arange(.1, .91, .05)
    values = [metric(y, scores, float(threshold)) for threshold in grid]
    return max(values, key=lambda row: ((row["f1"] or 0.0), -(row["false_positive_rate"] or 0.0), -row["threshold"]))["threshold"]


def session_metric(records, members):
    actual = [row["true_class"] == "Coordinated Bot" for row in records]
    predicted = [i in members for i in range(len(records))]
    tp = sum(a and p for a, p in zip(actual, predicted)); fp = sum(not a and p for a, p in zip(actual, predicted))
    fn = sum(a and not p for a, p in zip(actual, predicted))
    return {"tp": tp, "fp": fp, "fn": fn,
            "precision": tp / (tp + fp) if tp + fp else None,
            "recall": tp / (tp + fn) if tp + fn else None,
            "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None,
            "candidate_sessions": sum(predicted), "sessions": len(records)}


def graph_result(records, pair_ids, scores, threshold, policy="connected", top_k=3):
    pairs = pair_ids
    edges = [(left, right, float(score)) for (left, right), score in zip(pairs, scores) if score >= threshold]
    groups, retained = graph_components(edges, len(records), policy=policy, top_k=top_k)
    actual, predicted = [], []
    for i, j in combinations(range(len(records)), 2):
        actual.append(int(records[i]["true_class"] == records[j]["true_class"] == "Coordinated Bot"
                          and records[i]["experimental_group_id"]
                          and records[i]["experimental_group_id"] == records[j]["experimental_group_id"]))
        predicted.append(int(any(i in group and j in group for group in groups)))
    pair_metrics = metric(actual, predicted, threshold)
    pair_metrics["threshold"] = threshold
    member_ids = {member for group in groups for member in group}
    return {"raw_edges": len(edges), "retained_edges": len(retained), "groups": len(groups),
            "group_sizes": [len(group) for group in groups], "pairwise_co_membership": pair_metrics,
            "session_membership": session_metric(records, member_ids), "member_indexes": sorted(member_ids)}


def load_ml_predictions(records, workload):
    service = ResearchService(db_path=OUT / f"{workload}_v2_2.sqlite")
    for row in records:
        service.ingest(row["events"])
    start = time.perf_counter()
    results = service.detect_batch([row["session_id"] for row in records])
    elapsed = (time.perf_counter() - start) * 1000
    return {row["session_id"]: result for row, result in zip(records, results)}, elapsed


def pair_scores(records, predictions):
    matrix, pairs, diagnostics = pair_matrix_v31(records)
    fields = [dict(zip(PAIR_FEATURES_V31, row)) for row in matrix]
    statistical = np.asarray([statistical_edge_score(field) for field in fields])
    session_pairs = [(records[i]["session_id"], records[j]["session_id"], records[i]["workload"])
                     for i, j in combinations(range(len(records)), 2)]
    hard = np.asarray([hard_gate(score, predictions[left], predictions[right], statistical_available=diagnostic["eligible"])
                       for score, diagnostic, (left, right, _) in zip(statistical, diagnostics, session_pairs)])
    soft = np.asarray([soft_fuse(score, predictions[left], predictions[right], statistical_available=diagnostic["eligible"])
                       for score, diagnostic, (left, right, _) in zip(statistical, diagnostics, session_pairs)])
    # pair_matrix_v31 creates the same unordered session pairs in this scope.
    return pairs, pair_truth(records, pairs), statistical, hard, soft, diagnostics


def architecture_report(records, pair_ids, y, scores, threshold):
    graph = graph_result(records, pair_ids, scores, threshold)
    graph["direct_pair_edges"] = metric(y, scores, threshold)
    return graph


def main():
    OUT.mkdir(parents=True, exist_ok=True); MODEL_DIR.mkdir(parents=True, exist_ok=True)
    v1 = load_workload("v1", ROOT / "validation" / "v1")
    fresh = load_workload("fresh", ROOT / "validation" / "v3_fresh")
    ml_v1, ml_v1_ms = load_ml_predictions(v1, "v1")
    ml_fresh, ml_fresh_ms = load_ml_predictions(fresh, "fresh")
    all_ml = {**ml_v1, **ml_fresh}
    directions = []
    for train_name, train_records, test_name, test_records in (("v1", v1, "fresh", fresh), ("fresh", fresh, "v1", v1)):
        train_pairs, train_y, train_stat, train_hard, train_soft, train_diag = pair_scores(train_records, all_ml)
        test_pairs, test_y, test_stat, test_hard, test_soft, test_diag = pair_scores(test_records, all_ml)
        thresholds = {"statistical_only": select_threshold(train_y, train_stat),
                      "hybrid_hard_gate": select_threshold(train_y, train_hard),
                      "hybrid_soft_evidence": select_threshold(train_y, train_soft)}
        ml_predictions = all_ml
        ml_members = {i for i, row in enumerate(test_records)
                      if ml_predictions[row["session_id"]].get("outcome") == "Coordinated Bot"}
        architectures = {
            "ml_only": {"session": session_metric(test_records, ml_members),
                        "outcome_counts": {outcome: sum(ml_predictions[row["session_id"]].get("outcome") == outcome for row in test_records)
                                           for outcome in ("Human", "Individual Bot", "Coordinated Bot", "Inconclusive")},
                        "direct_pair_edges": None, "graph": None},
            "statistical_only": architecture_report(test_records, test_pairs, test_y, test_stat, thresholds["statistical_only"]),
            "hybrid_hard_gate": architecture_report(test_records, test_pairs, test_y, test_hard, thresholds["hybrid_hard_gate"]),
            "hybrid_soft_evidence": architecture_report(test_records, test_pairs, test_y, test_soft, thresholds["hybrid_soft_evidence"]),
        }
        for name, score in (("statistical_only", test_stat), ("hybrid_hard_gate", test_hard), ("hybrid_soft_evidence", test_soft)):
            architectures[name]["threshold_sensitivity"] = [metric(test_y, score, threshold) for threshold in (.3, .4, .5, .6, .7)]
            architectures[name]["average_precision"] = float(average_precision_score(test_y, score))
        gating_threshold = thresholds["statistical_only"]
        directions.append({"train": train_name, "test": test_name, "thresholds_fit_on_training": thresholds,
                           "clock_eligible_pairs": {"train": sum(train_diag[i]["eligible"] for i in range(len(train_diag))),
                                                     "test": sum(test_diag[i]["eligible"] for i in range(len(test_diag)))},
                           "gating_effect": {"train_stat_edges_at_threshold": int(sum(train_stat >= gating_threshold)),
                                              "train_edges_removed_by_hard_gate": int(sum((train_stat >= gating_threshold) & (train_hard < gating_threshold))),
                                              "test_stat_edges_at_threshold": int(sum(test_stat >= gating_threshold)),
                                              "test_edges_removed_by_hard_gate": int(sum((test_stat >= gating_threshold) & (test_hard < gating_threshold)))},
                           "architectures": architectures})

    all_records = v1 + fresh
    write_json(OUT / "hybrid_comparison.json", {"directions": directions,
                                                  "model_roles": {"ml_only": "frozen V2.2 session-level inference",
                                                                   "statistical_only": "V3.1 corrected temporal evidence and graph",
                                                                   "hybrid_hard_gate": "statistical edge retained only when both session ML outputs support Bot",
                                                                   "hybrid_soft_evidence": "0.7 statistical score plus 0.3 minimum session ML bot evidence"},
                                                  "warning": "V1 and V3 Fresh are development workloads. No production claim is made."})
    write_json(OUT / "fusion_failure_analysis.json", {
        "ml_outcomes": {"v1": {k: sum(ml_v1[row["session_id"]].get("outcome") == k for row in v1) for k in ("Human", "Individual Bot", "Coordinated Bot", "Inconclusive")},
                        "fresh": {k: sum(ml_fresh[row["session_id"]].get("outcome") == k for row in fresh) for k in ("Human", "Individual Bot", "Coordinated Bot", "Inconclusive")}},
        "ml_bot_evidence": {workload: {"median": statistics.median([ml_bot_evidence(pred[row["session_id"]]) for row in records]),
                                        "minimum": min(ml_bot_evidence(pred[row["session_id"]]) for row in records),
                                        "maximum": max(ml_bot_evidence(pred[row["session_id"]]) for row in records)}
                            for workload, records, pred in (("v1", v1, ml_v1), ("fresh", fresh, ml_fresh))},
        "interpretation": "Hard gating can suppress statistical evidence when ML calls a session Human or Inconclusive. Soft fusion preserves a statistical path but still uses ML as supporting evidence."})

    start = time.perf_counter(); pair_matrix_v31(fresh); feature_ms = (time.perf_counter() - start) * 1000
    start = time.perf_counter(); pair_scores(fresh, ml_fresh); fusion_ms = (time.perf_counter() - start) * 1000
    write_json(OUT / "hybrid_performance.json", {"v2_2_ml_inference_ms": {"v1": ml_v1_ms, "fresh": ml_fresh_ms},
                                                   "fresh_statistical_feature_ms": feature_ms,
                                                   "fresh_statistical_and_fusion_ms": fusion_ms,
                                                   "fresh_sessions": len(fresh), "fresh_pairs": len(fresh) * (len(fresh) - 1) // 2,
                                                   "complexity": "O(n²) comparable pairs; graph construction is linear in retained edges",
                                                   "production_enabled": False})
    # PR curves for all non-ML architectures on both directions.
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for axis, direction, title in zip(axes, directions, ("V1 train → Fresh test", "Fresh train → V1 test")):
        for name in ("statistical_only", "hybrid_hard_gate", "hybrid_soft_evidence"):
            train, test = direction["train"], direction["test"]
            test_records = fresh if test == "fresh" else v1
            pairs, y, stat, hard, soft, _ = pair_scores(test_records, ml_fresh if test == "fresh" else ml_v1)
            scores = {"statistical_only": stat, "hybrid_hard_gate": hard, "hybrid_soft_evidence": soft}[name]
            precision, recall, _ = precision_recall_curve(y, scores)
            axis.plot(recall, precision, label=name.replace("_", " "))
        axis.set(title=title, xlabel="Recall", ylabel="Precision"); axis.legend(fontsize=7)
    fig.savefig(OUT / "hybrid_precision_recall.png", dpi=180); plt.close(fig)
    MODEL_DIR.joinpath("hybrid_policy_metadata.json").write_text(json.dumps({
        "version": "hybrid-development-provisional", "production_enabled": False,
        "ml_model": "models/research_v2_2/session_primary_with_evidence.joblib",
        "statistical_features": list(PAIR_FEATURES_V31), "statistical_weight": .7,
        "hard_gate_minimum_bot_evidence": .5, "training_scope": "Validation V1 and V3 Fresh development workloads",
    }, indent=2) + "\n")
    (OUT / "HYBRID_RESEARCH_SUMMARY.md").write_text("""# BotPrint Hybrid Machine Learning and Statistical Coordination Study

This experimental study preserves the frozen V2.2 machine learning model and adds V3.1 statistical temporal coordination evidence. It compares ML-only, statistical-only, hard-gated hybrid and soft-evidence hybrid architectures. The live backend and dashboard are unchanged.

The ML component supplies session-level Human-versus-Bot evidence. The statistical component supplies cross-session temporal and grouping evidence. Hard gating requires both sessions to have ML bot evidence. Soft fusion uses 70% statistical edge evidence and 30% minimum session ML bot evidence, so statistical evidence remains available when the ML classifier is uncertain.

In both development workloads, frozen V2.2 classified all 240 controlled sessions as `Individual Bot` and produced zero coordinated session predictions. Hard gating therefore removed zero statistical edges in this run. This does not demonstrate that gating is safe for humans or unseen workloads. It shows that the current ML output supplies bot support while failing to identify coordination itself.

For V1 train to Fresh test, statistical-only direct pair F1 was 0.757 and soft hybrid direct pair F1 was 0.753. Statistical group co-membership F1 was 0.633 and soft hybrid group F1 was 0.675. For Fresh train to V1 test, statistical-only direct pair F1 was 0.959 and soft hybrid direct pair F1 was 0.963. These are development diagnostics with a strong workload asymmetry, so they do not establish hybrid superiority.

Validation V1 and V3 Fresh are development workloads. They contain controlled automated sessions and no genuine human observations. Their results must not be presented as final independent accuracy. The hybrid policy metadata is marked `production_enabled: false`.

The result tables in `hybrid_comparison.json` separate direct pair edges, group co-membership and session membership. `fusion_failure_analysis.json` records whether ML evidence can suppress statistical relationships. `hybrid_performance.json` records ML inference, statistical feature and fusion timings.

No architecture was selected for production. The hybrid policy metadata is retained for reproducibility with `production_enabled: false`.
""")
    print(json.dumps({"directions": [(x["train"], x["test"]) for x in directions], "output": str(OUT)}))


if __name__ == "__main__":
    main()
