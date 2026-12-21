"""Refine the experimental hybrid detector without training new ML models."""
from __future__ import annotations

import hashlib
import json
import random
import statistics
import time
from itertools import combinations
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score

from research_engine.candidate_index import candidate_recall, discover_temporal_candidates, exhaustive_pairs
from research_engine.hybrid import (complete_link_groups, connected_groups, density_groups, hard_gate,
                                    ml_bot_evidence, soft_fuse, statistical_edge_score)
from research_engine.inference_v2_2 import DEFAULT_MODEL
from research_engine.service import ResearchService
from research_engine.v31 import PAIR_FEATURES_V31, pair_matrix_v31, pair_truth
from validation.hybrid_study import (load_workload, metric, select_threshold, session_metric)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "validation" / "hybrid_refinement"
MODEL_DIR = ROOT / "models" / "research_hybrid"


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False, default=str) + "\n")


def ml_predictions(records, workload):
    service = ResearchService(db_path=OUT / f"{workload}_v2_2.sqlite")
    for record in records:
        service.ingest(record["events"])
    return {record["session_id"]: result for record, result in
            zip(records, service.detect_batch([record["session_id"] for record in records]))}


def pair_scores(records, predictions, weight=.7, mode="soft", shuffle_seed=None):
    matrix, pairs, diagnostics = pair_matrix_v31(records)
    fields = [dict(zip(PAIR_FEATURES_V31, row)) for row in matrix]
    statistical = np.asarray([statistical_edge_score(field) for field in fields])
    session_pairs = [(records[i]["session_id"], records[j]["session_id"])
                     for i, j in combinations(range(len(records)), 2)]
    pred = predictions
    if shuffle_seed is not None:
        rng = random.Random(shuffle_seed)
        values = [pred[key] for key in sorted(pred)]
        rng.shuffle(values)
        pred = {key: value for key, value in zip(sorted(pred), values)}
    if mode == "statistical":
        scores = statistical
    elif mode == "hard":
        scores = np.asarray([hard_gate(score, pred[left], pred[right], statistical_available=diagnostic["eligible"])
                             for score, diagnostic, (left, right) in zip(statistical, diagnostics, session_pairs)])
    elif mode == "soft":
        scores = np.asarray([soft_fuse(score, pred[left], pred[right], statistical_weight=weight,
                                       statistical_available=diagnostic["eligible"])
                             for score, diagnostic, (left, right) in zip(statistical, diagnostics, session_pairs)])
    elif mode == "constant_bot":
        constant = {key: {"outcome": "Individual Bot", "human_bot_score": 0.0} for key in pred}
        scores = np.asarray([soft_fuse(score, constant[left], constant[right], statistical_weight=weight,
                                       statistical_available=diagnostic["eligible"])
                             for score, diagnostic, (left, right) in zip(statistical, diagnostics, session_pairs)])
    else:
        raise ValueError(mode)
    return pairs, pair_truth(records, pairs), statistical, scores, diagnostics


def policy_groups(edges, count, policy, density=.5):
    if policy == "connected":
        return connected_groups(edges, count)
    if policy == "density":
        return density_groups(edges, count, minimum_density=density, minimum_degree=1)
    if policy == "complete_link":
        return complete_link_groups(edges, count)
    raise ValueError(policy)


def group_report(records, pairs, scores, truth, threshold, policy, density=.5):
    edges = [(left, right, float(score)) for (left, right), score in zip(pairs, scores) if score >= threshold]
    groups = policy_groups(edges, len(records), policy, density)
    actual, predicted = [], []
    for left, right in combinations(range(len(records)), 2):
        actual.append(int(records[left]["true_class"] == records[right]["true_class"] == "Coordinated Bot"
                          and records[left]["experimental_group_id"]
                          and records[left]["experimental_group_id"] == records[right]["experimental_group_id"]))
        predicted.append(int(any(left in group and right in group for group in groups)))
    member_set = {member for group in groups for member in group}
    return {"policy": policy, "density": density, "raw_edges": len(edges), "groups": len(groups),
            "group_sizes": [len(group) for group in groups],
            "pairwise": metric(actual, predicted, threshold),
            "session": session_metric(records, member_set),
            "candidate_members": len(member_set)}


def fusion_metrics(records, pairs, truth, scores, threshold):
    return {"direct_pair": metric(truth, scores, threshold),
            "connected_graph": group_report(records, pairs, scores, truth, threshold, "connected")}


def main():
    OUT.mkdir(parents=True, exist_ok=True); MODEL_DIR.mkdir(parents=True, exist_ok=True)
    v1 = load_workload("v1", ROOT / "validation" / "v1")
    fresh = load_workload("fresh", ROOT / "validation" / "v3_fresh")
    ml_v1, ml_fresh = ml_predictions(v1, "v1"), ml_predictions(fresh, "fresh")

    directions = []
    for train_name, train_records, train_ml, test_name, test_records, test_ml in (
        ("v1", v1, ml_v1, "fresh", fresh, ml_fresh), ("fresh", fresh, ml_fresh, "v1", v1, ml_v1)):
        train_pairs, train_y, _, train_stat, _ = pair_scores(train_records, train_ml, mode="statistical")
        test_pairs, test_y, _, test_stat, _ = pair_scores(test_records, test_ml, mode="statistical")
        train_soft = {weight: pair_scores(train_records, train_ml, weight=weight, mode="soft")[3]
                      for weight in (.5, .7, .9)}
        test_soft = {weight: pair_scores(test_records, test_ml, weight=weight, mode="soft")[3]
                     for weight in (.5, .7, .9)}
        controls = {}
        for name, train_score, test_score in (("statistical", train_stat, test_stat),
                                              *( (f"soft_{weight}", train_soft[weight], test_soft[weight]) for weight in (.5, .7, .9)),
                                              ("constant_bot", pair_scores(train_records, train_ml, weight=.7, mode="constant_bot")[3],
                                               pair_scores(test_records, test_ml, weight=.7, mode="constant_bot")[3]),
                                              ("shuffled_ml", pair_scores(train_records, train_ml, weight=.7, mode="soft", shuffle_seed=41)[3],
                                               pair_scores(test_records, test_ml, weight=.7, mode="soft", shuffle_seed=41)[3])):
            threshold = select_threshold(train_y, train_score)
            controls[name] = {"threshold_fit_on_training": threshold,
                              "train": fusion_metrics(train_records, train_pairs, train_y, train_score, threshold),
                              "test": fusion_metrics(test_records, test_pairs, test_y, test_score, threshold),
                              "test_average_precision": float(average_precision_score(test_y, test_score))}
        hard_train = pair_scores(train_records, train_ml, mode="hard")[3]
        hard_test = pair_scores(test_records, test_ml, mode="hard")[3]
        hard_threshold = select_threshold(train_y, hard_train)
        controls["hard_gate"] = {"threshold_fit_on_training": hard_threshold,
                                  "train": fusion_metrics(train_records, train_pairs, train_y, hard_train, hard_threshold),
                                  "test": fusion_metrics(test_records, test_pairs, test_y, hard_test, hard_threshold)}
        directions.append({"train": train_name, "test": test_name, "controls": controls})

    # Compare graph policies at the original soft-hybrid training threshold.
    graph_rows = []
    for train_name, train_records, train_ml, test_name, test_records, test_ml in ((
        "v1", v1, ml_v1, "fresh", fresh, ml_fresh), ("fresh", fresh, ml_fresh, "v1", v1, ml_v1)):
        train_pairs, train_y, _, train_soft, _ = pair_scores(train_records, train_ml, weight=.7, mode="soft")
        test_pairs, test_y, _, test_soft, _ = pair_scores(test_records, test_ml, weight=.7, mode="soft")
        threshold = select_threshold(train_y, train_soft)
        for policy in ("connected", "density", "complete_link"):
            for density in (.5, .66, .8):
                row = group_report(test_records, test_pairs, test_soft, test_y, threshold, policy, density)
                row.update({"train": train_name, "test": test_name, "threshold": threshold})
                graph_rows.append(row)
    write_json(OUT / "graph_policy_refinement.json", graph_rows)
    write_json(OUT / "ml_contribution_ablation.json", {"directions": directions,
                                                        "interpretation": "Constant and shuffled controls test whether soft fusion adds information beyond changing the statistical operating point."})

    # Indexed candidate discovery against exhaustive pairs and known development truth.
    indexing = []
    for name, records in (("v1", v1), ("fresh", fresh)):
        _, truth, _, _, _ = pair_scores(records, ml_v1 if name == "v1" else ml_fresh, mode="statistical")
        truth_pairs = {pair for pair, value in zip(exhaustive_pairs(len(records)), truth) if value}
        for tolerance in (50.0, 100.0, 200.0):
            timings = []
            for _ in range(5):
                started = time.perf_counter(); candidates = set(discover_temporal_candidates(records, tolerance)); timings.append((time.perf_counter() - started) * 1000)
            candidates = set(discover_temporal_candidates(records, tolerance))
            indexing.append({"workload": name, "tolerance_ms": tolerance, "exhaustive_pairs": len(records) * (len(records) - 1) // 2,
                             "candidates": len(candidates), "reduction_ratio": 1 - len(candidates) / (len(records) * (len(records) - 1) / 2),
                             "candidate_recall": candidate_recall(candidates, truth_pairs), "median_discovery_ms": statistics.median(timings),
                             "max_discovery_ms": max(timings)})
    write_json(OUT / "candidate_index_benchmark.json", {"rows": indexing,
                                                         "method": "click timestamp buckets with neighbouring bucket checks",
                                                         "ground_truth_used_only_for_benchmark_recall": True})

    # Semantics and artifact audit for the existing ML component.
    import joblib
    model = joblib.load(DEFAULT_MODEL)
    write_json(OUT / "ml_semantics_audit.json", {"artifact": str(DEFAULT_MODEL),
                                                  "sha256": hashlib.sha256(DEFAULT_MODEL.read_bytes()).hexdigest(),
                                                  "stage1_classes": list(model["stage1"].classes_),
                                                  "stage1_probability_semantics": "probability of the Human class from the frozen stage1 model",
                                                  "human_bot_score_used_by_fusion": "1 - stage1 Human probability",
                                                  "session_primary_classes": list(model["session_primary"].classes_),
                                                  "coordination_score_not_used_as_hybrid_bot_evidence": True})
    write_json(OUT / "candidate_freeze.json", {"production_enabled": False,
                                                "selected_for_final_validation": True,
                                                "candidates": [
                                                    {"name": "statistical_temporal_density", "threshold_source": "training workload only", "graph_policy": "density", "minimum_density": .66, "clock_required": True},
                                                    {"name": "soft_hybrid_density", "statistical_weight": .7, "threshold_source": "training workload only", "graph_policy": "density", "minimum_density": .66, "clock_required": True, "ml_evidence_is_supporting_only": True},
                                                ],
                                                "deferred_until_final_validation": ["operating point", "final group policy", "human gating behaviour"],
                                                "models_preserved": ["V2.2", "V3", "V3.1", "statistical temporal", "hybrid"]})

    # Repeated benchmark at increasing session counts.
    benchmarks = []
    for name, records, prediction in (("v1", v1, ml_v1), ("fresh", fresh, ml_fresh)):
        for count in (20, 40, 60, 80, 100, 120):
            subset = records[:count]; subpred = {row["session_id"]: prediction[row["session_id"]] for row in subset}
            repeated = []
            for _ in range(3):
                started = time.perf_counter(); pair_scores(subset, subpred, weight=.7, mode="soft"); repeated.append((time.perf_counter() - started) * 1000)
            candidates = discover_temporal_candidates(subset, 100.0)
            benchmarks.append({"workload": name, "sessions": count, "pairs": count * (count - 1) // 2,
                               "candidate_pairs": len(candidates), "median_total_feature_fusion_ms": statistics.median(repeated)})
    write_json(OUT / "refinement_performance.json", {"rows": benchmarks, "candidate_method": "timestamp bucket index at 100 ms",
                                                       "production_enabled": False})
    (OUT / "HYBRID_REFINEMENT_SUMMARY.md").write_text("""# BotPrint final hybrid refinement study

This phase preserves the V2.2 ML model and current statistical and hybrid artifacts. It investigates session-level false alarms, ML contribution, graph policy, statistical eligibility and timestamp-indexed candidate discovery. It does not train another complex model and does not modify the live dashboard or backend.

Unavailable temporal evidence now produces zero hybrid evidence. ML bot evidence cannot establish a coordination relationship by itself. The candidate index is benchmarked against exhaustive pairs and known development truth only for recall measurement.

V1 and V3 Fresh remain development workloads. The candidate configurations are frozen for a future independent validation protocol, with production disabled. No final independent accuracy claim is made.
""")
    print(json.dumps({"output": str(OUT), "v1_sessions": len(v1), "fresh_sessions": len(fresh)}))


if __name__ == "__main__":
    main()
