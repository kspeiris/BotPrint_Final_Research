"""Evaluate the frozen BotPrint candidates on an untouched final workload."""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import random
import sqlite3
import statistics
import time
import tracemalloc
from collections import Counter, defaultdict
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from research_engine.candidate_index import discover_temporal_candidates, exhaustive_pairs
from research_engine.hybrid import complete_link_groups, connected_groups, density_groups, hard_gate, soft_fuse, statistical_edge_score
from research_engine.service import ResearchService
from research_engine.v3 import PAIR_FEATURES as V3_FEATURES, pair_features as pair_features_v3
from research_engine.v31 import PAIR_FEATURES_V31, pair_matrix_v31_for_pairs, pair_truth

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = ROOT / "validation" / "final_independent"
FREEZE = ROOT / "validation" / "hybrid_refinement" / "candidate_freeze.json"


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False, default=str) + "\n")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_records(base):
    manifest = json.loads((base / "manifest.json").read_text())
    db = sqlite3.connect(f"file:{base / 'events.sqlite'}?mode=ro", uri=True)
    records = []
    for item in manifest:
        session_id = item.get("session_id") or item.get("sid")
        events = [json.loads(raw) for (raw,) in db.execute(
            "SELECT payload FROM events WHERE session_id=? ORDER BY rowid", (session_id,))]
        records.append({
            "session_id": session_id, "true_class": item.get("true_class") or item.get("truth"),
            "experimental_group_id": item.get("experimental_group_id") or item.get("group"),
            "matched_pair_id": item.get("matched_pair_id") or item.get("matched_control_id"),
            "profile": item.get("profile"), "task_variant": item.get("task_variant"),
            "group_size": item.get("group_size"), "jitter_condition": item.get("jitter_condition"),
            "run_id": item.get("run_id"), "workload": "final", "events": events,
        })
    db.close()
    return records


def binary_metrics(actual, predicted):
    actual = np.asarray(actual, dtype=int); predicted = np.asarray(predicted, dtype=int)
    tp = int(np.sum((actual == 1) & (predicted == 1)))
    fp = int(np.sum((actual == 0) & (predicted == 1)))
    fn = int(np.sum((actual == 1) & (predicted == 0)))
    tn = int(np.sum((actual == 0) & (predicted == 0)))
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None
    f1_negative = 2 * tn / (2 * tn + fp + fn) if 2 * tn + fp + fn else None
    return {
        "tp": tp, "fp": fp, "fn": fn, "tn": tn, "support": int(len(actual)),
        "accuracy": (tp + tn) / len(actual) if len(actual) else None,
        "precision": precision, "recall": recall, "f1": f1,
        "macro_f1": (f1 + f1_negative) / 2 if f1 is not None and f1_negative is not None else None,
        "false_positive_rate": fp / (fp + tn) if fp + tn else None,
        "false_negative_rate": fn / (fn + tp) if fn + tp else None,
    }


def score_metrics(actual, scores, threshold):
    scores = np.asarray(scores, dtype=float)
    return {"threshold": float(threshold), **binary_metrics(actual, scores >= threshold)}


def session_metrics(records, members, subset=None):
    indexes = list(range(len(records))) if subset is None else list(subset)
    actual = [int(records[i]["true_class"] == "Coordinated Bot") for i in indexes]
    predicted = [int(i in members) for i in indexes]
    result = binary_metrics(actual, predicted)
    result.update({"candidate_sessions": int(sum(predicted)), "sessions": len(indexes),
                   "coverage": len(indexes) / len(records) if records else None})
    return result


def group_quality(records, groups):
    predicted_groups = [sorted(group) for group in groups if len(group) > 1]
    labels = lambda index: records[index].get("experimental_group_id") or "independent"
    purities = []
    merged = 0
    for group in predicted_groups:
        counts = Counter(labels(index) for index in group)
        purities.append(max(counts.values()) / len(group))
        if len([key for key in counts if key != "independent"]) > 1 or "independent" in counts and len(counts) > 1:
            merged += 1
    truth_groups = defaultdict(list)
    for index, row in enumerate(records):
        if row.get("experimental_group_id"):
            truth_groups[row["experimental_group_id"]].append(index)
    predicted_by_member = {member: group for group in predicted_groups for member in group}
    completeness = []
    fragmented = 0
    for members in truth_groups.values():
        overlaps = Counter(id(predicted_by_member[index]) for index in members if index in predicted_by_member)
        best = max(overlaps.values(), default=0)
        completeness.append(best / len(members))
        if len(overlaps) > 1:
            fragmented += 1
    return {
        "predicted_groups": len(predicted_groups),
        "group_sizes": [len(group) for group in predicted_groups],
        "mean_group_purity": statistics.mean(purities) if purities else None,
        "group_purity_values": purities,
        "mean_group_completeness": statistics.mean(completeness) if completeness else None,
        "group_completeness_values": completeness,
        "incorrect_group_merges": merged,
        "fragmented_true_groups": fragmented,
    }


def graph_report(records, pairs, scores, threshold, policy, density=None):
    edges = [(left, right, float(score)) for (left, right), score in zip(pairs, scores) if score >= threshold]
    if policy == "connected":
        groups = connected_groups(edges, len(records))
    elif policy == "density":
        groups = density_groups(edges, len(records), minimum_density=density or .66, minimum_degree=1)
    elif policy == "complete_link":
        groups = complete_link_groups(edges, len(records))
    else:
        raise ValueError(policy)
    member_set = {member for group in groups for member in group}
    actual = pair_truth(records, pairs)
    predicted = np.asarray([int(any(left in group and right in group for group in groups))
                            for left, right in pairs], dtype=int)
    result = {
        "policy": policy, "minimum_density": density, "threshold": float(threshold),
        "raw_edges": len(edges), "candidate_members": len(member_set),
        "pairwise_co_membership": binary_metrics(actual, predicted),
        "session_membership": session_metrics(records, member_set),
        "group_quality": group_quality(records, groups),
        "groups": [sorted(group) for group in groups],
    }
    result["session_membership"]["independent_bot_false_positive_rate"] = (
        result["session_membership"]["fp"] / sum(row["true_class"] == "Individual Bot" for row in records))
    result["session_membership"]["coordinated_bot_false_negative_rate"] = (
        result["session_membership"]["fn"] / sum(row["true_class"] == "Coordinated Bot" for row in records))
    return result


def _full_scores(all_pairs, candidate_pairs, candidate_scores):
    values = dict(zip(candidate_pairs, map(float, candidate_scores)))
    return np.asarray([values.get(pair, 0.0) for pair in all_pairs], dtype=float)


def v31_evidence(records, predictions, indexed, tolerance_ms, candidate_pairs=None):
    all_pairs = exhaustive_pairs(len(records))
    if candidate_pairs is None:
        candidate_pairs = discover_temporal_candidates(records, tolerance_ms) if indexed else all_pairs
    started = time.perf_counter()
    matrix, extracted_pairs, diagnostics = pair_matrix_v31_for_pairs(records, candidate_pairs)
    feature_ms = (time.perf_counter() - started) * 1000
    fields = [dict(zip(PAIR_FEATURES_V31, row)) for row in matrix]
    statistical_candidate = np.asarray([statistical_edge_score(field) for field in fields])
    session_pairs = [(records[i]["session_id"], records[j]["session_id"]) for i, j in extracted_pairs]
    hard_candidate = np.asarray([hard_gate(score, predictions[left], predictions[right], .5,
                                           statistical_available=diagnostic["eligible"])
                                 for score, diagnostic, (left, right) in zip(statistical_candidate, diagnostics, session_pairs)])
    soft_candidate = np.asarray([soft_fuse(score, predictions[left], predictions[right], .7,
                                           statistical_available=diagnostic["eligible"])
                                 for score, diagnostic, (left, right) in zip(statistical_candidate, diagnostics, session_pairs)])
    return {
        "all_pairs": all_pairs, "candidate_pairs": extracted_pairs,
        "candidate_count": len(extracted_pairs), "exhaustive_count": len(all_pairs),
        "feature_ms": feature_ms, "eligible_candidate_pairs": sum(d["eligible"] for d in diagnostics),
        "scores": {
            "statistical_temporal": _full_scores(all_pairs, extracted_pairs, statistical_candidate),
            "hard_hybrid": _full_scores(all_pairs, extracted_pairs, hard_candidate),
            "soft_hybrid": _full_scores(all_pairs, extracted_pairs, soft_candidate),
        },
    }


def legacy_scores(records, indexed, tolerance_ms, version):
    all_pairs = exhaustive_pairs(len(records))
    candidate_pairs = discover_temporal_candidates(records, tolerance_ms) if indexed else all_pairs
    if version == "v3":
        artifact = ROOT / "models" / "research_v3" / "v3_pair_logistic_development.joblib"
        feature_names = V3_FEATURES
        model = joblib.load(artifact)["model"]
        rows, usable = [], []
        for i, j in candidate_pairs:
            values, diagnostic = pair_features_v3(records[i]["events"], records[j]["events"])
            rows.append([values[name] for name in feature_names])
            usable.append(diagnostic["eligible"])
        matrix = np.asarray(rows, dtype=float)
        threshold = .5
    else:
        artifact = ROOT / "models" / "research_v3_1" / "v3_1_pair_logistic_development.joblib"
        feature_names = PAIR_FEATURES_V31
        model = joblib.load(artifact)["model"]
        matrix, candidate_pairs, diagnostics = pair_matrix_v31_for_pairs(records, candidate_pairs)
        usable = [diagnostic["eligible"] for diagnostic in diagnostics]
        threshold = .5
    if len(matrix):
        candidate_scores = model.predict_proba(matrix)[:, 1]
        candidate_scores = np.asarray([score if available else 0.0 for score, available in zip(candidate_scores, usable)])
    else:
        candidate_scores = np.asarray([], dtype=float)
    return {"all_pairs": all_pairs, "candidate_pairs": candidate_pairs,
            "candidate_count": len(candidate_pairs), "exhaustive_count": len(all_pairs),
            "scores": _full_scores(all_pairs, candidate_pairs, candidate_scores), "threshold": threshold,
            "artifact": str(artifact.relative_to(ROOT)), "artifact_sha256": sha256(artifact),
            "feature_count": len(feature_names)}


def slice_metrics(records, members):
    rows = {}
    dimensions = ("profile", "jitter_condition", "group_size", "run_id")
    for dimension in dimensions:
        values = sorted({str(row.get(dimension)) for row in records})
        rows[dimension] = {
            value: session_metrics(records, members, [i for i, row in enumerate(records) if str(row.get(dimension)) == value])
            for value in values
        }
    return rows


def architecture_report(records, evidence, architecture, threshold, graph_policies):
    pairs = evidence["all_pairs"]
    scores = evidence["scores"][architecture]
    actual = pair_truth(records, pairs)
    report = {
        "architecture": architecture,
        "threshold": threshold,
        "direct_pair": score_metrics(actual, scores, threshold),
        "indexed_candidate_count": evidence["candidate_count"],
        "exhaustive_pair_count": evidence["exhaustive_count"],
        "candidate_reduction_ratio": 1.0 - evidence["candidate_count"] / evidence["exhaustive_count"],
        "clock_eligible_candidate_pairs": evidence["eligible_candidate_pairs"],
        "graph_policies": {},
    }
    for policy in graph_policies:
        name = policy["name"]
        report["graph_policies"][name] = graph_report(records, pairs, scores, threshold, name,
                                                       policy.get("minimum_density"))
    connected = report["graph_policies"]["connected"]
    report["session"] = connected["session_membership"]
    report["slice_metrics"] = slice_metrics(records, {member for group in connected["groups"] for member in group})
    return report


def ml_report(records, predictions):
    actual = np.asarray([int(row["true_class"] == "Coordinated Bot") for row in records])
    predicted = np.asarray([int(predictions[row["session_id"]].get("outcome") == "Coordinated Bot") for row in records])
    outcomes = Counter(predictions[row["session_id"]].get("outcome", "Missing") for row in records)
    result = {"session_binary_coordinated_vs_not": binary_metrics(actual, predicted),
              "outcome_counts": dict(outcomes), "model_role": "session-level behavioural evidence; not a coordination proof",
              "human_generalization": "unavailable on final workload because no genuine human observations were collected"}
    return result


def run_performance(records, predictions, freeze):
    rows = []
    tolerance = freeze["frozen_candidates"]["statistical_temporal"]["index_tolerance_ms"]
    for indexed in (False, True):
        for repeat in range(3):
            tracemalloc.start()
            started = time.perf_counter()
            discovery_started = time.perf_counter()
            candidates = discover_temporal_candidates(records, tolerance) if indexed else exhaustive_pairs(len(records))
            discovery_ms = (time.perf_counter() - discovery_started) * 1000
            evidence = v31_evidence(records, predictions, indexed, tolerance, candidate_pairs=candidates)
            feature_ms = evidence["feature_ms"]
            scoring_started = time.perf_counter()
            scores = evidence["scores"]["soft_hybrid"]
            score_ms = (time.perf_counter() - scoring_started) * 1000
            graph_started = time.perf_counter()
            graph_report(records, evidence["all_pairs"], scores,
                         freeze["frozen_candidates"]["soft_hybrid"]["threshold"], "connected")
            graph_ms = (time.perf_counter() - graph_started) * 1000
            total_ms = (time.perf_counter() - started) * 1000
            _, peak = tracemalloc.get_traced_memory(); tracemalloc.stop()
            rows.append({"variant": "indexed" if indexed else "exhaustive", "repeat": repeat,
                         "candidate_pairs": len(candidates), "exhaustive_pairs": len(exhaustive_pairs(len(records))),
                         "candidate_discovery_ms": discovery_ms, "feature_extraction_ms": feature_ms,
                         "statistical_scoring_ms": score_ms, "graph_construction_ms": graph_ms,
                         "total_pipeline_ms": total_ms, "peak_traced_memory_bytes": peak})
    return {"rows": rows, "index_tolerance_ms": tolerance,
            "notes": ["ML inference is measured separately before pair processing.",
                      "Indexed non-candidate pairs are assigned zero coordination score for evaluation, so missed relationships remain false negatives."]}


def shuffled_records(records, seed=91731):
    """Create a separate in-memory timestamp-shuffled negative-control workload."""
    copied = copy.deepcopy(records)
    pool = []
    locations = []
    for row_index, row in enumerate(copied):
        action_events = [event for event in row["events"]
                         if str(event.get("EventType", "")).lower() not in {"session_start", "session_end"}]
        for event in action_events:
            raw = event.get("Timestamp")
            if raw is not None:
                try:
                    value = datetime.fromisoformat(str(raw).replace("Z", "+00:00")).timestamp() * 1000
                except (TypeError, ValueError, OverflowError):
                    continue
                pool.append(value); locations.append((row_index, event))
    random.Random(seed).shuffle(pool)
    cursor = 0
    for row_index, row in enumerate(copied):
        events = [event for event in row["events"]
                  if str(event.get("EventType", "")).lower() not in {"session_start", "session_end"}]
        count = len([event for event in events if event.get("Timestamp") is not None])
        values = sorted(pool[cursor:cursor + count]); cursor += count
        for event, value in zip(events, values):
            event["Timestamp"] = datetime.fromtimestamp(value / 1000, timezone.utc).isoformat().replace("+00:00", "Z")
        if values:
            start = datetime.fromtimestamp((values[0] - 1) / 1000, timezone.utc).isoformat().replace("+00:00", "Z")
            end = datetime.fromtimestamp((values[-1] + 1) / 1000, timezone.utc).isoformat().replace("+00:00", "Z")
            for event in row["events"]:
                kind = str(event.get("EventType", "")).lower()
                if kind == "session_start": event["Timestamp"] = start
                elif kind == "session_end": event["Timestamp"] = end
    return copied


def write_predictions(path, records, predictions):
    with Path(path).open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["session_id", "true_class", "experimental_group_id", "profile",
                                                     "group_size", "jitter_condition", "outcome", "human_bot_score",
                                                     "coordination_evidence_score", "evidence_available"])
        writer.writeheader()
        for row in records:
            prediction = predictions[row["session_id"]]
            writer.writerow({key: row.get(key, prediction.get(key)) if key in row else prediction.get(key)
                             for key in writer.fieldnames})


def markdown_report(output, records, collection, freeze, final_result, performance):
    methods = final_result["architectures"]
    lines = [
        "# BotPrint Final Research Evaluation",
        "",
        "This report evaluates frozen BotPrint candidates on the new automated browser workload. It does not include genuine human observations and therefore does not claim independent Human-versus-Bot generalization or a complete three-class validation.",
        "",
        "## Validation integrity",
        "",
        f"- Assigned sessions: {collection.get('assigned')}; finished: {collection.get('finished')}; events: {collection.get('events')}",
        f"- Primary evaluation ready: {collection.get('primary_evaluation_ready')}",
        f"- Candidate freeze: {freeze.get('version')}; production enabled: {freeze.get('production_enabled')}",
        "- Ground truth was kept in the manifest and was not sent to the SDK, feature extractor or detector.",
        "- Final methods used fixed development thresholds; no final-test tuning was performed.",
        "",
        "## Method comparison",
        "",
        "| Method | Direct pair F1 | Connected session F1 | Candidate reduction |",
        "|---|---:|---:|---:|",
    ]
    for name, row in methods.items():
        direct = row["indexed"]["direct_pair"]
        session = row["indexed"]["session"]
        reduction = row["indexed"]["candidate_reduction_ratio"]
        lines.append(f"| {name} | {direct['f1']:.4f} | {session['f1']:.4f} | {reduction:.2%} |")
    lines += [
        "",
        "The indexed path assigns zero score to non-candidate pairs during evaluation, so candidate misses are retained as false negatives. The exhaustive path is the reference implementation.",
        "",
        "## Human-data limitation",
        "",
        "The final workload contains independent and coordinated automated browser sessions only. Existing historical genuine-human results remain separate development/historical evidence. Genuine-human false-alarm rate and unseen-human Human-versus-Bot generalization are unavailable here.",
        "",
        "## Lightweight performance",
        "",
        f"The complete pipeline measurements are in `{Path(performance).name}`. They separate candidate discovery, V3.1 feature extraction, statistical scoring, graph construction and total processing. SDK/browser collection delivery is reported in `collection_summary.json`; it is not conflated with backend coordination latency.",
        "",
        "## Research decision",
        "",
        "No automatic production decision is made. The final architecture must be selected from the untouched results, failure cases and resource measurements. Production remains disabled.",
    ]
    Path(output).write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    args = parser.parse_args()
    base = args.input
    freeze = json.loads(FREEZE.read_text())
    if freeze.get("production_enabled") is not False:
        raise RuntimeError("candidate freeze is not production-disabled")
    if freeze.get("version") != "final-candidate-freeze-v1":
        raise RuntimeError("final candidate freeze has not been completed")
    collection = json.loads((base / "collection_summary.json").read_text())
    if not collection.get("primary_evaluation_ready"):
        raise RuntimeError("final collection contains failed or incomplete sessions")
    records = load_records(base)
    if len(records) != 180 or sum(row["true_class"] == "Coordinated Bot" for row in records) != 90:
        raise RuntimeError("final workload does not match the frozen 180-session specification")
    output = base
    predictions_started = time.perf_counter()
    service = ResearchService(db_path=output / "analysis_v2_2.sqlite")
    for row in records:
        service.ingest(row["events"])
    predictions = {row["session_id"]: result for row, result in zip(
        records, service.detect_batch([row["session_id"] for row in records]))}
    ml_ms = (time.perf_counter() - predictions_started) * 1000
    write_predictions(output / "predictions.csv", records, predictions)
    write_json(output / "predictions.json", list(predictions.values()))

    tolerance = freeze["frozen_candidates"]["statistical_temporal"]["index_tolerance_ms"]
    graph_policies = freeze["graph_policies"]
    architectures = {}
    indexed_vs_exhaustive = {}
    for name in ("statistical_temporal", "hard_hybrid", "soft_hybrid"):
        threshold = freeze["frozen_candidates"][name]["threshold"]
        exhaustive = v31_evidence(records, predictions, False, tolerance)
        indexed = v31_evidence(records, predictions, True, tolerance)
        architectures[name] = {
            "threshold": threshold,
            "exhaustive": architecture_report(records, exhaustive, name, threshold, graph_policies),
            "indexed": architecture_report(records, indexed, name, threshold, graph_policies),
        }
        truth = pair_truth(records, indexed["all_pairs"])
        true_pairs = {pair for pair, value in zip(indexed["all_pairs"], truth) if value}
        candidate_set = set(indexed["candidate_pairs"])
        indexed_vs_exhaustive[name] = {
            "candidate_recall_against_final_truth": len(true_pairs & candidate_set) / len(true_pairs) if true_pairs else None,
            "candidate_true_pairs_missed": len(true_pairs - candidate_set),
            "exhaustive_direct_pair": architectures[name]["exhaustive"]["direct_pair"],
            "indexed_direct_pair": architectures[name]["indexed"]["direct_pair"],
            "candidate_score_difference_max": float(np.max(np.abs(
                exhaustive["scores"][name][[pair in candidate_set for pair in indexed["all_pairs"]]] -
                indexed["scores"][name][[pair in candidate_set for pair in indexed["all_pairs"]]])))
            if candidate_set else 0.0,
            "non_candidate_exhaustive_edges_at_threshold": int(sum(
                score >= freeze["frozen_candidates"][name]["threshold"]
                for pair, score in zip(exhaustive["all_pairs"], exhaustive["scores"][name])
                if pair not in candidate_set)),
        }

    legacy = {}
    for name, artifact_name in (("v3", "v3"), ("v3_1", "v3_1")):
        evidence = legacy_scores(records, True, tolerance, artifact_name)
        threshold = freeze["legacy_methods"][name]["threshold"]
        legacy[name] = {"threshold": threshold, "artifact": evidence["artifact"],
                        "artifact_sha256": evidence["artifact_sha256"],
                        "indexed": architecture_report(records, evidence, "legacy", threshold, graph_policies)
                        if False else {"direct_pair": score_metrics(pair_truth(records, evidence["all_pairs"]), evidence["scores"], threshold),
                                       "candidate_count": evidence["candidate_count"],
                                       "exhaustive_count": evidence["exhaustive_count"],
                                       "candidate_reduction_ratio": 1 - evidence["candidate_count"] / evidence["exhaustive_count"]}}

    ml = ml_report(records, predictions)
    shuffled = shuffled_records(records)
    shuffled_predictions = {row["session_id"]: predictions[row["session_id"]] for row in shuffled}
    shuffled_evidence = v31_evidence(shuffled, shuffled_predictions, True, tolerance)
    shuffled_result = {}
    for name in ("statistical_temporal", "hard_hybrid", "soft_hybrid"):
        threshold = freeze["frozen_candidates"][name]["threshold"]
        shuffled_result[name] = architecture_report(shuffled, shuffled_evidence, name, threshold, graph_policies)

    performance = run_performance(records, predictions, freeze)
    performance["ml_session_inference_total_ms"] = ml_ms
    write_json(output / "indexed_vs_exhaustive.json", indexed_vs_exhaustive)
    write_json(output / "ml_contribution_final.json", {
        "architectures": {name: {"indexed_direct_pair": row["indexed"]["direct_pair"],
                                  "indexed_session": row["indexed"]["session"]}
                          for name, row in architectures.items()},
        "constant_bot_and_shuffled_controls": "Development controls are in validation/hybrid_refinement/ml_contribution_ablation.json; no final ML retuning was performed.",
        "ml_role": "session-level supporting evidence only",
    })
    write_json(output / "timestamp_shuffled_robustness.json", {
        "seed": 91731, "input_is_in_memory_copy": True,
        "ground_truth_used_for_scoring_only": True, "architectures": shuffled_result,
    })
    write_json(output / "performance.json", performance)
    write_json(output / "final_evaluation.json", {
        "production_enabled": False, "candidate_freeze": freeze["version"],
        "sessions": len(records), "events": sum(len(row["events"]) for row in records),
        "collection": collection, "ml_baseline": ml, "architectures": architectures,
        "legacy_methods": legacy, "limitations": [
            "No genuine human observations in the final workload",
            "Controlled browser workload is not real-world accuracy",
            "Human false-alarm rate and unseen-human generalization are unavailable",
        ],
    })
    write_json(output / "failure_analysis.json", {
        "methods": {name: {"connected_group_quality": row["indexed"]["graph_policies"]["connected"]["group_quality"],
                           "density_group_quality": row["indexed"]["graph_policies"]["density"]["group_quality"],
                           "complete_link_group_quality": row["indexed"]["graph_policies"]["complete_link"]["group_quality"]}
                    for name, row in architectures.items()},
        "candidate_misses": {name: row["candidate_true_pairs_missed"] for name, row in indexed_vs_exhaustive.items()},
    })
    write_json(output / "prevalidation_correctness.json", {
        "python_suite": "Run separately before final collection; final source archive contains the tested code.",
        "node_suite": "Run separately before final collection; final source archive contains the tested code.",
        "freeze_report": str((ROOT / "validation" / "hybrid_refinement" / "PREVALIDATION_FREEZE_REPORT.json").relative_to(ROOT)),
        "production_enabled": False,
    })
    fig, axis = plt.subplots(figsize=(8, 5))
    for name, color in (("statistical_temporal", "#54d6b5"), ("hard_hybrid", "#f6b94c"), ("soft_hybrid", "#8aa4e8")):
        row = architectures[name]["indexed"]["direct_pair"]
        axis.scatter([row["recall"]], [row["precision"]], label=name.replace("_", " "))
    axis.set(xlabel="Pair recall", ylabel="Pair precision", title="Final indexed coordination operating points")
    axis.legend(); fig.tight_layout(); fig.savefig(output / "final_precision_recall.png", dpi=180); plt.close(fig)
    markdown_report(output / "FINAL_RESEARCH_EVALUATION.md", records, collection, freeze,
                    {"architectures": architectures}, output / "performance.json")
    print(json.dumps({"output": str(output), "sessions": len(records),
                      "events": sum(len(row["events"]) for row in records),
                      "production_enabled": False}, indent=2))


if __name__ == "__main__":
    main()
