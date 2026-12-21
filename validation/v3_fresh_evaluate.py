"""Evaluate the provisional V3 policy and frozen V2.2 on fresh V3 workload."""
from __future__ import annotations

import csv
import json
import sqlite3
import time
from datetime import datetime
from collections import Counter
from itertools import combinations
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from research_engine.service import ResearchService
from research_engine.v3 import PAIR_FEATURES, mutual_components, pair_matrix

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "validation" / "v3_fresh"
REPORTS = BASE / "reports"


def save(name, value):
    (REPORTS / name).write_text(json.dumps(value, indent=2, allow_nan=False, default=str))


def binary_metrics(actual, predicted):
    actual, predicted = np.asarray(actual), np.asarray(predicted)
    tp = int(np.sum((actual == 1) & (predicted == 1)))
    fp = int(np.sum((actual == 0) & (predicted == 1)))
    fn = int(np.sum((actual == 1) & (predicted == 0)))
    tn = int(np.sum((actual == 0) & (predicted == 0)))
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "precision": precision,
            "recall": recall, "f1": f1, "false_positive_rate": fp / (fp + tn) if fp + tn else None,
            "false_negative_rate": fn / (fn + tp) if fn + tp else None, "pairs": len(actual)}


def truth_pairs(records):
    return np.asarray([int(records[i]["true_class"] == records[j]["true_class"] == "Coordinated Bot"
                            and records[i]["experimental_group_id"]
                            and records[i]["experimental_group_id"] == records[j]["experimental_group_id"])
                       for i, j in combinations(range(len(records)), 2)], dtype=int)


def group_metrics(records, groups):
    actual, predicted = [], []
    for i, j in combinations(range(len(records)), 2):
        actual.append(int(records[i]["true_class"] == records[j]["true_class"] == "Coordinated Bot"
                          and records[i]["experimental_group_id"]
                          and records[i]["experimental_group_id"] == records[j]["experimental_group_id"]))
        predicted.append(int(any(i in group and j in group for group in groups)))
    return binary_metrics(actual, predicted)


def synchronization_audit(records):
    by_arm = {}
    for arm in ("Individual Bot", "Coordinated Bot"):
        spreads = []
        for pair_id in sorted({row["matched_pair_id"] for row in records}):
            rows = [row for row in records if row["matched_pair_id"] == pair_id and row["true_class"] == arm]
            clicks = []
            for row in rows:
                values = []
                for event in row["events"]:
                    if event.get("EventType") == "click":
                        try:
                            values.append(datetime.fromisoformat(event["Timestamp"].replace("Z", "+00:00")).timestamp() * 1000)
                        except (KeyError, TypeError, ValueError):
                            values.append(None)
                clicks.append(values)
            for checkpoint in range(5):
                values = [row[checkpoint] for row in clicks if len(row) > checkpoint and row[checkpoint] is not None]
                if len(values) == len(rows):
                    spreads.append(max(values) - min(values))
        by_arm[arm] = {"checkpoints": len(spreads), "median_spread_ms": float(np.median(spreads)),
                       "mean_spread_ms": float(np.mean(spreads)), "max_spread_ms": float(max(spreads)),
                       "spreads_ms": [float(x) for x in spreads]}
    return by_arm


def main():
    REPORTS.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((BASE / "manifest.json").read_text())
    db = sqlite3.connect(f"file:{BASE / 'events.sqlite'}?mode=ro", uri=True)
    records = []
    for row in manifest:
        events = [json.loads(x[0]) for x in db.execute("SELECT payload FROM events WHERE session_id=? ORDER BY rowid", (row["session_id"],))]
        records.append({**row, "events": events})
    db.close()
    assert len(records) == 120 and all(row["status"] == "finished" for row in records)
    X, _, pairs = pair_matrix(records)
    y = truth_pairs(records)
    model = joblib.load(ROOT / "models" / "research_v3" / "v3_pair_logistic_development.joblib")["model"]
    scores = model.predict_proba(X)[:, 1]
    predicted = scores >= 0.5
    groups, edges = mutual_components(scores, pairs, threshold=0.5, top_k=3)
    member_ids = {i for group in groups for i in group}
    v3_outcomes = ["Coordinated Bot" if i in member_ids else "Individual Bot" for i in range(len(records))]
    actual_classes = [row["true_class"] for row in records]
    v2_service = ResearchService(db_path=BASE / "v2_baseline.sqlite")
    for row in records:
        v2_events = row["events"]
        v2_service.ingest(v2_events)
    v2_results = v2_service.detect_batch([row["session_id"] for row in records])
    v2_outcomes = [result["outcome"] for result in v2_results]
    session_rows = [{"session_id": row["session_id"], "truth": row["true_class"], "profile": row["profile"],
                     "task_variant": row["task_variant"], "v2_outcome": v2, "v3_outcome": v3,
                     "v3_candidate_member": i in member_ids}
                    for i, (row, v2, v3) in enumerate(zip(records, v2_outcomes, v3_outcomes))]
    with (REPORTS / "session_predictions.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=session_rows[0].keys())
        writer.writeheader()
        writer.writerows(session_rows)
    pair_report = binary_metrics(y, predicted)
    group_report = group_metrics(records, groups)
    sync_report = synchronization_audit(records)
    profile_report = {}
    for profile in sorted({row["profile"] for row in records}):
        indexes = [i for i, row in enumerate(records) if row["profile"] == profile]
        subset_pairs = [(i, j) for i, j in pairs if i in indexes and j in indexes]
        subset_scores = np.asarray([scores[pairs.index(pair)] for pair in subset_pairs])
        subset_y = np.asarray([int(records[i]["true_class"] == records[j]["true_class"] == "Coordinated Bot"
                                    and records[i]["experimental_group_id"] == records[j]["experimental_group_id"])
                               for i, j in subset_pairs])
        profile_report[profile] = binary_metrics(subset_y, subset_scores >= 0.5)
    group_details = []
    for index, group in enumerate(groups):
        truth_counts = Counter(records[i]["experimental_group_id"] or "independent" for i in group)
        group_details.append({"candidate_id": index, "size": len(group), "members": [records[i]["session_id"] for i in group],
                              "truth_composition": truth_counts, "purity": max(truth_counts.values()) / len(group)})
    final_v2 = Counter(v2_outcomes)
    final_v3 = Counter(v3_outcomes)
    write = {
        "data": {"sessions": len(records), "events": sum(len(row["events"]) for row in records),
                 "finished": sum(row["status"] == "finished" for row in records), "fresh_untouched_after_design": True},
        "v2_2_baseline": {"outcomes": final_v2, "coordinated_recall": sum(v == "Coordinated Bot" and t == "Coordinated Bot" for v, t in zip(v2_outcomes, actual_classes)) / 60},
        "v3_session_scope": {"outcomes": final_v3, "coordinated_recall": sum(v == "Coordinated Bot" and t == "Coordinated Bot" for v, t in zip(v3_outcomes, actual_classes)) / 60,
                             "individual_false_coordination_alarms": sum(v == "Coordinated Bot" and t == "Individual Bot" for v, t in zip(v3_outcomes, actual_classes))},
        "v3_pairwise_edges": pair_report,
        "v3_group_co_membership": group_report,
        "synchronization_audit": sync_report,
        "by_profile": profile_report,
        "candidate_groups": group_details,
        "limitations": ["No human sessions are in this fresh controlled workload", "V3 policy was trained on Validation V1", "Session outcome is derived from graph membership for bot-only comparison", "This is a held-out workload for this development artifact, not a production model validation"],
    }
    save("fresh_evaluation.json", write)
    save("ground_truth_manifest_audit.json", {"fields": ["session_id", "true_class", "profile", "matched_pair_id", "experimental_group_id", "seed", "checkpoints"],
                                                "prediction_inputs": list(PAIR_FEATURES), "ground_truth_in_features": False})
    timing = []
    for count in (20, 40, 60, 80, 100, 120):
        start = time.perf_counter()
        pair_matrix(records[:count])
        timing.append({"sessions": count, "pairs": count * (count - 1) // 2, "feature_extraction_ms": (time.perf_counter() - start) * 1000})
    save("scalability.json", {"measurements": timing, "complexity": "O(n²)", "candidate_pruning": "not enabled in this evaluation"})
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    matrix = np.asarray([[sum(a == actual and b == predicted_label for a, b in zip(actual_classes, v2_outcomes)) for predicted_label in ["Individual Bot", "Coordinated Bot"]] for actual in ["Individual Bot", "Coordinated Bot"]])
    axes[0].imshow(matrix, cmap="Blues")
    axes[0].set(title="V2.2 fresh session outcomes", xticks=[0, 1], xticklabels=["Individual", "Coordinated"], yticks=[0, 1], yticklabels=["Individual", "Coordinated"])
    for (i, j), value in np.ndenumerate(matrix): axes[0].text(j, i, str(value), ha="center", va="center")
    axes[1].plot([x["sessions"] for x in timing], [x["feature_extraction_ms"] for x in timing], marker="o")
    axes[1].set(title="V3 pair feature extraction", xlabel="sessions", ylabel="milliseconds")
    fig.savefig(REPORTS / "fresh_evaluation.png", dpi=180)
    plt.close(fig)
    (REPORTS / "V3_FRESH_SUMMARY.md").write_text(f"""# V3 fresh held-out evaluation

This report evaluates the provisional V3 pair model on 120 newly generated Chromium sessions collected after the V3 design was implemented. The raw SDK events are in the separate `events.sqlite` database. Ground truth is retained in `manifest.json` and is excluded from feature extraction.

V2.2 coordinated session recall was {write['v2_2_baseline']['coordinated_recall']:.1%}. V3 graph-derived coordinated session recall was {write['v3_session_scope']['coordinated_recall']:.1%}, with {write['v3_session_scope']['individual_false_coordination_alarms']} individual sessions incorrectly included in candidate groups.

V3 direct pairwise precision was {pair_report['precision']}, recall was {pair_report['recall']}, and F1 was {pair_report['f1']}. Group co-membership precision was {group_report['precision']}, recall was {group_report['recall']}, and F1 was {group_report['f1']}.

The workload contains 60 independent and 60 coordinated automated sessions. It has no genuine human observations. The V3 policy was fitted using Validation V1, so this result evaluates held-out workload generalization for this provisional policy. It does not establish real-world accuracy or justify production replacement.
""")
    print(json.dumps({"sessions": len(records), "pairwise": pair_report, "groups": len(groups), "v2": final_v2, "v3": final_v3}))


if __name__ == "__main__":
    main()
