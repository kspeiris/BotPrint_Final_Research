"""Run the V3 development study on Validation V1.

Validation V1 is explicitly a development set here. This script creates a
group-aware comparison, a feature audit, ablations, timing results and a
provisional artifact. It does not modify the V2.2 model or enable V3 in the
backend.
"""
from __future__ import annotations

import csv
import hashlib
import json
import platform
import sqlite3
import statistics
import time
from collections import Counter
from itertools import combinations
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support
from sklearn.model_selection import StratifiedGroupKFold

from research_engine.v3 import PAIR_FEATURES, artifact_metadata, fit_pair_model, mutual_components, pair_matrix

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "validation" / "v1"
OUT = ROOT / "validation" / "v3_dev"
MODEL_DIR = ROOT / "models" / "research_v3"


def write_json(path, payload):
    path.write_text(json.dumps(payload, indent=2, allow_nan=False, default=str) + "\n")


def read_events(db, session_id):
    return [json.loads(row[0]) for row in db.execute(
        "SELECT payload FROM events WHERE session_id=? ORDER BY rowid", (session_id,))]


def load_records():
    manifest = json.loads((SOURCE / "manifest.json").read_text())
    db = sqlite3.connect(f"file:{SOURCE / 'events.sqlite'}?mode=ro", uri=True)
    records = []
    for row in manifest:
        records.append({"id": row["sid"], "truth": row["truth"], "profile": row["profile"],
                        "pair": str(row["pair"]), "group": row["group"],
                        "events": read_events(db, row["sid"])})
    db.close()
    return records, manifest


def binary_metrics(y_true, y_pred):
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=[0, 1], zero_division=0)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {"precision": float(precision[1]), "recall": float(recall[1]), "f1": float(f1[1]),
            "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
            "support": [int(x) for x in support], "confusion_matrix": [[int(tn), int(fp)], [int(fn), int(tp)]],
            "false_positive_rate": float(fp / (fp + tn)) if fp + tn else None,
            "false_negative_rate": float(fn / (fn + tp)) if fn + tp else None}


def pair_truth(records, pairs):
    return np.asarray([int(records[i]["truth"] == records[j]["truth"] == "Coordinated Bot"
                            and records[i]["group"] == records[j]["group"])
                       for i, j in pairs], dtype=int)


def co_membership_metrics(records, groups):
    truth = []
    predicted = []
    for i, j in combinations(range(len(records)), 2):
        truth.append(int(records[i]["truth"] == records[j]["truth"] == "Coordinated Bot"
                         and records[i]["group"] == records[j]["group"]))
        predicted.append(int(any(i in group and j in group for group in groups)))
    return binary_metrics(np.asarray(truth), np.asarray(predicted))


def split_records(records, train_indices, test_indices):
    return [records[i] for i in train_indices], [records[i] for i in test_indices]


def evaluate_variant(train, test, variant):
    train_x, train_y, _ = pair_matrix(train)
    train_y = pair_truth(train, list(combinations(range(len(train)), 2)))
    test_x, _, test_pairs = pair_matrix(test)
    test_y = pair_truth(test, test_pairs)
    if variant == "temporal":
        columns = [PAIR_FEATURES.index(x) for x in PAIR_FEATURES
                   if "alignment" in x or "correlation" in x or x == "overlap_fraction"]
    elif variant == "behavioural":
        columns = [PAIR_FEATURES.index("behavioural_distance_log"),
                   PAIR_FEATURES.index("relative_click_timing_similarity")]
    else:
        columns = list(range(len(PAIR_FEATURES)))
    model = fit_pair_model(train_x[:, columns], train_y, "logistic")
    probabilities = model.predict_proba(test_x[:, columns])[:, 1]
    threshold = 0.5
    return binary_metrics(test_y, probabilities >= threshold), probabilities, test_pairs, columns


def feature_registry():
    rows = [
        ("overlap_fraction", "overlap duration / maximum session duration", "fraction", 2, "zero if no valid ElapsedMs"),
        ("click_alignment_25ms", "fraction of left click times within 25 ms of right clicks", "fraction", 2, "zero if no clicks"),
        ("click_alignment_50ms", "fraction of left click times within 50 ms of right clicks", "fraction", 2, "zero if no clicks"),
        ("click_alignment_100ms", "fraction of left click times within 100 ms of right clicks", "fraction", 2, "zero if no clicks"),
        ("keypress_alignment_50ms", "fraction of left keypress times within 50 ms of right keypresses", "fraction", 2, "zero if no keypresses"),
        ("keypress_alignment_100ms", "fraction of left keypress times within 100 ms of right keypresses", "fraction", 2, "zero if no keypresses"),
        ("click_lag_correlation", "best normalized nearest-time alignment over ±100 ms lag", "score", 3, "zero below three clicks"),
        ("keypress_lag_correlation", "best normalized nearest-time alignment over ±100 ms lag", "score", 3, "zero below three keypresses"),
        ("relative_event_sequence_similarity", "normalized longest common subsequence of event types", "score", 2, "zero for empty sequences"),
        ("navigation_sequence_similarity", "normalized longest common subsequence of navigation events", "score", 1, "zero for empty sequences"),
        ("behavioural_distance_log", "Euclidean distance between log interval summaries", "log ms distance", 2, "zero if either interval vector is incomplete"),
        ("relative_click_timing_similarity", "one minus mean absolute normalized click-time difference", "score", 2, "zero below two clicks"),
    ]
    return [{"feature": a, "formula": b, "unit": c, "minimum_observations": d, "missing_policy": e,
             "complexity": "O(n log n) per event type pair" if "alignment" in a else "O(n) per pair"} for a, b, c, d, e in rows]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    records, manifest = load_records()
    assert len(records) == 120
    write_json(OUT / "temporal_data_audit.json", {
        "source": str(SOURCE), "sessions": len(records),
        "event_count": sum(len(r["events"]) for r in records),
        "timestamp_source": "SDK ISO Timestamp for cross-session features, ElapsedMs retained as fallback",
        "timestamp_resolution": "millisecond ISO timestamps",
        "clock_policy": "absolute timestamps are used only after same-host clock consistency checks. ElapsedMs is a fallback for missing ISO values",
        "ordered_events": all([e.get("EventSequence") for r in records for e in r["events"]]),
        "usable_for_pair_temporal_features": True,
        "ground_truth_excluded_from_features": ["truth", "group", "pair", "seed", "sync", "checkpoints"],
        "limitations": ["V1 uses one fixed task and one local host", "ElapsedMs clocks are local to each browser context", "No fresh untouched test set is available"],
    })
    with (OUT / "feature_registry.csv").open("w", newline="") as handle:
        rows = feature_registry()
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    pair_ids = np.asarray([r["pair"] for r in records])
    labels = np.asarray([int(r["truth"] == "Coordinated Bot") for r in records])
    splitter = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=73)
    folds, variants, all_pair_rows, perf = [], [], [], []
    for fold, (train_idx, test_idx) in enumerate(splitter.split(records, labels, pair_ids), 1):
        train, test = split_records(records, train_idx, test_idx)
        fold_result = {"fold": fold, "train_pairs": sorted({r["pair"] for r in train}),
                       "test_pairs": sorted({r["pair"] for r in test}), "models": {}}
        for variant in ("temporal", "behavioural", "combined"):
            start = time.perf_counter()
            metrics, probabilities, test_pairs, columns = evaluate_variant(train, test, variant)
            fold_result["models"][variant] = {**metrics, "features": [PAIR_FEATURES[i] for i in columns]}
            variants.append({"fold": fold, "variant": variant, **metrics})
            perf.append({"fold": fold, "variant": variant, "pair_inference_ms": (time.perf_counter() - start) * 1000,
                         "comparisons": len(test_pairs)})
            if variant == "combined":
                groups, edges = mutual_components(probabilities, test_pairs, threshold=0.5, top_k=3)
                fold_result["combined_groups"] = {"edges": len(edges), "groups": [len(g) for g in groups],
                                                   "co_membership": co_membership_metrics(test, groups)}
        folds.append(fold_result)

    write_json(OUT / "model_comparison.json", {"development_split": "StratifiedGroupKFold by matched pair ID",
                                                "folds": folds, "variants": variants,
                                                "warning": "Validation V1 is development data and these are not final held-out estimates"})
    write_json(OUT / "ablation.json", {"variants": variants, "features": {
        "temporal": [x for x in PAIR_FEATURES if "alignment" in x or "correlation" in x or x == "overlap_fraction"],
        "behavioural": ["behavioural_distance_log", "relative_click_timing_similarity"],
        "combined": list(PAIR_FEATURES)}})
    write_json(OUT / "performance.json", {"measurements": perf, "median_pair_inference_ms": statistics.median(x["pair_inference_ms"] for x in perf),
                                          "p95_pair_inference_ms": sorted(x["pair_inference_ms"] for x in perf)[int(.95 * (len(perf) - 1))],
                                          "pair_complexity": "O(n²) without candidate pruning", "python": platform.python_version(),
                                          "v2_production_comparison": "V2.2 timing artifact is retained separately"})

    all_x, all_y, all_pairs = pair_matrix(records)
    all_y = pair_truth(records, all_pairs)
    model = fit_pair_model(all_x, all_y, "logistic")
    artifact_path = MODEL_DIR / "v3_pair_logistic_development.joblib"
    joblib.dump({"model": model, "feature_order": list(PAIR_FEATURES), "threshold": 0.5,
                 "version": "v3-development-provisional", "production_enabled": False}, artifact_path)
    metadata = artifact_metadata(artifact_path)
    write_json(MODEL_DIR / "model_metadata.json", metadata)
    manifest_copy = [{"SessionId": r["id"], "development_pair": r["pair"], "fold_group": r["pair"]} for r in records]
    write_json(OUT / "development_split_manifest.json", {"splitter": "StratifiedGroupKFold", "folds": folds,
                                                          "sessions": manifest_copy, "labels_used_only_for_training_and_evaluation": True})

    # A compact figure shows development F1 by feature family and is clearly labelled.
    grouped = {name: [r["f1"] for r in variants if r["variant"] == name] for name in ("temporal", "behavioural", "combined")}
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.boxplot(list(grouped.values()), tick_labels=list(grouped), showmeans=True)
    ax.set_title("V3 development pair F1 by feature family")
    ax.set_ylabel("F1 on group-aware development folds")
    fig.tight_layout()
    fig.savefig(OUT / "development_ablation.png", dpi=180)
    plt.close(fig)
    (OUT / "V3_RESEARCH_SUMMARY.md").write_text("""# BotPrint V3 research summary

V3 is an experimental temporal and relational engine. It is separate from the V2.2 production service. The V2.2 model, dashboard, SDK and historical datasets were preserved.

Validation V1 was used as development data because it is the only controlled temporal workload currently available. Group aware folds keep all sessions from a matched experimental pair together. The source manifest labels, group identifiers, seeds and synchronization checkpoints are used for split construction and evaluation only. They are excluded from pair features.

The pair feature registry covers session overlap, event-time alignment at 25, 50 and 100 ms, lag-aware timing, event sequence similarity, navigation sequence similarity, interval distance and relative click timing. Features use SDK ElapsedMs and raw event types. No experimental checkpoint ID or ground-truth group enters the model.

The comparison includes temporal-only, behavioural-only and combined logistic pair models. The graph policy uses mutual top-three neighbours to reduce transitive merging. The supplied `model_metadata.json` describes a provisional development artifact and marks production use as disabled.

No fresh untouched validation dataset was available. V3 accuracy therefore has not been established. A new held-out workload with varied tasks, imperfect synchronization, unrelated concurrent groups, negative controls and new seeds must be collected after the design and policy are frozen. The V3 artifact must remain experimental until that evaluation is complete.
""")
    print(json.dumps({"sessions": len(records), "pairs": len(all_pairs), "artifact": str(artifact_path),
                      "artifact_sha256": hashlib.sha256(artifact_path.read_bytes()).hexdigest()}))


if __name__ == "__main__":
    main()
