"""Freeze final-validation operating points from development workloads only.

This command must be run before opening any final-validation observations. It
does not train a model and it never reads a final-validation directory.
"""
from __future__ import annotations

import hashlib
import json
import math
import tempfile
from pathlib import Path

import numpy as np

from research_engine.hybrid import hard_gate, soft_fuse, statistical_edge_score
from research_engine.service import ResearchService
from research_engine.v31 import PAIR_FEATURES_V31, pair_matrix_v31
from validation.v31_experiment import load_workload

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "validation" / "hybrid_refinement"
GRID = tuple(float(value) for value in np.arange(0.1, 0.91, 0.05))


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def metric(y, score, threshold):
    y = np.asarray(y, dtype=int)
    predicted = np.asarray(score, dtype=float) >= threshold
    tp = int(np.sum(predicted & (y == 1)))
    fp = int(np.sum(predicted & (y == 0)))
    fn = int(np.sum(~predicted & (y == 1)))
    tn = int(np.sum(~predicted & (y == 0)))
    f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0
    return {"threshold": threshold, "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "precision": tp / (tp + fp) if tp + fp else None,
            "recall": tp / (tp + fn) if tp + fn else None,
            "f1": f1, "false_positive_rate": fp / (fp + tn) if fp + tn else None}


def select_threshold(y, score):
    rows = [metric(y, score, threshold) for threshold in GRID]
    return max(rows, key=lambda row: (row["f1"], -(row["false_positive_rate"] or 0.0), -row["threshold"]))["threshold"]


def predictions(records, name, temporary_root):
    service = ResearchService(db_path=temporary_root / f"{name}.sqlite")
    for row in records:
        service.ingest(row["events"])
    values = service.detect_batch([row["session_id"] for row in records])
    return {row["session_id"]: value for row, value in zip(records, values)}


def scores(records, prediction):
    matrix, pairs, diagnostics = pair_matrix_v31(records)
    fields = [dict(zip(PAIR_FEATURES_V31, row)) for row in matrix]
    statistical = np.asarray([statistical_edge_score(field) for field in fields])
    ids = [(records[i]["session_id"], records[j]["session_id"]) for i, j in pairs]
    hard = np.asarray([hard_gate(value, prediction[left], prediction[right], statistical_available=diagnostic["eligible"])
                       for value, diagnostic, (left, right) in zip(statistical, diagnostics, ids)])
    soft = np.asarray([soft_fuse(value, prediction[left], prediction[right], statistical_weight=.7,
                                 statistical_available=diagnostic["eligible"])
                       for value, diagnostic, (left, right) in zip(statistical, diagnostics, ids)])
    truth = np.asarray([int(records[i]["true_class"] == records[j]["true_class"] == "Coordinated Bot"
                            and records[i].get("experimental_group_id")
                            and records[i]["experimental_group_id"] == records[j].get("experimental_group_id"))
                       for i, j in pairs])
    return {"statistical_only": (truth, statistical), "hard_hybrid": (truth, hard), "soft_hybrid": (truth, soft)}, len(pairs), len(diagnostics)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    workloads = {
        "v1": load_workload("v1", ROOT / "validation" / "v1"),
        "fresh": load_workload("fresh", ROOT / "validation" / "v3_fresh"),
    }
    development = {}
    with tempfile.TemporaryDirectory(prefix="botprint-freeze-") as temporary:
        temporary_root = Path(temporary)
        for name, records in workloads.items():
            prediction = predictions(records, name, temporary_root)
            scored, pairs, diagnostics = scores(records, prediction)
            development[name] = {
                method: {"threshold": select_threshold(y, score),
                         "metrics": metric(y, score, select_threshold(y, score))}
                for method, (y, score) in scored.items()
            }
            development[name]["pairs"] = pairs
            development[name]["clock_eligible_pairs"] = diagnostics

    thresholds = {
        method: round(float(np.median([development[name][method]["threshold"] for name in workloads])), 2)
        for method in ("statistical_only", "hard_hybrid", "soft_hybrid")
    }
    source_files = [
        ROOT / "research_engine" / "candidate_index.py",
        ROOT / "research_engine" / "v31.py",
        ROOT / "research_engine" / "hybrid.py",
        ROOT / "validation" / "final_freeze.py",
        ROOT / "validation" / "final_collect.py",
        ROOT / "validation" / "final_validation.py",
    ]
    model_files = {
        "v2_2": ROOT / "models" / "research_v2_2" / "session_primary_with_evidence.joblib",
        "v3": ROOT / "models" / "research_v3" / "v3_pair_logistic_development.joblib",
        "v3_1": ROOT / "models" / "research_v3_1" / "v3_1_pair_logistic_development.joblib",
    }
    freeze = {
        "version": "final-candidate-freeze-v1",
        "production_enabled": False,
        "selected_for_final_validation": True,
        "selection_note": "Operating points are frozen from V1 and V3 Fresh development workloads only; no final observations were read.",
        "development_workloads": ["v1", "fresh"],
        "threshold_grid": list(GRID),
        "development_selection_rule": "Select maximum direct pair F1 per development workload, then take the median threshold across workloads.",
        "development_thresholds": development,
        "frozen_candidates": {
            "statistical_temporal": {"threshold": thresholds["statistical_only"], "clock_required": True, "index_tolerance_ms": 100.0},
            "hard_hybrid": {"threshold": thresholds["hard_hybrid"], "statistical_weight": 1.0,
                            "minimum_bot_evidence": 0.5, "clock_required": True, "index_tolerance_ms": 100.0},
            "soft_hybrid": {"threshold": thresholds["soft_hybrid"], "statistical_weight": 0.7,
                            "ml_weight": 0.3, "clock_required": True, "index_tolerance_ms": 100.0},
        },
        "graph_policies": [
            {"name": "connected", "minimum_density": None},
            {"name": "density", "minimum_density": 0.66, "minimum_degree": 1},
            {"name": "complete_link", "minimum_density": 1.0},
        ],
        "legacy_methods": {
            "v2_2": {"session_artifact": "models/research_v2_2/session_primary_with_evidence.joblib"},
            "v3": {"threshold": 0.5, "artifact": "models/research_v3/v3_pair_logistic_development.joblib"},
            "v3_1": {"threshold": 0.5, "artifact": "models/research_v3_1/v3_1_pair_logistic_development.joblib"},
        },
        "eligibility": {
            "required": "both sessions pass V3.1 clock_audit and have matching workload identifiers",
            "missing_or_invalid_timestamp": "ineligible; zero coordination score",
            "abstention_is_not_success": True,
        },
        "source_sha256": {str(path.relative_to(ROOT)): sha256(path) for path in source_files},
        "model_sha256": {name: sha256(path) for name, path in model_files.items()},
        "models_preserved": ["V2.2", "V3", "V3.1", "statistical temporal", "hybrid"],
        "final_test_data_read": False,
    }
    (OUT / "candidate_freeze.json").write_text(json.dumps(freeze, indent=2, allow_nan=False) + "\n")
    (OUT / "PREVALIDATION_FREEZE_REPORT.json").write_text(json.dumps({
        "freeze_version": freeze["version"],
        "production_enabled": False,
        "thresholds": thresholds,
        "development_only": development,
        "source_sha256": freeze["source_sha256"],
        "model_sha256": freeze["model_sha256"],
        "final_test_data_read": False,
    }, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"freeze": str(OUT / "candidate_freeze.json"), "thresholds": thresholds}, indent=2))


if __name__ == "__main__":
    main()
