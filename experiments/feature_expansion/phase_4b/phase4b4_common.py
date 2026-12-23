"""Common Phase 4B.4 development-only utilities."""
from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import sys
from itertools import combinations
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
P2A = HERE.parent / "phase_2a"
P3 = HERE.parent / "phase_3"
OUT = HERE / "phase_4b_4"
REPORTS = HERE / "reports"
MODELS = HERE / "models/phase_4b_4"
FIGURES = HERE / "figures/phase_4b_4"
OUT.mkdir(parents=True, exist_ok=True); MODELS.mkdir(parents=True, exist_ok=True); FIGURES.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(P3))

from canonical_feature_transform import CONTRACTS, F12, F38, contract_hash, transform_pair  # noqa: E402
from feature_recovery import recover_session  # noqa: E402
from phase4b3_common import batch_transform, selective_f12, event_summary, raw_event_index, measure, json_safe  # noqa: E402

SEED = 20261222
C_VALUES = [0.01, 0.1, 1.0, 10.0]
CLASS_WEIGHTS = [None, "balanced"]
THRESHOLDS = [round(value, 2) for value in np.arange(0.05, 0.951, 0.05)]
INDEX_TOLERANCE_MS = 100.0
STATISTICAL_THRESHOLD = 0.85
FROZEN_STATUS = "frozen_for_fresh_independent_validation_not_for_deployment"


def write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(json_safe(payload), indent=2, sort_keys=True) + "\n", encoding="utf-8")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_development() -> pd.DataFrame:
    frame = pd.read_csv(P2A / "harmonised_session_features.csv")
    frame = frame[
        frame["development_eligible"].astype(str).str.lower().eq("true")
        & frame["dataset"].isin(["zip_v3_1_completed", "zip_v4_completed"])
        & frame["role"].isin(["independent_bot", "coordinated_bot"])
    ].copy()
    if len(frame) != 299:
        raise RuntimeError(f"Expected 299 approved sessions, found {len(frame)}")
    frame["session_id"] = frame["SessionId"].astype(str)
    return frame.sort_values(["record_id", "session_id"], kind="mergesort").reset_index(drop=True)


def pair_records(frame: pd.DataFrame) -> tuple[list[dict[str, Any]], list[tuple[int, int]], pd.DataFrame]:
    records = frame.to_dict("records")
    pairs: list[tuple[int, int]] = []
    rows: list[dict[str, Any]] = []
    for left_index, right_index in combinations(range(len(records)), 2):
        left, right = records[left_index], records[right_index]
        left_coord = str(left.get("coordination_group_id") or "")
        right_coord = str(right.get("coordination_group_id") or "")
        positive = left.get("role") == "coordinated_bot" and right.get("role") == "coordinated_bot" and bool(left_coord) and left_coord == right_coord
        pairs.append((left_index, right_index))
        rows.append({
            "pair_id": f"{left['record_id']}__{right['record_id']}",
            "left_record_id": str(left["record_id"]), "right_record_id": str(right["record_id"]),
            "left_session_id": str(left["session_id"]), "right_session_id": str(right["session_id"]),
            "left_run_id": str(left["run_id"]), "right_run_id": str(right["run_id"]),
            "left_batch_id": str(left["batch_id"]), "right_batch_id": str(right["batch_id"]),
            "target": int(positive), "pair_type": "same_coordination_group" if positive else "negative",
        })
    return records, pairs, pd.DataFrame(rows)


def contract_matrix(records: list[dict[str, Any]], pairs: list[tuple[int, int]], key: str) -> tuple[np.ndarray, list[str]]:
    contract = CONTRACTS[key]
    matrix = batch_transform(records, pairs, contract)
    prefix = "B" if key == "B" else "C"
    return matrix, [f"{prefix}__{name}" for name in contract["pair_inputs"]]


def fit_function(key: str):
    if key == "B":
        from genuine_f12_training import fit_pipeline
    else:
        from minimal_pair_training import fit_pipeline
    return fit_pipeline


def model_path(candidate: str) -> Path:
    return MODELS / f"{candidate}.joblib"


def indexed_session_pairs(summaries: dict[str, dict[str, Any]], tolerance_ms: float = INDEX_TOLERANCE_MS) -> set[tuple[str, str]]:
    buckets: dict[tuple[str, int], set[str]] = {}
    times: dict[str, list[float]] = {}
    for session_id, summary in summaries.items():
        if not summary.get("clock_eligible"):
            continue
        run = str(summary.get("run_id")); times[session_id] = list(summary.get("click_times_ms") or [])
        for timestamp in times[session_id]:
            bucket = int(float(timestamp) // tolerance_ms)
            for adjacent in (bucket - 1, bucket, bucket + 1):
                buckets.setdefault((run, adjacent), set()).add(session_id)
    candidates: set[tuple[str, str]] = set()
    for members in buckets.values():
        for left, right in combinations(sorted(members), 2):
            if summaries[left].get("run_id") != summaries[right].get("run_id"):
                continue
            if any(abs(a - b) <= tolerance_ms for a in times[left] for b in times[right]):
                candidates.add(tuple(sorted((left, right))))
    return candidates


def exhaustive_session_pairs(ids: list[str]) -> set[tuple[str, str]]:
    return set(combinations(sorted(map(str, ids)), 2))


def positive_probability(model: Any, matrix: Any) -> np.ndarray:
    classes = np.asarray(model.classes_)
    if 1 not in classes:
        raise ValueError("final model does not expose positive class 1")
    index = int(np.flatnonzero(classes == 1)[0])
    return np.asarray(model.predict_proba(matrix)[:, index], dtype=float)


def environment() -> dict[str, Any]:
    import sklearn
    return {"python": sys.version, "python_executable": sys.executable, "platform": platform.platform(), "machine": platform.machine(), "processor": platform.processor(), "cpu_count": os.cpu_count(), "numpy": np.__version__, "pandas": pd.__version__, "scikit_learn": sklearn.__version__, "joblib": joblib.__version__}


ORIGINAL_INTEGRITY_PATHS = [
    "experiments/feature_expansion/phase_2a/harmonised_session_features.csv",
    "experiments/feature_expansion/phase_2b/experimental_configurations.json",
    "experiments/feature_expansion/phase_3/candidate_freeze.json",
    "experiments/feature_expansion/phase_3/models/selected_pair_candidate.joblib",
    "experiments/feature_expansion/phase_3/pair_dataset_audit.csv",
    "experiments/feature_expansion/phase_4b/PHASE_4B_1_REPORT.md",
    "experiments/feature_expansion/phase_4b/canonical_feature_transform.py",
    "experiments/feature_expansion/phase_4b/feature_contracts.json",
    "experiments/feature_expansion/phase_4b/feature_dependency_registry.csv",
    "experiments/feature_expansion/phase_4b/golden_reference_fixtures.json",
    "experiments/feature_expansion/phase_4b/reports/candidate_a_parity.json",
]


def integrity_snapshot() -> dict[str, str]:
    return {path: sha256(ROOT / path) for path in ORIGINAL_INTEGRITY_PATHS}
