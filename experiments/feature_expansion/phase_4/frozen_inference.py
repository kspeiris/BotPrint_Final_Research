"""Frozen Phase 4 inference helpers.

This module has no fitting code.  It loads the Phase 3 F12 artefact, recovers
observable session features from the fresh event file, and applies the frozen
0.90 operating point.  Ground-truth columns are deliberately not accepted by
the feature builders.
"""
from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path
from typing import Any, Iterable

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
PHASE3 = ROOT / "experiments/feature_expansion/phase_3"
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "experiments/feature_expansion"))
sys.path.insert(0, str(PHASE3))
sys.path.insert(0, str(ROOT))

from feature_recovery import recover_session  # noqa: E402
from pair_feature_extraction import build_pair_features  # noqa: E402
from research_engine.v31 import clock_audit, parse_timestamp  # noqa: E402


FROZEN_MODEL = PHASE3 / "models/selected_pair_candidate.joblib"
FROZEN_FREEZE = PHASE3 / "candidate_freeze.json"
STAT_FREEZE = ROOT / "validation/hybrid_refinement/candidate_freeze.json"
GROUND_TRUTH_COLUMNS = {
    "planned_session_key", "profile", "condition", "group_id", "group_size",
    "timing_jitter_level", "timing_jitter_ms", "hard_negative_condition",
    "seed",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def frozen_contract() -> dict[str, Any]:
    freeze = json.loads(FROZEN_FREEZE.read_text())
    artifact = joblib.load(FROZEN_MODEL)
    model = artifact["model"]
    return {
        "model_path": str(FROZEN_MODEL.relative_to(ROOT)),
        "model_sha256": sha256(FROZEN_MODEL),
        "frozen_sha256": freeze.get("model_sha256"),
        "threshold": float(freeze["threshold"]),
        "feature_columns": list(artifact["feature_columns"]),
        "feature_count": len(artifact["feature_columns"]),
        "architecture": artifact.get("architecture"),
        "algorithm": artifact.get("algorithm"),
        "pipeline_steps": list(getattr(model, "named_steps", {}).keys()),
        "normalisation": {
            "kind": "StandardScaler",
            "mean": getattr(model.named_steps["scaler"], "mean_", []).tolist(),
            "scale": getattr(model.named_steps["scaler"], "scale_", []).tolist(),
        },
        "logistic": {
            "coef": model.named_steps["model"].coef_.tolist(),
            "intercept": model.named_steps["model"].intercept_.tolist(),
            "C": float(model.named_steps["model"].C),
        },
        "missing_policy": "complete-case pair; any missing F12 source measurement yields unavailable prediction",
        "statistical_freeze": {
            "threshold": float(json.loads(STAT_FREEZE.read_text())["frozen_candidates"]["statistical_temporal"]["threshold"]),
            "index_tolerance_ms": float(json.loads(STAT_FREEZE.read_text())["frozen_candidates"]["statistical_temporal"]["index_tolerance_ms"]),
            "clock_required": bool(json.loads(STAT_FREEZE.read_text())["frozen_candidates"]["statistical_temporal"]["clock_required"]),
            "grouping": "complete_link",
        },
    }


def load_event_rows(path: Path = OUT / "fresh_validation_events.csv") -> dict[str, list[dict[str, Any]]]:
    frame = pd.read_csv(path, keep_default_na=False, na_values=[""])
    if GROUND_TRUTH_COLUMNS.intersection(frame.columns):
        raise ValueError("ground-truth metadata was supplied as inference input")
    result: dict[str, list[dict[str, Any]]] = {}
    for session_id, group in frame.groupby("actual_session_id", sort=False):
        rows = []
        for row in group.to_dict("records"):
            cleaned = {key: (None if pd.isna(value) else value) for key, value in row.items()}
            cleaned["EventSequence"] = int(float(cleaned["EventSequence"]))
            rows.append(cleaned)
        result[str(session_id)] = sorted(rows, key=lambda item: item["EventSequence"])
    return result


def recover_features(events_by_session: dict[str, list[dict[str, Any]]]) -> pd.DataFrame:
    rows = []
    for session_id, events in events_by_session.items():
        recovered = recover_session(events, dataset="phase4_fresh", collector="V4", source="fresh_playwright_sdk")
        recovered.pop("UserType", None)
        recovered.pop("BotType", None)
        recovered.pop("Condition", None)
        recovered.pop("CoordinationGroupId", None)
        recovered.pop("MatchedPairId", None)
        recovered["session_id"] = session_id
        recovered["source_event_count"] = len(events)
        rows.append(recovered)
    frame = pd.DataFrame(rows)
    if not frame.empty:
        frame = frame[["session_id", *[column for column in frame.columns if column != "session_id"]]]
    return frame


def build_event_records(events_by_session: dict[str, list[dict[str, Any]]], ground_truth: pd.DataFrame) -> list[dict[str, Any]]:
    run_by_session = ground_truth.set_index("actual_session_id")["collection_run_id"].to_dict()
    records = []
    for session_id in sorted(events_by_session):
        records.append({
            "record_id": session_id,
            "events": events_by_session[session_id],
            "workload": str(run_by_session.get(session_id, "")),
        })
    return records


def pair_feature_row(left: pd.Series, right: pd.Series, feature_columns: list[str]) -> tuple[np.ndarray | None, dict[str, Any]]:
    values = build_pair_features(left, right, [
        "click_interval_mean_ms", "click_interval_median_ms", "interkey_interval_mean_ms",
        "interkey_interval_median_ms", "click_interval_sd_ms", "click_interval_cv",
        "interkey_interval_sd_ms", "interkey_interval_cv", "click_frequency_hz",
        "typing_frequency_hz", "scroll_frequency_hz", "session_duration_recovered_ms",
    ])
    vector = np.asarray([values.get(column, np.nan) for column in feature_columns], dtype=float)
    return (vector if np.all(np.isfinite(vector)) else None), values


def score_f12(left: pd.Series, right: pd.Series, artifact: dict[str, Any] | None = None) -> dict[str, Any]:
    artifact = artifact or joblib.load(FROZEN_MODEL)
    vector, values = pair_feature_row(left, right, list(artifact["feature_columns"]))
    if vector is None:
        return {"available": False, "score": None, "prediction": None, "reason": "missing_f12_measurement"}
    score = float(artifact["model"].predict_proba(vector.reshape(1, -1))[0, 1])
    threshold = float(json.loads(FROZEN_FREEZE.read_text())["threshold"])
    return {"available": True, "score": score, "prediction": int(score >= threshold), "threshold": threshold, "reason": ""}


def timestamp_ms(value: Any) -> float | None:
    parsed = parse_timestamp(value)
    return float(parsed) if parsed is not None else None


def indexed_pairs(records: list[dict[str, Any]], tolerance_ms: float = 100.0) -> list[tuple[int, int]]:
    """Frozen same-run timestamp bucket index; labels are never consulted."""
    buckets: dict[tuple[str, int], set[int]] = {}
    times: dict[int, list[float]] = {}
    for index, record in enumerate(records):
        audit = clock_audit(record["events"])
        if not audit["clock_verified"]:
            continue
        values = sorted(value for event in record["events"]
                        if str(event.get("EventType", "")).lower() == "click"
                        if (value := timestamp_ms(event.get("Timestamp"))) is not None)
        times[index] = values
        for value in values:
            bucket = int(value // tolerance_ms)
            for neighbour in (bucket - 1, bucket, bucket + 1):
                buckets.setdefault((str(record.get("workload", "")), neighbour), set()).add(index)
    candidates: set[tuple[int, int]] = set()
    for (run_id, _bucket), indexes in buckets.items():
        ordered = sorted(indexes)
        for left, right in combinations(ordered, 2):
            if any(abs(a - b) <= tolerance_ms for a in times[left] for b in times[right]):
                candidates.add((left, right))
    return sorted(candidates)


def perturb_events(events_by_session: dict[str, list[dict[str, Any]]], mode: str, seed: int = 426000) -> dict[str, list[dict[str, Any]]]:
    rng = np.random.default_rng(seed)
    result = {}
    for session_id, rows in events_by_session.items():
        copied = [dict(row) for row in rows]
        candidates = [index for index, row in enumerate(copied) if str(row.get("EventType", "")).lower() not in {"session_start", "session_end"}]
        if mode == "missing_events":
            remove = set(rng.choice(candidates, size=max(1, round(len(candidates) * 0.10)), replace=False).tolist())
            copied = [row for index, row in enumerate(copied) if index not in remove]
        elif mode == "timestamp_jitter_50ms":
            for index in candidates:
                parsed = timestamp_ms(copied[index].get("Timestamp"))
                if parsed is not None:
                    delta = int(rng.integers(-50, 51))
                    copied[index]["Timestamp"] = datetime.fromtimestamp((parsed + delta) / 1000.0, tz=timezone.utc).isoformat().replace("+00:00", "Z")
        elif mode == "timestamp_missing_10pct":
            remove = set(rng.choice(candidates, size=max(1, round(len(candidates) * 0.10)), replace=False).tolist())
            for index in remove:
                copied[index]["Timestamp"] = None
        else:
            raise ValueError(f"unknown perturbation: {mode}")
        result[session_id] = copied
    return result
