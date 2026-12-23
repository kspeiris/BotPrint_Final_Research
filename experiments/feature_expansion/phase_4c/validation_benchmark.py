"""Measured Phase 4C computational benchmark on the immutable fresh snapshot.

This benchmark loads the already-collected raw SDK event snapshot and runs the
frozen B and C inference paths.  It does not fit, tune, relabel, or rewrite
the validation data.  Indexed runs use only the observable timestamp index;
ground-truth assignments are never consulted by the pipeline.
"""
from __future__ import annotations

import json
import os
import platform
import resource
import sys
import time
import tracemalloc
from pathlib import Path
from typing import Any
import itertools

import joblib
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
P4B = ROOT / "experiments/feature_expansion/phase_4b"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(P4B))
sys.path.insert(0, str(ROOT / "experiments/feature_expansion"))
sys.path.insert(0, str(ROOT))

from canonical_feature_transform import CONTRACTS  # noqa: E402
from phase4b3_common import batch_transform, selective_f12  # noqa: E402
from research_engine.candidate_index import discover_temporal_candidates  # noqa: E402
from research_engine.hybrid import complete_link_groups  # noqa: E402
from validation_evaluation import load_snapshot  # noqa: E402

from final_candidate_inference import FinalCandidateInference  # noqa: E402

OUT = HERE
REPORTS = HERE / "reports"
MODELS = P4B / "models/phase_4b_4"
REPETITIONS = 3
WARMUPS = 1
TOLERANCE_MS = 100.0


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, default=_json_safe) + "\n", encoding="utf-8")


def _json_safe(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, np.ndarray):
        return value.tolist()
    return value


def session_endpoints(events: dict[str, list[dict[str, Any]]], truth: pd.DataFrame) -> tuple[list[str], list[dict[str, Any]], dict[str, dict[str, Any]]]:
    ids = sorted(truth.actual_session_id.astype(str))
    endpoints: dict[str, dict[str, Any]] = {}
    records: list[dict[str, Any]] = []
    for sid in ids:
        rows = events[sid]
        endpoints[sid] = selective_f12(rows)
        records.append({"events": rows, "workload": "phase4c-fresh"})
    return ids, records, endpoints


def current_rusage() -> dict[str, float]:
    usage = resource.getrusage(resource.RUSAGE_SELF)
    return {
        "user_cpu_seconds": float(usage.ru_utime),
        "system_cpu_seconds": float(usage.ru_stime),
        "max_rss_kb": float(usage.ru_maxrss),
    }


def run_pipeline(candidate: str, mode: str) -> dict[str, Any]:
    """Run the complete observable pipeline once and return stage timings."""
    overall_start = time.perf_counter()
    stages: dict[str, float] = {}

    start = time.perf_counter()
    events, truth = load_snapshot()
    stages["raw_event_loading"] = (time.perf_counter() - start) * 1000.0

    start = time.perf_counter()
    ids, records, endpoints = session_endpoints(events, truth)
    stages["session_feature_extraction"] = (time.perf_counter() - start) * 1000.0

    start = time.perf_counter()
    index_pairs = discover_temporal_candidates(records, TOLERANCE_MS)
    stages["candidate_discovery"] = (time.perf_counter() - start) * 1000.0

    all_pairs = list(itertools.combinations(range(len(ids)), 2))
    pairs = all_pairs if mode == "exhaustive" else index_pairs
    start = time.perf_counter()
    matrix = batch_transform([endpoints[sid] for sid in ids], pairs, CONTRACTS["B" if candidate == "B_genuine_F12" else "C"])
    stages["pair_transformation"] = (time.perf_counter() - start) * 1000.0

    start = time.perf_counter()
    inference = FinalCandidateInference(candidate)
    columns = inference.columns
    complete = np.isfinite(matrix).all(axis=1)
    probabilities = np.full(len(pairs), np.nan, dtype=float)
    if complete.any():
        classes = np.asarray(inference.model.classes_)
        positive_index = int(np.flatnonzero(classes == 1)[0])
        frame = pd.DataFrame(matrix[complete], columns=columns, dtype=np.float64)
        probabilities[complete] = inference.model.predict_proba(frame)[:, positive_index]
    stages["model_inference"] = (time.perf_counter() - start) * 1000.0

    start = time.perf_counter()
    accepted: list[tuple[int, int, float]] = []
    predictions = np.zeros(len(pairs), dtype=np.int8)
    for offset, (left, right) in enumerate(pairs):
        probability = probabilities[offset]
        if np.isfinite(probability) and probability >= inference.threshold:
            predictions[offset] = 1
            accepted.append((left, right, float(probability)))
    stages["threshold_result_construction"] = (time.perf_counter() - start) * 1000.0

    start = time.perf_counter()
    # Group construction is deliberately measured even when no edges survive.
    complete_link_groups(accepted, len(ids))
    stages["group_construction"] = (time.perf_counter() - start) * 1000.0
    stages["observed_end_to_end"] = (time.perf_counter() - overall_start) * 1000.0

    return {
        "candidate": candidate,
        "mode": mode,
        "sessions": len(ids),
        "unrestricted_pairs": len(all_pairs),
        "candidate_pairs": len(pairs),
        "accepted_edges": int(predictions.sum()),
        "stages_ms": stages,
    }


def benchmark() -> dict[str, Any]:
    REPORTS.mkdir(parents=True, exist_ok=True)
    combinations = [(candidate, mode) for candidate in ("B_genuine_F12", "C_minimal_abs") for mode in ("exhaustive", "indexed")]
    repetition_rows: list[dict[str, Any]] = []
    for candidate, mode in combinations:
        for warmup in range(WARMUPS):
            run_pipeline(candidate, mode)
        for repetition in range(1, REPETITIONS + 1):
            tracemalloc.start()
            before = current_rusage()
            result = run_pipeline(candidate, mode)
            current, peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            after = current_rusage()
            row: dict[str, Any] = {
                "candidate": candidate,
                "mode": mode,
                "repetition": repetition,
                "warmup_repetitions": WARMUPS,
                "sessions": result["sessions"],
                "unrestricted_pairs": result["unrestricted_pairs"],
                "candidate_pairs": result["candidate_pairs"],
                "accepted_edges": result["accepted_edges"],
                "peak_tracemalloc_bytes": int(peak),
                "current_tracemalloc_bytes": int(current),
                "user_cpu_delta_seconds": after["user_cpu_seconds"] - before["user_cpu_seconds"],
                "system_cpu_delta_seconds": after["system_cpu_seconds"] - before["system_cpu_seconds"],
                "max_rss_kb": after["max_rss_kb"],
            }
            row.update(result["stages_ms"])
            repetition_rows.append(row)
    repetitions = pd.DataFrame(repetition_rows)
    repetitions.to_csv(OUT / "benchmark_repetitions.csv", index=False)

    stage_names = [
        "raw_event_loading", "session_feature_extraction", "candidate_discovery",
        "pair_transformation", "model_inference", "threshold_result_construction",
        "group_construction", "observed_end_to_end",
    ]
    aggregate_rows: list[dict[str, Any]] = []
    for (candidate, mode), group in repetitions.groupby(["candidate", "mode"], sort=True):
        for stage in stage_names:
            values = group[stage].astype(float)
            aggregate_rows.append({
                "candidate": candidate,
                "mode": mode,
                "stage": stage,
                "repetitions": len(values),
                "median_ms": float(values.median()),
                "mean_ms": float(values.mean()),
                "p95_ms": float(values.quantile(0.95, interpolation="linear")),
                "min_ms": float(values.min()),
                "max_ms": float(values.max()),
                "candidate_pairs": int(group.candidate_pairs.iloc[0]),
                "unrestricted_pairs": int(group.unrestricted_pairs.iloc[0]),
            })
        model_path = MODELS / f"{candidate}.joblib"
        aggregate_rows.append({
            "candidate": candidate, "mode": mode, "stage": "model_artifact",
            "repetitions": len(group), "median_ms": None, "mean_ms": None,
            "p95_ms": None, "min_ms": None, "max_ms": None,
            "candidate_pairs": int(group.candidate_pairs.iloc[0]),
            "unrestricted_pairs": int(group.unrestricted_pairs.iloc[0]),
            "model_artifact_bytes": model_path.stat().st_size,
        })
    performance = pd.DataFrame(aggregate_rows)
    performance.to_csv(OUT / "computational_performance.csv", index=False)

    environment = {
        "python": sys.version,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "workload_sessions": int(repetitions.sessions.iloc[0]),
        "workload_unrestricted_pairs": int(repetitions.unrestricted_pairs.iloc[0]),
        "repetitions": REPETITIONS,
        "warmup_repetitions": WARMUPS,
        "timestamp_tolerance_ms": TOLERANCE_MS,
        "note": "Observed end-to-end timings are measured whole-pipeline timings; stage medians are not summed to claim a speedup.",
    }
    write_json(REPORTS / "performance_environment.json", environment)
    result = {
        "status": "PASS",
        "candidates": ["B_genuine_F12", "C_minimal_abs"],
        "modes": ["exhaustive", "indexed"],
        "repetitions": REPETITIONS,
        "warmup_repetitions": WARMUPS,
        "benchmark_repetitions": "benchmark_repetitions.csv",
        "computational_performance": "computational_performance.csv",
        "performance_environment": "reports/performance_environment.json",
        "model_sizes_bytes": {candidate: (MODELS / f"{candidate}.joblib").stat().st_size for candidate in ("B_genuine_F12", "C_minimal_abs")},
        "observed_end_to_end_medians_ms": {
            f"{candidate}/{mode}": float(repetitions.loc[(repetitions["candidate"] == candidate) & (repetitions["mode"] == mode), "observed_end_to_end"].median())
            for candidate, mode in combinations
        },
    }
    write_json(REPORTS / "benchmark_execution.json", result)
    return result


if __name__ == "__main__":
    print(json.dumps(benchmark(), indent=2, default=str))
