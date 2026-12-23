"""Measured lightweight performance benchmark for the frozen Phase 4 pipeline."""
from __future__ import annotations

import json
import os
import platform
import sys
import time
import tracemalloc
from itertools import combinations
from pathlib import Path
from statistics import median

import joblib
import numpy as np
import pandas as pd
import sklearn

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "experiments/feature_expansion"))

from frozen_inference import FROZEN_MODEL, build_event_records, indexed_pairs, load_event_rows, pair_feature_row, recover_features  # noqa: E402
from grouping_evaluation import connected_components  # noqa: E402


def measured(function):
    tracemalloc.start()
    started = time.perf_counter()
    value = function()
    elapsed = (time.perf_counter() - started) * 1000.0
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return value, elapsed, peak / (1024 * 1024)


def benchmark() -> pd.DataFrame:
    events = load_event_rows()
    ground_truth = pd.read_csv(HERE / "validation_ground_truth.csv")
    ground_truth["actual_session_id"] = ground_truth["actual_session_id"].astype(str)
    ids = sorted(events)
    rows = []
    model_size = FROZEN_MODEL.stat().st_size
    for size in (20, 50, 100, 240):
        selected = ids[:size]
        selected_events = {key: events[key] for key in selected}
        selected_gt = ground_truth[ground_truth.actual_session_id.isin(selected)].copy()
        repetitions = 3
        measurements = []
        for repetition in range(repetitions):
            stage = {}
            features, stage["raw_event_feature_extraction_ms"], stage["raw_event_feature_extraction_peak_mb"] = measured(lambda: recover_features(selected_events))
            records = build_event_records(selected_events, selected_gt)
            _, stage["candidate_discovery_ms"], stage["candidate_discovery_peak_mb"] = measured(lambda: indexed_pairs(records, 100.0))
            model, stage["model_loading_ms"], stage["model_loading_peak_mb"] = measured(lambda: joblib.load(FROZEN_MODEL))
            pair_count = 0
            predictions = []
            feature_index = features.set_index("session_id")
            def infer_pairs():
                nonlocal pair_count
                for left_id, right_id in combinations(selected, 2):
                    vector, _ = pair_feature_row(feature_index.loc[left_id], feature_index.loc[right_id], list(model["feature_columns"]))
                    if vector is not None:
                        predictions.append(int(float(model["model"].predict_proba(vector.reshape(1, -1))[0, 1]) >= .90))
                    else:
                        predictions.append(0)
                    pair_count += 1
                return predictions
            _, stage["pair_feature_extraction_and_inference_ms"], stage["pair_feature_extraction_and_inference_peak_mb"] = measured(infer_pairs)
            graph_frame = pd.DataFrame({"left_session_id": [a for a, _ in combinations(selected, 2)], "right_session_id": [b for _, b in combinations(selected, 2)], "y_pred": predictions})
            _, stage["group_construction_ms"], stage["group_construction_peak_mb"] = measured(lambda: connected_components(graph_frame, selected))
            def end_to_end():
                end_features = recover_features(selected_events)
                end_index = end_features.set_index("session_id")
                end_records = build_event_records(selected_events, selected_gt)
                indexed_pairs(end_records, 100.0)
                end_model = joblib.load(FROZEN_MODEL)
                end_predictions = []
                for left_id, right_id in combinations(selected, 2):
                    vector, _ = pair_feature_row(end_index.loc[left_id], end_index.loc[right_id], list(end_model["feature_columns"]))
                    score = float(end_model["model"].predict_proba(vector.reshape(1, -1))[0, 1]) if vector is not None else 0.0
                    end_predictions.append(int(score >= .90))
                end_graph = pd.DataFrame({"left_session_id": [a for a, _ in combinations(selected, 2)], "right_session_id": [b for _, b in combinations(selected, 2)], "y_pred": end_predictions})
                return connected_components(end_graph, selected)
            _, stage["end_to_end_ms"], stage["end_to_end_peak_mb"] = measured(end_to_end)
            stage["pairs"] = pair_count; stage["sessions"] = size; stage["repetition"] = repetition
            measurements.append(stage)
        for metric in ("raw_event_feature_extraction_ms", "candidate_discovery_ms", "model_loading_ms", "pair_feature_extraction_and_inference_ms", "group_construction_ms", "end_to_end_ms"):
            values = [item[metric] for item in measurements]
            peak_name = metric.replace("_ms", "_peak_mb")
            rows.append({"sessions": size, "stage": metric, "median_ms": median(values), "mad_ms": median([abs(value - median(values)) for value in values]), "traced_peak_mb_median": median([item[peak_name] for item in measurements]), "repetitions": repetitions, "pairs": size * (size - 1) // 2, "serialized_model_bytes": model_size})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    result = benchmark()
    result.to_csv(HERE / "computational_performance.csv", index=False)
    metadata = {"hardware": platform.platform(), "machine": platform.machine(), "processor": platform.processor(), "python": platform.python_version(), "numpy": np.__version__, "scikit_learn": sklearn.__version__, "thread_settings": {key: os.getenv(key) for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")}, "tracemalloc_note": "peak traced Python allocation, not total process RSS"}
    (HERE / "reports" / "performance_environment.json").write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")
    print(result.to_string(index=False))
