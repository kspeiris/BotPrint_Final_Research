"""Repeatable model size and latency benchmarks for Phase 2B candidates."""
from __future__ import annotations

import os
import tempfile
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from model_training import build_pipeline, SEED


def percentile(values: list[float], p: float) -> float:
    return float(np.percentile(values, p)) if values else 0.0


def benchmark_model(model, x: np.ndarray, model_name: str, configuration: str, track: str, repetitions: int = 9) -> list[dict[str, Any]]:
    rows = []
    warm = x[:1]
    for _ in range(2):
        model.predict(warm)
    for size in (1, 5, 20, 50, 100):
        batch = x[:size] if len(x) >= size else np.vstack([x for _ in range((size + len(x) - 1) // len(x))])[:size]
        measurements = []
        for _ in range(repetitions):
            started = time.perf_counter()
            model.predict(batch)
            measurements.append((time.perf_counter() - started) * 1000.0)
        rows.append({
            "track": track,
            "configuration": configuration,
            "algorithm": model_name,
            "batch_size": size,
            "warm": True,
            "repetitions": repetitions,
            "latency_median_ms": float(np.median(measurements)),
            "latency_p95_ms": percentile(measurements, 95),
            "latency_sd_ms": float(np.std(measurements, ddof=1)) if len(measurements) > 1 else 0.0,
            "threads": os.environ.get("OMP_NUM_THREADS", "default"),
            "methodology": "warm model; real canonical feature rows; repeated rows only for requested batch-size timing; not research observations",
        })
    return rows


def model_size(model) -> int:
    with tempfile.NamedTemporaryFile(suffix=".joblib") as handle:
        joblib.dump(model, handle.name)
        return Path(handle.name).stat().st_size


def benchmark_serialized_model(model, x: np.ndarray, model_name: str, configuration: str, track: str) -> list[dict[str, Any]]:
    rows = []
    with tempfile.NamedTemporaryFile(suffix=".joblib") as handle:
        started = time.perf_counter()
        joblib.dump(model, handle.name)
        save_ms = (time.perf_counter() - started) * 1000.0
        started = time.perf_counter()
        loaded = joblib.load(handle.name)
        load_ms = (time.perf_counter() - started) * 1000.0
        rows.extend(benchmark_model(loaded, x, model_name, configuration, track))
        for row in rows:
            row.update({"model_size_bytes": Path(handle.name).stat().st_size, "model_save_ms": save_ms, "model_load_ms": load_ms})
    return rows
