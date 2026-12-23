"""Shared, read-only utilities for the Phase 4B.3 measurements.

All code in this module is confined to the Phase 4B.3 experiment.  It loads
the approved Phase 4B.2 development cohort and raw event sources, but never
opens the locked validation cohort and never writes to source artefacts.
"""
from __future__ import annotations

import hashlib
import itertools
import json
import math
import os
import platform
import resource
import sys
import time
import tracemalloc
from pathlib import Path
from typing import Any, Callable, Iterable

import joblib
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
EXP = HERE.parent
P3 = EXP / "phase_3"
sys.path.insert(0, str(EXP))
sys.path.insert(0, str(P3))
sys.path.insert(0, str(HERE))

from feature_recovery import (  # noqa: E402
    _event_intervals,
    _ordered,
    _stats,
    canonical_event_type,
    timestamp_ms,
    value,
    recover_session,
)
from measurement_audit import load_sources, group_source_rows  # noqa: E402
from canonical_feature_transform import (  # noqa: E402
    CONTRACTS,
    F12,
    F38,
    contract_hash,
    input_names,
    transform_pair,
)

OUT = HERE
REPORTS = OUT / "reports"
FIGURES = OUT / "figures/phase_4b_3"
REPORTS.mkdir(parents=True, exist_ok=True)
FIGURES.mkdir(parents=True, exist_ok=True)
WARMUPS = 3
REPETITIONS = 5
TOLERANCE_MS = 100.0


def json_safe(value_: Any) -> Any:
    if isinstance(value_, dict):
        return {str(k): json_safe(v) for k, v in value_.items()}
    if isinstance(value_, (list, tuple, set)):
        return [json_safe(v) for v in value_]
    if isinstance(value_, np.ndarray):
        return [json_safe(v) for v in value_.tolist()]
    if isinstance(value_, (np.integer,)):
        return int(value_)
    if isinstance(value_, (np.floating, float)):
        return float(value_) if math.isfinite(float(value_)) else None
    if isinstance(value_, (np.bool_,)):
        return bool(value_)
    if value_ is pd.NA or value_ is None:
        return None
    try:
        if pd.isna(value_):
            return None
    except (TypeError, ValueError):
        pass
    return value_


def write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(json_safe(payload), indent=2, sort_keys=True) + "\n", encoding="utf-8")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_development() -> pd.DataFrame:
    frame = pd.read_csv(EXP / "phase_2a/harmonised_session_features.csv")
    frame = frame[
        frame["development_eligible"].astype(str).str.lower().eq("true")
        & frame["dataset"].isin(["zip_v3_1_completed", "zip_v4_completed"])
        & frame["role"].isin(["independent_bot", "coordinated_bot"])
    ].copy()
    if len(frame) != 299:
        raise RuntimeError(f"expected 299 approved development sessions, got {len(frame)}")
    frame["session_id"] = frame["SessionId"].astype(str)
    return frame.sort_values(["record_id", "session_id"], kind="mergesort").reset_index(drop=True)


def raw_event_index(frame: pd.DataFrame | None = None) -> tuple[dict[tuple[str, str], dict[str, Any]], list[dict[str, Any]]]:
    """Build a dataset-qualified raw session index from the supplied sources."""
    wanted = None
    if frame is not None:
        wanted = {(str(r.dataset), str(r.session_id)) for r in frame.itertuples()}
    sources, inventory = load_sources()
    index: dict[tuple[str, str], dict[str, Any]] = {}
    for source in sources:
        if source["dataset"] not in {"zip_v3_1_completed", "zip_v4_completed"}:
            continue
        for group in group_source_rows(source):
            key = (str(source["dataset"]), str(group["session_id"]))
            if wanted is None or key in wanted:
                index[key] = group
    return index, inventory


def selective_f12(rows: list[dict[str, Any]]) -> dict[str, float | None]:
    """Recover exactly F12 using the same primitives as the shared extractor.

    This is deliberately isolated so the B/C benchmark is not described as
    F12-selective when the shared all-feature extractor was actually used.
    """
    ordered = _ordered(rows)
    timestamps = [timestamp_ms(value(row, "Timestamp")) for row in ordered]
    timestamps = [item for item in timestamps if item is not None]
    duration = max(timestamps) - min(timestamps) if len(timestamps) >= 2 and max(timestamps) > min(timestamps) else None
    denominator = duration / 1000.0 if duration and duration > 0 else None
    clicks = _event_intervals(ordered, "click", "ClickIntervalMs")
    keys = _event_intervals(ordered, "keypress", "InterKeyIntervalMs")
    click_stats = _stats(clicks)
    key_stats = _stats(keys)
    click_count = sum(canonical_event_type(row) == "click" for row in ordered)
    key_count = sum(canonical_event_type(row) == "keypress" for row in ordered)
    scroll_count = sum(canonical_event_type(row) == "scroll" for row in ordered)
    return {
        "click_interval_mean_ms": click_stats["mean"],
        "click_interval_median_ms": click_stats["median"],
        "interkey_interval_mean_ms": key_stats["mean"],
        "interkey_interval_median_ms": key_stats["median"],
        "click_interval_sd_ms": click_stats["sd"],
        "click_interval_cv": click_stats["cv"],
        "interkey_interval_sd_ms": key_stats["sd"],
        "interkey_interval_cv": key_stats["cv"],
        "click_frequency_hz": click_count / denominator if denominator else None,
        "typing_frequency_hz": key_count / denominator if denominator else None,
        "scroll_frequency_hz": scroll_count / denominator if denominator else None,
        "session_duration_recovered_ms": duration,
    }


def endpoint_rows(frame: pd.DataFrame, raw: dict[tuple[str, str], dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Return canonical session feature dictionaries keyed by record_id."""
    output = {}
    for row in frame.to_dict("records"):
        output[str(row["record_id"])] = row
    return output


def matched_workloads(frame: pd.DataFrame) -> dict[str, list[str]]:
    groups = sorted(frame["matched_pair_id"].astype(str).unique())
    targets = {"w020": 20, "w050": 50, "w100": 100, "w200": 200, "w299": len(frame)}
    result: dict[str, list[str]] = {}
    for name, target in targets.items():
        chosen: list[str] = []
        for group in groups:
            members = frame.loc[frame["matched_pair_id"].astype(str).eq(group), "record_id"].astype(str).tolist()
            if len(chosen) + len(members) <= target or not chosen:
                chosen.extend(members)
            if len(chosen) >= target:
                break
        if name == "w299":
            chosen = frame["record_id"].astype(str).tolist()
        result[name] = chosen
    return result


def pair_ids(records: list[str]) -> list[tuple[str, str]]:
    return list(itertools.combinations(sorted(map(str, records)), 2))


def batch_transform(endpoints: list[dict[str, Any]], pairs: list[tuple[int, int]], contract: dict[str, Any]) -> np.ndarray:
    """Vectorized benchmark implementation of the unchanged scalar contract."""
    source = list(contract["session_source_features"])
    left = np.asarray([[float(row.get(name)) if _value_for_batch(row, name) is not None else np.nan for name in source] for row in endpoints], dtype=np.float64)
    right = left.copy()
    if pairs:
        # The caller supplies endpoint indices; use a separately built right
        # endpoint matrix so same-position pairs remain valid.
        right = np.asarray([[float(row.get(name)) if _value_for_batch(row, name) is not None else np.nan for name in source] for row in endpoints], dtype=np.float64)
        left, right = left[np.asarray([p[0] for p in pairs])], right[np.asarray([p[1] for p in pairs])]
    else:
        return np.empty((0, len(contract["pair_inputs"])), dtype=np.float64)
    finite = np.isfinite(left) & np.isfinite(right)
    absolute = np.where(finite, np.abs(left - right), np.nan)
    denominator = np.abs(left) + np.abs(right)
    relative = np.divide(absolute, denominator, out=np.zeros_like(absolute), where=finite & (denominator > 0))
    relative = np.where(finite & (denominator == 0), 0.0, relative)
    pair_mean = np.where(finite, (left + right) / 2.0, np.nan)
    values = np.where(finite, left, 0.0); other = np.where(finite, right, 0.0)
    valid_count = finite.sum(axis=1)
    euclidean = np.sqrt(np.sum((values - other) ** 2, axis=1)); manhattan = np.sum(np.abs(values - other), axis=1)
    norms = np.sqrt(np.sum(values ** 2, axis=1)) * np.sqrt(np.sum(other ** 2, axis=1))
    cosine = np.divide(np.sum(values * other, axis=1), norms, out=np.full(len(pairs), np.nan), where=norms > 0)
    euclidean = np.where(valid_count > 0, euclidean, np.nan); manhattan = np.where(valid_count > 0, manhattan, np.nan)
    columns = {}
    for index, feature in enumerate(source):
        columns[f"abs_diff__{feature}"] = absolute[:, index]
        columns[f"relative_diff__{feature}"] = relative[:, index]
        columns[f"pair_mean__{feature}"] = pair_mean[:, index]
    columns.update({"euclidean_distance": euclidean, "manhattan_distance": manhattan, "cosine_similarity": cosine})
    for name, members in contract["aggregate_source_members"].items():
        indexes = [source.index(member) for member in members if member in source]
        member_values = relative[:, indexes] if indexes else np.empty((len(pairs), 0))
        valid = np.isfinite(member_values); counts = valid.sum(axis=1)
        means = np.divide(np.nansum(member_values, axis=1), counts, out=np.full(len(pairs), np.nan), where=counts > 0)
        columns[name] = np.where(counts > 0, 1.0 / (1.0 + means), np.nan)
    return np.column_stack([columns.get(name, np.full(len(pairs), np.nan)) for name in contract["pair_inputs"]]).astype(np.float64)


def _value_for_batch(row: dict[str, Any], name: str) -> float | None:
    try:
        value_ = float(row.get(name))
    except (TypeError, ValueError):
        return None
    return value_ if np.isfinite(value_) else None


def matrix_for(records: list[str], session_features: dict[str, dict[str, Any]], contract_key: str) -> np.ndarray:
    contract = CONTRACTS[contract_key]
    pairs = pair_ids(records)
    endpoints = [session_features[record] for record in records]
    positions = {record: index for index, record in enumerate(records)}
    indexes = [(positions[left], positions[right]) for left, right in pairs]
    return batch_transform(endpoints, indexes, contract)


def model_for(candidate: str, fold: int = 0) -> tuple[dict[str, Any], Path]:
    if candidate == "A_F38_restored":
        path = P3 / "models/selected_pair_candidate.joblib"
    else:
        name = "B_genuine_F12" if candidate.startswith("B") else "C_minimal_abs"
        path = OUT / f"models/phase_4b_2/{name}/outer_fold_{fold}.joblib"
    return joblib.load(path), path


def model_contract_key(candidate: str) -> str:
    return "A" if candidate.startswith("A") else ("B" if candidate.startswith("B") else "C")


def candidate_threshold(candidate: str, artifact: dict[str, Any]) -> float:
    if "threshold" in artifact:
        return float(artifact["threshold"])
    # Phase 3 freeze is a development-only benchmark operating point.
    return float(json.loads((P3 / "candidate_freeze.json").read_text())["threshold"])


def summarize_times(values: list[float]) -> dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    return {
        "repetitions": int(len(arr)), "median_ms": float(np.median(arr)),
        "mean_ms": float(np.mean(arr)), "std_ms": float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0,
        "min_ms": float(np.min(arr)), "max_ms": float(np.max(arr)),
        "p95_ms": float(np.percentile(arr, 95)),
    }


def measure(fn: Callable[[], Any], warmups: int = WARMUPS, repetitions: int = REPETITIONS) -> tuple[dict[str, float], list[float], int, int | None]:
    for _ in range(warmups):
        fn()
    values: list[float] = []
    peaks: list[int] = []
    before_rss = getattr(resource.getrusage(resource.RUSAGE_SELF), "ru_maxrss", None)
    for _ in range(repetitions):
        tracemalloc.start()
        started = time.perf_counter_ns()
        fn()
        elapsed = (time.perf_counter_ns() - started) / 1_000_000.0
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        values.append(elapsed); peaks.append(int(peak))
    after_rss = getattr(resource.getrusage(resource.RUSAGE_SELF), "ru_maxrss", None)
    summary = summarize_times(values)
    summary["peak_traced_bytes"] = int(max(peaks) if peaks else 0)
    summary["rss_delta"] = int(after_rss - before_rss) if before_rss is not None and after_rss is not None else None
    return summary, values, int(max(peaks) if peaks else 0), summary["rss_delta"]


def environment() -> dict[str, Any]:
    import sklearn
    return {
        "python": sys.version,
        "python_executable": sys.executable,
        "platform": platform.platform(), "machine": platform.machine(),
        "processor": platform.processor(), "cpu_count": os.cpu_count(),
        "numpy": np.__version__, "pandas": pd.__version__, "scikit_learn": sklearn.__version__,
        "joblib": joblib.__version__, "resource_ru_maxrss_available": True,
        "thread_environment": {key: os.environ.get(key) for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")},
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }


def pair_record_id(left: str, right: str) -> str:
    return "__".join(sorted((str(left), str(right))))


def event_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    ordered = _ordered(rows)
    timestamps = [timestamp_ms(value(row, "Timestamp")) for row in ordered]
    valid = [x for x in timestamps if x is not None]
    types = [canonical_event_type(row) for row in ordered]
    run_id = next((str(row.get("RunID") or row.get("RunId")) for row in ordered if row.get("RunID") or row.get("RunId")), "")
    lifecycle = types.count("session_start") == 1 and types.count("session_end") == 1
    monotonic = len(valid) == len(timestamps) and all(b >= a for a, b in zip(valid, valid[1:]))
    return {
        "run_id": run_id, "all_times_ms": valid,
        "click_times_ms": [x for x, row in zip(timestamps, ordered) if x is not None and canonical_event_type(row) == "click"],
        "clock_eligible": bool(valid and len(set(valid)) >= 2 and monotonic and lifecycle),
        "event_count": len(rows),
        "clock_audit": {"valid_timestamps": len(valid), "monotonic": monotonic, "lifecycle": lifecycle},
    }
