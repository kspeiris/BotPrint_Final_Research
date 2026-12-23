"""Compare exhaustive and timestamp-indexed candidate discovery."""
from __future__ import annotations

import time
from itertools import combinations
from typing import Any


def exhaustive_pairs(session_ids: list[str]) -> set[tuple[str, str]]:
    return {(a, b) for a, b in combinations(sorted(session_ids), 2)}


def indexed_pairs(event_summaries: dict[str, dict[str, Any]], tolerance_ms: float = 100.0) -> set[tuple[str, str]]:
    buckets: dict[tuple[str, int], set[str]] = {}
    times: dict[str, list[float]] = {}
    for session_id, summary in event_summaries.items():
        if not summary.get("clock_eligible"):
            continue
        run_id = str(summary.get("run_id"))
        times[session_id] = [float(value) for value in summary.get("click_times_ms") or []]
        for timestamp in summary.get("click_times_ms") or []:
            bucket = int(float(timestamp) // tolerance_ms)
            for neighbour in (bucket - 1, bucket, bucket + 1):
                buckets.setdefault((run_id, neighbour), set()).add(session_id)
    candidates: set[tuple[str, str]] = set()
    for sessions in buckets.values():
        for left, right in combinations(sorted(sessions), 2):
            if str(event_summaries[left].get("run_id")) != str(event_summaries[right].get("run_id")):
                continue
            if any(abs(a - b) <= tolerance_ms for a in times.get(left, []) for b in times.get(right, [])):
                candidates.add((left, right))
    return candidates


def benchmark(event_summaries: dict[str, dict[str, Any]], truth_positive_pairs: set[tuple[str, str]], tolerance_ms: float = 100.0, repetitions: int = 3) -> dict[str, Any]:
    sessions = sorted(event_summaries)
    exhaustive = set(); indexed = set(); exhaustive_times = []; indexed_times = []
    for _ in range(repetitions):
        start = time.perf_counter(); exhaustive = exhaustive_pairs(sessions); exhaustive_times.append((time.perf_counter() - start) * 1000)
        start = time.perf_counter(); indexed = indexed_pairs(event_summaries, tolerance_ms); indexed_times.append((time.perf_counter() - start) * 1000)
    discovered_truth = truth_positive_pairs & indexed
    return {
        "sessions": len(sessions), "total_possible_pairs": len(exhaustive), "indexed_candidate_pairs": len(indexed),
        "candidate_reduction_fraction": 1.0 - len(indexed) / len(exhaustive) if exhaustive else None,
        "positive_pairs": len(truth_positive_pairs), "candidate_discovery_recall": len(discovered_truth) / len(truth_positive_pairs) if truth_positive_pairs else None,
        "exhaustive_median_ms": float(sorted(exhaustive_times)[len(exhaustive_times) // 2]), "indexed_median_ms": float(sorted(indexed_times)[len(indexed_times) // 2]),
        "tolerance_ms": tolerance_ms, "clock_shifted": False,
    }
