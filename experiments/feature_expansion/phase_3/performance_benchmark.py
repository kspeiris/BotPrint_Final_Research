"""Actual, small performance measurements for Phase 3 artefacts."""
from __future__ import annotations

import time
import tracemalloc
from typing import Any, Callable


def measure(name: str, function: Callable[[], Any], repetitions: int = 3) -> dict[str, Any]:
    times = []; peak = 0
    for _ in range(repetitions):
        tracemalloc.start(); start = time.perf_counter(); function(); elapsed = (time.perf_counter() - start) * 1000
        _, current_peak = tracemalloc.get_traced_memory(); tracemalloc.stop()
        times.append(elapsed); peak = max(peak, current_peak)
    times.sort()
    return {"component": name, "repetitions": repetitions, "median_ms": float(times[len(times) // 2]), "p95_ms": float(times[-1]), "peak_traced_bytes": int(peak)}
