"""Observable, symmetric pair-fingerprint extraction for Phase 3.

Pair features contain measurements from two sessions only.  Ground-truth group
IDs, run IDs, labels and identifiers are retained as audit columns, never as
predictors. Missing measurements remain missing.
"""
from __future__ import annotations

from collections import Counter
from difflib import SequenceMatcher
from typing import Any

import numpy as np
import pandas as pd


FEATURE_GROUPS = {
    "timing": {
        "click_interval_mean_ms", "click_interval_median_ms", "click_interval_sd_ms", "click_interval_cv",
        "interkey_interval_mean_ms", "interkey_interval_median_ms", "interkey_interval_sd_ms", "interkey_interval_cv",
    },
    "interaction_frequency": {"click_frequency_hz", "typing_frequency_hz", "scroll_frequency_hz", "session_duration_recovered_ms"},
    "mouse_speed": {"mouse_speed_mean_px_s", "mouse_speed_median_px_s", "mouse_speed_sd_px_s", "mouse_speed_p95_px_s"},
    "acceleration": {"acceleration_abs_mean_px_s2", "acceleration_abs_median_px_s2", "acceleration_abs_sd_px_s2", "deceleration_abs_mean_px_s2"},
    "scroll": {"scroll_delta_abs_mean_raw", "scroll_delta_abs_sd_raw", "scroll_direction_change_count", "scroll_frequency_hz", "scroll_speed_mean_px_s", "scroll_speed_median_px_s"},
    "mouse_geometry": {"mouse_distance_px", "mouse_direction_change_mean_rad", "mouse_direction_change_sd_rad", "mouse_straightness", "mouse_pause_count", "mouse_pause_ratio"},
    "navigation_sequence": {"navigation_transition_count", "unique_page_count", "page_dwell_mean_ms", "page_dwell_sd_ms", "idle_mean_ms", "idle_p95_ms", "event_type_entropy"},
}


def _finite_pair(left: Any, right: Any) -> tuple[float, float] | None:
    try:
        a, b = float(left), float(right)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(a) or not np.isfinite(b):
        return None
    return a, b


def _summary(values: list[float]) -> tuple[float | None, float | None]:
    if not values:
        return None, None
    return float(np.mean(values)), float(np.median(values))


def _sequence_similarity(left: list[str] | None, right: list[str] | None) -> float | None:
    if not left or not right:
        return None
    return float(SequenceMatcher(None, left, right, autojunk=False).ratio())


def _relative_timing_similarity(left: list[float] | None, right: list[float] | None) -> float | None:
    if not left or not right or len(left) < 2 or len(right) < 2:
        return None
    def normalise(values: list[float]) -> np.ndarray:
        values = np.asarray(values, dtype=float)
        span = values[-1] - values[0]
        return (values - values[0]) / span if span > 0 else np.zeros_like(values)
    a, b = normalise(left), normalise(right)
    n = max(len(a), len(b))
    grid = np.linspace(0.0, 1.0, n)
    ai = np.interp(grid, np.linspace(0.0, 1.0, len(a)), a)
    bi = np.interp(grid, np.linspace(0.0, 1.0, len(b)), b)
    return float(1.0 / (1.0 + np.mean(np.abs(ai - bi))))


def _one_to_one_matches(left: list[float], right: list[float], tolerance: float) -> list[tuple[float, float, float]]:
    candidates = sorted((abs(a - b), i, j) for i, a in enumerate(left) for j, b in enumerate(right) if abs(a - b) <= tolerance)
    used_left, used_right, matches = set(), set(), []
    for distance, i, j in candidates:
        if i not in used_left and j not in used_right:
            used_left.add(i); used_right.add(j); matches.append((left[i], right[j], distance))
    return matches


def _chance_adjusted(left: list[float], right: list[float], tolerance: float, window: tuple[float, float] | None) -> float | None:
    if not window:
        return np.nan
    if not left or not right:
        return 0.0
    observed = len(_one_to_one_matches(left, right, tolerance)) / min(len(left), len(right))
    width = max(window[1] - window[0], 1.0)
    expected = min(1.0, max(len(left), len(right)) * (2.0 * tolerance / width))
    return float(max(-1.0, min(1.0, (observed - expected) / max(1.0 - expected, 1e-9))))


def _offset_consistency(left: list[float], right: list[float], tolerance: float) -> tuple[float, float, float]:
    matches = _one_to_one_matches(left, right, tolerance)
    if not matches:
        return 0.0, 0.0, 0.0
    offsets = np.asarray([a - b for a, b, _ in matches], dtype=float)
    median = float(np.median(offsets)); mad = float(np.median(np.abs(offsets - median)))
    return float(np.exp(-mad / max(tolerance, 1.0))), abs(median), mad


def temporal_pair_features(left_event: dict[str, Any], right_event: dict[str, Any], tolerance_ms: float = 100.0) -> dict[str, Any]:
    """Reproduce observable temporal evidence without clock shifting."""
    left_times = np.asarray(left_event.get("click_times_ms") or [], dtype=float)
    right_times = np.asarray(right_event.get("click_times_ms") or [], dtype=float)
    eligible = bool(left_event.get("clock_eligible") and right_event.get("clock_eligible") and left_event.get("run_id") == right_event.get("run_id"))
    left_all = np.asarray(left_event.get("all_times_ms") or [], dtype=float)
    right_all = np.asarray(right_event.get("all_times_ms") or [], dtype=float)
    window = None
    if len(left_all) and len(right_all):
        start, end = max(float(left_all.min()), float(right_all.min())), min(float(left_all.max()), float(right_all.max()))
        if end > start:
            window = (start, end)
    result = {
        "temporal_clock_eligible": eligible,
        "temporal_overlap_fraction": np.nan,
        "click_sync_score": np.nan,
        "click_sync_25_chance_adjusted": np.nan,
        "click_sync_50_chance_adjusted": np.nan,
        "click_sync_100_chance_adjusted": np.nan,
        "click_sync_200_chance_adjusted": np.nan,
        "click_offset_consistency": np.nan,
        "click_median_lag_ms": np.nan,
        "click_lag_mad_ms": np.nan,
        "click_offset_abs_mean_ms": np.nan,
        "click_offset_sd_ms": np.nan,
        "relative_click_timing_similarity": np.nan,
        "relative_event_sequence_similarity": _sequence_similarity(left_event.get("event_sequence"), right_event.get("event_sequence")),
    }
    result["relative_click_timing_similarity"] = _relative_timing_similarity(left_times.tolist(), right_times.tolist())
    if not eligible or not len(left_times) or not len(right_times):
        return result
    if window:
        left_times = left_times[(left_times >= window[0]) & (left_times <= window[1])]
        right_times = right_times[(right_times >= window[0]) & (right_times <= window[1])]
    distances = np.min(np.abs(left_times[:, None] - right_times[None, :]), axis=1)
    reverse = np.min(np.abs(right_times[:, None] - left_times[None, :]), axis=1)
    matched = distances <= tolerance_ms
    reverse_matched = reverse <= tolerance_ms
    overlap = 0.5 * (float(matched.mean()) + float(reverse_matched.mean()))
    offsets = []
    for value in left_times:
        index = int(np.argmin(np.abs(right_times - value)))
        if abs(float(right_times[index] - value)) <= tolerance_ms:
            offsets.append(float(right_times[index] - value))
    result.update({
        "temporal_overlap_fraction": overlap,
        "click_sync_score": overlap,
        "click_offset_abs_mean_ms": float(abs(np.mean(offsets))) if offsets else np.nan,
        "click_offset_sd_ms": float(np.std(offsets, ddof=1)) if len(offsets) > 1 else (0.0 if offsets else np.nan),
    })
    if window:
        union = max(float(left_all.max()), float(right_all.max())) - min(float(left_all.min()), float(right_all.min()))
        result["temporal_overlap_fraction"] = float((window[1] - window[0]) / max(union, 1.0))
    for tolerance in (25.0, 50.0, 100.0, 200.0):
        result[f"click_sync_{int(tolerance)}_chance_adjusted"] = _chance_adjusted(left_times.tolist(), right_times.tolist(), tolerance, window)
    consistency, lag, mad = _offset_consistency(left_times.tolist(), right_times.tolist(), tolerance_ms)
    result.update({"click_offset_consistency": consistency, "click_median_lag_ms": lag, "click_lag_mad_ms": mad})
    return result


def pair_feature_registry(configurations: dict[str, list[str]]) -> list[dict[str, Any]]:
    rows = []
    for config, features in configurations.items():
        for feature in features:
            rows.extend([
                {"configuration": config, "feature_name": f"abs_diff__{feature}", "family": "absolute_feature_difference", "unit": "source feature unit", "symmetric": True, "missing_policy": "pair excluded if either measurement missing"},
                {"configuration": config, "feature_name": f"relative_diff__{feature}", "family": "normalised_relative_difference", "unit": "unitless", "symmetric": True, "missing_policy": "pair excluded if either measurement missing"},
                {"configuration": config, "feature_name": f"pair_mean__{feature}", "family": "symmetric_pair_context", "unit": "source feature unit", "symmetric": True, "missing_policy": "pair excluded if either measurement missing"},
            ])
    for name, family, unit in [
        ("euclidean_distance", "distance", "feature-scale dependent"),
        ("manhattan_distance", "distance", "feature-scale dependent"),
        ("cosine_similarity", "similarity", "unitless"),
        ("timing_similarity", "feature-group similarity", "unitless"),
        ("mouse_speed_similarity", "feature-group similarity", "unitless"),
        ("acceleration_similarity", "feature-group similarity", "unitless"),
        ("scroll_similarity", "feature-group similarity", "unitless"),
        ("interaction_frequency_similarity", "feature-group similarity", "unitless"),
        ("mouse_geometry_similarity", "feature-group similarity", "unitless"),
        ("event_sequence_similarity", "sequence similarity", "unitless"),
        ("temporal_overlap_fraction", "absolute temporal evidence", "fraction; only clock-eligible pairs"),
        ("click_sync_score", "chance-unadjusted temporal evidence", "fraction; tolerance 100 ms"),
        ("click_sync_25_chance_adjusted", "chance-adjusted temporal evidence", "unitless; tolerance 25 ms"),
        ("click_sync_50_chance_adjusted", "chance-adjusted temporal evidence", "unitless; tolerance 50 ms"),
        ("click_sync_100_chance_adjusted", "chance-adjusted temporal evidence", "unitless; tolerance 100 ms"),
        ("click_sync_200_chance_adjusted", "chance-adjusted temporal evidence", "unitless; tolerance 200 ms"),
        ("click_offset_consistency", "click offset consistency", "unitless; only clock-eligible pairs"),
        ("click_median_lag_ms", "click offset consistency", "ms; only clock-eligible pairs"),
        ("click_lag_mad_ms", "click offset consistency", "ms; only clock-eligible pairs"),
        ("click_offset_abs_mean_ms", "click offset consistency", "ms; only clock-eligible pairs"),
        ("click_offset_sd_ms", "click offset consistency", "ms; only clock-eligible pairs"),
        ("relative_click_timing_similarity", "relative timing evidence", "unitless"),
        ("relative_event_sequence_similarity", "relative sequence evidence", "unitless"),
        ("session_evidence_mean", "OOF session ML supporting evidence", "probability"),
        ("session_evidence_min", "OOF session ML supporting evidence", "probability"),
        ("session_evidence_absdiff", "OOF session ML supporting evidence", "probability difference"),
    ]:
        rows.append({"configuration": "all", "feature_name": name, "family": family, "unit": unit, "symmetric": True, "missing_policy": "retain missing; complete-case architecture cohort"})
    return rows


def build_pair_features(left: pd.Series, right: pd.Series, features: list[str], left_event: dict[str, Any] | None = None, right_event: dict[str, Any] | None = None, left_session_score: float | None = None, right_session_score: float | None = None) -> dict[str, Any]:
    values = []
    result: dict[str, Any] = {}
    for feature in features:
        pair = _finite_pair(left.get(feature), right.get(feature))
        if pair is None:
            result[f"abs_diff__{feature}"] = np.nan
            result[f"relative_diff__{feature}"] = np.nan
            result[f"pair_mean__{feature}"] = np.nan
            continue
        a, b = pair
        absolute = abs(a - b)
        relative = absolute / (abs(a) + abs(b)) if abs(a) + abs(b) > 0 else 0.0
        result[f"abs_diff__{feature}"] = absolute
        result[f"relative_diff__{feature}"] = relative
        result[f"pair_mean__{feature}"] = (a + b) / 2.0
        values.append((feature, a, b, absolute, relative))
    abs_values = [item[3] for item in values]
    vector_a = np.asarray([item[1] for item in values], dtype=float)
    vector_b = np.asarray([item[2] for item in values], dtype=float)
    result["euclidean_distance"] = float(np.linalg.norm(vector_a - vector_b)) if len(values) else np.nan
    result["manhattan_distance"] = float(np.abs(vector_a - vector_b).sum()) if len(values) else np.nan
    denominator = np.linalg.norm(vector_a) * np.linalg.norm(vector_b)
    result["cosine_similarity"] = float(np.dot(vector_a, vector_b) / denominator) if denominator > 0 else np.nan
    for group_name, group_features in FEATURE_GROUPS.items():
        group_values = [item[4] for item in values if item[0] in group_features]
        similarity = 1.0 / (1.0 + float(np.mean(group_values))) if group_values else np.nan
        result[f"{group_name}_similarity"] = similarity
    result["event_sequence_similarity"] = np.nan
    if left_event is not None and right_event is not None:
        result.update(temporal_pair_features(left_event, right_event))
        result["event_sequence_similarity"] = _sequence_similarity(left_event.get("event_sequence"), right_event.get("event_sequence"))
    if left_session_score is not None and right_session_score is not None and np.isfinite(left_session_score) and np.isfinite(right_session_score):
        result["session_evidence_mean"] = (left_session_score + right_session_score) / 2.0
        result["session_evidence_min"] = min(left_session_score, right_session_score)
        result["session_evidence_absdiff"] = abs(left_session_score - right_session_score)
    else:
        result["session_evidence_mean"] = np.nan
        result["session_evidence_min"] = np.nan
        result["session_evidence_absdiff"] = np.nan
    return result
