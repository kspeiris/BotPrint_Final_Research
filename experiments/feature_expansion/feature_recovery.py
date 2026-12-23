"""Read-only behavioural feature recovery primitives for Phase 1.

The module deliberately operates on supplied event rows and never writes to
the research datasets.  ``measurement_audit.py`` is the only orchestration
entry point and writes derived artefacts under ``experiments/feature_expansion``.

All recovered motion values use an explicit unit: pixels/second for speed and
pixels/second² for acceleration.  Stored historical values are retained for
comparison, but are never silently treated as equivalent when their collector
formula or unit is not documented.
"""
from __future__ import annotations

import math
from collections import Counter, defaultdict
from datetime import datetime, timezone
from statistics import mean, median, pstdev
from typing import Any, Iterable

import numpy as np


MOUSE_GAP_LIMIT_MS = 5_000.0
PAUSE_THRESHOLD_MS = 500.0


FEATURE_DEFINITIONS = [
    ("mouse_speed_mean_px_s", "mouse", "mean Euclidean movement speed from X/Y and timestamp", "px/s", "two valid same-page mouse positions", "retain missing"),
    ("mouse_speed_median_px_s", "mouse", "median Euclidean movement speed from X/Y and timestamp", "px/s", "two valid same-page mouse positions", "retain missing"),
    ("mouse_speed_sd_px_s", "mouse", "population standard deviation of recovered mouse speed", "px/s", "two valid same-page mouse positions", "retain missing"),
    ("mouse_speed_p95_px_s", "mouse", "95th percentile of recovered mouse speed", "px/s", "two valid same-page mouse positions", "retain missing"),
    ("mouse_distance_px", "mouse", "sum of valid same-page Euclidean movement distances", "px", "one valid movement segment", "retain missing"),
    ("mouse_direction_change_mean_rad", "mouse", "mean absolute wrapped change in movement direction", "radians", "three valid movement segments", "retain missing"),
    ("mouse_direction_change_sd_rad", "mouse", "standard deviation of movement direction changes", "radians", "three valid movement segments", "retain missing"),
    ("mouse_straightness", "mouse", "direct displacement divided by movement path length", "ratio", "one valid movement segment", "unavailable when path is zero"),
    ("mouse_pause_count", "mouse", "number of same-page mouse gaps at or above 500 ms", "count", "two valid mouse positions", "retain missing"),
    ("mouse_pause_ratio", "mouse", "pause gaps divided by valid same-page mouse gaps", "ratio", "two valid mouse positions", "retain missing"),
    ("acceleration_abs_mean_px_s2", "mouse", "mean absolute change in recovered speed divided by time", "px/s²", "three valid movement segments", "retain missing"),
    ("acceleration_abs_median_px_s2", "mouse", "median absolute change in recovered speed divided by time", "px/s²", "three valid movement segments", "retain missing"),
    ("acceleration_abs_sd_px_s2", "mouse", "standard deviation of absolute recovered acceleration", "px/s²", "three valid movement segments", "retain missing"),
    ("deceleration_abs_mean_px_s2", "mouse", "mean absolute negative change in recovered speed", "px/s²", "three valid movement segments", "retain missing"),
    ("scroll_delta_abs_mean_raw", "scroll", "mean absolute recorded ScrollDelta; raw collector units", "collector units", "one valid scroll event", "do not convert without collector contract"),
    ("scroll_delta_abs_sd_raw", "scroll", "standard deviation of absolute recorded ScrollDelta", "collector units", "two valid scroll events", "do not convert without collector contract"),
    ("scroll_direction_change_count", "scroll", "number of sign changes in recorded ScrollDelta", "count", "two valid scroll events", "retain missing"),
    ("scroll_frequency_hz", "scroll", "valid scroll events divided by recovered session duration", "events/s", "one scroll event and duration", "retain missing"),
    ("scroll_speed_mean_px_s", "scroll", "mean absolute ScrollDelta divided by inter-scroll time", "px/s where units are documented", "two same-page scroll events", "unavailable for unknown units"),
    ("scroll_speed_median_px_s", "scroll", "median absolute ScrollDelta divided by inter-scroll time", "px/s where units are documented", "two same-page scroll events", "unavailable for unknown units"),
    ("click_frequency_hz", "click", "click events divided by recovered session duration", "events/s", "one click and duration", "retain missing"),
    ("click_interval_mean_ms", "click", "mean positive click interval measurement or timestamp interval", "ms", "two clicks", "retain missing"),
    ("click_interval_median_ms", "click", "median positive click interval measurement or timestamp interval", "ms", "two clicks", "retain missing"),
    ("click_interval_sd_ms", "click", "standard deviation of click intervals", "ms", "three clicks", "retain missing"),
    ("click_interval_cv", "click", "click interval standard deviation divided by mean", "ratio", "three clicks", "unavailable for zero mean"),
    ("typing_frequency_hz", "keyboard", "keypress events divided by recovered session duration", "events/s", "one keypress and duration", "retain missing"),
    ("interkey_interval_mean_ms", "keyboard", "mean positive inter-key interval measurement or timestamp interval", "ms", "two keypresses", "retain missing"),
    ("interkey_interval_median_ms", "keyboard", "median positive inter-key interval measurement or timestamp interval", "ms", "two keypresses", "retain missing"),
    ("interkey_interval_sd_ms", "keyboard", "standard deviation of inter-key intervals", "ms", "three keypresses", "retain missing"),
    ("interkey_interval_cv", "keyboard", "inter-key interval standard deviation divided by mean", "ratio", "three keypresses", "unavailable for zero mean"),
    ("navigation_transition_count", "navigation", "count of explicit navigation events or page transitions", "count", "one event", "retain missing"),
    ("unique_page_count", "navigation", "number of privacy-safe page values observed within a session", "count", "one page", "retain missing"),
    ("page_dwell_mean_ms", "navigation", "mean dwell time from stored navigation dwell or derived page segment", "ms", "one completed page segment", "retain missing"),
    ("page_dwell_sd_ms", "navigation", "standard deviation of page dwell times", "ms", "two completed page segments", "retain missing"),
    ("idle_mean_ms", "session", "mean non-negative stored IdleMs measurement", "ms", "one valid IdleMs", "retain missing"),
    ("idle_p95_ms", "session", "95th percentile of stored IdleMs measurements", "ms", "one valid IdleMs", "retain missing"),
    ("session_duration_recovered_ms", "session", "last valid timestamp minus first valid timestamp within session", "ms", "two valid timestamps", "retain missing"),
    ("event_type_entropy", "sequence", "Shannon entropy of event-type frequency distribution", "bits", "one event", "retain missing"),
    ("timestamp_valid_ratio", "quality", "valid parseable timestamps divided by session rows", "ratio", "one row", "retain missing"),
    ("event_sequence_contiguous", "quality", "whether supplied EventSequenceNumber values are contiguous", "binary", "two sequence values", "unavailable when absent"),
]


COLLECTOR_SPECS = {
    "V1": {
        "speed_unit": "unknown",
        "scroll_speed_unit": "unknown",
        "speed_formula": "not supplied with repository",
        "acceleration_formula": "not supplied with repository",
        "source_evidence": "datasets/raw/BotPrint Research Dataset (8).xlsx / Events",
    },
    "V2": {
        "speed_unit": "px/ms",
        "scroll_speed_unit": "px/ms",
        "speed_formula": "hypot(dx, dy) / dt_ms",
        "acceleration_formula": "speed / dt_ms (legacy; not change-in-speed acceleration)",
        "source_evidence": "BotPrint-Selenium/DATA_DICTIONARY.md and src/services/tracker.js",
    },
    "V3.1": {
        "speed_unit": "px/ms",
        "scroll_speed_unit": "px/ms",
        "speed_formula": "inherited Events_V2 collector formula",
        "acceleration_formula": "inherited legacy speed / dt_ms formula",
        "source_evidence": "accepted Events_V2 rows plus V3.1 completed manifest",
    },
    "V4": {
        "speed_unit": "px/ms",
        "scroll_speed_unit": "px/ms",
        "speed_formula": "BotPrint-Selenium hypot(dx, dy) / dt_ms",
        "acceleration_formula": "BotPrint-Selenium speed / dt_ms (legacy; not physical acceleration)",
        "source_evidence": "BotPrint-Selenium/src/services/tracker.js",
    },
}


ALIASES = {
    "EventID": ("EventID", "EventId", "eventId"),
    "SessionID": ("SessionID", "SessionId", "sessionId"),
    "EventType": ("EventType", "eventType"),
    "Timestamp": ("Timestamp", "timestamp"),
    "EventSequenceNumber": ("EventSequenceNumber", "eventSequenceNumber"),
    "UserType": ("UserType", "userType"),
    "BotType": ("BotType", "botType"),
    "CoordinationGroupID": ("CoordinationGroupID", "CoordinationGroupId", "coordinationGroupId"),
    "MatchedPairID": ("MatchedPairID", "MatchedPairId", "matched_pair"),
    "Condition": ("Condition", "condition"),
    "Page": ("Page", "page"),
    "PreviousPage": ("PreviousPage", "previousPage"),
    "X": ("X", "x"),
    "Y": ("Y", "y"),
    "DX": ("DX", "Dx", "dx"),
    "DY": ("DY", "Dy", "dy"),
    "Speed": ("Speed", "speed"),
    "Acceleration": ("Acceleration", "acceleration"),
    "ScrollDelta": ("ScrollDelta", "scrollDelta"),
    "ScrollSpeed": ("ScrollSpeed", "scrollSpeed"),
    "ClickIntervalMs": ("ClickIntervalMs", "clickIntervalMs"),
    "InterKeyIntervalMs": ("InterKeyIntervalMs", "interKeyIntervalMs"),
    "IdleMs": ("IdleMs", "idleMs"),
    "PageDwellTimeMs": ("PageDwellTimeMs", "pageDwellTimeMs"),
}


def value(row: dict[str, Any], field: str, default: Any = None) -> Any:
    for key in ALIASES.get(field, (field,)):
        if key in row and row[key] not in (None, ""):
            return row[key]
    return default


def numeric(raw: Any) -> float | None:
    try:
        result = float(raw)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def timestamp_ms(raw: Any) -> float | None:
    """Parse ISO timestamps or epoch seconds/milliseconds without guessing units."""
    number = numeric(raw)
    if number is not None:
        absolute = abs(number)
        if 1e12 <= absolute < 1e13:
            return number
        if 1e9 <= absolute < 1e10:
            return number * 1000.0
        return None
    if raw in (None, ""):
        return None
    try:
        parsed = datetime.fromisoformat(str(raw).replace("Z", "+00:00"))
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        if not 2000 <= parsed.year <= 2100:
            return None
        return parsed.timestamp() * 1000.0
    except (ValueError, TypeError, OverflowError):
        return None


def canonical_event_type(row: dict[str, Any]) -> str:
    return str(value(row, "EventType", "")).strip().lower()


def stored_to_px_s(raw: Any, collector: str) -> float | None:
    number = numeric(raw)
    if number is None:
        return None
    if COLLECTOR_SPECS.get(collector, {}).get("speed_unit") != "px/ms":
        return None
    return number * 1000.0


def _stats(values: Iterable[float]) -> dict[str, float | int | None]:
    cleaned = [float(x) for x in values if numeric(x) is not None]
    if not cleaned:
        return {"n": 0, "mean": None, "median": None, "sd": None, "p95": None, "cv": None}
    cleaned.sort()
    avg = mean(cleaned)
    return {
        "n": len(cleaned),
        "mean": avg,
        "median": median(cleaned),
        "sd": pstdev(cleaned) if len(cleaned) > 1 else 0.0,
        "p95": float(np.percentile(cleaned, 95)),
        "cv": pstdev(cleaned) / avg if len(cleaned) > 1 and avg else None,
    }


def _same_page(previous: dict[str, Any], current: dict[str, Any]) -> bool:
    return str(value(previous, "Page", "__missing__")) == str(value(current, "Page", "__missing__"))


def _ordered(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    indexed = [(index, row, timestamp_ms(value(row, "Timestamp")), numeric(value(row, "EventSequenceNumber"))) for index, row in enumerate(rows)]
    if sum(item[2] is not None for item in indexed) >= 2:
        return [item[1] for item in sorted(indexed, key=lambda item: (item[2] is None, item[2] if item[2] is not None else float("inf"), item[3] if item[3] is not None else float("inf"), item[0]))]
    return [item[1] for item in indexed]


def _event_intervals(rows: list[dict[str, Any]], event_type: str, field: str) -> list[float]:
    events = [row for row in rows if canonical_event_type(row) == event_type]
    recorded = []
    for row in events:
        value_ = numeric(value(row, field))
        if value_ is not None and value_ > 0:
            recorded.append(value_)
    if len(recorded) >= 2:
        return recorded
    recovered = []
    previous = None
    for row in events:
        current = timestamp_ms(value(row, "Timestamp"))
        if current is not None and previous is not None and _same_page(previous[0], row):
            delta = current - previous[1]
            if 0 < delta <= 120_000:
                recovered.append(delta)
        if current is not None:
            previous = (row, current)
    return recovered


def recover_mouse_measurements(rows: list[dict[str, Any]], collector: str) -> dict[str, Any]:
    movement = []
    previous = None
    for row in rows:
        if canonical_event_type(row) != "mousemove":
            continue
        current_time = timestamp_ms(value(row, "Timestamp"))
        x, y = numeric(value(row, "X")), numeric(value(row, "Y"))
        if current_time is None or x is None or y is None:
            previous = None
            continue
        if previous is not None:
            prior_row, prior_time, prior_x, prior_y = previous
            dt_ms = current_time - prior_time
            if _same_page(prior_row, row) and 0 < dt_ms <= MOUSE_GAP_LIMIT_MS:
                dx, dy = x - prior_x, y - prior_y
                distance = math.hypot(dx, dy)
                speed = distance / (dt_ms / 1000.0)
                movement.append({
                    "page": str(value(row, "Page", "__missing__")),
                    "timestamp_ms": current_time,
                    "dt_ms": dt_ms,
                    "dx": dx,
                    "dy": dy,
                    "distance_px": distance,
                    "speed_px_s": speed,
                    "stored_speed_px_s": stored_to_px_s(value(row, "Speed"), collector),
                    "stored_acceleration": numeric(value(row, "Acceleration")),
                    "angle_rad": math.atan2(dy, dx) if distance else None,
                })
        previous = (row, current_time, x, y)
    speeds = [item["speed_px_s"] for item in movement]
    distances = [item["distance_px"] for item in movement]
    direction_changes = []
    for left, right in zip(movement, movement[1:]):
        if left["page"] != right["page"] or left["angle_rad"] is None or right["angle_rad"] is None:
            continue
        delta = abs((right["angle_rad"] - left["angle_rad"] + math.pi) % (2 * math.pi) - math.pi)
        direction_changes.append(delta)
    accelerations = []
    decelerations = []
    for left, right in zip(movement, movement[1:]):
        if left["page"] != right["page"]:
            continue
        dt_s = (right["timestamp_ms"] - left["timestamp_ms"]) / 1000.0
        if dt_s <= 0:
            continue
        acceleration = (right["speed_px_s"] - left["speed_px_s"]) / dt_s
        accelerations.append(acceleration)
        if acceleration < 0:
            decelerations.append(abs(acceleration))
    pauses = [item["dt_ms"] for item in movement if item["dt_ms"] >= PAUSE_THRESHOLD_MS]
    direct = math.hypot(movement[-1]["dx"], movement[-1]["dy"]) if len(movement) == 1 else None
    if len(movement) >= 2:
        first = movement[0]
        last = movement[-1]
        # This is a conservative segment-based proxy: it never bridges a page.
        direct = math.hypot(sum(item["dx"] for item in movement), sum(item["dy"] for item in movement))
    path = sum(distances)
    return {
        "observations": movement,
        "speed": _stats(speeds),
        "distance_px": sum(distances) if distances else None,
        "direction_changes": _stats(direction_changes),
        "straightness": direct / path if direct is not None and path > 0 else None,
        "pause_count": len(pauses) if movement else None,
        "pause_ratio": len(pauses) / len(movement) if movement else None,
        "acceleration": _stats(accelerations),
        "acceleration_abs": _stats(abs(item) for item in accelerations),
        "deceleration_abs": _stats(decelerations),
    }


def recover_scroll_measurements(rows: list[dict[str, Any]], collector: str) -> dict[str, Any]:
    events = []
    previous = None
    for row in rows:
        if canonical_event_type(row) != "scroll":
            continue
        timestamp = timestamp_ms(value(row, "Timestamp"))
        delta = numeric(value(row, "ScrollDelta"))
        if timestamp is None or delta is None:
            previous = None
            continue
        recovered_speed = None
        if previous is not None and _same_page(previous[0], row):
            dt_ms = timestamp - previous[1]
            if 0 < dt_ms <= 120_000 and COLLECTOR_SPECS.get(collector, {}).get("scroll_speed_unit") == "px/ms":
                recovered_speed = abs(delta) / (dt_ms / 1000.0)
        events.append({
            "timestamp_ms": timestamp,
            "delta": delta,
            "recovered_speed_px_s": recovered_speed,
            "stored_speed_px_s": stored_to_px_s(value(row, "ScrollSpeed"), collector),
            "page": str(value(row, "Page", "__missing__")),
        })
        previous = (row, timestamp)
    deltas = [abs(item["delta"]) for item in events]
    speeds = [item["recovered_speed_px_s"] for item in events if item["recovered_speed_px_s"] is not None]
    changes = sum(1 for left, right in zip(events, events[1:]) if left["delta"] * right["delta"] < 0 and left["page"] == right["page"])
    return {"observations": events, "delta": _stats(deltas), "speed": _stats(speeds), "direction_changes": changes}


def _entropy(values: Iterable[str]) -> float | None:
    counts = Counter(values)
    total = sum(counts.values())
    if not total:
        return None
    return -sum((count / total) * math.log2(count / total) for count in counts.values())


def recover_session(rows: list[dict[str, Any]], dataset: str, collector: str, source: str) -> dict[str, Any]:
    rows = _ordered(rows)
    sid = str(value(rows[0], "SessionID", "")) if rows else ""
    valid_times = [timestamp_ms(value(row, "Timestamp")) for row in rows]
    valid_times = [item for item in valid_times if item is not None]
    duration = max(valid_times) - min(valid_times) if len(valid_times) >= 2 and max(valid_times) > min(valid_times) else None
    mouse = recover_mouse_measurements(rows, collector)
    scroll = recover_scroll_measurements(rows, collector)
    clicks = _event_intervals(rows, "click", "ClickIntervalMs")
    keys = _event_intervals(rows, "keypress", "InterKeyIntervalMs")
    pages = [str(value(row, "Page", "__missing__")) for row in rows if value(row, "Page") not in (None, "")]
    page_sequence = []
    for page in pages:
        if not page_sequence or page_sequence[-1] != page:
            page_sequence.append(page)
    navigation_events = [row for row in rows if canonical_event_type(row) in {"navigation", "session_start", "session_end"}]
    dwell = [numeric(value(row, "PageDwellTimeMs")) for row in rows]
    dwell = [item for item in dwell if item is not None and item >= 0]
    if not dwell and len(rows) >= 2:
        for left, right in zip(rows, rows[1:]):
            lt, rt = timestamp_ms(value(left, "Timestamp")), timestamp_ms(value(right, "Timestamp"))
            if lt is not None and rt is not None and _same_page(left, right) and 0 < rt - lt <= 120_000:
                if canonical_event_type(right) == "navigation":
                    dwell.append(rt - lt)
    idle = [numeric(value(row, "IdleMs")) for row in rows]
    idle = [item for item in idle if item is not None and item >= 0]
    click_count = sum(canonical_event_type(row) == "click" for row in rows)
    key_count = sum(canonical_event_type(row) == "keypress" for row in rows)
    move_count = sum(canonical_event_type(row) == "mousemove" for row in rows)
    scroll_count = sum(canonical_event_type(row) == "scroll" for row in rows)
    denominator = duration / 1000.0 if duration and duration > 0 else None
    sequence = [numeric(value(row, "EventSequenceNumber")) for row in rows]
    sequence = [int(item) for item in sequence if item is not None and item.is_integer()]
    sequence_contiguous = bool(len(sequence) >= 2 and sorted(sequence) == list(range(min(sequence), max(sequence) + 1))) if sequence else None
    row = {
        "dataset": dataset,
        "collector_version": collector,
        "source": source,
        "SessionId": sid,
        "UserType": value(rows[0], "UserType", ""),
        "BotType": value(rows[0], "BotType", ""),
        "Condition": value(rows[0], "Condition", ""),
        "CoordinationGroupId": value(rows[0], "CoordinationGroupID", ""),
        "MatchedPairId": value(rows[0], "MatchedPairID", ""),
        "event_count": len(rows),
        "session_duration_recovered_ms": duration,
        "timestamp_valid_ratio": len(valid_times) / len(rows) if rows else None,
        "event_sequence_contiguous": sequence_contiguous,
        "unique_page_count": len(set(pages)) if pages else None,
        "navigation_transition_count": max(0, len(page_sequence) - 1) + sum(canonical_event_type(row_) == "navigation" for row_ in rows),
        "page_dwell_mean_ms": _stats(dwell)["mean"],
        "page_dwell_sd_ms": _stats(dwell)["sd"],
        "idle_mean_ms": _stats(idle)["mean"],
        "idle_p95_ms": _stats(idle)["p95"],
        "event_type_entropy": _entropy(canonical_event_type(item) for item in rows),
        "click_frequency_hz": click_count / denominator if denominator else None,
        "typing_frequency_hz": key_count / denominator if denominator else None,
        "scroll_frequency_hz": scroll_count / denominator if denominator else None,
        "mouse_frequency_hz": move_count / denominator if denominator else None,
        "click_interval_mean_ms": _stats(clicks)["mean"],
        "click_interval_median_ms": _stats(clicks)["median"],
        "click_interval_sd_ms": _stats(clicks)["sd"],
        "click_interval_cv": _stats(clicks)["cv"],
        "interkey_interval_mean_ms": _stats(keys)["mean"],
        "interkey_interval_median_ms": _stats(keys)["median"],
        "interkey_interval_sd_ms": _stats(keys)["sd"],
        "interkey_interval_cv": _stats(keys)["cv"],
        "mouse_speed_mean_px_s": mouse["speed"]["mean"],
        "mouse_speed_median_px_s": mouse["speed"]["median"],
        "mouse_speed_sd_px_s": mouse["speed"]["sd"],
        "mouse_speed_p95_px_s": mouse["speed"]["p95"],
        "mouse_distance_px": mouse["distance_px"],
        "mouse_direction_change_mean_rad": mouse["direction_changes"]["mean"],
        "mouse_direction_change_sd_rad": mouse["direction_changes"]["sd"],
        "mouse_straightness": mouse["straightness"],
        "mouse_pause_count": mouse["pause_count"],
        "mouse_pause_ratio": mouse["pause_ratio"],
        "acceleration_abs_mean_px_s2": mouse["acceleration_abs"]["mean"],
        "acceleration_abs_median_px_s2": mouse["acceleration_abs"]["median"],
        "acceleration_abs_sd_px_s2": mouse["acceleration_abs"]["sd"],
        "deceleration_abs_mean_px_s2": mouse["deceleration_abs"]["mean"],
        "scroll_delta_abs_mean_raw": scroll["delta"]["mean"],
        "scroll_delta_abs_sd_raw": scroll["delta"]["sd"],
        "scroll_direction_change_count": scroll["direction_changes"] if scroll["observations"] else None,
        "scroll_speed_mean_px_s": scroll["speed"]["mean"],
        "scroll_speed_median_px_s": scroll["speed"]["median"],
    }
    row["stored_speed_mean_px_s"] = _stats(item["stored_speed_px_s"] for item in mouse["observations"] if item["stored_speed_px_s"] is not None)["mean"]
    row["stored_acceleration_mean_raw"] = _stats(item["stored_acceleration"] for item in mouse["observations"] if item["stored_acceleration"] is not None)["mean"]
    row["stored_scroll_speed_mean_px_s"] = _stats(item["stored_speed_px_s"] for item in scroll["observations"] if item["stored_speed_px_s"] is not None)["mean"]
    row["_mouse_valid_segments"] = len(mouse["observations"])
    row["_scroll_valid_events"] = len(scroll["observations"])
    row["_click_valid_intervals"] = len(clicks)
    row["_key_valid_intervals"] = len(keys)
    return row


def feature_names() -> list[str]:
    return [item[0] for item in FEATURE_DEFINITIONS]


def feature_registry_rows() -> list[dict[str, Any]]:
    rows = []
    for feature, category, definition, unit, minimum, missing_policy in FEATURE_DEFINITIONS:
        rows.append({
            "feature_name": feature,
            "category": category,
            "definition": definition,
            "unit": unit,
            "minimum_sample_requirements": minimum,
            "missing_value_policy": missing_policy,
            "formula_source": "experiments/feature_expansion/feature_recovery.py",
            "predictive_metadata_excluded": True,
        })
    return rows


def make_synthetic_rows() -> list[dict[str, Any]]:
    """Small deterministic rows used by unit tests only, not audit outputs."""
    return [
        {"SessionID": "test", "EventType": "mousemove", "Timestamp": "2026-01-01T00:00:00.000Z", "Page": "/", "X": 0, "Y": 0},
        {"SessionID": "test", "EventType": "mousemove", "Timestamp": "2026-01-01T00:00:01.000Z", "Page": "/", "X": 3, "Y": 4},
        {"SessionID": "test", "EventType": "mousemove", "Timestamp": "2026-01-01T00:00:02.000Z", "Page": "/", "X": 3, "Y": 14},
    ]
