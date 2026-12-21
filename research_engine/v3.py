"""Experimental V3 temporal and relational coordination engine.

This module is deliberately separate from the V2.2 production service.  It
uses only observable event payloads when constructing pair features.  Manifest
labels, seeds, matched pair IDs and synchronization checkpoints are evaluation
metadata and never enter feature extraction or inference.
"""
from __future__ import annotations

import hashlib
import json
import math
import statistics
from datetime import datetime
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_recall_fscore_support
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

PAIR_FEATURES = (
    "overlap_fraction",
    "click_alignment_25ms",
    "click_alignment_50ms",
    "click_alignment_100ms",
    "keypress_alignment_50ms",
    "keypress_alignment_100ms",
    "click_lag_correlation",
    "keypress_lag_correlation",
    "relative_event_sequence_similarity",
    "navigation_sequence_similarity",
    "behavioural_distance_log",
    "relative_click_timing_similarity",
)
TOLERANCES_MS = (25.0, 50.0, 100.0)
EVENT_TYPES = ("click", "keypress", "navigation")


def _number(value):
    try:
        value = float(value)
        return value if math.isfinite(value) else None
    except (TypeError, ValueError):
        return None


def _event_time(event):
    # Cross-session alignment requires a shared clock. The SDK Timestamp is
    # an ISO wall-clock value produced by the same local host in this study.
    # ElapsedMs remains a fallback for streams that do not provide ISO time.
    raw = event.get("Timestamp")
    if raw is not None:
        try:
            value = datetime.fromisoformat(str(raw).replace("Z", "+00:00"))
            return value.timestamp() * 1000.0
        except (TypeError, ValueError, OverflowError):
            pass
    return _number(event.get("ElapsedMs"))


def _times(events, event_type):
    return sorted(t for e in events if e.get("EventType", "").lower() == event_type
                  if (t := _event_time(e)) is not None)


def _nearest_fraction(left, right, tolerance):
    if not left or not right:
        return 0.0
    return sum(min(abs(a - b) for b in right) <= tolerance for a in left) / len(left)


def _best_lag_correlation(left, right, max_lag=100.0, step=10.0):
    if len(left) < 3 or len(right) < 3:
        return 0.0
    left = np.asarray(left, dtype=float)
    right = np.asarray(right, dtype=float)
    left = (left - left[0]) / max(left[-1] - left[0], 1.0)
    right = (right - right[0]) / max(right[-1] - right[0], 1.0)
    best = 0.0
    for lag in np.arange(-max_lag, max_lag + step, step):
        shifted = right + lag / 1000.0
        distances = np.abs(left[:, None] - shifted[None, :])
        nearest = distances.min(axis=1)
        score = 1.0 - min(float(np.mean(nearest)) / 0.25, 1.0)
        best = max(best, score)
    return best


def _sequence_similarity(left, right):
    """Normalized LCS similarity for event type sequences."""
    if not left or not right:
        return 0.0
    previous = [0] * (len(right) + 1)
    for a in left:
        current = [0]
        for j, b in enumerate(right, 1):
            current.append(previous[j - 1] + 1 if a == b else max(previous[j], current[-1]))
        previous = current
    return 2.0 * previous[-1] / (len(left) + len(right))


def _relative_similarity(left, right, event_type):
    a, b = _times(left, event_type), _times(right, event_type)
    if len(a) < 2 or len(b) < 2:
        return 0.0
    a = np.asarray(a)
    b = np.asarray(b)
    a = (a - a[0]) / max(a[-1] - a[0], 1.0)
    b = (b - b[0]) / max(b[-1] - b[0], 1.0)
    n = min(len(a), len(b))
    return max(0.0, 1.0 - float(np.mean(np.abs(a[:n] - b[:n]))))


def session_window(events):
    values = [_event_time(e) for e in events]
    values = [v for v in values if v is not None]
    return (min(values), max(values)) if len(values) >= 2 else None


def pair_features(left, right, tolerance=50.0):
    """Return observable pair features and diagnostic availability flags."""
    left_window, right_window = session_window(left), session_window(right)
    if not left_window or not right_window:
        return {name: 0.0 for name in PAIR_FEATURES}, {"eligible": False, "reason": "missing_elapsed_ms"}
    start = max(left_window[0], right_window[0])
    end = min(left_window[1], right_window[1])
    overlap = max(0.0, end - start)
    span = max(left_window[1] - left_window[0], right_window[1] - right_window[0], 1.0)
    click_left, click_right = _times(left, "click"), _times(right, "click")
    key_left, key_right = _times(left, "keypress"), _times(right, "keypress")
    types_left = [e.get("EventType", "").lower() for e in left if e.get("EventType") in EVENT_TYPES]
    types_right = [e.get("EventType", "").lower() for e in right if e.get("EventType") in EVENT_TYPES]
    # The log distance is scale-stable and uses the same four measured values
    # as V2.2. Missing intervals produce zero distance plus an ineligible flag.
    def interval_vector(events):
        values = []
        for event_type, field in (("click", "ClickIntervalMs"), ("keypress", "InterKeyIntervalMs")):
            samples = [_number(e.get(field)) for e in events if e.get("EventType", "").lower() == event_type]
            samples = [v for v in samples if v is not None and v > 0]
            values.extend([statistics.mean(samples), statistics.median(samples)] if len(samples) >= 2 else [None, None])
        return values
    a, b = interval_vector(left), interval_vector(right)
    valid = all(v is not None for v in a + b)
    distance = float(np.linalg.norm(np.log(np.asarray(a)) - np.log(np.asarray(b)))) if valid else 0.0
    values = {
        "overlap_fraction": overlap / span,
        "click_alignment_25ms": _nearest_fraction(click_left, click_right, 25.0),
        "click_alignment_50ms": _nearest_fraction(click_left, click_right, 50.0),
        "click_alignment_100ms": _nearest_fraction(click_left, click_right, 100.0),
        "keypress_alignment_50ms": _nearest_fraction(key_left, key_right, 50.0),
        "keypress_alignment_100ms": _nearest_fraction(key_left, key_right, 100.0),
        "click_lag_correlation": _best_lag_correlation(click_left, click_right),
        "keypress_lag_correlation": _best_lag_correlation(key_left, key_right),
        "relative_event_sequence_similarity": _sequence_similarity(types_left, types_right),
        "navigation_sequence_similarity": _sequence_similarity(
            [x for x in types_left if x == "navigation"], [x for x in types_right if x == "navigation"]),
        "behavioural_distance_log": distance,
        "relative_click_timing_similarity": _relative_similarity(left, right, "click"),
    }
    return values, {"eligible": bool(click_left and click_right), "reason": "" if click_left and click_right else "insufficient_clicks"}


def pair_matrix(records, labels=None):
    """Build every unordered pair from records without consulting metadata."""
    rows, targets, pairs = [], [], []
    for i, j in combinations(range(len(records)), 2):
        values, _ = pair_features(records[i]["events"], records[j]["events"])
        rows.append([values[name] for name in PAIR_FEATURES])
        pairs.append((i, j))
        if labels is not None:
            targets.append(int(labels[i] == labels[j] and labels[i] == "Coordinated Bot"))
    return np.asarray(rows, dtype=float), np.asarray(targets, dtype=int), pairs


def fit_pair_model(X, y, kind="logistic"):
    if kind == "logistic":
        model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced", random_state=41))
    elif kind == "random_forest":
        model = RandomForestClassifier(n_estimators=200, max_depth=7, class_weight="balanced", random_state=41, n_jobs=1)
    else:
        raise ValueError(f"unknown pair model {kind}")
    return model.fit(X, y)


def mutual_components(probabilities, pairs, threshold=0.7, top_k=3):
    neighbours = defaultdict(list)
    for (i, j), score in zip(pairs, probabilities):
        if score >= threshold:
            neighbours[i].append((float(score), j))
            neighbours[j].append((float(score), i))
    top = {i: {j for _, j in sorted(items, reverse=True)[:top_k]} for i, items in neighbours.items()}
    parent = list(range(max((max(p) for p in pairs), default=-1) + 1))
    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    edges = []
    for (i, j), score in zip(pairs, probabilities):
        if score >= threshold and j in top.get(i, set()) and i in top.get(j, set()):
            parent[root(j)] = root(i)
            edges.append((i, j, float(score)))
    groups = defaultdict(list)
    for i in range(len(parent)):
        groups[root(i)].append(i)
    return [members for members in groups.values() if len(members) > 1], edges


def artifact_metadata(path, feature_names=PAIR_FEATURES):
    return {
        "version": "v3-development-provisional",
        "feature_order": list(feature_names),
        "units": ["fraction", "fraction", "fraction", "fraction", "fraction", "fraction", "score", "score", "score", "score", "log_ms_distance", "score"],
        "sha256": hashlib.sha256(Path(path).read_bytes()).hexdigest(),
        "training_scope": "validation V1 development only",
        "production_enabled": False,
    }
