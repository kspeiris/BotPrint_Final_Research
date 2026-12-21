"""V3.1 experimental temporal features with explicit clock eligibility.

V3.1 is separate from the production service and from research_engine.v3.
Absolute cross-session features require verified ISO timestamps from the same
workload clock. Session-local ElapsedMs is never used as an absolute fallback.
"""
from __future__ import annotations

import math
import statistics
from datetime import datetime
from itertools import combinations

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

PAIR_FEATURES_V31 = (
    "overlap_fraction",
    "click_sync_25_chance_adjusted",
    "click_sync_50_chance_adjusted",
    "click_sync_100_chance_adjusted",
    "click_sync_200_chance_adjusted",
    "keypress_sync_100_chance_adjusted",
    "click_offset_consistency",
    "click_median_lag_ms",
    "click_lag_mad_ms",
    "relative_click_timing_similarity",
    "relative_event_sequence_similarity",
    "navigation_path_similarity",
    "behavioural_distance_log",
    "behavioural_missing",
    "absolute_clock_eligible",
)


def _number(value):
    try:
        value = float(value)
        return value if math.isfinite(value) else None
    except (TypeError, ValueError):
        return None


def parse_timestamp(value):
    try:
        return datetime.fromisoformat(str(value).replace("Z", "+00:00")).timestamp() * 1000.0
    except (TypeError, ValueError, OverflowError):
        return None


def timestamp_values(events):
    values = [parse_timestamp(event.get("Timestamp")) for event in events]
    return [value for value in values if value is not None]


def clock_audit(events):
    """Check that ISO timestamps exist and follow the recorded event order."""
    ordered = sorted(enumerate(events), key=lambda item: (item[1].get("EventSequence", item[0]), item[0]))
    values = [parse_timestamp(event.get("Timestamp")) for _, event in ordered]
    valid = all(value is not None for value in values)
    monotonic = valid and all(right >= left for left, right in zip(values, values[1:]))
    resolution = len(set(values)) >= 2 if valid else False
    lifecycle = sum(event.get("EventType") == "session_start" for _, event in ordered) == 1 and \
        sum(event.get("EventType") == "session_end" for _, event in ordered) == 1
    return {"clock_verified": bool(valid and monotonic and resolution and lifecycle),
            "valid_timestamps": sum(value is not None for value in values),
            "event_count": len(events), "monotonic": monotonic, "resolution": resolution,
            "lifecycle": lifecycle}


def _times(events, event_type, absolute=True):
    values = []
    for event in events:
        if event.get("EventType", "").lower() != event_type:
            continue
        value = parse_timestamp(event.get("Timestamp")) if absolute else _number(event.get("ElapsedMs"))
        if value is not None:
            values.append(value)
    return sorted(values)


def _shared_window(left, right):
    if not left or not right:
        return None
    start, end = max(min(left), min(right)), min(max(left), max(right))
    return (start, end) if end > start else None


def _one_to_one_matches(left, right, tolerance):
    """Symmetric greedy minimum-distance matching with each event used once."""
    candidates = sorted((abs(a - b), min(a, b), max(a, b), i, j)
                        for i, a in enumerate(left) for j, b in enumerate(right)
                        if abs(a - b) <= tolerance)
    used_left, used_right, matches = set(), set(), []
    for distance, _, _, i, j in candidates:
        if i not in used_left and j not in used_right:
            used_left.add(i)
            used_right.add(j)
            matches.append((left[i], right[j], distance))
    return matches


def _chance_adjusted(left, right, tolerance, window):
    if not left or not right or not window:
        return 0.0
    matches = len(_one_to_one_matches(left, right, tolerance))
    denominator = min(len(left), len(right))
    observed = matches / denominator
    width = max(window[1] - window[0], 1.0)
    expected = min(1.0, max(len(left), len(right)) * (2.0 * tolerance / width))
    return max(-1.0, min(1.0, (observed - expected) / max(1.0 - expected, 1e-9)))


def _offset_features(left, right, tolerance, window):
    if not left or not right or not window:
        return 0.0, 0.0, 0.0
    matches = _one_to_one_matches(left, right, tolerance)
    if not matches:
        return 0.0, 0.0, 0.0
    offsets = [a - b for a, b, _ in matches]
    signed_median = statistics.median(offsets)
    median = abs(signed_median)
    mad = statistics.median(abs(value - signed_median) for value in offsets)
    consistency = math.exp(-mad / max(tolerance, 1.0))
    return consistency, median, mad


def _sequence_similarity(left, right):
    if not left or not right:
        return 0.0
    prev = [0] * (len(right) + 1)
    for value in left:
        cur = [0]
        for index, other in enumerate(right, 1):
            cur.append(prev[index - 1] + 1 if value == other else max(prev[index], cur[-1]))
        prev = cur
    return 2.0 * prev[-1] / (len(left) + len(right))


def _relative_similarity(left, right, event_type):
    a, b = _times(left, event_type), _times(right, event_type)
    if len(a) < 2 or len(b) < 2:
        return 0.0
    a = np.asarray(a)
    b = np.asarray(b)
    a = (a - a[0]) / max(a[-1] - a[0], 1.0)
    b = (b - b[0]) / max(b[-1] - b[0], 1.0)
    count = min(len(a), len(b))
    return max(0.0, 1.0 - float(np.mean(np.abs(a[:count] - b[:count]))))


def _navigation_path(events):
    path = []
    previous = object()
    for event in events:
        page = event.get("Page")
        if isinstance(page, str) and page and page != previous:
            path.append(page)
            previous = page
    return path


def _behavioural_vector(events):
    result = []
    for event_type, field in (("click", "ClickIntervalMs"), ("keypress", "InterKeyIntervalMs")):
        values = [_number(event.get(field)) for event in events if event.get("EventType", "").lower() == event_type]
        values = [value for value in values if value is not None and value > 0]
        if len(values) < 2:
            return None
        result.extend([statistics.mean(values), statistics.median(values)])
    return result


def pair_features_v31(left, right, left_workload=None, right_workload=None):
    """Extract symmetric pair features and explicit eligibility diagnostics."""
    left_clock, right_clock = clock_audit(left), clock_audit(right)
    absolute_eligible = bool(left_clock["clock_verified"] and right_clock["clock_verified"]
                             and left_workload is not None and left_workload == right_workload)
    left_times = _times(left, "click") if absolute_eligible else []
    right_times = _times(right, "click") if absolute_eligible else []
    key_left = _times(left, "keypress") if absolute_eligible else []
    key_right = _times(right, "keypress") if absolute_eligible else []
    all_left = timestamp_values(left) if absolute_eligible else []
    all_right = timestamp_values(right) if absolute_eligible else []
    window = _shared_window(all_left, all_right)
    if window:
        left_times = [value for value in left_times if window[0] <= value <= window[1]]
        right_times = [value for value in right_times if window[0] <= value <= window[1]]
        key_left = [value for value in key_left if window[0] <= value <= window[1]]
        key_right = [value for value in key_right if window[0] <= value <= window[1]]
    overlap = (window[1] - window[0]) if window else 0.0
    union = (max(all_left + all_right) - min(all_left + all_right)) if all_left and all_right else 1.0
    consistency, median_lag, lag_mad = _offset_features(left_times, right_times, 100.0, window)
    vector_left, vector_right = _behavioural_vector(left), _behavioural_vector(right)
    behavioural_missing = int(vector_left is None or vector_right is None)
    behavioural_distance = (float(np.linalg.norm(np.log(vector_left) - np.log(vector_right)))
                           if not behavioural_missing else 0.0)
    navigation_left, navigation_right = _navigation_path(left), _navigation_path(right)
    return {
        "overlap_fraction": overlap / max(union, 1.0),
        "click_sync_25_chance_adjusted": _chance_adjusted(left_times, right_times, 25.0, window),
        "click_sync_50_chance_adjusted": _chance_adjusted(left_times, right_times, 50.0, window),
        "click_sync_100_chance_adjusted": _chance_adjusted(left_times, right_times, 100.0, window),
        "click_sync_200_chance_adjusted": _chance_adjusted(left_times, right_times, 200.0, window),
        "keypress_sync_100_chance_adjusted": _chance_adjusted(key_left, key_right, 100.0, window),
        "click_offset_consistency": consistency,
        "click_median_lag_ms": median_lag,
        "click_lag_mad_ms": lag_mad,
        "relative_click_timing_similarity": _relative_similarity(left, right, "click"),
        "relative_event_sequence_similarity": _sequence_similarity(
            [event.get("EventType", "") for event in left], [event.get("EventType", "") for event in right]),
        "navigation_path_similarity": _sequence_similarity(navigation_left, navigation_right),
        "behavioural_distance_log": behavioural_distance,
        "behavioural_missing": float(behavioural_missing),
        "absolute_clock_eligible": float(absolute_eligible),
    }, {"eligible": absolute_eligible, "reason": "" if absolute_eligible else "incomparable_or_unverified_clock"}


def pair_matrix_v31(records):
    rows, pairs, diagnostics = [], [], []
    return pair_matrix_v31_for_pairs(records, combinations(range(len(records)), 2))


def pair_matrix_v31_for_pairs(records, candidate_pairs):
    """Extract V3.1 features only for the supplied observable candidate pairs.

    Candidate discovery is intentionally separate from feature extraction. The
    caller must supply index pairs created from telemetry only; this function
    never inspects labels, group IDs or other evaluation metadata.
    """
    rows, pairs, diagnostics = [], [], []
    seen = set()
    for raw_left, raw_right in candidate_pairs:
        i, j = int(raw_left), int(raw_right)
        if i == j or i < 0 or j < 0 or i >= len(records) or j >= len(records):
            raise ValueError("candidate pair index out of range or self-pair")
        if i > j:
            i, j = j, i
        if (i, j) in seen:
            continue
        seen.add((i, j))
        values, diagnostic = pair_features_v31(records[i]["events"], records[j]["events"],
                                               records[i].get("workload"), records[j].get("workload"))
        rows.append([values[name] for name in PAIR_FEATURES_V31])
        pairs.append((i, j))
        diagnostics.append(diagnostic)
    return np.asarray(rows, dtype=float), pairs, diagnostics


def classifier(name):
    if name == "logistic":
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced", random_state=41))
    if name == "random_forest":
        return RandomForestClassifier(n_estimators=200, max_depth=8, class_weight="balanced", random_state=41, n_jobs=1)
    if name == "extra_trees":
        return ExtraTreesClassifier(n_estimators=200, max_depth=8, class_weight="balanced", random_state=41, n_jobs=1)
    if name == "histogram_gradient_boosting":
        return HistGradientBoostingClassifier(max_iter=150, max_leaf_nodes=15, learning_rate=.08, random_state=41)
    if name == "svm":
        return make_pipeline(StandardScaler(), SVC(kernel="rbf", probability=True, class_weight="balanced", random_state=41))
    raise ValueError(f"unsupported classifier {name}")


def pair_truth(records, pairs):
    return np.asarray([int(records[i].get("true_class") == records[j].get("true_class") == "Coordinated Bot"
                            and records[i].get("experimental_group_id")
                            and records[i].get("experimental_group_id") == records[j].get("experimental_group_id"))
                       for i, j in pairs], dtype=int)


def graph_threshold_edges(scores, pairs, threshold):
    return [(i, j, float(score)) for (i, j), score in zip(pairs, scores) if score >= threshold]


def graph_components(edges, count, policy="connected", top_k=3):
    if policy == "threshold":
        selected = edges
    elif policy == "mutual_top_k":
        neighbours = {i: [] for i in range(count)}
        for i, j, score in edges:
            neighbours[i].append((score, j)); neighbours[j].append((score, i))
        top = {i: {j for _, j in sorted(values, reverse=True)[:top_k]} for i, values in neighbours.items()}
        selected = [(i, j, score) for i, j, score in edges if j in top[i] and i in top[j]]
    else:
        selected = edges
    parent = list(range(count))
    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for i, j, _ in selected:
        parent[root(j)] = root(i)
    groups = {}
    for i in range(count):
        groups.setdefault(root(i), []).append(i)
    return [group for group in groups.values() if len(group) > 1], selected
