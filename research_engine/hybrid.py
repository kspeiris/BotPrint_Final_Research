"""Experimental fusion utilities for ML and statistical coordination evidence."""
from __future__ import annotations

import math
from collections import defaultdict


def _clamp(value):
    return max(0.0, min(1.0, float(value)))


def statistical_edge_score(values):
    """Combine observable temporal evidence without using an ML prediction."""
    if not values.get("absolute_clock_eligible"):
        return 0.0
    synchronization = sum(
        _clamp((values.get(name, -1.0) + 1.0) / 2.0)
        for name in ("click_sync_50_chance_adjusted", "click_sync_100_chance_adjusted", "click_sync_200_chance_adjusted")
    ) / 3.0
    lag_consistency = _clamp(values.get("click_offset_consistency", 0.0))
    relative = _clamp(values.get("relative_click_timing_similarity", 0.0))
    sequence = _clamp(values.get("relative_event_sequence_similarity", 0.0))
    overlap = _clamp(values.get("overlap_fraction", 0.0))
    return _clamp(.45 * synchronization + .20 * lag_consistency + .15 * relative + .10 * sequence + .10 * overlap)


def ml_bot_evidence(prediction):
    """Return supporting bot evidence from the session-level ML output."""
    score = prediction.get("human_bot_score")
    if isinstance(score, (int, float)) and math.isfinite(score):
        return _clamp(1.0 - float(score))
    if prediction.get("outcome") in {"Individual Bot", "Coordinated Bot"}:
        return 1.0
    if prediction.get("outcome") == "Human":
        return 0.0
    return 0.5


def hard_gate(statistical_score, left_prediction, right_prediction, minimum_bot_evidence=.5,
              statistical_available=True):
    """Keep statistical coordination evidence only when both ML sessions support bot evidence."""
    if not statistical_available:
        return 0.0
    left = ml_bot_evidence(left_prediction)
    right = ml_bot_evidence(right_prediction)
    allowed = left >= minimum_bot_evidence and right >= minimum_bot_evidence
    return statistical_score if allowed else 0.0


def soft_fuse(statistical_score, left_prediction, right_prediction, statistical_weight=.7,
              statistical_available=True):
    """Fuse edge evidence without making ML a hard prerequisite."""
    if not 0.0 <= statistical_weight <= 1.0:
        raise ValueError("statistical_weight must be between zero and one")
    if not statistical_available:
        return 0.0
    ml_score = min(ml_bot_evidence(left_prediction), ml_bot_evidence(right_prediction))
    return statistical_weight * _clamp(statistical_score) + (1.0 - statistical_weight) * ml_score


def connected_groups(edges, count):
    parent = list(range(count))
    def root(index):
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index
    for left, right, _ in edges:
        parent[root(right)] = root(left)
    groups = defaultdict(list)
    for index in range(count):
        groups[root(index)].append(index)
    return [group for group in groups.values() if len(group) > 1]


def density_groups(edges, count, minimum_density=.5, minimum_degree=1):
    """Retain connected components only when internal edge support is dense."""
    groups = connected_groups(edges, count)
    edge_set = {(min(left, right), max(left, right)) for left, right, _ in edges}
    retained = []
    for group in groups:
        possible = len(group) * (len(group) - 1) // 2
        actual = sum((min(left, right), max(left, right)) in edge_set
                     for left in group for right in group if left < right)
        degrees = {index: sum(index in edge for edge in edge_set) for index in group}
        density = actual / possible if possible else 0.0
        if density >= minimum_density and min(degrees.values(), default=0) >= minimum_degree:
            retained.append(group)
    return retained


def complete_link_groups(edges, count):
    """Build groups only when every cross-member pair has an accepted edge."""
    accepted = {(min(left, right), max(left, right)): score for left, right, score in edges}
    groups = [{index} for index in range(count)]
    for (left, right), _score in sorted(accepted.items(), key=lambda item: item[1], reverse=True):
        left_group = next(group for group in groups if left in group)
        right_group = next(group for group in groups if right in group)
        if left_group is right_group:
            continue
        merged = left_group | right_group
        if all((min(a, b), max(a, b)) in accepted for a in merged for b in merged if a < b):
            groups.remove(left_group); groups.remove(right_group); groups.append(merged)
    return [sorted(group) for group in groups if len(group) > 1]
