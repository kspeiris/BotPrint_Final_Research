"""Frozen graph and session/group evaluation for Phase 4."""
from __future__ import annotations

from collections import defaultdict
from itertools import combinations
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score


def connected_components(edges: pd.DataFrame, nodes: list[str]) -> list[set[str]]:
    adjacency: dict[str, set[str]] = defaultdict(set)
    for row in edges.itertuples():
        if int(row.y_pred) != 1:
            continue
        left, right = str(row.left_session_id), str(row.right_session_id)
        adjacency[left].add(right); adjacency[right].add(left)
    groups: list[set[str]] = []
    unseen = set(adjacency)
    while unseen:
        root = unseen.pop(); group = {root}; stack = [root]
        while stack:
            current = stack.pop()
            for neighbour in adjacency[current] - group:
                group.add(neighbour); unseen.discard(neighbour); stack.append(neighbour)
        groups.append(group)
    return groups


def complete_link(edges: pd.DataFrame, nodes: list[str]) -> list[set[str]]:
    accepted = {(min(str(row.left_session_id), str(row.right_session_id)), max(str(row.left_session_id), str(row.right_session_id)))
                for row in edges.itertuples() if int(row.y_pred) == 1}
    groups: list[set[str]] = []
    for node in sorted(nodes):
        compatible = [group for group in groups if all((min(node, other), max(node, other)) in accepted for other in group)]
        if compatible:
            compatible[0].add(node)
        else:
            groups.append({node})
    return [group for group in groups if len(group) > 1]


def truth_groups(ground_truth: pd.DataFrame) -> dict[str, set[str]]:
    result: dict[str, set[str]] = defaultdict(set)
    for row in ground_truth.itertuples():
        if str(row.condition) == "coordinated" and str(row.group_id) not in {"", "nan", "None"}:
            result[str(row.group_id)].add(str(row.actual_session_id))
    return dict(result)


def session_metrics(predictions: pd.DataFrame, ground_truth: pd.DataFrame) -> dict[str, Any]:
    nodes = sorted(set(ground_truth.actual_session_id.astype(str)))
    truth = {str(row.actual_session_id): int(str(row.condition) == "coordinated") for row in ground_truth.itertuples()}
    predicted = {node: 0 for node in nodes}
    for row in predictions.itertuples():
        if int(row.y_pred) == 1:
            predicted[str(row.left_session_id)] = 1
            predicted[str(row.right_session_id)] = 1
    y_true = [truth[node] for node in nodes]
    y_pred = [predicted[node] for node in nodes]
    return {
        "sessions": len(nodes),
        "coordinated_sessions": sum(y_true),
        "predicted_coordinated_sessions": sum(y_pred),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "tp": int(sum(a == b == 1 for a, b in zip(y_true, y_pred))),
        "fp": int(sum(a == 0 and b == 1 for a, b in zip(y_true, y_pred))),
        "fn": int(sum(a == 1 and b == 0 for a, b in zip(y_true, y_pred))),
        "tn": int(sum(a == b == 0 for a, b in zip(y_true, y_pred))),
    }


def group_metrics(predictions: pd.DataFrame, ground_truth: pd.DataFrame, method: str) -> tuple[dict[str, Any], list[set[str]]]:
    nodes = sorted(ground_truth.actual_session_id.astype(str))
    predicted_groups = connected_components(predictions, nodes) if method == "connected_components" else complete_link(predictions, nodes)
    truths = truth_groups(ground_truth)
    truth_members = set().union(*truths.values()) if truths else set()
    purities = []
    merges = 0
    false_assignments = 0
    for group in predicted_groups:
        overlaps = sorted((len(group & target) for target in truths.values()), reverse=True)
        purities.append(overlaps[0] / len(group) if overlaps else 0.0)
        if sum(value > 0 for value in overlaps) > 1:
            merges += 1
        false_assignments += len(group - truth_members)
    completeness = []
    fragmented = 0
    exact = 0
    for target in truths.values():
        overlap = max((len(target & group) for group in predicted_groups), default=0)
        completeness.append(overlap / len(target) if target else 0.0)
        if overlap < len(target):
            fragmented += 1
        if any(group == target for group in predicted_groups):
            exact += 1
    truth_pairs = {(min(a, b), max(a, b)) for target in truths.values() for a, b in combinations(sorted(target), 2)}
    predicted_pairs = {(min(str(a), str(b)), max(str(a), str(b)))
                       for group in predicted_groups for a, b in combinations(sorted(group), 2)}
    tp = len(truth_pairs & predicted_pairs)
    fp = len(predicted_pairs - truth_pairs)
    fn = len(truth_pairs - predicted_pairs)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return {
        "method": method,
        "predicted_groups": len(predicted_groups),
        "truth_groups": len(truths),
        "group_purity": float(np.mean(purities)) if purities else None,
        "group_completeness": float(np.mean(completeness)) if completeness else None,
        "exact_group_recovery": exact,
        "incorrect_group_merges": merges,
        "group_fragmentation": fragmented,
        "false_coordination_assignments": false_assignments,
        "missed_coordination_groups": sum(1 for target in truths.values() if not any(target & group for group in predicted_groups)),
        "co_membership_precision": precision,
        "co_membership_recall": recall,
        "co_membership_f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
        "predicted_group_sizes": [len(group) for group in predicted_groups],
    }, predicted_groups
