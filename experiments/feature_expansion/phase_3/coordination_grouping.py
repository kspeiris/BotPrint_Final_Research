"""Conservative graph grouping and group-level evaluation."""
from __future__ import annotations

from collections import defaultdict
from itertools import combinations
from typing import Any

import pandas as pd


def connected_components(edges: pd.DataFrame, threshold: float = 0.5) -> list[set[str]]:
    adjacency: dict[str, set[str]] = defaultdict(set)
    for row in edges.itertuples():
        if float(row.score) >= threshold:
            a, b = str(row.left_record_id), str(row.right_record_id)
            adjacency[a].add(b); adjacency[b].add(a)
    components = []
    unseen = set(adjacency)
    while unseen:
        root = unseen.pop(); component = {root}; stack = [root]
        while stack:
            current = stack.pop()
            for neighbour in adjacency[current] - component:
                component.add(neighbour); unseen.discard(neighbour); stack.append(neighbour)
        components.append(component)
    return components


def complete_link_groups(edges: pd.DataFrame, threshold: float = 0.5) -> list[set[str]]:
    """Greedy complete-link groups; all retained edges must meet the threshold."""
    positive = {(min(str(r.left_record_id), str(r.right_record_id)), max(str(r.left_record_id), str(r.right_record_id))): float(r.score) for r in edges.itertuples() if float(r.score) >= threshold}
    nodes = sorted({node for pair in positive for node in pair})
    groups: list[set[str]] = []
    for node in nodes:
        compatible = [group for group in groups if all((min(node, other), max(node, other)) in positive for other in group)]
        if not compatible:
            groups.append({node})
        else:
            compatible[0].add(node)
    return [group for group in groups if len(group) > 1]


def evaluate_groups(predictions: pd.DataFrame, session_frame: pd.DataFrame, method: str = "connected_components", threshold: float = 0.5) -> dict[str, Any]:
    grouping = connected_components if method == "connected_components" else complete_link_groups
    groups = grouping(predictions, threshold)
    truth: dict[str, set[str]] = defaultdict(set)
    for row in session_frame.itertuples():
        if str(row.role) == "coordinated_bot" and str(row.coordination_group_id) not in {"", "nan", "None"}:
            truth[str(row.coordination_group_id)].add(str(row.record_id))
    merged = 0; fragmented = 0; assigned = set(); purity_values = []
    for group in groups:
        overlaps = [len(group & target) for target in truth.values()]
        best = max(overlaps, default=0)
        purity_values.append(best / len(group) if group else 0.0)
        if sum(value > 0 for value in overlaps) > 1: merged += 1
        assigned.update(group)
    completeness_values = []
    for target in truth.values():
        overlap = max((len(target & group) for group in groups), default=0)
        completeness_values.append(overlap / len(target) if target else 0.0)
        if overlap < len(target): fragmented += 1
    fp_assignments = sum(1 for node in assigned if node not in {item for group in truth.values() for item in group})
    return {
        "method": method, "threshold": float(threshold), "predicted_groups": len(groups),
        "truth_groups": len(truth), "group_purity_mean": sum(purity_values) / len(purity_values) if purity_values else None,
        "group_completeness_mean": sum(completeness_values) / len(completeness_values) if completeness_values else None,
        "incorrect_group_merges": merged, "fragmented_truth_groups": fragmented,
        "false_coordination_assignments": fp_assignments,
        "predicted_group_sizes": [len(group) for group in groups],
    }
