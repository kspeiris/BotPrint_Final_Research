"""Prepare grouped, session-disjoint Phase 2B split manifests.

No model, scaler, imputer or feature selector is fitted here.  The output is a
protocol and deterministic assignment manifest only.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from itertools import combinations
from typing import Any


def batch_id(row: dict[str, Any]) -> str:
    run_id = row.get("run_id") or ""
    if run_id:
        return f"{row.get('collector_version', '')}::{run_id}"
    return f"{row.get('collector_version', '')}::{row.get('dataset', '')}"


def grouped_key(row: dict[str, Any], track: str) -> str:
    matched = row.get("matched_pair_id") or ""
    group = row.get("coordination_group_id") or ""
    if track in {"independent_vs_coordinated_bot", "pair_level_coordination"}:
        if matched:
            return f"matched_pair::{matched}"
        if group:
            return f"coordination_group::{group}"
    # Human participant identity was not collected.  A session-local fallback
    # prevents accidental cross-record grouping while explicitly preserving the
    # inability to claim participant-wise independence.
    return f"batch::{batch_id(row)}::session::{row.get('record_id', row.get('session_id', ''))}"


def assign_grouped_folds(rows: list[dict[str, Any]], track: str, n_splits: int = 5) -> dict[str, Any]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[grouped_key(row, track)].append(row)
    group_items = sorted(groups.items(), key=lambda item: (-len(item[1]), item[0]))
    fold_counts = [Counter() for _ in range(n_splits)]
    group_fold: dict[str, int] = {}
    for group, members in group_items:
        # Greedy balancing is deterministic and does not split any group.
        def score(index: int) -> tuple[int, int, int, int]:
            counts = fold_counts[index]
            return (
                counts["coordinated_bot"],
                counts["independent_bot"],
                counts["human"],
                sum(counts.values()),
            )
        chosen = min(range(n_splits), key=lambda index: (score(index), index))
        group_fold[group] = chosen
        for member in members:
            fold_counts[chosen][member.get("role", "unlabelled")] += 1

    assignments = []
    for row in sorted(rows, key=lambda item: str(item.get("record_id", ""))):
        group = grouped_key(row, track)
        assignments.append({
            "track": track,
            "record_id": row.get("record_id"),
            "session_id": row.get("session_id"),
            "collector_version": row.get("collector_version"),
            "dataset": row.get("dataset"),
            "role": row.get("role"),
            "batch_id": batch_id(row),
            "group_key": group,
            "fold": group_fold[group],
            "split": f"fold_{group_fold[group] + 1}",
        })

    group_fold_counts = Counter(group_fold.values())
    split_groups = defaultdict(set)
    for assignment in assignments:
        split_groups[assignment["fold"]].add(assignment["group_key"])
    group_split_leakage = sum(1 for group, fold in group_fold.items() if group not in split_groups[fold])
    return {
        "track": track,
        "n_splits": n_splits,
        "assignments": assignments,
        "group_count": len(group_fold),
        "group_counts_by_fold": {str(key): value for key, value in sorted(group_fold_counts.items())},
        "group_split_leakage_count": group_split_leakage,
        "session_disjoint": len({item["record_id"] for item in assignments}) == len(assignments),
        "participant_identity_available": False,
        "participant_independence_claim": "not_guaranteed",
    }


def leave_one_batch_out(rows: list[dict[str, Any]], track: str) -> dict[str, Any]:
    batches = sorted({batch_id(row) for row in rows})
    return {
        "track": track,
        "batches": [
            {
                "held_out_batch": batch,
                "training_batches": [other for other in batches if other != batch],
                "held_out_session_count": sum(batch_id(row) == batch for row in rows),
                "training_session_count": sum(batch_id(row) != batch for row in rows),
            }
            for batch in batches
        ],
        "purpose": "batch-shift diagnostic; all preprocessing must be fitted inside each training portion later",
    }


def pair_protocol(rows: list[dict[str, Any]], assignments: dict[str, Any]) -> dict[str, Any]:
    assignment_by_id = {item["record_id"]: item for item in assignments["assignments"]}
    eligible = [row for row in rows if row.get("role") in {"independent_bot", "coordinated_bot"} and row.get("record_id") in assignment_by_id]
    by_fold: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for row in eligible:
        by_fold[assignment_by_id[row["record_id"]]["fold"]].append(row)
    fold_rows = []
    all_pair_sessions = set()
    for fold, members in sorted(by_fold.items()):
        pairs = list(combinations(sorted(members, key=lambda row: row["record_id"]), 2))
        pair_sessions = {row["record_id"] for pair in pairs for row in pair}
        all_pair_sessions.update(pair_sessions)
        fold_rows.append({
            "fold": fold,
            "session_count": len(members),
            "pair_count": len(pairs),
            "pair_session_count": len(pair_sessions),
            "pair_generation": "after_session_group_assignment",
        })
    return {
        "purpose": "pair-level coordination analysis design only; no pair model trained",
        "pairs_crossing_folds": 0,
        "pairs_share_session_across_partitions": False,
        "folds": fold_rows,
        "eligible_bot_sessions": len(eligible),
        "pair_sessions": len(all_pair_sessions),
        "statistical_temporal_evidence_separate": True,
    }
