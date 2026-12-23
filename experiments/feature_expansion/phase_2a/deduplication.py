"""Session identity, canonical event hashing and conservative overlap handling.

This module never merges event payloads.  It only classifies source-scoped
records as exact duplicates, complete-prefix overlaps, or conflicts so the
Phase 2A orchestrator can retain one documented canonical source or exclude an
ambiguous record set.
"""
from __future__ import annotations

import hashlib
import json
import math
from collections import defaultdict
from datetime import datetime, timezone
from typing import Any


EVENT_FIELDS = (
    "EventType", "Timestamp", "Page", "PreviousPage", "X", "Y", "DX", "DY",
    "Speed", "Acceleration", "ScrollDelta", "ScrollSpeed", "ClickIntervalMs",
    "InterKeyIntervalMs", "IdleMs", "PageDwellTimeMs", "NavigationType",
    "FieldType", "KeyCategory", "Value", "Detail", "EventSequenceNumber",
)

ALIASES = {
    "EventID": ("EventID", "EventId", "eventId"),
    "EventType": ("EventType", "eventType"),
    "Timestamp": ("Timestamp", "timestamp"),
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
    "NavigationType": ("NavigationType", "navigationType"),
    "FieldType": ("FieldType", "fieldType"),
    "KeyCategory": ("KeyCategory", "keyCategory"),
    "Value": ("Value", "value"),
    "Detail": ("Detail", "detail"),
    "EventSequenceNumber": ("EventSequenceNumber", "EventSequence", "eventSequenceNumber"),
}


def raw_value(row: dict[str, Any], field: str) -> Any:
    for key in ALIASES.get(field, (field,)):
        if key in row and row[key] is not None:
            value = row[key]
            try:
                if bool(value != value):  # NaN without importing pandas.
                    continue
            except Exception:
                pass
            if value != "":
                return value
    return None


def numeric(raw: Any) -> float | None:
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def timestamp_ms(raw: Any) -> float | None:
    value = numeric(raw)
    if value is not None:
        absolute = abs(value)
        if 1e12 <= absolute < 1e13:
            return value
        if 1e9 <= absolute < 1e10:
            return value * 1000.0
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


def canonical_event(row: dict[str, Any]) -> dict[str, Any]:
    """Return an identifier-free, unit-preserving event representation."""
    output: dict[str, Any] = {}
    string_fields = {"EventType", "Page", "PreviousPage", "NavigationType", "FieldType", "KeyCategory", "Value", "Detail"}
    for field in EVENT_FIELDS:
        raw = raw_value(row, field)
        if raw is None:
            continue
        if field == "Timestamp":
            parsed = timestamp_ms(raw)
            output[field] = round(parsed, 3) if parsed is not None else str(raw)
        elif field not in string_fields and numeric(raw) is not None:
            output[field] = round(float(numeric(raw)), 9)
        else:
            output[field] = str(raw)
    return output


def ordered_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    indexed = []
    for index, row in enumerate(rows):
        timestamp = timestamp_ms(raw_value(row, "Timestamp"))
        sequence = numeric(raw_value(row, "EventSequenceNumber"))
        indexed.append((index, row, timestamp, sequence))
    return [item[1] for item in sorted(
        indexed,
        key=lambda item: (
            item[2] is None,
            item[2] if item[2] is not None else float("inf"),
            item[3] if item[3] is not None else float("inf"),
            item[0],
        ),
    )]


def event_hashes(rows: list[dict[str, Any]]) -> list[str]:
    hashes = []
    for row in ordered_rows(rows):
        payload = json.dumps(canonical_event(row), sort_keys=True, separators=(",", ":"), ensure_ascii=True)
        hashes.append(hashlib.sha256(payload.encode("utf-8")).hexdigest())
    return hashes


def session_digest(rows: list[dict[str, Any]]) -> str:
    payload = json.dumps(event_hashes(rows), separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def sequence_relation(left: list[str], right: list[str]) -> str:
    """Classify exact, prefix, or unresolved relation between event streams."""
    if left == right:
        return "exact"
    if len(left) < len(right) and left == right[:len(left)] and len(left) >= 3:
        return "left_prefix_of_right"
    if len(right) < len(left) and right == left[:len(right)] and len(right) >= 3:
        return "right_prefix_of_left"
    if not left or not right:
        return "unresolved"
    shared = len(set(left).intersection(right))
    overlap = shared / min(len(left), len(right))
    return "partial_overlap" if overlap >= 0.8 and min(len(left), len(right)) >= 5 else "conflict"


SOURCE_PRIORITY = {
    "zip_v4_completed": 40,
    "zip_v3_1_completed": 35,
    "historical_xlsx_events_v2": 20,
    "historical_xlsx_events_v1": 10,
}


def record_priority(record: dict[str, Any]) -> tuple[int, int, int, str]:
    return (
        1 if record.get("complete_boundary") else 0,
        SOURCE_PRIORITY.get(record.get("dataset"), 0),
        int(record.get("event_count", 0)),
        str(record.get("record_id", "")),
    )


def pairwise_overlaps(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Produce deterministic pair-level overlap evidence."""
    event_map = {record["record_id"]: event_hashes(record["rows"]) for record in records}
    by_id: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_digest: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        by_id[str(record["session_id"])].append(record)
        by_digest[record["session_digest"]].append(record)

    pairs: dict[tuple[str, str], dict[str, Any]] = {}

    def add(left: dict[str, Any], right: dict[str, Any], relation: str, evidence: str) -> None:
        key = tuple(sorted((left["record_id"], right["record_id"])))
        if key in pairs and pairs[key]["relation"] == "exact":
            return
        pairs[key] = {
            "left_record_id": key[0],
            "right_record_id": key[1],
            "left_dataset": left["dataset"] if left["record_id"] == key[0] else right["dataset"],
            "right_dataset": right["dataset"] if right["record_id"] == key[1] else left["dataset"],
            "left_session_id": left["session_id"] if left["record_id"] == key[0] else right["session_id"],
            "right_session_id": right["session_id"] if right["record_id"] == key[1] else left["session_id"],
            "relation": relation,
            "evidence": evidence,
            "left_event_count": left["event_count"] if left["record_id"] == key[0] else right["event_count"],
            "right_event_count": right["event_count"] if right["record_id"] == key[1] else left["event_count"],
            "left_session_digest": left["session_digest"] if left["record_id"] == key[0] else right["session_digest"],
            "right_session_digest": right["session_digest"] if right["record_id"] == key[1] else left["session_digest"],
        }

    for group in by_id.values():
        for index, left in enumerate(group):
            for right in group[index + 1:]:
                relation = sequence_relation(event_map[left["record_id"]], event_map[right["record_id"]])
                add(left, right, relation, "same_session_identifier")

    for group in by_digest.values():
        for index, left in enumerate(group):
            for right in group[index + 1:]:
                if left["session_id"] != right["session_id"]:
                    add(left, right, "exact", "same_canonical_event_digest_different_identifier")

    # Detect partial overlap between different identifiers without comparing
    # every pair of 65k-event payloads.  Prefix matches are the supported,
    # high-confidence partial-export signal for this phase.
    first_hash_index: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        hashes = event_map[record["record_id"]]
        if hashes:
            first_hash_index[hashes[0]].append(record)
    seen = set(pairs)
    for record in records:
        hashes = event_map[record["record_id"]]
        if len(hashes) < 3:
            continue
        for other in first_hash_index.get(hashes[0], []):
            if other["record_id"] == record["record_id"] or tuple(sorted((record["record_id"], other["record_id"]))) in seen:
                continue
            relation = sequence_relation(hashes, event_map[other["record_id"]])
            if relation in {"left_prefix_of_right", "right_prefix_of_left", "partial_overlap"}:
                add(record, other, relation, "shared_ordered_canonical_event_sequence")
                seen.add(tuple(sorted((record["record_id"], other["record_id"]))))

    return [pairs[key] for key in sorted(pairs)]


def choose_canonical(records: list[dict[str, Any]], overlaps: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Return record decisions without merging event payloads."""
    by_id = {record["record_id"]: record for record in records}
    exact_or_prefix: dict[str, set[str]] = defaultdict(set)
    conflict_ids: set[str] = set()
    for overlap in overlaps:
        left, right = overlap["left_record_id"], overlap["right_record_id"]
        relation = overlap["relation"]
        if relation in {"conflict", "partial_overlap"}:
            if relation == "conflict":
                conflict_ids.update((left, right))
            # A partial overlap is not a conflict: the longer complete export
            # can be retained while the shorter export is excluded.
        if relation in {"exact", "left_prefix_of_right", "right_prefix_of_left"}:
            exact_or_prefix[left].add(right)
            exact_or_prefix[right].add(left)

    # Connected components of exact/complete-prefix relations.
    components = []
    unseen = set(exact_or_prefix)
    while unseen:
        start = unseen.pop()
        component = {start}
        frontier = [start]
        while frontier:
            current = frontier.pop()
            for neighbour in exact_or_prefix.get(current, set()):
                if neighbour in unseen:
                    unseen.remove(neighbour)
                    component.add(neighbour)
                    frontier.append(neighbour)
        components.append(component)

    decisions = {
        record["record_id"]: {
            "canonical_record_id": record["record_id"],
            "is_canonical": True,
            "deduplication_status": "unique",
            "deduplication_reason": "no exact or prefix overlap detected",
        }
        for record in records
    }
    for component in components:
        candidates = sorted((by_id[item] for item in component), key=record_priority, reverse=True)
        canonical = candidates[0]
        for record in candidates:
            if record["record_id"] == canonical["record_id"]:
                decisions[record["record_id"]].update({
                    "canonical_record_id": canonical["record_id"],
                    "is_canonical": True,
                    "deduplication_status": "canonical_overlap_representative",
                    "deduplication_reason": "highest-priority complete source in exact/prefix component",
                })
            else:
                relation = next((item["relation"] for item in overlaps if {item["left_record_id"], item["right_record_id"]} == {record["record_id"], canonical["record_id"]}), "overlap")
                decisions[record["record_id"]].update({
                    "canonical_record_id": canonical["record_id"],
                    "is_canonical": False,
                    "deduplication_status": "excluded_duplicate_or_partial_export",
                    "deduplication_reason": relation,
                })
    for record_id in conflict_ids:
        decisions[record_id].update({
            "is_canonical": False,
            "deduplication_status": "excluded_conflicting_identity",
            "deduplication_reason": "same_session_identifier_with_non-equivalent_event_stream",
        })
    return decisions
