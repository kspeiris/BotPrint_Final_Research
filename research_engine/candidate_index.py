"""Observable temporal candidate discovery for the experimental engine."""
from __future__ import annotations

from collections import defaultdict
from itertools import combinations

from .v31 import parse_timestamp


def event_times(events, event_type="click"):
    return sorted(value for event in events
                  if event.get("EventType", "").lower() == event_type
                  if (value := parse_timestamp(event.get("Timestamp"))) is not None)


def discover_temporal_candidates(records, tolerance_ms=100.0, event_type="click"):
    """Return session-index pairs with at least one indexed event coincidence.

    The index uses time buckets and neighbouring buckets. It only creates
    candidates from observable timestamps. It does not use labels, groups,
    seeds or task metadata.
    """
    if tolerance_ms <= 0:
        raise ValueError("tolerance_ms must be positive")
    buckets = defaultdict(set)
    times = {}
    width = float(tolerance_ms)
    for index, record in enumerate(records):
        values = event_times(record["events"], event_type)
        times[index] = values
        for value in values:
            bucket = int(value // width)
            for neighbour in (bucket - 1, bucket, bucket + 1):
                buckets[neighbour].add(index)
    candidates = set()
    for index, values in times.items():
        possible = set()
        for value in values:
            possible.update(buckets[int(value // width)])
        for other in possible:
            if other <= index:
                continue
            if any(abs(left - right) <= width for left in values for right in times[other]):
                candidates.add((index, other))
    return sorted(candidates)


def exhaustive_pairs(count):
    return list(combinations(range(count), 2))


def candidate_recall(candidates, truth_pairs):
    truth = set(truth_pairs)
    return len(truth.intersection(candidates)) / len(truth) if truth else None
