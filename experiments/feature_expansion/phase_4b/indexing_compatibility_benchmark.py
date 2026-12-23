"""Benchmark frozen timestamp candidate discovery on the approved dev cohort."""
from __future__ import annotations

import itertools
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from phase4b3_common import (  # noqa: E402
    TOLERANCE_MS, event_summary, load_development, measure, pair_record_id,
    raw_event_index, write_json,
)


def exhaustive(ids: list[str]) -> set[tuple[str, str]]:
    return set(itertools.combinations(sorted(ids), 2))


def indexed(summaries: dict[str, dict], tolerance: float = TOLERANCE_MS) -> set[tuple[str, str]]:
    buckets: dict[tuple[str, int], set[str]] = {}
    times: dict[str, list[float]] = {}
    for sid, summary in summaries.items():
        if not summary.get("clock_eligible"):
            continue
        run = str(summary.get("run_id")); times[sid] = list(summary.get("click_times_ms") or [])
        for timestamp in times[sid]:
            bucket = int(float(timestamp) // tolerance)
            for adjacent in (bucket - 1, bucket, bucket + 1):
                buckets.setdefault((run, adjacent), set()).add(sid)
    candidates: set[tuple[str, str]] = set()
    for members in buckets.values():
        for left, right in itertools.combinations(sorted(members), 2):
            if summaries[left].get("run_id") != summaries[right].get("run_id"):
                continue
            if any(abs(a - b) <= tolerance for a in times[left] for b in times[right]):
                candidates.add(tuple(sorted((left, right))))
    return candidates


def main() -> None:
    frame = load_development(); raw, _ = raw_event_index(frame)
    records = frame["record_id"].astype(str).tolist()
    by_record = frame.set_index("record_id").to_dict("index")
    summaries = {}
    for record in records:
        row = by_record[record]
        group = raw[(str(row["dataset"]), str(row["session_id"]))]
        summaries[record] = event_summary(group["rows"])
    all_pairs = exhaustive(records)
    indexed_session_pairs = indexed(summaries)
    indexed_ids = {pair_record_id(*pair) for pair in indexed_session_pairs}
    oof = pd.read_csv(HERE / "phase_4b_2_out_of_fold_predictions.csv")
    oof_ids = set(oof["pair_id"].astype(str))
    positive_ids = set(oof.loc[oof.y_true.astype(int).eq(1), "pair_id"].astype(str))
    rows = []
    for architecture in ("B_genuine_F12", "C_minimal_abs"):
        accepted = set(oof.loc[(oof.candidate == architecture) & oof.y_pred.astype(int).eq(1), "pair_id"].astype(str))
        rows.append({"architecture": architecture, "cohort": "within_fold_OOF", "sessions": len(records), "exhaustive_pairs": len(all_pairs), "indexed_candidates": len(indexed_ids), "candidate_search_reduction": 1 - len(indexed_ids) / len(all_pairs), "positive_pairs": len(positive_ids), "indexed_positive_pairs": len(positive_ids & indexed_ids), "positive_recall": len(positive_ids & indexed_ids) / len(positive_ids), "exhaustive_accepted_edges": len(accepted), "indexed_accepted_edges": len(accepted & indexed_ids), "accepted_edge_retention": len(accepted & indexed_ids) / len(accepted) if accepted else None, "clock_eligible_sessions": sum(bool(x.get("clock_eligible")) for x in summaries.values()), "tolerance_ms": TOLERANCE_MS, "clock_shifted": False, "evaluation_note": "Predictive edge comparison is restricted to the already executed Phase 4B.2 within-fold OOF cohort; cross-fold pair scores were not fabricated."})
    # The frozen statistical temporal rule is independently available in the
    # Phase 3 audit.  Map its session pair endpoints into the current IDs.
    audit = pd.read_csv(HERE.parent / "phase_3/pair_dataset_audit.csv")
    audit["mapped_id"] = [pair_record_id(a, b) for a, b in zip(audit.left_record_id, audit.right_record_id)]
    stat = audit[audit.temporal_clock_eligible.astype(str).str.lower().eq("true")] if "temporal_clock_eligible" in audit else audit
    accepted_stat = set(stat.loc[stat.statistical_temporal.astype(float) >= 0.85, "mapped_id"])
    rows.append({"architecture": "statistical_temporal_frozen", "cohort": "approved_development_pair_audit", "sessions": len(records), "exhaustive_pairs": len(all_pairs), "indexed_candidates": len(indexed_ids), "candidate_search_reduction": 1 - len(indexed_ids) / len(all_pairs), "positive_pairs": int(audit.target.astype(int).sum()), "indexed_positive_pairs": int(sum((audit.target.astype(int).eq(1)) & audit.mapped_id.isin(indexed_ids))), "positive_recall": None, "exhaustive_accepted_edges": len(accepted_stat), "indexed_accepted_edges": len(accepted_stat & indexed_ids), "accepted_edge_retention": len(accepted_stat & indexed_ids) / len(accepted_stat) if accepted_stat else None, "clock_eligible_sessions": sum(bool(x.get("clock_eligible")) for x in summaries.values()), "threshold": 0.85, "tolerance_ms": TOLERANCE_MS, "clock_shifted": False, "evaluation_note": "Frozen statistical scores are read from the Phase 3 development audit; no threshold or timestamps were changed."})
    # Time discovery separately, exactly as a deployment boundary benchmark.
    ex_stats, ex_reps, _, _ = measure(lambda: exhaustive(records))
    ix_stats, ix_reps, _, _ = measure(lambda: indexed(summaries))
    for row in rows:
        row["exhaustive_median_ms"] = ex_stats["median_ms"]; row["indexed_median_ms"] = ix_stats["median_ms"]
        row["discovery_speedup"] = ex_stats["median_ms"] / ix_stats["median_ms"] if ix_stats["median_ms"] else None
    pd.DataFrame(rows).to_csv(HERE / "phase_4b_3_indexing_compatibility.csv", index=False)
    print(f"indexing: {len(indexed_ids)} indexed candidates / {len(all_pairs)} exhaustive pairs")


if __name__ == "__main__":
    main()
