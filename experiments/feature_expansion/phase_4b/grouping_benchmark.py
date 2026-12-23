"""Benchmark the existing connected-component and complete-link policies."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / "phase_3"))
from phase4b3_common import load_development, measure  # noqa: E402
from coordination_grouping import connected_components, complete_link_groups  # noqa: E402


def main() -> None:
    frame = load_development()
    oof = pd.read_csv(HERE / "phase_4b_2_out_of_fold_predictions.csv")
    lookup = frame.set_index("session_id")["record_id"].astype(str).to_dict()
    rows = []
    for architecture, group in oof.groupby("candidate", sort=True):
        accepted = group[group.y_pred.astype(int).eq(1)].copy()
        accepted["left_record_id"] = accepted.left_session_id.map(lookup)
        accepted["right_record_id"] = accepted.right_session_id.map(lookup)
        accepted["score"] = 1.0  # preserves the already thresholded OOF edge set
        for method, fn in (("connected_components", connected_components), ("complete_link", complete_link_groups)):
            stats, reps, _, _ = measure(lambda: fn(accepted[["left_record_id", "right_record_id", "score"]], 0.5))
            groups = fn(accepted[["left_record_id", "right_record_id", "score"]], 0.5)
            rows.append({"architecture": architecture, "cohort": "within_fold_OOF", "method": method, "input_sessions": int(frame.shape[0]), "accepted_edges": len(accepted), "predicted_groups": len(groups), "group_sizes": ";".join(map(str, sorted((len(x) for x in groups), reverse=True))), "threshold": 0.5, "score_source": "Phase 4B.2 y_pred using each fold's inner-selected threshold; score reset to 1 only to preserve accepted-edge membership", **stats})
    audit = pd.read_csv(HERE.parent / "phase_3/pair_dataset_audit.csv")
    stat = audit[audit.statistical_temporal.astype(float) >= 0.85].copy()
    stat = stat.rename(columns={"left_record_id": "left_record_id", "right_record_id": "right_record_id"})
    stat["score"] = stat.statistical_temporal.astype(float)
    for method, fn in (("connected_components", connected_components), ("complete_link", complete_link_groups)):
        stats, reps, _, _ = measure(lambda: fn(stat[["left_record_id", "right_record_id", "score"]], 0.85))
        groups = fn(stat[["left_record_id", "right_record_id", "score"]], 0.85)
        rows.append({"architecture": "statistical_temporal_frozen", "cohort": "phase3_development_pair_audit", "method": method, "input_sessions": int(frame.shape[0]), "accepted_edges": len(stat), "predicted_groups": len(groups), "group_sizes": ";".join(map(str, sorted((len(x) for x in groups), reverse=True))), "threshold": 0.85, "score_source": "frozen Phase 3 statistical_temporal >= 0.85", **stats})
    pd.DataFrame(rows).to_csv(HERE / "phase_4b_3_grouping_performance.csv", index=False)
    print(f"grouping benchmark: {len(rows)} rows")


if __name__ == "__main__":
    main()
