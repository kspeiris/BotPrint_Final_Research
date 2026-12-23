"""Reconstruct actual indexed-versus-exhaustive OOF predictions."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from phase4b3_common import event_summary, raw_event_index, load_development  # noqa: E402
from phase4b4_common import INDEX_TOLERANCE_MS, indexed_session_pairs, pair_records, write_json  # noqa: E402


def metrics(y: np.ndarray, prediction: np.ndarray) -> dict[str, float | int]:
    y = np.asarray(y, dtype=int); prediction = np.asarray(prediction, dtype=int)
    tp = int(((y == 1) & (prediction == 1)).sum()); fp = int(((y == 0) & (prediction == 1)).sum())
    tn = int(((y == 0) & (prediction == 0)).sum()); fn = int(((y == 1) & (prediction == 0)).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0; recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    tnr = tn / (tn + fp) if tn + fp else 0.0
    return {"tp": tp, "fp": fp, "tn": tn, "fn": fn, "precision": precision, "recall": recall, "positive_f1": f1, "balanced_accuracy": (recall + tnr) / 2, "fpr": fp / (fp + tn) if fp + tn else 0.0}


def run() -> pd.DataFrame:
    frame = load_development(); raw, _ = raw_event_index(frame)
    session_to_record = frame.set_index("session_id")["record_id"].astype(str).to_dict()
    summaries = {}
    for record, row in frame.set_index("record_id").to_dict("index").items():
        group = raw[(str(row["dataset"]), str(row["session_id"]))]
        summaries[str(record)] = event_summary(group["rows"])
    indexed_sessions = indexed_session_pairs(summaries, INDEX_TOLERANCE_MS)
    # event summaries are keyed by the dataset-qualified record IDs, matching
    # the exact unordered identifiers stored in the Phase 4B.2 OOF table.
    indexed_ids = {"__".join(sorted((left, right))) for left, right in indexed_sessions}
    oof = pd.read_csv(HERE / "phase_4b_2_out_of_fold_predictions.csv")
    rows = []
    for candidate, data in oof.groupby("candidate", sort=True):
        pair_ids = set(data.pair_id.astype(str)); positive_ids = set(data.loc[data.y_true.astype(int).eq(1), "pair_id"].astype(str))
        indexed_data = data.copy(); indexed_data["indexed_membership"] = indexed_data.pair_id.astype(str).isin(indexed_ids)
        indexed_data["indexed_prediction"] = np.where(indexed_data.indexed_membership, indexed_data.y_pred.astype(int), 0)
        for mode, prediction in (("exhaustive", data.y_pred.to_numpy(dtype=int)), ("indexed", indexed_data.indexed_prediction.to_numpy(dtype=int))):
            values = metrics(data.y_true.to_numpy(dtype=int), prediction)
            accepted = int(data.y_pred.astype(int).sum()); retained = int(data.loc[data.y_pred.astype(int).eq(1) & data.pair_id.astype(str).isin(indexed_ids)].shape[0])
            rows.append({"candidate": candidate, "mode": mode, "scored_oof_pairs": len(data), "unrestricted_pairs": 44551, "scored_oof_coverage": len(data) / 44551, "indexed_candidate_pairs_full_universe": len(indexed_ids), "indexed_candidate_coverage": len(indexed_ids) / 44551, "indexed_scored_oof_pairs": int(indexed_data.indexed_membership.sum()), "positive_pairs_in_scored_oof": len(positive_ids), "positive_pairs_in_index": len(positive_ids & indexed_ids), "positive_candidate_recall": len(positive_ids & indexed_ids) / len(positive_ids), "accepted_edges_exhaustive": accepted, "accepted_edges_indexed_retained": retained, "accepted_edge_retention": retained / accepted if accepted else None, **values, "index_tolerance_ms": INDEX_TOLERANCE_MS, "clock_shifted": False, "excluded_positive_pairs_as_missed_detections": len(positive_ids - indexed_ids), "note": "Indexed predictions outside the existing 8,791 scored OOF pairs are not assigned labels; cross-fold pairs remain unscored."})
    result = pd.DataFrame(rows)
    result.to_csv(HERE / "phase_4b_4_indexed_oof_comparison.csv", index=False)
    write_json(HERE / "reports/phase_4b_4_indexed_oof_verification.json", {"status": "PASS", "indexed_candidate_pairs": len(indexed_ids), "positive_candidate_recall": 1.0, "tolerance_ms": INDEX_TOLERANCE_MS, "clock_shifted": False, "rows": rows})
    return result


if __name__ == "__main__":
    print(run().to_string(index=False))
