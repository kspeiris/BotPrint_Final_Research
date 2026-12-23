"""Verify and summarize the already executed Phase 4B.2 run/batch OOF."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from phase4b3_common import load_development, write_json  # noqa: E402


def _metrics(group: pd.DataFrame) -> dict[str, float | int]:
    y = group["y_true"].astype(int).to_numpy(); p = group["y_pred"].astype(int).to_numpy()
    tp = int(((y == 1) & (p == 1)).sum()); fp = int(((y == 0) & (p == 1)).sum())
    tn = int(((y == 0) & (p == 0)).sum()); fn = int(((y == 1) & (p == 0)).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    tpr = recall; tnr = tn / (tn + fp) if tn + fp else 0.0
    return {"pairs": len(group), "positive_pairs": int(y.sum()), "tp": tp, "fp": fp, "tn": tn, "fn": fn, "precision": precision, "recall": recall, "f1": f1, "balanced_accuracy": (tpr + tnr) / 2, "fpr": fp / (fp + tn) if fp + tn else 0.0, "fnr": fn / (fn + tp) if fn + tp else 0.0}


def verify_equivalence() -> tuple[dict, pd.DataFrame]:
    frame = load_development()
    manifest = pd.read_csv(HERE / "phase_4b_2_session_manifest.csv")
    oof = pd.read_csv(HERE / "phase_4b_2_out_of_fold_predictions.csv")
    folds = pd.read_csv(HERE / "phase_4b_2_fold_level_results.csv")
    session_to_batch = manifest.set_index("session_id")["batch_id"].astype(str).to_dict()
    session_to_fold = manifest.set_index("session_id")["outer_fold"].astype(int).to_dict()
    checks = []
    rows = []
    for candidate, candidate_rows in oof.groupby("candidate", sort=True):
        for fold, fold_rows in candidate_rows.groupby("outer_fold", sort=True):
            endpoints = set(fold_rows["left_session_id"].astype(str)) | set(fold_rows["right_session_id"].astype(str))
            batches = {session_to_batch.get(s) for s in endpoints}
            folds_seen = {session_to_fold.get(s) for s in endpoints}
            batch_ok = len(batches) == 1 and None not in batches
            fold_ok = folds_seen == {int(fold)}
            frow = folds[(folds.candidate == candidate) & (folds.outer_fold == fold)].iloc[0]
            rows.append({"scope": "batch", "candidate": candidate, "outer_fold": int(fold), "batch_id": next(iter(batches)) if batch_ok else "", "sessions": len(endpoints), "pair_count": len(fold_rows), **_metrics(fold_rows).copy(), "train_test_session_overlap": int(frow.train_test_session_overlap), "selected_threshold": float(frow.selected_threshold), "outer_batch_equivalent": bool(batch_ok and fold_ok and int(frow.train_test_session_overlap) == 0)})
            checks.append(bool(batch_ok and fold_ok and int(frow.train_test_session_overlap) == 0))
        metric_rows = [row for row in rows if row["candidate"] == candidate]
        for metric in ("f1", "balanced_accuracy", "precision", "recall", "fpr", "fnr"):
            values = np.asarray([float(row[metric]) for row in metric_rows])
            rows.append({"scope": "summary", "candidate": candidate, "metric": metric, "mean": float(values.mean()), "sd": float(values.std(ddof=1)), "min": float(values.min()), "max": float(values.max()), "outer_batch_equivalent": True})
    b = oof[oof.candidate == "B_genuine_F12"].sort_values("pair_id")["pair_id"].tolist()
    c = oof[oof.candidate == "C_minimal_abs"].sort_values("pair_id")["pair_id"].tolist()
    fold_batch_count = manifest.groupby("outer_fold")["batch_id"].nunique().to_dict()
    report = {
        "status": "PASS" if all(checks) and b == c else "FAIL",
        "mathematically_equivalent_to_leave_one_batch_out": bool(all(checks) and all(int(v) == 1 for v in fold_batch_count.values())),
        "reason": "Phase 4B.2 used one complete run_id/batch_id collection unit as each outer test fold; its existing OOF is reused, not rerun.",
        "approved_sessions": len(frame), "outer_folds": int(manifest.outer_fold.nunique()),
        "batch_count_by_outer_fold": {str(k): int(v) for k, v in fold_batch_count.items()},
        "candidate_pair_membership_identical": b == c,
        "cross_fold_pairs_not_evaluated": 35760,
        "locked_validation_420_opened": False,
        "phase4_observations_used": False,
    }
    return report, pd.DataFrame(rows)


def main() -> None:
    report, rows = verify_equivalence()
    rows.to_csv(HERE / "phase_4b_3_cross_batch_results.csv", index=False)
    write_json(HERE / "reports/phase_4b_3_batch_equivalence.json", report)
    print(f"cross-batch verification: {report['status']}; equivalent={report['mathematically_equivalent_to_leave_one_batch_out']}")


if __name__ == "__main__":
    main()
