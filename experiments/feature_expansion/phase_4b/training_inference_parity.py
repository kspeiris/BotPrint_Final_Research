"""Standalone parity verification for saved Phase 4B.2 B/C fold models."""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from canonical_feature_transform import CONTRACTS, F12, contract_hash, transform_pair
from grouped_nested_evaluation import (
    CANDIDATES,
    MODELS,
    OUT,
    build_group_manifest,
    build_pairs,
    load_development,
    _finite_mask,
)


def run() -> dict:
    frame = load_development()
    manifest, _ = build_group_manifest(frame)
    pairs = build_pairs(frame, manifest)
    stored = pd.read_csv(OUT / "phase_4b_2_out_of_fold_predictions.csv")
    records = []
    failures = []
    for candidate, contract_key in CANDIDATES.items():
        contract = CONTRACTS[contract_key]
        columns = [f"{'B' if contract_key == 'B' else 'C'}__{name}" for name in contract["pair_inputs"]]
        for fold in range(5):
            path = MODELS / candidate / f"outer_fold_{fold}.joblib"
            artifact = joblib.load(path)
            model = artifact["model"]
            test = pairs[pairs.outer_fold.eq(fold)].copy()
            test = test[_finite_mask(test, columns)]
            observed = stored[stored.candidate.eq(candidate) & stored.outer_fold.eq(fold)].sort_values("pair_id")
            test = test[test.pair_id.isin(observed.pair_id)].sort_values("pair_id")
            observed = observed[observed.pair_id.isin(test.pair_id)].sort_values("pair_id")
            scores = model.predict_proba(test[columns])[:, list(model.classes_).index(1)]
            predictions = (scores >= float(artifact["threshold"])).astype(int)
            score_diff = np.abs(scores - observed.score.to_numpy(dtype=float))
            pred_diff = int(np.count_nonzero(predictions != observed.y_pred.to_numpy(dtype=int)))
            row = {
                "candidate": candidate, "outer_fold": fold,
                "contract_hash_match": artifact["contract_hash"] == contract_hash(contract),
                "feature_order_match": artifact["feature_columns"] == columns,
                "class_order": [int(value) for value in model.classes_],
                "pairs_checked": len(test),
                "max_probability_difference": float(score_diff.max()) if len(score_diff) else 0.0,
                "prediction_mismatch": pred_diff,
                "serialization_parity": bool(len(score_diff) == len(test) and (score_diff <= 1e-12).all() and pred_diff == 0),
            }
            records.append(row)
            if not row["contract_hash_match"] or not row["feature_order_match"] or not row["serialization_parity"]:
                failures.append(row)

    left = frame.iloc[0].to_dict()
    right = frame.iloc[1].to_dict()
    symmetry = {}
    for key in ("B", "C"):
        forward = transform_pair(left, right, CONTRACTS[key])
        reverse = transform_pair(right, left, CONTRACTS[key])
        differences = [abs(forward[name] - reverse[name]) for name in forward if np.isfinite(forward[name]) and np.isfinite(reverse[name])]
        symmetry[key] = {"max_abs_difference": float(max(differences)) if differences else 0.0, "passed": not differences or max(differences) <= 1e-12}
    missing_left = dict(left)
    missing_left[F12[0]] = np.nan
    missing = {}
    for key in ("B", "C"):
        result = transform_pair(missing_left, right, CONTRACTS[key])
        missing[key] = {"dependent_abs_diff_is_nan": bool(np.isnan(result[f"abs_diff__{F12[0]}"])), "passed": bool(np.isnan(result[f"abs_diff__{F12[0]}"]))}

    report = {
        "status": "PASS" if not failures and all(row["passed"] for row in symmetry.values()) and all(row["passed"] for row in missing.values()) else "FAIL",
        "models_checked": len(records), "folds": records, "symmetry": symmetry, "artificial_missing_mutation": missing,
        "note": "The missing mutation is artificial because no approved development session has missing F12/F38 measurements; it is not research data.",
    }
    (OUT / "reports/phase_4b_2_parity.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
