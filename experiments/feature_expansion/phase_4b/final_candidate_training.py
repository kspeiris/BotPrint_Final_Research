"""Fit the final development-only B/C pipelines for Phase 4C preparation.

This script never reads the locked validation cohort or Phase 4 observations.
It uses the already executed Phase 4B.2 grouped OOF/search artefacts for
development-only hyperparameter and threshold selection, then refits only the
selected configuration on all 299 approved development sessions.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from phase4b4_common import (  # noqa: E402
    C_VALUES, CLASS_WEIGHTS, CONTRACTS, FROZEN_STATUS, MODELS, OUT, REPORTS,
    SEED, THRESHOLDS, contract_matrix, contract_hash, environment, fit_function,
    integrity_snapshot, load_development, pair_records, write_json,
)


def _select_final_configuration(search: pd.DataFrame, candidate: str) -> tuple[dict, pd.DataFrame]:
    data = search[search.candidate.eq(candidate)].copy()
    data["class_weight_key"] = data["class_weight"].fillna("none").astype(str)
    grouped = data.groupby(["C", "class_weight_key", "threshold"], as_index=False).agg(
        mean_inner_positive_f1=("inner_positive_f1", "mean"),
        mean_inner_false_positive_rate=("inner_false_positive_rate", "mean"),
        mean_inner_positive_recall=("inner_positive_recall", "mean"),
        mean_inner_balanced_accuracy=("inner_balanced_accuracy", "mean"),
        outer_folds=("outer_fold", "nunique"),
    )
    if int(grouped.outer_folds.max()) != 5:
        raise RuntimeError(f"Development search does not cover all five folds for {candidate}")
    # This is the declared Phase 4B.2 objective/tie-break order applied to the
    # pooled inner development evidence, not a fresh-validation selection.
    grouped["_none_preference"] = grouped.class_weight_key.eq("none").astype(int)
    grouped = grouped.sort_values(
        ["mean_inner_positive_f1", "mean_inner_false_positive_rate", "mean_inner_positive_recall", "mean_inner_balanced_accuracy", "_none_preference", "threshold", "C"],
        ascending=[False, True, False, False, False, True, True], kind="mergesort",
    ).reset_index(drop=True)
    selected = grouped.iloc[0].to_dict()
    selected["class_weight"] = None if selected["class_weight_key"] == "none" else selected["class_weight_key"]
    selected["candidate"] = candidate
    selected["selection_scope"] = "all five Phase4B.2 grouped inner-development search summaries"
    return selected, grouped


def run() -> dict:
    started = time.perf_counter()
    frame = load_development()
    records, pairs, pair_frame = pair_records(frame)
    if len(pairs) != 44551 or int(pair_frame.target.sum()) != 300:
        raise RuntimeError("Final training pair universe is not the verified 44,551/300 cohort")
    search = pd.read_csv(HERE / "phase_4b_2_hyperparameter_search.csv")
    oof = pd.read_csv(HERE / "phase_4b_2_out_of_fold_predictions.csv")
    if len(oof) != 17582 or oof.pair_id.nunique() != 8791:
        raise RuntimeError("Phase 4B.2 OOF artefact does not contain the verified 8,791-pair common cohort")
    inner_prevalence = 300 / 8791
    full_prevalence = 300 / 44551
    selections = {}
    selection_tables = {}
    training_rows = []
    for candidate, key in (("B_genuine_F12", "B"), ("C_minimal_abs", "C")):
        selected, table = _select_final_configuration(search, candidate)
        selections[candidate] = selected; selection_tables[candidate] = table
        matrix, columns = contract_matrix(records, pairs, key)
        if not np.isfinite(matrix).all():
            raise RuntimeError(f"Nonfinite final {candidate} pair inputs")
        X = pd.DataFrame(matrix, columns=columns, dtype=np.float64)
        y = pair_frame.target.to_numpy(dtype=int)
        model = fit_function(key)(X, y, float(selected["C"]), selected["class_weight"], SEED + (0 if key == "B" else 100))
        model_path = MODELS / f"{candidate}.joblib"
        artifact = {
            "status": FROZEN_STATUS,
            "candidate": candidate, "contract_key": key, "contract_hash": contract_hash(CONTRACTS[key]),
            "source_features": CONTRACTS[key]["session_source_features"], "feature_columns": columns,
            "selected_C": float(selected["C"]), "selected_class_weight": selected["class_weight"],
            "threshold": float(selected["threshold"]), "seed": SEED + (0 if key == "B" else 100),
            "training_cohort": "Phase 2A development_eligible zip_v3_1_completed + zip_v4_completed",
            "training_sessions": len(frame), "training_pairs": len(pair_frame), "training_positive_pairs": int(y.sum()), "training_negative_pairs": int((y == 0).sum()),
            "development_oof_pairs_for_selection": 8791, "development_oof_positive_pairs": 300,
            "within_fold_selection_prevalence": inner_prevalence, "full_training_pair_prevalence": full_prevalence,
            "model": model,
        }
        joblib.dump(artifact, model_path)
        training_rows.append({"candidate": candidate, "contract_key": key, "model_path": str(model_path.relative_to(HERE)), "training_sessions": len(frame), "training_pairs": len(pair_frame), "positive_pairs": int(y.sum()), "negative_pairs": int((y == 0).sum()), "selected_C": float(selected["C"]), "selected_class_weight": selected["class_weight"] or "none", "threshold": float(selected["threshold"]), "contract_hash": artifact["contract_hash"], "serialized_bytes": model_path.stat().st_size})
    pd.DataFrame(training_rows).to_csv(OUT / "phase_4b_4_final_training_manifest.csv", index=False)
    for candidate, table in selection_tables.items():
        table.to_csv(OUT / f"phase_4b_4_{'B' if candidate.startswith('B') else 'C'}_selection_search.csv", index=False)
    oof.to_csv(OUT / "phase_4b_4_development_oof_predictions.csv", index=False)
    manifest = {"status": "PASS", "training_rows": training_rows, "selection_rule": "mean pooled inner positive F1 across five grouped outer searches; lower mean FPR; higher mean recall; higher balanced accuracy; deterministic none-weight, lower threshold and lower C tie-breaks", "development_oof_predictions_reused": True, "locked_validation_420_opened": False, "phase4_observations_used": False, "within_fold_selection_prevalence": inner_prevalence, "full_training_pair_prevalence": full_prevalence, "prevalence_difference": full_prevalence - inner_prevalence, "note": "The final refit is not independently evaluated; its fitted probabilities may be affected by class weighting and prevalence shift, so Phase4C thresholds are frozen operating points rather than recalibrated on validation data.", "duration_seconds": time.perf_counter() - started}
    write_json(OUT / "phase_4b_4_final_training_manifest.json", manifest)
    write_json(OUT / "phase_4b_4_candidate_selection.json", {"status": "PASS", "primary_candidate": "B_genuine_F12", "compact_baseline": "C_minimal_abs", "original_contract_reference": "A_F38_restored", "selections": selections, "decision_basis": ["B higher pooled positive F1", "B higher recall", "B lower FPR", "B lower batch F1 SD", "B/C share F12 source measurements", "C retained as compact baseline"], "not_independently_validated": True, "not_for_deployment": True})
    print(json.dumps({"status": "PASS", "duration_seconds": manifest["duration_seconds"], "selected": {key: {k: value for k, value in row.items() if k in ("C", "class_weight", "threshold", "mean_inner_positive_f1")} for key, row in selections.items()}}, indent=2, default=str))
    return manifest


if __name__ == "__main__":
    run()
