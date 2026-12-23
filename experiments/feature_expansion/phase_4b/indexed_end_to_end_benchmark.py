"""Same-workload exhaustive versus frozen-index end-to-end benchmark."""
from __future__ import annotations

import itertools
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / "phase_3"))
from coordination_grouping import complete_link_groups  # noqa: E402
from phase4b3_common import event_summary, measure, raw_event_index  # noqa: E402
from phase4b4_common import (  # noqa: E402
    CONTRACTS, INDEX_TOLERANCE_MS, MODELS, batch_transform, indexed_session_pairs,
    load_development, write_json,
)


def _pair_ids(ids: list[str]) -> list[tuple[str, str]]:
    return list(itertools.combinations(sorted(ids), 2))


def _matrix(features: dict[str, dict], ids: list[str], pairs: list[tuple[str, str]], key: str) -> np.ndarray:
    positions = {record: index for index, record in enumerate(ids)}
    endpoints = [features[record] for record in ids]
    indexes = [(positions[left], positions[right]) for left, right in pairs]
    return batch_transform(endpoints, indexes, CONTRACTS[key])


def _complete_link(features: dict[str, dict], pair_ids: list[tuple[str, str]], probabilities: np.ndarray, threshold: float) -> int:
    accepted = probabilities >= threshold
    edges = [{"left_record_id": left, "right_record_id": right, "score": 1.0} for (left, right), keep in zip(pair_ids, accepted) if keep]
    if not edges:
        return 0
    return len(complete_link_groups(pd.DataFrame(edges), 0.5))


def run() -> pd.DataFrame:
    frame = load_development(); raw, _ = raw_event_index(frame)
    rows_by_record = frame.set_index("record_id").to_dict("index")
    ids = sorted(frame.record_id.astype(str).tolist())
    oof_index = pd.read_csv(HERE / "phase_4b_4_indexed_oof_comparison.csv")
    outputs = []; repetitions = []
    for candidate, key in (("B_genuine_F12", "B"), ("C_minimal_abs", "C")):
        artifact = joblib.load(MODELS / f"{candidate}.joblib")
        model = artifact["model"]; threshold = float(artifact["threshold"])
        def prepare() -> dict[str, dict]:
            result = {}
            for record in ids:
                row = rows_by_record[record]
                group = raw[(str(row["dataset"]), str(row["session_id"]))]
                from phase4b3_common import selective_f12
                result[record] = selective_f12(group["rows"])
            return result
        prepared = prepare()
        summaries = {}
        for record in ids:
            row = rows_by_record[record]
            group = raw[(str(row["dataset"]), str(row["session_id"]))]
            summaries[record] = event_summary(group["rows"])
        indexed_pairs_set = {tuple(sorted(pair)) for pair in indexed_session_pairs(summaries, INDEX_TOLERANCE_MS)}
        exhaustive_pairs = _pair_ids(ids)
        pair_sets = {"exhaustive": exhaustive_pairs, "indexed": sorted(indexed_pairs_set)}
        for mode, pairs in pair_sets.items():
            selected = [(left, right) for left, right in pairs]
            stage_functions = {
                "raw_event_preparation": prepare,
                "pair_discovery": (lambda mode=mode: _pair_ids(ids) if mode == "exhaustive" else sorted(indexed_pairs_set)),
                "pair_transformation": lambda selected=selected: _matrix(prepared, ids, selected, key),
            }
            matrix = _matrix(prepared, ids, selected, key)
            complete = np.isfinite(matrix).all(axis=1)
            if not complete.all():
                raise RuntimeError(f"nonfinite final {candidate} matrix in {mode} benchmark")
            scaled = model.named_steps["scaler"].transform(pd.DataFrame(matrix, columns=artifact["feature_columns"]))
            positive_index = int(np.flatnonzero(np.asarray(model.classes_) == 1)[0])
            stage_functions["model_inference"] = lambda scaled=scaled: model.named_steps["model"].predict_proba(scaled)[:, positive_index]
            probabilities = model.named_steps["model"].predict_proba(scaled)[:, positive_index]
            stage_functions["threshold_application"] = lambda probabilities=probabilities: probabilities >= threshold
            predictions = probabilities >= threshold
            stage_functions["result_construction"] = lambda: [{"pair_id": f"{left}__{right}", "probability": float(probability), "prediction": int(prediction)} for (left, right), probability, prediction in zip(selected, probabilities, predictions)]
            stage_functions["group_construction_complete_link"] = lambda: _complete_link(prepared, selected, probabilities, threshold)
            for stage, function in stage_functions.items():
                stats, reps, _, _ = measure(function, warmups=3, repetitions=5)
                outputs.append({"candidate": candidate, "mode": mode, "stage": stage, "sessions": len(ids), "pairs_processed": len(selected), "threshold": threshold, "index_tolerance_ms": INDEX_TOLERANCE_MS, "observed_end_to_end": False, **stats})
                repetitions.extend({"candidate": candidate, "mode": mode, "stage": stage, "replicate": index + 1, "elapsed_ms": value} for index, value in enumerate(reps))
            def end_to_end() -> list[dict]:
                features = prepare()
                summaries_local = {}
                for record in ids:
                    row = rows_by_record[record]; group = raw[(str(row["dataset"]), str(row["session_id"]))]
                    summaries_local[record] = event_summary(group["rows"])
                discovered = _pair_ids(ids) if mode == "exhaustive" else sorted(indexed_session_pairs(summaries_local, INDEX_TOLERANCE_MS))
                matrix_local = _matrix(features, ids, discovered, key)
                frame_local = pd.DataFrame(matrix_local, columns=artifact["feature_columns"])
                probabilities_local = model.predict_proba(frame_local)[:, positive_index]
                predictions_local = probabilities_local >= threshold
                return [{"pair_id": f"{left}__{right}", "probability": float(probability), "prediction": int(prediction)} for (left, right), probability, prediction in zip(discovered, probabilities_local, predictions_local)]
            stats, reps, _, _ = measure(end_to_end, warmups=1, repetitions=3)
            outputs.append({"candidate": candidate, "mode": mode, "stage": "end_to_end", "sessions": len(ids), "pairs_processed": len(selected), "threshold": threshold, "index_tolerance_ms": INDEX_TOLERANCE_MS, "observed_end_to_end": True, **stats})
            repetitions.extend({"candidate": candidate, "mode": mode, "stage": "end_to_end", "replicate": index + 1, "elapsed_ms": value} for index, value in enumerate(reps))
    result = pd.DataFrame(outputs)
    result.to_csv(HERE / "phase_4b_4_end_to_end_comparison.csv", index=False)
    pd.DataFrame(repetitions).to_csv(HERE / "phase_4b_4_end_to_end_benchmark_repetitions.csv", index=False)
    summary = []
    for candidate in ("B_genuine_F12", "C_minimal_abs"):
        exhaustive = result[(result["candidate"] == candidate) & (result["mode"] == "exhaustive") & (result["stage"] == "end_to_end")].iloc[0]
        indexed = result[(result["candidate"] == candidate) & (result["mode"] == "indexed") & (result["stage"] == "end_to_end")].iloc[0]
        summary.append({"candidate": candidate, "exhaustive_end_to_end_median_ms": exhaustive.median_ms, "indexed_end_to_end_median_ms": indexed.median_ms, "indexed_divided_by_exhaustive": indexed.median_ms / exhaustive.median_ms, "runtime_savings": exhaustive.median_ms - indexed.median_ms, "indexed_pair_count": int(result[(result["candidate"] == candidate) & (result["mode"] == "indexed") & (result["stage"] == "pair_discovery")]["pairs_processed"].iloc[0]), "exhaustive_pair_count": 44551, "index_overhead_offset_conclusion": "indexed faster" if indexed.median_ms < exhaustive.median_ms else "indexed discovery overhead not offset"})
    pd.DataFrame(summary).to_csv(HERE / "phase_4b_4_performance_efficiency_summary.csv", index=False)
    write_json(HERE / "reports/phase_4b_4_end_to_end_execution.json", {"status": "PASS", "same_workload_sessions": len(ids), "same_models": True, "same_thresholds": True, "raw_extraction": "selective_f12 for B and C", "index_tolerance_ms": INDEX_TOLERANCE_MS, "no_stage_median_sum_used": True, "end_to_end_rows": [row for row in outputs if row["stage"] == "end_to_end"], "summary": summary})
    print(pd.DataFrame(summary).to_string(index=False))
    return result


if __name__ == "__main__":
    run()
