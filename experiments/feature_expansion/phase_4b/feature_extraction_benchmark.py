"""Phase 4B.3 raw-event loading, feature extraction and parity benchmark."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from phase4b3_common import (  # noqa: E402
    CONTRACTS, F12, F38, EXP, endpoint_rows, load_development, matched_workloads,
    measure, raw_event_index, recover_session, selective_f12, write_json,
)


def feature_parity(frame: pd.DataFrame, raw: dict[tuple[str, str], dict[str, Any]]) -> dict[str, Any]:
    session_rows = endpoint_rows(frame, raw)
    rows = []
    missing_raw = []
    mismatches = {"shared_f12": 0, "shared_f38": 0, "selective_f12": 0}
    max_error = {key: 0.0 for key in mismatches}
    for item in frame.to_dict("records"):
        record_id = str(item["record_id"])
        group = raw.get((str(item["dataset"]), str(item["session_id"])))
        if group is None:
            missing_raw.append(record_id)
            continue
        recovered = recover_session(group["rows"], group["dataset"], group["collector"], group["source"])
        selective = selective_f12(group["rows"])
        for label, names, produced in (("shared_f12", F12, recovered), ("shared_f38", F38, recovered), ("selective_f12", F12, selective)):
            for name in names:
                left = item.get(name); right = produced.get(name)
                try:
                    if pd.isna(left) and right is None:
                        continue
                    if pd.isna(left) and pd.isna(right):
                        continue
                    err = abs(float(left) - float(right))
                except (TypeError, ValueError):
                    err = 0.0 if str(left) == str(right) else float("inf")
                if not np.isfinite(err) or err > 1e-9:
                    mismatches[label] += 1
                if np.isfinite(err):
                    max_error[label] = max(max_error[label], float(err))
        rows.append({"record_id": record_id, "dataset": item["dataset"], "shared_f12_checked": True, "shared_f38_checked": True, "selective_f12_checked": True})
    dependencies = {
        "A_F38_restored": {"raw_event_features": F38, "pair_inputs": len(CONTRACTS["A"]["pair_inputs"]), "extractor": "recover_session computes shared all-feature recovery; F38 source contract selected after extraction"},
        "B_genuine_F12": {"raw_event_features": F12, "pair_inputs": len(CONTRACTS["B"]["pair_inputs"]), "extractor": "isolated selective_f12 for this benchmark; canonical F12 contract"},
        "C_minimal_abs": {"raw_event_features": F12, "pair_inputs": len(CONTRACTS["C"]["pair_inputs"]), "extractor": "isolated selective_f12 for this benchmark; pair transform retains only twelve abs_diff inputs"},
    }
    passed = not missing_raw and not any(mismatches.values())
    return {"status": "PASS" if passed else "FAIL", "sessions_expected": len(frame), "sessions_checked": len(rows), "missing_raw_sessions": missing_raw, "mismatch_counts": mismatches, "max_absolute_error": max_error, "tolerance": 1e-9, "dependency_registry": dependencies, "raw_event_to_session_parity": passed}


def _load_selected(ids: list[str], frame: pd.DataFrame, raw: dict[tuple[str, str], dict[str, Any]]) -> list[dict[str, Any]]:
    lookup = frame.set_index("record_id").to_dict("index")
    return [raw[(str(lookup[record]["dataset"]), str(lookup[record]["session_id"]))]["rows"] for record in ids]


def benchmark_feature_extraction(frame: pd.DataFrame, raw: dict[tuple[str, str], dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    workloads = matched_workloads(frame)
    summary_rows: list[dict[str, Any]] = []
    repetition_rows: list[dict[str, Any]] = []
    workload_manifest = []
    for workload, records in workloads.items():
        rows = _load_selected(records, frame, raw)
        workload_manifest.append({"workload": workload, "requested_sessions": int(workload[1:]), "actual_sessions": len(records), "record_ids": records, "pair_count": len(records) * (len(records) - 1) // 2})
        loaders = {"raw_event_loading": lambda: _load_selected(records, frame, raw)}
        for stage, fn in loaders.items():
            stats, reps, _, _ = measure(fn)
            summary_rows.append({"workload": workload, "architecture": "all", "stage": stage, "sessions": len(records), "pair_count": len(records) * (len(records) - 1) // 2, **stats})
            repetition_rows.extend({"workload": workload, "architecture": "all", "stage": stage, "replicate": i + 1, "elapsed_ms": value} for i, value in enumerate(reps))
        for architecture, extractor in (("A_F38_shared", lambda r: recover_session(r, "benchmark", "V4", "phase4b3")), ("B_F12_selective", selective_f12), ("C_F12_selective", selective_f12)):
            stats, reps, _, _ = measure(lambda: [extractor(r) for r in rows])
            summary_rows.append({"workload": workload, "architecture": architecture, "stage": "session_feature_extraction", "sessions": len(records), "pair_count": len(records) * (len(records) - 1) // 2, **stats})
            repetition_rows.extend({"workload": workload, "architecture": architecture, "stage": "session_feature_extraction", "replicate": i + 1, "elapsed_ms": value} for i, value in enumerate(reps))
    return summary_rows, repetition_rows, {"workloads": workload_manifest, "extractor_scope": {"A_F38_shared": "shared recover_session computes all recovered features before F38 selection", "B_F12_selective": "isolated F12-only raw extractor", "C_F12_selective": "same isolated F12-only raw extractor; C differs at pair transformation"}}


def main() -> None:
    frame = load_development(); raw, inventory = raw_event_index(frame)
    parity = feature_parity(frame, raw)
    summary, reps, manifest = benchmark_feature_extraction(frame, raw)
    pd.DataFrame(summary).to_csv(HERE / "phase_4b_3_feature_extraction_results.csv", index=False)
    pd.DataFrame(reps).to_csv(HERE / "phase_4b_3_benchmark_repetitions.csv", index=False)
    write_json(HERE / "reports/phase_4b_3_feature_parity.json", {**parity, "source_inventory": inventory})
    write_json(HERE / "phase_4b_3_workload_manifest.json", manifest)
    print(f"feature extraction benchmark: {len(summary)} summaries; parity={parity['status']}")


if __name__ == "__main__":
    main()
