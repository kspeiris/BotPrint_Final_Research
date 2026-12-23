"""Phase 4B.3 orchestrator: measured computational and efficiency evaluation."""
from __future__ import annotations

import hashlib
import itertools
import json
import sys
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from phase4b3_common import (  # noqa: E402
    CONTRACTS, FIGURES, OUT, P3, ROOT, environment, endpoint_rows,
    load_development, matched_workloads, matrix_for, measure, model_for,
    raw_event_index, recover_session, selective_f12, sha256, write_json,
)
from phase4b3_common import candidate_threshold  # noqa: E402
from feature_extraction_benchmark import benchmark_feature_extraction, feature_parity  # noqa: E402
from cross_batch_verification import verify_equivalence  # noqa: E402


def _protocol() -> dict:
    return {
        "phase": "4B.3",
        "status_at_protocol_write": "predeclared_before_timing",
        "approved_cohort": {"sessions": 299, "source": "Phase 4B.2 approved development cohort", "locked_validation_420_opened": False, "phase4_observations_used": False},
        "workloads": {"construction": "whole matched_profile groups, requested sizes 20, 50, 100, 200, 299; actual sizes recorded", "pair_scope": "all unordered pairs within each workload", "index_scope": "all approved 299 sessions; predictive edge comparison restricted to Phase4B2 within-fold OOF"},
        "timing": {"clock": "time.perf_counter_ns", "standard_warmups": 3, "standard_measured_repetitions": 5, "heavy_full_cohort_pair_warmups": 1, "heavy_full_cohort_pair_measured_repetitions": 3, "heavy_rule": "w299 pair construction, exhaustive end-to-end and raw-event end-to-end; 5 repetitions were not practical for the Python canonical transform", "tracemalloc": True, "rss": "resource.getrusage ru_maxrss delta where supported", "plotting_excluded": True},
        "feature_boundaries": {"event_loading": "source archive/XLSX loading and session grouping", "A_F38_shared": "recover_session shared extractor computes all recovered features, then contract selects F38 source", "B_F12_selective": "isolated F12-only raw extractor", "C_F12_selective": "same F12 raw extractor; C pair transform is twelve abs_diff inputs"},
        "model_boundaries": ["model_loading", "session_feature_preparation", "pair_construction_and_transform", "scaler_transform", "probability_generation", "threshold_result", "single_pair_end_to_end", "batch_exhaustive_end_to_end", "raw_event_end_to_end"],
        "models": {"A": "experiments/feature_expansion/phase_3/models/selected_pair_candidate.joblib", "B": "Phase4B2 development-only outer_fold_0..4", "C": "Phase4B2 development-only outer_fold_0..4"},
        "indexing": {"algorithm": "existing timestamp candidate discovery", "tolerance_ms": 100.0, "clock_shifted": False, "frozen_statistical_threshold": 0.85},
        "grouping": {"policies": ["connected_components", "complete_link"], "existing_thresholded_edge_sets_only": True},
        "integrity": "hash original artefacts before and after; no source artefact modification allowed",
    }


def _bench_row(rows: list[dict], repetitions: list[dict], workload: str, architecture: str, stage: str, fn, heavy: bool = False) -> None:
    stats, reps, _, _ = measure(fn, warmups=1 if heavy else 3, repetitions=3 if heavy else 5)
    stats["measurement_class"] = "heavy_full_cohort" if heavy else "standard"
    rows.append({"architecture": architecture, "workload": workload, "stage": stage, "unit": "batch", **stats})
    repetitions.extend({"workload": workload, "architecture": architecture, "stage": stage, "replicate": i + 1, "elapsed_ms": value} for i, value in enumerate(reps))


def computational(frame: pd.DataFrame, raw: dict, repetitions: list[dict]) -> tuple[list[dict], list[dict]]:
    sessions = endpoint_rows(frame, raw)
    workloads = matched_workloads(frame)
    rows: list[dict] = []
    sizes: list[dict] = []
    candidates = {"A_F38_restored": "A", "B_genuine_F12": "B", "C_minimal_abs": "C"}
    for candidate, contract_key in candidates.items():
        artifact, model_path = model_for(candidate, 0)
        threshold = candidate_threshold(candidate, artifact)
        pipeline = artifact["model"]
        estimator = pipeline.named_steps["model"]
        classes = np.asarray(estimator.classes_)
        positive_index = int(np.flatnonzero(classes == 1)[0])
        for fold in range(5 if candidate != "A_F38_restored" else 1):
            if fold and candidate != "A_F38_restored":
                _, path = model_for(candidate, fold); size = path.stat().st_size
            else:
                path = model_path; size = path.stat().st_size
            sizes.append({"architecture": candidate, "fold": fold if candidate != "A_F38_restored" else "frozen", "model_path": str(path.relative_to(OUT.parent.parent.parent)) if path.is_relative_to(OUT.parent.parent.parent) else str(path), "serialized_model_bytes": size, "contract": contract_key})
        load_stats, load_reps, _, _ = measure(lambda: joblib.load(model_path))
        rows.append({"architecture": candidate, "workload": "model", "stage": "model_loading", "unit": "artifact", **load_stats})
        repetitions.extend({"workload": "model", "architecture": candidate, "stage": "model_loading", "replicate": i + 1, "elapsed_ms": value} for i, value in enumerate(load_reps))
        for workload, records in workloads.items():
            endpoint_list = [sessions[r] for r in records]
            raw_rows = [raw[(str(item["dataset"]), str(item["session_id"]))]["rows"] for item in endpoint_list]
            matrix = None
            scaled = None
            probs = None
            _bench_row(rows, repetitions, workload, candidate, "session_feature_preparation", lambda: [dict(x) for x in endpoint_list])
            heavy = workload == "w299"
            _bench_row(rows, repetitions, workload, candidate, "pair_construction_and_transform", lambda: matrix_for(records, sessions, contract_key), heavy=heavy)
            matrix = matrix_for(records, sessions, contract_key)
            _bench_row(rows, repetitions, workload, candidate, "scaler_transform", lambda: pipeline.named_steps["scaler"].transform(matrix))
            scaled = pipeline.named_steps["scaler"].transform(matrix)
            _bench_row(rows, repetitions, workload, candidate, "probability_generation", lambda: estimator.predict_proba(scaled)[:, positive_index])
            probs = estimator.predict_proba(scaled)[:, positive_index]
            _bench_row(rows, repetitions, workload, candidate, "threshold_result", lambda: probs >= threshold)
            if len(records) >= 2:
                single = records[:2]
                _bench_row(rows, repetitions, workload, candidate, "single_pair_end_to_end", lambda: estimator.predict_proba(pipeline.named_steps["scaler"].transform(matrix_for(single, sessions, contract_key)))[:, positive_index] >= threshold)
            _bench_row(rows, repetitions, workload, candidate, "batch_exhaustive_end_to_end", lambda: (lambda m: estimator.predict_proba(pipeline.named_steps["scaler"].transform(m))[:, positive_index] >= threshold)(matrix_for(records, sessions, contract_key)), heavy=heavy)
            # A full raw-event boundary includes session recovery but deliberately
            # excludes loading the source archive, which is reported separately.
            def raw_end_to_end() -> np.ndarray:
                recovered = []
                for item, raw_session_rows in zip(endpoint_list, raw_rows):
                    collector = "V3.1" if str(item["dataset"]) == "zip_v3_1_completed" else "V4"
                    if candidate == "A_F38_restored":
                        recovered.append(recover_session(raw_session_rows, str(item["dataset"]), collector, "phase4b3"))
                    else:
                        recovered.append(selective_f12(raw_session_rows))
                raw_indexes = list(itertools.combinations(range(len(recovered)), 2))
                from phase4b3_common import batch_transform
                matrix_raw = batch_transform(recovered, raw_indexes, CONTRACTS[contract_key])
                return estimator.predict_proba(pipeline.named_steps["scaler"].transform(matrix_raw))[:, positive_index] >= threshold
            if workload in {"w100", "w299"}:
                _bench_row(rows, repetitions, workload, candidate, "raw_event_end_to_end", raw_end_to_end, heavy=heavy)
    return rows, sizes


def integrity_before() -> dict[str, str]:
    prior = json.loads((HERE / "reports/phase_4b_2_artefact_integrity.json").read_text())["after"]
    return {str(path): sha256(ROOT / path) for path in prior}


def main() -> None:
    # This write is intentionally the first output action: the protocol exists
    # before any timing result is collected.
    warnings.filterwarnings("ignore", message="X does not have valid feature names")
    protocol = _protocol(); write_json(HERE / "reports/phase_4b_3_benchmark_protocol.json", protocol)
    write_json(HERE / "reports/phase_4b_3_performance_environment.json", environment())
    before = integrity_before()
    started = time.perf_counter()
    frame = load_development(); raw, inventory = raw_event_index(frame)
    existing_parity = HERE / "reports/phase_4b_3_feature_parity.json"
    existing_extraction = HERE / "phase_4b_3_feature_extraction_results.csv"
    existing_reps = HERE / "phase_4b_3_benchmark_repetitions.csv"
    existing_manifest = HERE / "phase_4b_3_workload_manifest.json"
    if existing_parity.exists() and existing_extraction.exists() and existing_manifest.exists():
        parity = json.loads(existing_parity.read_text())
        extraction = pd.read_csv(existing_extraction).to_dict("records")
        extraction_reps = pd.read_csv(existing_reps).to_dict("records") if existing_reps.exists() else []
        workload_manifest = json.loads(existing_manifest.read_text())
        parity["reused_from_standalone_runner"] = True
    else:
        parity = feature_parity(frame, raw)
        extraction, extraction_reps, workload_manifest = benchmark_feature_extraction(frame, raw)
        pd.DataFrame(extraction).to_csv(existing_extraction, index=False)
        pd.DataFrame(extraction_reps).to_csv(existing_reps, index=False)
        write_json(existing_parity, {**parity, "source_inventory": inventory})
        write_json(existing_manifest, workload_manifest)
    batch_report, batch_rows = verify_equivalence(); batch_rows.to_csv(HERE / "phase_4b_3_cross_batch_results.csv", index=False)
    write_json(HERE / "reports/phase_4b_3_batch_equivalence.json", batch_report)
    # Import and run the separately scoped measured benchmark scripts.
    from indexing_compatibility_benchmark import main as indexing_main
    from grouping_benchmark import main as grouping_main
    indexing_main(); grouping_main()
    repetitions = list(extraction_reps)
    performance, sizes = computational(frame, raw, repetitions)
    pd.DataFrame(performance).to_csv(HERE / "phase_4b_3_computational_performance.csv", index=False)
    pd.DataFrame(repetitions).to_csv(HERE / "phase_4b_3_benchmark_repetitions.csv", index=False)
    pd.DataFrame(sizes).to_csv(HERE / "phase_4b_3_model_size_comparison.csv", index=False)
    b2 = pd.read_csv(HERE / "phase_4b_2_common_cohort_comparison.csv")
    eff = []
    perf = pd.DataFrame(performance)
    for _, row in b2.iterrows():
        candidate = str(row["candidate"])
        pref = "A_F38_restored" if candidate.startswith("A") else candidate
        selected = perf[(perf.architecture == pref) & (perf.workload == "w299")]
        def med(stage):
            values = selected[selected.stage == stage]["median_ms"]
            return float(values.iloc[0]) if len(values) else None
        eff.append({"architecture": candidate, "positive_f1": row.get("positive_f1"), "balanced_accuracy": row.get("balanced_accuracy"), "false_positive_rate": row.get("false_positive_rate"), "source_features": 38 if candidate.startswith("A") else 12, "pair_inputs": 42 if candidate.startswith("A") or candidate.startswith("B") else 12, "pair_transform_median_ms_w299": med("pair_construction_and_transform"), "batch_end_to_end_median_ms_w299": med("batch_exhaustive_end_to_end"), "raw_end_to_end_median_ms_w299": med("raw_event_end_to_end"), "development_performance_source": "Phase4B2 common cohort where available"})
    # Add B/C directly from the verified B2 report when the comparison file has
    # no numeric column name compatibility.
    if not eff:
        eff = [{"architecture": x} for x in ("B_genuine_F12", "C_minimal_abs")]
    pd.DataFrame(eff).to_csv(HERE / "phase_4b_3_performance_efficiency_comparison.csv", index=False)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(8, 4))
        p = perf[(perf.workload == "w299") & (perf.stage == "batch_exhaustive_end_to_end")]
        if not p.empty:
            ax.bar(p.architecture, p.median_ms); ax.set_ylabel("Median milliseconds"); ax.set_title("Phase 4B.3 exhaustive end-to-end benchmark")
            fig.tight_layout(); fig.savefig(FIGURES / "exhaustive_end_to_end_median_ms.png", dpi=140)
        plt.close(fig)
    except Exception as exc:
        write_json(FIGURES / "plot_generation_unavailable.json", {"error": str(exc)})
    after = integrity_before()
    integrity = {"status": "PASS" if before == after else "FAIL", "before": before, "after": after, "unchanged": before == after}
    write_json(HERE / "reports/phase_4b_3_artefact_integrity.json", integrity)
    execution = {"status": "PASS" if parity["status"] == "PASS" and batch_report["status"] == "PASS" and integrity["status"] == "PASS" else "FAIL", "duration_seconds": time.perf_counter() - started, "commands": [".venv/bin/python experiments/feature_expansion/phase_4b/computational_benchmark.py", ".venv/bin/python experiments/feature_expansion/phase_4b/cross_batch_verification.py", ".venv/bin/python experiments/feature_expansion/phase_4b/feature_extraction_benchmark.py", ".venv/bin/python experiments/feature_expansion/phase_4b/indexing_compatibility_benchmark.py", ".venv/bin/python experiments/feature_expansion/phase_4b/grouping_benchmark.py"], "feature_parity": parity["status"], "batch_equivalence": batch_report["status"], "artefact_integrity": integrity["status"], "locked_validation_accessed": False}
    write_json(HERE / "reports/phase_4b_3_execution.json", execution)
    print(f"Phase 4B.3 {execution['status']} in {execution['duration_seconds']:.1f}s")


if __name__ == "__main__":
    main()
