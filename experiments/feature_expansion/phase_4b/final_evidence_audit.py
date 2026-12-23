"""Audit the actual Phase 4B.1-4B.4 development artefacts."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from phase4b4_common import CONTRACTS, contract_hash, integrity_snapshot, load_development, write_json  # noqa: E402


def run() -> dict:
    frame = load_development()
    oof = pd.read_csv(HERE / "phase_4b_2_out_of_fold_predictions.csv")
    fold = pd.read_csv(HERE / "phase_4b_2_fold_level_results.csv")
    manifest = pd.read_csv(HERE / "phase_4b_2_session_manifest.csv")
    indexed = pd.read_csv(HERE / "phase_4b_4_indexed_oof_comparison.csv")
    b_pairs = set(oof.loc[oof.candidate.eq("B_genuine_F12"), "pair_id"])
    c_pairs = set(oof.loc[oof.candidate.eq("C_minimal_abs"), "pair_id"])
    report3 = json.loads((HERE / "reports/phase_4b_3_batch_equivalence.json").read_text())
    protocol2 = json.loads((HERE / "reports/phase_4b_2_experimental_protocol.json").read_text())
    parity3 = json.loads((HERE / "reports/phase_4b_3_feature_parity.json").read_text())
    integrity3 = json.loads((HERE / "reports/phase_4b_3_artefact_integrity.json").read_text())
    freeze = json.loads((HERE / "phase_4b_4_candidate_freeze.json").read_text())
    checks = {
        "approved_sessions_299": len(frame) == 299,
        "unrestricted_pairs_44551": protocol2.get("approved_cohort", {}).get("unrestricted_pairs") == 44551,
        "unrestricted_positive_pairs_300": protocol2.get("approved_cohort", {}).get("positive_pairs") == 300,
        "valid_within_fold_oof_8791": int(oof.pair_id.nunique()) == 8791,
        "cross_fold_pairs_excluded_35760": report3.get("cross_fold_pairs_not_evaluated") == 35760,
        "exact_common_cohort_membership": b_pairs == c_pairs,
        "zero_prohibited_session_overlap": int(fold.train_test_session_overlap.max()) == 0,
        "leave_one_batch_out_equivalence": report3.get("mathematically_equivalent_to_leave_one_batch_out") is True,
        "canonical_contract_hashes": all(contract_hash(CONTRACTS[key]) == freeze["candidates"][candidate]["contract_hash"] for key, candidate in (("B", "B_genuine_F12"), ("C", "C_minimal_abs"))),
        "raw_event_extraction_parity": parity3.get("raw_event_to_session_parity") is True,
        "benchmark_workload_manifest_exists": (HERE / "phase_4b_3_workload_manifest.json").exists(),
        "phase4b3_integrity_pass": integrity3.get("status") == "PASS" and integrity3.get("unchanged") is True,
        "indexed_oof_actual_rows": set(indexed["mode"].astype(str)) == {"exhaustive", "indexed"} and len(indexed) == 4,
        "final_freeze_status": freeze.get("status") == "frozen_for_fresh_independent_validation_not_for_deployment",
        "final_models_exist": all((HERE / freeze["candidates"][candidate]["model_path"]).exists() for candidate in ("B_genuine_F12", "C_minimal_abs")),
    }
    pooled = pd.read_csv(HERE / "phase_4b_2_common_cohort_comparison.csv")[["candidate", "positive_f1", "positive_recall", "false_positive_rate"]].to_dict("records")
    batch = pd.read_csv(HERE / "phase_4b_3_cross_batch_results.csv")
    batch_summary = batch[batch.scope.eq("summary")][["candidate", "metric", "mean", "sd", "min", "max"]].to_dict("records")
    report = {"status": "PASS" if all(checks.values()) else "FAIL", "checks": checks, "pooled_oof_metrics": pooled, "batch_mean_metrics": batch_summary, "distinction": "Pooled OOF metrics and mean batch metrics are reported separately; batch summary is not treated as a new independent experiment.", "locked_validation_420_opened": False, "phase4_observations_used": False}
    write_json(HERE / "reports/phase_4b_4_evidence_audit.json", report)
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    run()
