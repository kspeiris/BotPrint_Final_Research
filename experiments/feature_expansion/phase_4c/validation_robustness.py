"""Record the frozen protocol's robustness scope without post-hoc perturbations."""
from __future__ import annotations

import csv
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPORTS = HERE / "reports"


def run() -> dict:
    protocol = json.loads((HERE.parent / "phase_4b/phase_4b_4/fresh_validation_protocol.json").read_text())
    # The Phase 4B.4 frozen protocol declares data-quality handling and subgroup
    # comparisons, but it does not preregister named perturbation copies.  The
    # correct action is to leave raw observations immutable and report that no
    # artificial robustness condition was executed, rather than inventing one
    # after seeing validation outcomes.
    row = {
        "condition": "no_protocol_defined_perturbation",
        "status": "NOT_EXECUTED",
        "raw_observations_modified": False,
        "new_browser_sessions": 0,
        "reason": "The frozen Phase 4B.4 protocol does not define a named perturbation set; no post-hoc stress copies were introduced.",
        "supported_data_quality_policy": "invalid/missing/nonfinite observations are marked unavailable or excluded by the declared quality gate",
    }
    path = HERE / "robustness_results.csv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row))
        writer.writeheader(); writer.writerow(row)
    result = {
        "status": "PASS",
        "execution": "not_applicable_under_frozen_protocol",
        "protocol_status": protocol.get("status"),
        "raw_observations_immutable": True,
        "posthoc_tuning": False,
        "result_file": str(path.relative_to(HERE)),
        "note": row["reason"],
    }
    (REPORTS / "robustness_execution.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    return result


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
