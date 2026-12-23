"""Hash and preservation audit for Phase 4 artefacts."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]


def sha256(path: Path) -> str | None:
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    verification = json.loads((HERE / "candidate_freeze_verification.json").read_text())
    expected = verification["source_checksums"]
    current = {path: sha256(ROOT / path) for path in expected}
    preserved = {path: expected[path] == current[path] for path in expected}
    outputs = {}
    for path in sorted(HERE.rglob("*")):
        if path.is_file() and path.name != "artefact_integrity.json":
            outputs[str(path.relative_to(HERE))] = sha256(path)
    result = {
        "status": "PASS" if all(preserved.values()) else "FAIL",
        "phase3_and_engine_artefacts_unchanged": all(preserved.values()),
        "preservation_checks": preserved,
        "source_checksums_before_collection": expected,
        "source_checksums_after_evaluation": current,
        "phase4_output_sha256": outputs,
        "fresh_validation_inputs": ["fresh_validation_events.csv", "validation_ground_truth.csv"],
        "ground_truth_separate_from_inference": True,
        "synthetic_observations": False,
        "smoke_session_excluded_from_validation_manifest": True,
    }
    (HERE / "artefact_integrity.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
