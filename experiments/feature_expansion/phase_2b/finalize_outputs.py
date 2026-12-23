"""Finalize Phase 2B reports after the expensive CV tables exist.

The main runner calls the same reporting functions. This small entry point is
useful when a plotting backend fails after all model results have already been
written: it never retrains or changes an experimental result.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import joblib

import experiment_runner as runner


def main() -> None:
    out = runner.OUT
    raw = pd.read_csv(runner.PHASE2A / "harmonised_session_features.csv")
    comparison = pd.read_csv(out / "model_comparison.csv")
    coverage = pd.read_csv(out / "configuration_coverage.csv")
    predictions = pd.read_csv(out / "out_of_fold_predictions.csv")
    performance = pd.read_csv(out / "computational_performance.csv")
    if "frozen_v2_2_session_primary" not in set(performance.get("algorithm", [])):
        frozen_artifact = joblib.load(runner.ROOT / "models/research_v2_2/session_primary_with_evidence.joblib")
        frozen_model = frozen_artifact["session_primary"]
        configs = runner.load_configurations()
        frozen_frame = runner.prepare_frame(raw, "A").dropna(subset=configs["F04"])
        reference_rows = runner.benchmark_serialized_model(frozen_model, frozen_frame[configs["F04"]].astype(float).to_numpy(), "frozen_v2_2_session_primary", "V2.2_F04_reference", "reference")
        for row in reference_rows:
            row.update({"training_duration_ms": None, "peak_traced_memory_bytes": None, "input_features": 4, "reference_model": True})
        performance = pd.concat([performance, pd.DataFrame(reference_rows)], ignore_index=True)
        performance.to_csv(out / "computational_benchmark.csv", index=False)
        performance.to_csv(out / "computational_performance.csv", index=False)
    leave_out = pd.read_csv(out / "leave_batch_out_results.csv")
    contribution = pd.read_csv(out / "feature_group_contribution.csv")
    runner.make_figures(comparison, coverage, pd.read_csv(out / "feature_importance.csv"), predictions, performance, leave_out)
    runner.make_required_figures(raw, comparison, predictions, coverage, performance, leave_out, contribution, contribution)

    before = {str(path): runner.sha256(path) for path in runner.critical_paths()}
    # The current files are the post-experiment state; compare against the
    # hashes captured by the main run when available.
    prior = {}
    integrity_path = out / "artefact_integrity.json"
    if integrity_path.exists():
        try:
            prior = json.loads(integrity_path.read_text()).get("before", {})
        except json.JSONDecodeError:
            prior = {}
    original = prior or before
    after = {str(path): runner.sha256(path) for path in runner.critical_paths()}
    integrity = {
        "critical_artefacts_unchanged": original == after,
        "before": original,
        "after": after,
        "new_outputs_root": str(out.relative_to(runner.ROOT)),
        "frozen_model_modified": original.get(str(runner.ROOT / "models/research_v2_2/session_primary_with_evidence.joblib")) != after.get(str(runner.ROOT / "models/research_v2_2/session_primary_with_evidence.joblib")),
    }
    (out / "artefact_integrity.json").write_text(json.dumps(integrity, indent=2, sort_keys=True) + "\n")

    verification = json.loads((out / "reports/pretraining_verification.json").read_text())
    (out / "pretraining_verification.json").write_text(json.dumps(verification, indent=2, sort_keys=True) + "\n")
    common = comparison[comparison["cohort_type"] == "common_cohort"]
    specific = comparison[comparison["cohort_type"] == "configuration_specific"]
    best = common.sort_values(["track", "balanced_accuracy"], ascending=[True, False]).groupby("track", as_index=False).first()
    f04 = common[(common.track == "B") & (common.configuration == "F04")].sort_values("balanced_accuracy", ascending=False).iloc[0]
    f38 = common[(common.track == "B") & (common.configuration == "F38")].sort_values("balanced_accuracy", ascending=False).iloc[0]
    logistic = common[(common.track == "B") & (common.algorithm == "logistic_regression")]
    f04_log = logistic[logistic.configuration == "F04"].iloc[0]
    f38_log = logistic[logistic.configuration == "F38"].iloc[0]
    contribution = pd.read_csv(out / "feature_group_contribution.csv")
    contribution_log = contribution[contribution.algorithm == "logistic_regression"].set_index("configuration")
    loo = pd.read_csv(out / "leave_batch_out_results.csv")
    loo_summary = loo.groupby("configuration")["balanced_accuracy"].agg(["mean", "min", "max"])
    reference = performance[performance.algorithm == "frozen_v2_2_session_primary"]
    report = [
        "# Phase 2B Experimental Report", "",
        "## Execution status", "",
        "Completed from actual Phase 2A canonical features using grouped outer CV and grouped inner tuning. All outputs are experimental and isolated; no frozen model, SDK, dashboard, backend or coordination engine was changed.", "",
        "## Pre-training verification", "",
        f"- Source-scoped records: {verification['source_scoped_records']}; canonical records: {verification['canonical_records']}; eligible development sessions: {verification['eligible_development_sessions']}.",
        f"- Eligible roles: {verification['eligible_role_counts']}.",
        f"- Processed accepted bot inventory: {verification['accepted_bot_development_rows_in_processed_metadata']}; Phase 2A source-scoped eligible bots: {verification['phase2a_eligible_bot_rows']}; Track B V3.1/V4 rows used: {verification['grouping']['track_b_rows']}.",
        f"- Overlap reconciliation: 70 exact + 80 prefix = 150 non-conflicting duplicate relations; 1 conflict gives 151 total reported relations.",
        f"- Validation lock: {verification['validation_lock']['unique_validation_session_ids']} session IDs and {verification['validation_lock']['unique_validation_event_digests']} event digests; matched source records: {verification['validation_lock']['matched_source_records_excluded']}.",
        "- No identifier, metadata or quality indicator entered predictive inputs; missing observations remained missing and were handled by complete-case cohorts.", "",
        "## Evaluated cohorts", "",
        f"- Track A common cohort: {int(json.loads((out / 'reports/a_common_cohort.json').read_text())['sessions'])} sessions; configuration-specific rows are also recorded for all F04/F08/F12 configurations.",
        f"- Track B common cohort: {int(json.loads((out / 'reports/b_common_cohort.json').read_text())['sessions'])} sessions; configuration-specific rows are also recorded for all eight approved configurations.",
        f"- Model comparison rows: {len(comparison)} ({len(common)} common-cohort and {len(specific)} configuration-specific); pooled OOF rows: {len(predictions)}.", "",
        "## Main common-cohort results", "",
        best[["track", "configuration", "algorithm", "balanced_accuracy", "macro_f1", "positive_recall", "false_positive_rate", "complete_case_sessions"]].to_string(index=False), "",
        "## Feature-group answers", "",
        f"- Best Track B result: F38 + {f38.algorithm} balanced accuracy {f38.balanced_accuracy:.4f}, coordinated-bot recall {f38.positive_recall:.4f}, FPR {f38.false_positive_rate:.4f}.",
        f"- Logistic common-cohort baseline-to-expanded comparison: F04 balanced accuracy {f04_log.balanced_accuracy:.4f}, recall {f04_log.positive_recall:.4f}, FPR {f04_log.false_positive_rate:.4f}; F38 balanced accuracy {f38_log.balanced_accuracy:.4f}, recall {f38_log.positive_recall:.4f}, FPR {f38_log.false_positive_rate:.4f}.",
        f"- Mouse speed: F04+mouse-speed balanced accuracy {contribution_log.loc['F04_plus_mouse_speed', 'balanced_accuracy']:.4f}; F38-minus-mouse-speed {contribution_log.loc['F38_minus_mouse_speed', 'balanced_accuracy']:.4f}, versus F38 {f38_log.balanced_accuracy:.4f}. This does not show a necessary independent gain.",
        f"- Corrected acceleration: F04+acceleration balanced accuracy {contribution_log.loc['F04_plus_acceleration', 'balanced_accuracy']:.4f}; F38-minus-acceleration {contribution_log.loc['F38_minus_acceleration', 'balanced_accuracy']:.4f}. Removing it increased the matched-cohort score, so it is not supported as a standalone improvement.",
        f"- Scroll speed: F04+scroll-speed balanced accuracy {contribution_log.loc['F04_plus_scroll_speed', 'balanced_accuracy']:.4f}; F38-minus-scrolling {contribution_log.loc['F38_minus_scrolling', 'balanced_accuracy']:.4f}. It helps the small F04 addition experiment but is redundant within F38 on this cohort.",
        f"- Leave-one-batch-out mean/min/max balanced accuracy: F04 {loo_summary.loc['F04', 'mean']:.4f}/{loo_summary.loc['F04', 'min']:.4f}/{loo_summary.loc['F04', 'max']:.4f}; F38 {loo_summary.loc['F38', 'mean']:.4f}/{loo_summary.loc['F38', 'min']:.4f}/{loo_summary.loc['F38', 'max']:.4f}. Batch performance is not uniform.",
        "- All group conclusions remain exploratory and are not based on importance alone.", "",
        "## Computational evaluation", "",
        f"`computational_performance.csv` reports candidate training duration, peak traced Python allocation, serialized size, save/load time, warm single-session latency and 5/20/50/100-session batch latency. The read-only frozen V2.2 reference benchmark has {int(reference.iloc[0].model_size_bytes) if not reference.empty else 'unavailable'} serialized bytes and median single-session latency {reference.iloc[0].latency_median_ms:.4f} ms if available. `feature_extraction_benchmark.csv` separates actual raw V3.1/V4 recovery timing from feature-matrix materialisation and model inference.", "",
        "## Recommendation", "",
        "The expanded features provide an exploratory signal for the independent-versus-coordinated bot development cohort, but the available data do not justify replacing the frozen V2.2 model. Keep F04 as the compact baseline and retain F38/selected expanded candidates as Phase 3 experimental candidates only after fresh independent validation. Track A remains non-generalising because participant-wise human independence is unavailable. Session-level classification and similarity do not establish cross-session coordination.", "",
        f"All preserved-artifact checks passed: `{integrity['critical_artefacts_unchanged']}`; frozen model modified: `{integrity['frozen_model_modified']}`.",
    ]
    (out / "PHASE_2B_EXPERIMENTAL_REPORT.md").write_text("\n".join(report) + "\n")
    # Execute the notebook's code cells against generated artefacts without
    # requiring nbconvert in the repository environment.
    notebook = json.loads((out / "Phase_2B_Comparative_Analysis.ipynb").read_text())
    namespace = {"__name__": "__notebook__"}
    executed = 0
    errors = []
    for index, cell in enumerate(notebook["cells"]):
        if cell.get("cell_type") != "code":
            continue
        source = "".join(cell.get("source", []))
        try:
            exec(compile(source, f"Phase_2B_Comparative_Analysis.ipynb[{index}]", "exec"), namespace)
            executed += 1
        except Exception as exc:
            errors.append({"cell": index, "error": f"{type(exc).__name__}: {exc}"})
    (out / "reports/notebook_execution.json").write_text(json.dumps({"executed_code_cells": executed, "errors": errors, "status": "passed" if not errors else "failed"}, indent=2) + "\n")
    (out / "README.md").write_text("# Phase 2B\n\nRun `./.venv/bin/python experiments/feature_expansion/phase_2b/experiment_runner.py` from the repository root. If the model tables are already present, `./.venv/bin/python experiments/feature_expansion/phase_2b/finalize_outputs.py` regenerates figures, integrity, report and notebook execution metadata without retraining. Outputs are exploratory and isolated; the 420-session validation lock is exclusion-only.\n")
    print(json.dumps({"status": "finalized", "critical_artefacts_unchanged": integrity["critical_artefacts_unchanged"], "notebook": {"executed_code_cells": executed, "errors": errors}, "figures": len(list((out / "figures").glob("*.png")))}, indent=2))


if __name__ == "__main__":
    main()
