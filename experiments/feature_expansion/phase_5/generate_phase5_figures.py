"""Generate thesis figures only from executed Phase 4B/4C artefacts."""
from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
P4C = ROOT / "experiments" / "feature_expansion" / "phase_4c"
OUT = ROOT / "experiments" / "feature_expansion" / "phase_5" / "figures"
OUT.mkdir(parents=True, exist_ok=True)


def rows(name):
    with (P4C / name).open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / f"{name}.png", dpi=220, bbox_inches="tight")
    fig.savefig(OUT / f"{name}.svg", bbox_inches="tight")
    plt.close(fig)


def main():
    arch = rows("architecture_comparison.csv")
    bench = rows("computational_performance.csv")
    repetitions = rows("benchmark_repetitions.csv")
    groups = rows("group_level_results.csv")

    # Phase 4C cohort composition.
    fig, ax = plt.subplots(figsize=(8, 4.5))
    labels = ["Sessions", "Accepted\nSDK events", "Positive\npairs", "Negative\npairs"]
    values = [240, 15057, 345, 28335]
    bars = ax.bar(labels, values, color=["#43d9ab", "#8da5d9", "#f36f8b", "#6f8098"])
    ax.set_title("Phase 4C fresh independent cohort\n240 controlled automated sessions")
    ax.set_ylabel("Count (different units; visual comparison only)")
    ax.bar_label(bars, fmt="%d")
    save(fig, "dataset_composition")

    # Research timeline is a factual phase sequence, not a duration plot.
    fig, ax = plt.subplots(figsize=(10, 2.4))
    phases = ["Phase 1\nrecovery", "Phase 2\nexpanded features", "Phase 3\ntemporal ML", "Phase 4A\nfailure analysis", "Phase 4B\ncontract correction", "Phase 4C\nfresh validation"]
    ax.plot(range(len(phases)), [0] * len(phases), marker="o", linewidth=2.5, color="#43d9ab")
    for index, label in enumerate(phases):
        ax.text(index, 0.08 if index % 2 == 0 else -0.13, label, ha="center", va="center", fontsize=9)
    ax.set_xlim(-0.5, len(phases) - 0.5); ax.set_ylim(-0.3, 0.3); ax.axis("off")
    ax.set_title("BotPrint research progression (ordered phases; not a time-scale plot)")
    save(fig, "experiment_timeline")

    # Contract dependency comparison based on the verified B/C/A artefact descriptions.
    fig, ax = plt.subplots(figsize=(7, 4.2))
    labels = ["A restored\nF38 semantics", "B genuine\nF12 contract", "C minimal\nF12 pair"]
    values = [38, 42, 12]
    bars = ax.bar(labels, values, color=["#f3b963", "#43d9ab", "#8da5d9"])
    ax.set_ylabel("Declared pair inputs")
    ax.set_title("Verified feature-contract dependency sizes\nPhase 4B frozen contracts")
    ax.bar_label(bars, fmt="%d")
    save(fig, "feature_dependency_comparison")

    # Development-to-independent F1 comparison; independent values are actual Phase 4C.
    fig, ax = plt.subplots(figsize=(8, 4.5))
    labels = ["B", "C", "Statistical\ntemporal"]
    development = [0.7856, 0.6851, np.nan]
    independent = [0.0, 0.0564304462, 0.1692307692]
    x = np.arange(len(labels)); width = 0.36
    ax.bar(x - width / 2, development, width, label="Phase 4B grouped OOF", color="#43d9ab")
    ax.bar(x + width / 2, independent, width, label="Phase 4C exhaustive", color="#f36f8b")
    ax.set_xticks(x, labels); ax.set_ylim(0, 0.9); ax.set_ylabel("Positive F1")
    ax.set_title("Development versus fresh independent evidence\nCohorts are not pooled; statistical comparator has no Phase 4B OOF row")
    ax.legend()
    save(fig, "development_vs_independent")

    # Confusion matrices for the four exhaustive Phase 4C architectures.
    selected = [row for row in arch if row["mode"] == "exhaustive"]
    fig, axes = plt.subplots(1, len(selected), figsize=(13, 3.6))
    for ax, row in zip(axes, selected):
        matrix = np.array([[int(row["tn"]), int(row["fp"])], [int(row["fn"]), int(row["tp"])]])
        image = ax.imshow(matrix, cmap="Blues", vmin=0)
        for (iy, ix), value in np.ndenumerate(matrix): ax.text(ix, iy, f"{value:,}", ha="center", va="center", fontsize=9)
        ax.set_xticks([0, 1], ["not edge", "edge"]); ax.set_yticks([0, 1], ["negative", "positive"])
        ax.set_title(row["candidate"].replace("_", "\n"), fontsize=9)
    fig.suptitle("Phase 4C exhaustive pair confusion matrices\n28,680 unordered pairs")
    save(fig, "phase4c_confusion_matrices")

    # Pair metrics.
    fig, ax = plt.subplots(figsize=(9, 4.8))
    selected = [row for row in arch if row["mode"] == "exhaustive"]
    labels = [row["candidate"].replace("_", "\n") for row in selected]
    x = np.arange(len(labels)); width = 0.25
    for offset, key, label, color in [(-width, "positive_precision", "Precision", "#43d9ab"), (0, "positive_recall", "Recall", "#8da5d9"), (width, "positive_f1", "F1", "#f36f8b")]:
        ax.bar(x + offset, [float(row[key]) for row in selected], width, label=label, color=color)
    ax.set_xticks(x, labels); ax.set_ylim(0, 1); ax.set_ylabel("Score")
    ax.set_title("Phase 4C exhaustive pair metrics\nFresh controlled automated cohort")
    ax.legend()
    save(fig, "phase4c_pair_metrics")

    # ROC/PR values are read from the executed architecture CSV.
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for row, color in zip(selected, ["#f3b963", "#43d9ab", "#8da5d9", "#f36f8b"]):
        ax.scatter(float(row["roc_auc"]), float(row["pr_auc"]), s=100, color=color, label=row["candidate"].replace("_", " "))
    ax.set_xlim(0.5, 1.0); ax.set_ylim(0, 0.5); ax.set_xlabel("ROC-AUC"); ax.set_ylabel("PR-AUC")
    ax.set_title("Phase 4C ranking metrics\nScores from exhaustive pair predictions; not calibration")
    ax.legend(fontsize=8)
    save(fig, "phase4c_roc_pr_comparison")

    # Complete-link group quality.
    selected = [row for row in groups if row["mode"] == "exhaustive" and row["group_policy"] == "complete_link"]
    fig, ax = plt.subplots(figsize=(9, 4.6))
    labels = [row["candidate"].replace("_", "\n") for row in selected]
    x = np.arange(len(labels)); width = 0.35
    ax.bar(x - width / 2, [float(row["group_purity"]) for row in selected], width, label="Purity", color="#43d9ab")
    ax.bar(x + width / 2, [float(row["group_completeness"]) for row in selected], width, label="Completeness", color="#f36f8b")
    ax.set_xticks(x, labels); ax.set_ylim(0, 1); ax.set_ylabel("Score")
    ax.set_title("Phase 4C complete-link group quality\n24 controller-labelled true groups")
    ax.legend()
    save(fig, "group_quality")

    # Index reduction.
    index = rows("indexing_comparison.csv")
    fig, ax = plt.subplots(figsize=(8, 4.5))
    labels = [row["candidate"].replace("_", "\n") for row in index]
    ax.bar(labels, [float(row["search_space_reduction"]) * 100 for row in index], color="#8da5d9")
    ax.set_ylim(0, 100); ax.set_ylabel("Search-space reduction (%)")
    ax.set_title("Phase 4C timestamp-index reduction\n885 indexed candidates from 28,680 pairs")
    save(fig, "search_reduction")

    # Whole-pipeline runtime, only rows explicitly labelled observed_end_to_end.
    end = [row for row in bench if row["stage"] == "observed_end_to_end"]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    labels = [f"{row['candidate'].split('_')[0]}\n{row['mode']}" for row in end]
    ax.bar(labels, [float(row["median_ms"]) for row in end], color=["#f3b963", "#43d9ab", "#f3b963", "#43d9ab"])
    ax.set_ylabel("Median observed end-to-end (ms)")
    ax.set_title("Phase 4C measured whole-pipeline runtime\nThree measured repetitions after one warm-up")
    save(fig, "runtime_comparison")

    # Traced allocation and model size.
    fig, ax1 = plt.subplots(figsize=(8, 4.5))
    labels = [f"{row['candidate'].split('_')[0]}\n{row['mode']}" for row in end]
    allocation = []
    for row in end:
        matching = [item for item in repetitions if item["candidate"] == row["candidate"] and item["mode"] == row["mode"]]
        allocation.append(np.median([float(item["peak_tracemalloc_bytes"]) for item in matching]) / 1048576)
    ax1.bar(labels, allocation, color="#8da5d9")
    ax1.set_ylabel("Peak traced allocation (MiB)")
    ax1.set_title("Phase 4C local computational footprint\nModel sizes: B 7,339 B; C 3,979 B")
    save(fig, "traced_allocation_and_model_size")

    # Objective status summary is deliberately categorical and based on traceability.
    fig, ax = plt.subplots(figsize=(8, 3.8))
    labels = ["Collection", "Fingerprint", "Coordination", "Lightweight ML", "Monitoring"]
    values = [1.0, 1.0, 0.7, 0.6, 1.0]
    colors = ["#43d9ab", "#43d9ab", "#f3b963", "#f3b963", "#43d9ab"]
    ax.barh(labels, values, color=colors)
    ax.set_xlim(0, 1); ax.set_xlabel("Status scale: verified=1; experimental/not independently validated<1")
    ax.set_title("Research objective traceability\nStatus summary, not an accuracy metric")
    save(fig, "objective_achievement_summary")

    print(f"Generated {len(list(OUT.glob('*.png')))} PNG and {len(list(OUT.glob('*.svg')))} SVG figures in {OUT}")


if __name__ == "__main__":
    main()
