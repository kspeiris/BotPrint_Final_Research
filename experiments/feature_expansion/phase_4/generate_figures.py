"""Generate figures from measured Phase 4 CSV outputs only."""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

HERE = Path(__file__).resolve().parent
FIG = HERE / "figures"
FIG.mkdir(exist_ok=True)
plt.rcParams.update({"figure.dpi": 120, "savefig.dpi": 300, "font.size": 10, "axes.spines.top": False, "axes.spines.right": False})


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG / name, bbox_inches="tight")
    plt.close(fig)


architecture = pd.read_csv(HERE / "architecture_comparison.csv")
fig, ax = plt.subplots(figsize=(8, 4.5))
labels = ["Statistical\nfull", "Statistical\nindexed", "F12\nexhaustive", "F12\nindexed"]
values = architecture.positive_f1.to_list()
bars = ax.bar(labels, values, color=["#3bc9a8", "#6dc8b2", "#ffb454", "#ff8c69"])
ax.set_ylabel("Positive pair F1")
ax.set_ylim(0, max(.35, max(values) * 1.25))
ax.set_title("Fresh independent validation: direct pair F1")
for bar, value in zip(bars, values):
    ax.text(bar.get_x() + bar.get_width() / 2, value + .01, f"{value:.3f}", ha="center")
save(fig, "architecture_positive_f1.png")

index = pd.read_json(HERE / "candidate_indexing_results.json", typ="series")
fig, ax = plt.subplots(figsize=(6, 4))
ax.bar(["All pairs", "Indexed candidates"], [index.total_possible_pairs, index.candidate_pairs], color=["#64748b", "#3bc9a8"])
ax.set_ylabel("Pair count")
ax.set_title(f"Timestamp index reduction ({index.pair_reduction_percentage:.1f}%)")
save(fig, "candidate_indexing_reduction.png")

robust = pd.read_csv(HERE / "robustness_results.csv")
fig, ax = plt.subplots(figsize=(8, 4.5))
for architecture_name, group in robust.groupby("architecture"):
    ax.plot(group.variant, group.positive_f1, marker="o", label=architecture_name)
ax.set_ylabel("Positive pair F1")
ax.set_xlabel("Pre-registered perturbation copy")
ax.tick_params(axis="x", rotation=20)
ax.legend(frameon=False)
ax.set_title("Robustness without retuning")
save(fig, "robustness_positive_f1.png")

groups = pd.read_csv(HERE / "group_metrics.csv")
groups = groups[groups.method == "complete_link"]
fig, ax = plt.subplots(figsize=(8, 4.5))
for architecture_name, group in groups.groupby("architecture"):
    ax.scatter(group.group_purity, group.group_completeness, label=architecture_name, s=60)
ax.set_xlabel("Group purity")
ax.set_ylabel("Group completeness")
ax.set_xlim(0, 1.05); ax.set_ylim(0, 1.05)
ax.legend(frameon=False, fontsize=8)
ax.set_title("Complete-link grouping quality")
save(fig, "group_purity_completeness.png")
