"""Generate compact figures from measured Phase 3 outputs only."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

HERE = Path(__file__).resolve().parent
FIGURES = HERE / "figures"
FIGURES.mkdir(exist_ok=True)
plt.rcParams.update({"figure.dpi": 160, "axes.spines.top": False, "axes.spines.right": False, "font.size": 9})

architecture = pd.read_csv(HERE / "architecture_comparison.csv")
architecture["label"] = architecture["architecture"].str.replace("_", " ").str.replace("behavior", "behaviour")
plot = architecture.sort_values("balanced_accuracy", ascending=True)
fig, ax = plt.subplots(figsize=(10, 7))
ax.barh(plot["label"], plot["balanced_accuracy"], color=["#4fd1b5" if str(name).startswith("D_") else "#86a8e7" for name in plot["architecture"]])
ax.set_xlim(0.5, 1.0); ax.set_xlabel("Grouped outer-CV balanced accuracy")
ax.set_title("Phase 3 direct pair detection architectures")
for y, value, pairs in zip(range(len(plot)), plot["balanced_accuracy"], plot["pairs"]):
    ax.text(value + .003, y, f"{value:.3f}  (n={int(pairs):,})", va="center", fontsize=8)
fig.tight_layout(); fig.savefig(FIGURES / "architecture_balanced_accuracy.png"); plt.close(fig)

discovery = json.loads((HERE / "reports/candidate_discovery.json").read_text())
fig, ax = plt.subplots(figsize=(6, 4))
labels = ["Exhaustive", "Indexed candidates"]
values = [discovery["total_possible_pairs"], discovery["indexed_candidate_pairs"]]
bars = ax.bar(labels, values, color=["#64748b", "#4fd1b5"])
ax.set_ylabel("Pair count"); ax.set_title("Observable timestamp candidate reduction")
for bar, value in zip(bars, values): ax.text(bar.get_x() + bar.get_width()/2, value, f"{value:,}", ha="center", va="bottom")
ax.text(.5, .82, f"Reduction: {discovery['candidate_reduction_fraction']:.1%}\nPositive-pair recall: {discovery['candidate_discovery_recall']:.1%}", transform=ax.transAxes, ha="center", bbox={"boxstyle": "round", "facecolor": "white", "alpha": .8})
fig.tight_layout(); fig.savefig(FIGURES / "candidate_discovery_reduction.png"); plt.close(fig)

groups = pd.read_csv(HERE / "group_evaluation.csv")
fig, ax = plt.subplots(figsize=(7, 4))
x = range(len(groups)); width = .35
ax.bar([i - width/2 for i in x], groups["group_purity_mean"], width, label="Purity", color="#f59e0b")
ax.bar([i + width/2 for i in x], groups["group_completeness_mean"], width, label="Completeness", color="#4fd1b5")
ax.set_xticks(list(x), groups["method"].str.replace("_", " ")); ax.set_ylim(0, 1.05); ax.set_ylabel("Score")
ax.set_title("Coordination group discovery on selected OOF edges"); ax.legend(frameon=False)
fig.tight_layout(); fig.savefig(FIGURES / "group_purity_completeness.png"); plt.close(fig)

print("generated", len(list(FIGURES.glob("*.png"))), "figures")
