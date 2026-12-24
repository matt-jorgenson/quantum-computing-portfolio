from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt

DATA_PATH = Path(__file__).resolve().parents[1] / "results" / "qiskit_optimizer_comparison.json"
OUTPUT_PATH = Path(__file__).resolve().parents[1] / "results" / "qaoa_optimizer_probabilities.png"


def main() -> None:
    data = json.loads(DATA_PATH.read_text(encoding="utf-8"))
    bitstrings = sorted(data[0]["probabilities"].keys())
    fig, axes = plt.subplots(len(data), 1, figsize=(12, 8), sharex=True)
    if len(data) == 1:
        axes = [axes]

    colors = ["#ff8b94", "#8ac6d1", "#c3aed6", "#ffd3b6"]
    for idx, (ax, entry) in enumerate(zip(axes, data)):
        probs = [entry["probabilities"].get(bs, 0.0) for bs in bitstrings]
        ax.bar(range(len(bitstrings)), probs, color=colors[idx % len(colors)])
        ax.set_ylabel(entry["optimizer"], rotation=0, labelpad=40, ha="left", va="center", fontsize=12)
        ax.set_ylim(0, max(probs) * 1.2 if probs else 1)
        ax.grid(axis="y", alpha=0.3, linestyle=":")

    axes[-1].set_xticks(range(len(bitstrings)))
    axes[-1].set_xticklabels(bitstrings, rotation=90, fontsize=8)
    fig.suptitle("QAOA Bitstring Probabilities per Optimizer", fontsize=14)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT_PATH, dpi=200)
    print(f"Saved plot to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
