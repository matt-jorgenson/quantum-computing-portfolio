"""Analyze Bell/GHZ experiment logs and generate visual summaries."""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Dict, Iterable, List, Tuple

try:
    import matplotlib.pyplot as plt

    HAS_MPL = True
except ImportError:  # pragma: no cover - optional dependency
    HAS_MPL = False

ROOT = Path(__file__).resolve().parents[2]
METRICS_CSV = ROOT / "metrics" / "runs.csv"
ANALYSIS_DIR = Path(__file__).resolve().parent / "analysis"
PLOTS_DIR = ANALYSIS_DIR / "plots"

TARGET_STATES: Dict[str, Tuple[str, ...]] = {
    "bell": ("00", "11"),
    "ghz": ("000", "111"),
}
NUM_QUBITS = {"bell": 2, "ghz": 3}


def ensure_dirs() -> None:
    ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)


def load_runs() -> List[dict]:
    if not METRICS_CSV.exists():
        raise FileNotFoundError(f"Metrics file not found: {METRICS_CSV}")

    with METRICS_CSV.open() as f:
        reader = csv.DictReader(f)
        rows = [dict(row) for row in reader]

    enriched: List[dict] = []
    for row in rows:
        counts = json.loads(row["bitstring_counts"]) if row.get("bitstring_counts") else {}
        shots = int(row["shots"])
        target_states = TARGET_STATES.get(row["experiment"], tuple())
        correlated = sum(counts.get(state, 0) for state in target_states)
        row["shots"] = shots
        row["noise_p"] = float(row["noise_p"])
        row["correlated_pct"] = correlated / shots if shots else 0.0
        row["num_qubits"] = NUM_QUBITS.get(row["experiment"], 0)
        row["bitstring_counts_dict"] = counts
        enriched.append(row)
    return enriched


def aggregate(runs: Iterable[dict]) -> List[dict]:
    bucket: Dict[Tuple[str, str, str, float], List[float]] = defaultdict(list)
    for row in runs:
        key = (row["provider"], row["experiment"], row["variant"], row["noise_p"])
        bucket[key].append(row["correlated_pct"])

    summary = []
    for (provider, experiment, variant, noise_p), values in sorted(bucket.items()):
        summary.append(
            {
                "provider": provider,
                "experiment": experiment,
                "variant": variant,
                "noise_p": noise_p,
                "runs": len(values),
                "mean_correlated_pct": mean(values),
            }
        )
    return summary


def write_summary(summary: List[dict]) -> None:
    lines = ["# Bell/GHZ Experiment Summary", "", "| Provider | Experiment | Variant | Noise p | Runs | Mean correlated % |", "| --- | --- | --- | --- | --- | --- |"]
    for row in summary:
        pct = f"{row['mean_correlated_pct'] * 100:.2f}%"
        lines.append(
            f"| {row['provider']} | {row['experiment']} | {row['variant']} | {row['noise_p']:.3f} | {row['runs']} | {pct} |"
        )

    ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
    (ANALYSIS_DIR / "summary.md").write_text("\n".join(lines), encoding="utf-8")


def write_highlights(summary: List[dict]) -> None:
    groups: Dict[Tuple[str, str], List[dict]] = defaultdict(list)
    for row in summary:
        groups[(row["provider"], row["experiment"])].append(row)

    lines = ["# Noise-impact highlights", ""]
    for (provider, experiment), rows in sorted(groups.items()):
        rows = sorted(rows, key=lambda r: r["noise_p"])
        if len(rows) < 2:
            continue
        start = rows[0]
        end = rows[-1]
        start_pct = start["mean_correlated_pct"] * 100
        end_pct = end["mean_correlated_pct"] * 100
        delta = start_pct - end_pct
        lines.append(f"- {provider} / {experiment.upper()}: {start_pct:.2f}% → {end_pct:.2f}% (Δ {delta:.2f} pp across noise range {start['noise_p']:.3f}–{end['noise_p']:.3f})")

    (ANALYSIS_DIR / "highlights.md").write_text("\n".join(lines), encoding="utf-8")


def plot_correlated_vs_noise(runs: List[dict]) -> None:
    if not HAS_MPL:
        print("matplotlib not installed; skipping plot generation.")
        return

    providers = sorted({row["provider"] for row in runs})
    experiments = sorted({row["experiment"] for row in runs})

    for provider in providers:
        fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharex=True)
        y_ranges = [(0, 105), (90, 100.5)]
        subtitles = ["Full scale", "Zoomed (90–100%)"]

        for ax, (ymin, ymax), subtitle in zip(axes, y_ranges, subtitles):
            for experiment in experiments:
                filtered = [row for row in runs if row["provider"] == provider and row["experiment"] == experiment]
                if not filtered:
                    continue
                filtered.sort(key=lambda r: r["noise_p"])
                noise = [row["noise_p"] for row in filtered]
                correlated = [row["correlated_pct"] * 100 for row in filtered]
                ax.plot(noise, correlated, marker="o", label=experiment.upper())
                for x, y in zip(noise, correlated):
                    ax.annotate(f"{y:.1f}%", xy=(x, y), xytext=(0, 6), textcoords="offset points", ha="center", fontsize=8)

            ax.set_title(subtitle)
            ax.set_xlabel("Depolarizing probability (p)")
            ax.set_ylabel("Correlated measurement (%)")
            ax.set_ylim(ymin, ymax)
            ax.grid(True, alpha=0.3)

        axes[0].legend()
        fig.suptitle(f"Correlated outcome vs noise — {provider}")
        plot_path = PLOTS_DIR / f"{provider}_correlated_vs_noise.png"
        fig.tight_layout(rect=(0, 0, 1, 0.95))
        fig.savefig(plot_path)
        plt.close(fig)
        print(f"Wrote {plot_path.relative_to(Path.cwd())}")


def main() -> None:
    ensure_dirs()
    runs = load_runs()
    summary = aggregate(runs)
    write_summary(summary)
    write_highlights(summary)
    plot_correlated_vs_noise(runs)
    print(f"Processed {len(runs)} runs from {METRICS_CSV}")


if __name__ == "__main__":
    main()
