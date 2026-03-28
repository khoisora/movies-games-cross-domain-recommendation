"""Aggregate per-model benchmark results and generate comparison plots.

Reads JSON files from artifacts/results/ (one per algorithm),
produces comparison bar charts, an evolutionary plot, and a summary table.

Run:  python scripts/aggregate_benchmark.py
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from benchmark_common import ALGORITHMS, RESULTS_DIR, PLOT_DIR, DEMO_DIR, K_VALUES

logger = logging.getLogger(__name__)


# ── Loading ──────────────────────────────────────────────────────────────────

def load_results() -> dict[str, dict]:
    """Load all per-model result JSONs from RESULTS_DIR."""
    results: dict[str, dict] = {}
    for algo_name in ALGORITHMS:
        path = RESULTS_DIR / f"{algo_name}.json"
        if path.exists():
            with open(path) as f:
                results[algo_name] = json.load(f)
            logger.info("Loaded %s (NDCG@10=%.4f)", algo_name, results[algo_name].get("ndcg@10", 0))
        else:
            logger.warning("Result file not found: %s — skipping %s", path, algo_name)
    return results


# ── Plotting ─────────────────────────────────────────────────────────────────

def plot_benchmark_results(results: dict[str, dict], dest: Path) -> None:
    """Generate comparison bar charts and save to dest."""
    dest.mkdir(parents=True, exist_ok=True)
    algo_names = sorted(results.keys(), key=lambda n: ALGORITHMS[n]["order"])
    colors = [ALGORITHMS[n]["color"] for n in algo_names]
    labels = [ALGORITHMS[n]["label"] for n in algo_names]

    # Group metrics by type
    metric_groups = {
        "NDCG": [f"ndcg@{k}" for k in K_VALUES],
        "Recall": [f"recall@{k}" for k in K_VALUES],
        "Hit Rate": [f"hit_rate@{k}" for k in K_VALUES],
    }

    for group_name, metrics in metric_groups.items():
        fig, axes = plt.subplots(1, len(metrics), figsize=(5 * len(metrics), 5))
        if len(metrics) == 1:
            axes = [axes]

        for ax, metric in zip(axes, metrics):
            values = [results[n].get(metric, 0) for n in algo_names]
            bars = ax.bar(range(len(algo_names)), values, color=colors)
            ax.set_xticks(range(len(algo_names)))
            ax.set_xticklabels(labels, rotation=35, ha="right", fontsize=8)
            ax.set_title(metric.upper(), fontsize=12, fontweight="bold")
            ax.set_ylim(0, max(values) * 1.3 if max(values) > 0 else 1)
            for bar, val in zip(bars, values):
                ax.text(
                    bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.002,
                    f"{val:.4f}", ha="center", va="bottom", fontsize=7,
                )

        fig.suptitle(f"{group_name} Comparison", fontsize=14, fontweight="bold")
        fig.tight_layout()
        fig.savefig(dest / f"benchmark_{group_name.lower().replace(' ', '_')}.png", dpi=150)
        plt.close(fig)
        logger.info("Saved %s plot", group_name)

    # Single-domain vs cross-domain grouped chart
    fig, ax = plt.subplots(figsize=(10, 6))
    key_metric = "ndcg@10"
    sd_names = [n for n in algo_names if ALGORITHMS[n]["category"] == "single-domain"]
    cd_names = [n for n in algo_names if ALGORITHMS[n]["category"] == "cross-domain"]

    x = np.arange(max(len(sd_names), len(cd_names)))
    width = 0.35

    sd_vals = [results[n].get(key_metric, 0) for n in sd_names]
    cd_vals = [results[n].get(key_metric, 0) for n in cd_names]

    ax.bar(
        x[: len(sd_vals)] - width / 2, sd_vals, width,
        label="Single-Domain", color=[ALGORITHMS[n]["color"] for n in sd_names],
    )
    ax.bar(
        x[: len(cd_vals)] + width / 2, cd_vals, width,
        label="Cross-Domain", color=[ALGORITHMS[n]["color"] for n in cd_names],
    )

    all_labels_x = []
    for i in range(max(len(sd_names), len(cd_names))):
        parts = []
        if i < len(sd_names):
            parts.append(sd_names[i])
        if i < len(cd_names):
            parts.append(cd_names[i])
        all_labels_x.append(" / ".join(parts))

    ax.set_xticks(x[: len(all_labels_x)])
    ax.set_xticklabels(all_labels_x, fontsize=9)
    ax.set_ylabel("NDCG@10")
    ax.set_title("Single-Domain vs Cross-Domain: Evolutionary Comparison (NDCG@10)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(dest / "benchmark_evolutionary.png", dpi=150)
    plt.close(fig)
    logger.info("Saved evolutionary plot")

    # Summary table
    _save_summary_table(results, algo_names, dest)

    # Also save combined results JSON to demo dir
    DEMO_DIR.mkdir(parents=True, exist_ok=True)
    with open(DEMO_DIR / "benchmark_results.json", "w") as f:
        json.dump(results, f, indent=2)
    logger.info("Saved combined benchmark_results.json to %s", DEMO_DIR)


def _save_summary_table(results: dict, algo_names: list[str], dest: Path) -> None:
    """Save a markdown summary table."""
    lines = ["# Benchmark Results\n"]
    header = "| Algorithm | Category | Train Time |"
    sep = "|-----------|----------|-----------|"
    for k in K_VALUES:
        header += f" NDCG@{k} | Recall@{k} | HR@{k} |"
        sep += "---------|----------|------|"
    lines.append(header)
    lines.append(sep)

    for name in algo_names:
        cat = ALGORITHMS[name]["category"]
        tt = results[name].get("train_time_s", 0)
        row = f"| **{name}** | {cat} | {tt:.1f}s |"
        for k in K_VALUES:
            ndcg = results[name].get(f"ndcg@{k}", 0)
            recall = results[name].get(f"recall@{k}", 0)
            hr = results[name].get(f"hit_rate@{k}", 0)
            row += f" {ndcg:.4f} | {recall:.4f} | {hr:.4f} |"
        lines.append(row)

    (dest / "benchmark_results.md").write_text("\n".join(lines))
    logger.info("Saved benchmark_results.md")


# ── Main ─────────────────────────────────────────────────────────────────────

def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    )

    results = load_results()

    if not results:
        logger.error("No results found in %s. Run the per-model bench_*.py scripts first.", RESULTS_DIR)
        return

    logger.info("Loaded %d / %d algorithm results", len(results), len(ALGORITHMS))

    plot_benchmark_results(results, PLOT_DIR)

    # Print summary
    algo_names = sorted(results.keys(), key=lambda n: ALGORITHMS[n]["order"])
    logger.info("=" * 90)
    logger.info("BENCHMARK SUMMARY")
    logger.info("-" * 90)
    logger.info(
        "%-12s %-14s %8s %10s %10s %8s",
        "Algorithm", "Category", "NDCG@10", "Recall@10", "HR@10", "Time(s)",
    )
    logger.info("-" * 90)
    for name in algo_names:
        r = results[name]
        cat = ALGORITHMS[name]["category"]
        logger.info(
            "%-12s %-14s %8.4f %10.4f %10.4f %8.1f",
            name, cat,
            r.get("ndcg@10", 0), r.get("recall@10", 0), r.get("hit_rate@10", 0),
            r.get("train_time_s", 0),
        )
    logger.info("-" * 90)
    logger.info("Plots saved to %s", PLOT_DIR.resolve())


if __name__ == "__main__":
    main()
