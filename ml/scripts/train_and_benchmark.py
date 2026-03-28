"""Unified training & benchmark for all 6 recommendation algorithms.

Reads ONLY from processed parquet data (no raw data cleanup).
Trains, evaluates, saves demo artifacts, and generates comparison plots.

Algorithms:
  Single-domain:  MF → NCF/NeuMF → LightGCN
  Cross-domain:   CMF → EMCDR → Bi-TGCF

Run:  python scripts/train_and_benchmark.py
"""

from __future__ import annotations

import json
import logging
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from ml.data.data_splitter import leave_last_out_split
from ml.evaluation.metrics import compute_all_metrics, aggregate_metrics

from ml.models.matrix_factorization import MatrixFactorization
from ml.models.cmf import CMF
from ml.models.ncf import NCF
from ml.models.emcdr import EMCDR
from ml.models.lightgcn import LightGCN
from ml.models.bi_tgcf import BiTGCF

logger = logging.getLogger(__name__)

PROCESSED_DIR = Path("data/amazon_2023/processed")
DEMO_DIR = Path("artifacts/demo")
PLOT_DIR = Path("artifacts/plots")
K_VALUES = [5, 10, 20]
POSITIVE_THRESHOLD = 3.5
SEED = 42

# ── Algorithm registry ────────────────────────────────────────────────────────

ALGORITHMS = {
    # Single-domain path: MF → NCF → LightGCN
    "MF": {
        "category": "single-domain",
        "order": 1,
        "color": "#4C78A8",
        "label": "MF (Matrix Factorization)",
    },
    "NCF": {
        "category": "single-domain",
        "order": 2,
        "color": "#F58518",
        "label": "NCF / NeuMF",
    },
    "LightGCN": {
        "category": "single-domain",
        "order": 3,
        "color": "#E45756",
        "label": "LightGCN",
    },
    # Cross-domain path: CMF → EMCDR → Bi-TGCF
    "CMF": {
        "category": "cross-domain",
        "order": 4,
        "color": "#72B7B2",
        "label": "CMF (Collective MF)",
    },
    "EMCDR": {
        "category": "cross-domain",
        "order": 5,
        "color": "#54A24B",
        "label": "EMCDR",
    },
    "Bi-TGCF": {
        "category": "cross-domain",
        "order": 6,
        "color": "#B279A2",
        "label": "Bi-TGCF",
    },
}


# ── Data loading ──────────────────────────────────────────────────────────────

def load_processed_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load processed parquet data and return (interactions, movies, games)."""
    logger.info("Loading processed parquets from %s", PROCESSED_DIR)
    interactions = pd.read_parquet(PROCESSED_DIR / "interactions.parquet")
    movies = pd.read_parquet(PROCESSED_DIR / "movies.parquet")
    games = pd.read_parquet(PROCESSED_DIR / "games.parquet")
    logger.info(
        "Loaded: %d interactions, %d movies, %d games",
        len(interactions), len(movies), len(games),
    )
    return interactions, movies, games


def build_mappings(
    interactions: pd.DataFrame,
) -> tuple[dict[str, int], dict[str, int], dict[int, str]]:
    """Build user/item ID → index mappings from interactions."""
    all_users = sorted(interactions["user_external_id"].unique())
    all_items = sorted(interactions["item_external_id"].unique())
    user_to_idx = {u: i for i, u in enumerate(all_users)}
    item_to_idx = {it: i for i, it in enumerate(all_items)}
    idx_to_item = {i: it for it, i in item_to_idx.items()}
    logger.info("Mappings: %d users, %d items", len(user_to_idx), len(item_to_idx))
    return user_to_idx, item_to_idx, idx_to_item


# ── Evaluation ────────────────────────────────────────────────────────────────

def evaluate_model(
    model_name: str,
    predict_fn,
    test_df: pd.DataFrame,
    train_df: pd.DataFrame,
    user_to_idx: dict[str, int],
    item_to_idx: dict[str, int],
    max_users: int = 2000,
) -> dict[str, float]:
    """Evaluate a model using leave-last-out test set.

    Args:
        model_name: Name for logging.
        predict_fn: Callable(user_idx) -> np.ndarray of scores for all items.
        test_df: Test interactions (ground truth).
        train_df: Train interactions (to exclude from recommendations).
        user_to_idx: User ID mapping.
        item_to_idx: Item ID mapping.
        max_users: Cap on number of users to evaluate (for speed).

    Returns:
        Aggregated metrics dict.
    """
    # Build per-user test set (items with rating >= threshold)
    test_relevant: dict[int, set[int]] = {}
    for _, row in test_df.iterrows():
        uid = user_to_idx.get(row["user_external_id"])
        iid = item_to_idx.get(row["item_external_id"])
        if uid is not None and iid is not None and row["rating"] >= POSITIVE_THRESHOLD:
            test_relevant.setdefault(uid, set()).add(iid)

    # Build per-user train set (to exclude)
    train_items: dict[int, set[int]] = {}
    for _, row in train_df.iterrows():
        uid = user_to_idx.get(row["user_external_id"])
        iid = item_to_idx.get(row["item_external_id"])
        if uid is not None and iid is not None:
            train_items.setdefault(uid, set()).add(iid)

    # Evaluate
    eval_users = sorted(test_relevant.keys())
    if len(eval_users) > max_users:
        rng = np.random.RandomState(SEED)
        eval_users = sorted(rng.choice(eval_users, max_users, replace=False))

    per_user = []
    for uid in eval_users:
        relevant = test_relevant.get(uid, set())
        if not relevant:
            continue
        try:
            scores = predict_fn(uid)
        except Exception:
            continue
        # Exclude train items
        exclude = train_items.get(uid, set())
        for iid in exclude:
            if 0 <= iid < len(scores):
                scores[iid] = -np.inf

        # Get top-K recommendations
        max_k = max(K_VALUES)
        top_indices = np.argsort(scores)[::-1][:max_k]
        recommended = top_indices.tolist()
        metrics = compute_all_metrics(recommended, relevant, k_values=K_VALUES)
        per_user.append(metrics)

    agg = aggregate_metrics(per_user)
    logger.info(
        "%s evaluation: %d users | NDCG@10=%.4f | Recall@10=%.4f | HR@10=%.4f",
        model_name, len(per_user),
        agg.get("ndcg@10", 0), agg.get("recall@10", 0), agg.get("hit_rate@10", 0),
    )
    return agg


# ── Training ──────────────────────────────────────────────────────────────────

def train_mf(train_df, user_to_idx, item_to_idx, device="cpu"):
    logger.info("=" * 60)
    logger.info("Training MF (Matrix Factorization)...")
    mf = MatrixFactorization(
        num_users=len(user_to_idx), num_items=len(item_to_idx),
        embedding_dim=64, device=device,
    )
    mf.fit(train_df, user_to_idx, item_to_idx, epochs=10, lr=0.005, reg_lambda=0.01, batch_size=4096)
    return mf


def train_cmf(train_df, user_to_idx, item_to_idx, device="cpu"):
    logger.info("=" * 60)
    logger.info("Training CMF (Collective Matrix Factorization)...")
    cmf = CMF(
        num_users=len(user_to_idx), num_items=len(item_to_idx),
        embedding_dim=64, device=device,
    )
    cmf.fit(train_df, user_to_idx, item_to_idx, epochs=10, lr=0.005, reg_lambda=0.01, batch_size=4096)
    return cmf


def train_ncf(train_df, user_to_idx, item_to_idx, device="cpu"):
    logger.info("=" * 60)
    logger.info("Training NCF / NeuMF...")
    ncf = NCF(
        num_users=len(user_to_idx), num_items=len(item_to_idx),
        gmf_dim=32, mlp_dim=32, mlp_layers=(128, 64), device=device,
    )
    ncf.fit(
        train_df, user_to_idx, item_to_idx,
        epochs=5, lr=0.001, batch_size=1024, num_negatives=4,
    )
    return ncf


def train_emcdr(train_df, user_to_idx, item_to_idx, device="cpu"):
    logger.info("=" * 60)
    logger.info("Training EMCDR...")
    emcdr = EMCDR(
        num_users=len(user_to_idx), num_items=len(item_to_idx),
        embedding_dim=64, device=device,
    )
    emcdr.fit(
        train_df, user_to_idx, item_to_idx,
        epochs_mf=5, epochs_map=10, lr=0.01, lr_map=0.001, batch_size=4096,
    )
    return emcdr


def train_lightgcn(train_df, user_to_idx, item_to_idx, device="cpu"):
    logger.info("=" * 60)
    logger.info("Training LightGCN...")
    lgcn = LightGCN(
        num_users=len(user_to_idx), num_items=len(item_to_idx),
        embedding_dim=64, n_layers=3, device=device,
    )
    lgcn.fit(train_df, user_to_idx, item_to_idx, epochs=30, lr=0.001, reg_lambda=1e-4)
    return lgcn


def train_bi_tgcf(train_df, user_to_idx, item_to_idx, device="cpu"):
    logger.info("=" * 60)
    logger.info("Training Bi-TGCF...")
    bi_tgcf = BiTGCF(
        num_users=len(user_to_idx), num_items=len(item_to_idx),
        embedding_dim=64, n_layers=2, device=device,
    )
    bi_tgcf.fit(
        train_df, user_to_idx, item_to_idx,
        epochs=20, lr=0.001, reg_lambda=1e-4, align_lambda=0.1,
    )
    return bi_tgcf


# ── Artifact saving ──────────────────────────────────────────────────────────

def save_mf_artifacts(mf: MatrixFactorization, dest: Path) -> None:
    m = mf.model
    np.save(dest / "mf_user.npy", m.user_embeddings.weight.detach().cpu().numpy())
    np.save(dest / "mf_item.npy", m.item_embeddings.weight.detach().cpu().numpy())
    np.save(dest / "mf_user_bias.npy", m.user_bias.weight.detach().cpu().numpy().flatten())
    np.save(dest / "mf_item_bias.npy", m.item_bias.weight.detach().cpu().numpy().flatten())
    np.save(dest / "mf_global_bias.npy", m.global_bias.detach().cpu().numpy())


def save_embedding_artifacts(name: str, user_emb: np.ndarray, item_emb: np.ndarray, dest: Path) -> None:
    np.save(dest / f"{name}_user.npy", user_emb)
    np.save(dest / f"{name}_item.npy", item_emb)
    logger.info("Saved %s embeddings: user=%s item=%s", name, user_emb.shape, item_emb.shape)


# ── Plotting ──────────────────────────────────────────────────────────────────

def plot_benchmark_results(results: dict[str, dict[str, float]], dest: Path) -> None:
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
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.002,
                        f"{val:.4f}", ha="center", va="bottom", fontsize=7)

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

    ax.bar(x[:len(sd_vals)] - width / 2, sd_vals, width, label="Single-Domain",
           color=[ALGORITHMS[n]["color"] for n in sd_names])
    ax.bar(x[:len(cd_vals)] + width / 2, cd_vals, width, label="Cross-Domain",
           color=[ALGORITHMS[n]["color"] for n in cd_names])

    all_labels_x = []
    for i in range(max(len(sd_names), len(cd_names))):
        parts = []
        if i < len(sd_names):
            parts.append(sd_names[i])
        if i < len(cd_names):
            parts.append(cd_names[i])
        all_labels_x.append(" / ".join(parts))

    ax.set_xticks(x[:len(all_labels_x)])
    ax.set_xticklabels(all_labels_x, fontsize=9)
    ax.set_ylabel("NDCG@10")
    ax.set_title("Single-Domain vs Cross-Domain: Evolutionary Comparison (NDCG@10)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(dest / "benchmark_evolutionary.png", dpi=150)
    plt.close(fig)

    # Radar / summary table
    _save_summary_table(results, algo_names, dest)


def _save_summary_table(results: dict, algo_names: list[str], dest: Path) -> None:
    """Save a markdown summary table."""
    lines = ["# Benchmark Results\n"]
    header = "| Algorithm | Category |"
    sep = "|-----------|----------|"
    for k in K_VALUES:
        header += f" NDCG@{k} | Recall@{k} | HR@{k} |"
        sep += "---------|----------|------|"
    lines.append(header)
    lines.append(sep)

    for name in algo_names:
        cat = ALGORITHMS[name]["category"]
        row = f"| **{name}** | {cat} |"
        for k in K_VALUES:
            ndcg = results[name].get(f"ndcg@{k}", 0)
            recall = results[name].get(f"recall@{k}", 0)
            hr = results[name].get(f"hit_rate@{k}", 0)
            row += f" {ndcg:.4f} | {recall:.4f} | {hr:.4f} |"
        lines.append(row)

    (dest / "benchmark_results.md").write_text("\n".join(lines))
    logger.info("Saved benchmark_results.md")


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    )
    np.random.seed(SEED)

    t_start = time.time()

    # ── 1. Load processed data ────────────────────────────────────────────
    interactions, movies_df, games_df = load_processed_data()

    # ── 2. Build ID mappings ──────────────────────────────────────────────
    user_to_idx, item_to_idx, idx_to_item = build_mappings(interactions)
    num_users = len(user_to_idx)
    num_items = len(item_to_idx)

    # ── 3. Split data ────────────────────────────────────────────────────
    train_df, val_df, test_df = leave_last_out_split(interactions, n_val=1, n_test=1)
    logger.info("Split: train=%d, val=%d, test=%d", len(train_df), len(val_df), len(test_df))

    # Detect device
    import torch
    device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Using device: %s", device)

    # ── 4. Train all models ──────────────────────────────────────────────
    models = {}
    timings = {}

    for algo_name, train_fn in [
        ("MF", lambda: train_mf(train_df, user_to_idx, item_to_idx, device)),
        ("CMF", lambda: train_cmf(train_df, user_to_idx, item_to_idx, device)),
        ("NCF", lambda: train_ncf(train_df, user_to_idx, item_to_idx, device)),
        ("EMCDR", lambda: train_emcdr(train_df, user_to_idx, item_to_idx, device)),
        ("LightGCN", lambda: train_lightgcn(train_df, user_to_idx, item_to_idx, device)),
        ("Bi-TGCF", lambda: train_bi_tgcf(train_df, user_to_idx, item_to_idx, device)),
    ]:
        t0 = time.time()
        models[algo_name] = train_fn()
        timings[algo_name] = time.time() - t0
        logger.info("%s trained in %.1fs", algo_name, timings[algo_name])

    # ── 5. Evaluate all models ───────────────────────────────────────────
    logger.info("=" * 60)
    logger.info("EVALUATION")
    results = {}

    def _predict_mf(uid):
        return models["MF"].predict(uid)

    def _predict_cmf(uid):
        return models["CMF"].predict(uid)

    def _predict_ncf(uid):
        return models["NCF"].predict(uid)

    def _predict_emcdr(uid):
        return models["EMCDR"].predict(uid)

    def _predict_lightgcn(uid):
        return models["LightGCN"].predict(uid)

    def _predict_bi_tgcf(uid):
        return models["Bi-TGCF"].predict(uid)

    for algo_name, predict_fn in [
        ("MF", _predict_mf),
        ("CMF", _predict_cmf),
        ("NCF", _predict_ncf),
        ("EMCDR", _predict_emcdr),
        ("LightGCN", _predict_lightgcn),
        ("Bi-TGCF", _predict_bi_tgcf),
    ]:
        results[algo_name] = evaluate_model(
            algo_name, predict_fn, test_df, train_df,
            user_to_idx, item_to_idx, max_users=2000,
        )
        results[algo_name]["train_time_s"] = timings[algo_name]

    # ── 6. Save demo artifacts ───────────────────────────────────────────
    logger.info("=" * 60)
    logger.info("SAVING ARTIFACTS")
    DEMO_DIR.mkdir(parents=True, exist_ok=True)

    # Save mappings
    with open(DEMO_DIR / "user_to_idx.json", "w") as f:
        json.dump(user_to_idx, f)
    with open(DEMO_DIR / "item_to_idx.json", "w") as f:
        json.dump(item_to_idx, f)
    with open(DEMO_DIR / "idx_to_item.json", "w") as f:
        json.dump(idx_to_item, f)

    # Save train interactions
    train_records = train_df[["user_external_id", "item_external_id", "rating"]].to_dict("records")
    with open(DEMO_DIR / "train_interactions.json", "w") as f:
        json.dump(train_records, f)

    # Save MF artifacts (special: has biases)
    save_mf_artifacts(models["MF"], DEMO_DIR)

    # Save embedding-based models
    save_embedding_artifacts("cmf", models["CMF"].get_user_embeddings(), models["CMF"].get_item_embeddings(), DEMO_DIR)
    save_embedding_artifacts("ncf", models["NCF"].get_user_embeddings(), models["NCF"].get_item_embeddings(), DEMO_DIR)
    save_embedding_artifacts("emcdr", models["EMCDR"].get_user_embeddings(), models["EMCDR"].get_item_embeddings(), DEMO_DIR)

    # LightGCN
    save_embedding_artifacts("lightgcn", models["LightGCN"]._user_emb_cache, models["LightGCN"]._item_emb_cache, DEMO_DIR)

    # Bi-TGCF
    save_embedding_artifacts("bi_tgcf", models["Bi-TGCF"].get_user_embeddings(), models["Bi-TGCF"].get_item_embeddings(), DEMO_DIR)

    # Save benchmark results as JSON
    with open(DEMO_DIR / "benchmark_results.json", "w") as f:
        json.dump(results, f, indent=2)

    # ── 7. Generate plots ────────────────────────────────────────────────
    logger.info("=" * 60)
    logger.info("GENERATING PLOTS")
    plot_benchmark_results(results, PLOT_DIR)

    # ── 8. Print summary ─────────────────────────────────────────────────
    logger.info("=" * 60)
    logger.info("BENCHMARK SUMMARY")
    logger.info("-" * 90)
    logger.info("%-12s %-14s %8s %10s %10s %8s", "Algorithm", "Category", "NDCG@10", "Recall@10", "HR@10", "Time(s)")
    logger.info("-" * 90)
    for name in sorted(results.keys(), key=lambda n: ALGORITHMS[n]["order"]):
        r = results[name]
        cat = ALGORITHMS[name]["category"]
        logger.info(
            "%-12s %-14s %8.4f %10.4f %10.4f %8.1f",
            name, cat,
            r.get("ndcg@10", 0), r.get("recall@10", 0), r.get("hit_rate@10", 0),
            r.get("train_time_s", 0),
        )
    logger.info("-" * 90)
    logger.info("Total time: %.1fs", time.time() - t_start)
    logger.info("Artifacts: %s", DEMO_DIR.resolve())
    logger.info("Plots: %s", PLOT_DIR.resolve())


if __name__ == "__main__":
    main()
