"""Books + Movies + Games Three-Domain Cross-Domain Benchmark.

Tests 5 graph models (LightGCN, HAGO, HeroGRAPH, LNAHGN, CUT) on a
three-domain dataset to evaluate cross-domain recommendation performance
with more complex domain relationships and larger data size.
"""

from __future__ import annotations

import argparse
import json
import logging
import multiprocessing as mp
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config.settings import get_settings
from app.utils.logging import setup_logging
from app.utils.seeds import set_global_seed
from ml.config import MLConfig
from ml.data.amazon_books_movies import create_sample_dataset
from ml.data.data_splitter import leave_last_out_split
from ml.evaluation.evaluator import Evaluator
from ml.evaluation.metrics import aggregate_metrics, compute_all_metrics
from ml.models.lightgcn import LightGCN
from ml.models.hago import HAGO
from ml.models.herograph import HeroGRAPH
from ml.models.lnahgn import LNAHGN
from ml.models.cut import CUT

logger = logging.getLogger(__name__)
POSITIVE_THRESHOLD = 4.0  # Higher threshold for Books + Movies + Games


def evaluate_recommendations(evaluator, recommend_fn, k=10):
    per_user = []
    evaluated = 0
    for user_idx, relevant in evaluator.user_relevant.items():
        if not relevant:
            continue
        exclude = evaluator.user_seen.get(user_idx, set())
        try:
            recs = recommend_fn(user_idx, k, exclude)
        except Exception:
            continue
        rec_ids = [item_id for item_id, _ in recs]
        per_user.append(compute_all_metrics(rec_ids, relevant, [k]))
        evaluated += 1
    agg = aggregate_metrics(per_user)
    return {
        "precision_at_k": agg.get(f"precision@{k}", 0.0),
        "recall_at_k": agg.get(f"recall@{k}", 0.0),
        "ndcg_at_k": agg.get(f"ndcg@{k}", 0.0),
        "evaluated_users": evaluated,
    }


def generate_plots(results, output_dir, dataset_name):
    output_dir.mkdir(parents=True, exist_ok=True)
    models = list(results.keys())
    ndcg = [results[m]["ndcg_at_k"] for m in models]
    recall = [results[m]["recall_at_k"] for m in models]
    precision = [results[m]["precision_at_k"] for m in models]
    train_times = [results[m]["training_time"] for m in models]

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    x = np.arange(len(models))
    w = 0.25
    colors = ["#9E9E9E", "#2196F3", "#4CAF50", "#FF9800", "#E91E63"][:len(models)]
    
    axes[0, 0].bar(x - w, ndcg, width=w, label="NDCG@10", color="#2196F3")
    axes[0, 0].bar(x, recall, width=w, label="Recall@10", color="#4CAF50")
    axes[0, 0].bar(x + w, precision, width=w, label="Precision@10", color="#FF9800")
    axes[0, 0].set_xticks(x)
    axes[0, 0].set_xticklabels([m.upper() for m in models], rotation=15, fontsize=8)
    axes[0, 0].legend()
    axes[0, 0].set_title(f"{dataset_name}: Ranking Metrics")

    axes[0, 1].bar(x, train_times, color=colors)
    axes[0, 1].set_xticks(x)
    axes[0, 1].set_xticklabels([m.upper() for m in models], rotation=15, fontsize=8)
    axes[0, 1].set_title("Training Time (s)")

    for idx, model in enumerate(models):
        axes[1, 0].scatter(train_times[idx], ndcg[idx], s=200, c=colors[idx], zorder=5)
        axes[1, 0].annotate(model.upper(), (train_times[idx], ndcg[idx]),
                           xytext=(5, 5), textcoords="offset points", fontsize=8)
    axes[1, 0].set_xlabel("Training Time (s)")
    axes[1, 0].set_ylabel("NDCG@10")
    axes[1, 0].set_title("Quality vs Speed")

    table_rows = [
        [m.upper(), f"{results[m]['ndcg_at_k']:.4f}", f"{results[m]['recall_at_k']:.4f}",
         f"{results[m]['precision_at_k']:.4f}", f"{results[m]['training_time']:.2f}"]
        for m in models
    ]
    axes[1, 1].axis("off")
    table = axes[1, 1].table(
        cellText=table_rows,
        colLabels=["Model", "NDCG@10", "Recall@10", "Precision@10", "Train(s)"],
        loc="center", cellLoc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1.1, 1.4)

    plt.suptitle(f"Cross-Domain Models: {dataset_name}", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plot_path = output_dir / f"{dataset_name.lower().replace(' ', '_')}_comparison.png"
    plt.savefig(plot_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return plot_path


def build_item_embeddings(items_df, config, batch_size=256):
    """Build content embeddings for LNAHGN."""
    from ml.features.text_embeddings import TextEmbeddingPipeline, build_item_text
    
    pipeline = TextEmbeddingPipeline(
        model_name=config.embedding_model,
        device=config.device if config.device != "cpu" else None,
        batch_size=batch_size,
    )
    
    texts = [
        build_item_text(
            title=str(row["title"]),
            domain=str(row["domain"]),
            genres=str(row["categories"]) if pd.notna(row.get("categories")) else None,
            description=str(row["description"]) if pd.notna(row.get("description")) else None,
        )
        for _, row in items_df.iterrows()
    ]
    
    return pipeline.encode_batch(texts)


def main():
    setup_logging("INFO")
    parser = argparse.ArgumentParser(description="Books + Movies + Games Three-Domain Benchmark")
    parser.add_argument("--max-reviews", type=int, default=100000, help="Max reviews per domain")
    parser.add_argument("--epochs", type=int, default=40, help="Training epochs")
    parser.add_argument("--min-user-interactions", type=int, default=5, help="Min user interactions")
    parser.add_argument("--min-item-interactions", type=int, default=5, help="Min item interactions")
    parser.add_argument("--use-sample", action="store_true", help="Use synthetic sample data")
    args = parser.parse_args()

    settings = get_settings()
    set_global_seed(settings.ml_seed)
    config = MLConfig.from_settings()

    if config.device == "cpu":
        threads = mp.cpu_count()
        torch.set_num_threads(threads)
        torch.set_num_interop_threads(max(1, threads // 2))

    logger.info("=" * 80)
    logger.info("BOOKS + MOVIES + GAMES THREE-DOMAIN BENCHMARK")
    logger.info("max_reviews=%d | epochs=%d | min_user=%d | min_item=%d",
                args.max_reviews, args.epochs, args.min_user_interactions, args.min_item_interactions)
    logger.info("=" * 80)

    t_start = time.time()
    
    # Load or create dataset
    if args.use_sample:
        logger.info("Creating synthetic Books + Movies + Games dataset...")
        data_path = Path("data/amazon_three_domains")
        interactions, items_df, density = create_sample_dataset(
            data_path, 
            max_reviews_per_domain=args.max_reviews,
            min_user_interactions=args.min_user_interactions,
            min_item_interactions=args.min_item_interactions,
            include_games=True,
        )
    else:
        # TODO: Load real Amazon data for 3 domains
        logger.error("Real Amazon data not available yet. Use --use-sample flag.")
        return

    train_df, val_df, test_df = leave_last_out_split(interactions, n_val=1, n_test=1)

    all_users = sorted(interactions["user_external_id"].unique())
    all_items = sorted(items_df["external_id"].unique())
    user_to_idx = {uid: idx for idx, uid in enumerate(all_users)}
    item_to_idx = {iid: idx for idx, iid in enumerate(all_items)}
    items_df = items_df.set_index("external_id").loc[all_items].reset_index()

    item_domain_map = dict(zip(items_df["external_id"], items_df["domain"]))
    positive_train_df = train_df[train_df["rating"] >= POSITIVE_THRESHOLD].copy()

    # Count domain distribution
    domain_counts = interactions.groupby("domain")["item_external_id"].nunique()
    book_count = domain_counts.get("books", 0)
    movie_count = domain_counts.get("movies", 0)
    game_count = domain_counts.get("games", 0)

    logger.info("Dataset: %d interactions | %d train | %d test | %d users | %d items | density=%.5f",
                len(interactions), len(train_df), len(test_df), len(user_to_idx), len(item_to_idx), density)
    logger.info("Domains: %d books | %d movies | %d games", book_count, movie_count, game_count)
    
    # Calculate domain ratios
    if book_count > 0:
        logger.info("Domain ratios (books:games): 1:%.1f", game_count / book_count)
    if movie_count > 0:
        logger.info("Domain ratios (movies:games): 1:%.1f", game_count / movie_count)

    # Build item content embeddings for LNAHGN
    logger.info("Building item content embeddings for LNAHGN...")
    item_content_embeddings = build_item_embeddings(items_df, config, batch_size=256)
    logger.info("Content embeddings: shape=%s", item_content_embeddings.shape)

    evaluator = Evaluator(test_df, train_df, user_to_idx, item_to_idx,
                          k_values=[10], positive_threshold=POSITIVE_THRESHOLD)

    results = {}

    # ── 1. LightGCN (Baseline) ──────────────────────────────────────────
    logger.info("\n" + "=" * 60)
    logger.info("Training LightGCN (baseline)...")
    logger.info("=" * 60)
    t = time.time()
    lgcn = LightGCN(
        num_users=len(user_to_idx),
        num_items=len(item_to_idx),
        embedding_dim=128,
        n_layers=4,
        device=config.device,
    )
    lgcn.fit(positive_train_df, user_to_idx, item_to_idx,
             epochs=args.epochs, lr=0.01, reg_lambda=1e-4)
    train_time = time.time() - t
    t_eval = time.time()
    metrics = evaluate_recommendations(evaluator, lgcn.recommend)
    metrics["training_time"] = train_time
    metrics["evaluation_time"] = time.time() - t_eval
    results["lightgcn"] = metrics
    logger.info("LightGCN: NDCG@10=%.4f | Recall@10=%.4f | Time=%.1fs",
                metrics["ndcg_at_k"], metrics["recall_at_k"], train_time)

    # ── 2. HAGO ─────────────────────────────────────────────────────────
    logger.info("\n" + "=" * 60)
    logger.info("Training HAGO (Heterogeneous Adaptive Graph Coordinators)...")
    logger.info("=" * 60)
    t = time.time()
    hago = HAGO(
        num_users=len(user_to_idx),
        num_items=len(item_to_idx),
        embedding_dim=128,
        n_layers=3,
        num_coordinators=12,  # More coordinators for 3 domains
        device=config.device,
    )
    hago.fit(positive_train_df, user_to_idx, item_to_idx, item_domain_map,
             epochs=args.epochs, lr=0.005, reg_lambda=1e-4)
    train_time = time.time() - t
    t_eval = time.time()
    metrics = evaluate_recommendations(evaluator, hago.recommend)
    metrics["training_time"] = train_time
    metrics["evaluation_time"] = time.time() - t_eval
    results["hago"] = metrics
    logger.info("HAGO: NDCG@10=%.4f | Recall@10=%.4f | Time=%.1fs",
                metrics["ndcg_at_k"], metrics["recall_at_k"], train_time)

    # ── 3. HeroGRAPH ────────────────────────────────────────────────────
    logger.info("\n" + "=" * 60)
    logger.info("Training HeroGRAPH (Heterogeneous Graph + Recurrent Attention)...")
    logger.info("=" * 60)
    t = time.time()
    hero = HeroGRAPH(
        num_users=len(user_to_idx),
        num_items=len(item_to_idx),
        embedding_dim=128,
        n_layers=3,
        device=config.device,
    )
    hero.fit(positive_train_df, user_to_idx, item_to_idx, item_domain_map,
             epochs=args.epochs, lr=0.003, reg_lambda=1e-4)
    train_time = time.time() - t
    t_eval = time.time()
    metrics = evaluate_recommendations(evaluator, hero.recommend)
    metrics["training_time"] = train_time
    metrics["evaluation_time"] = time.time() - t_eval
    results["herograph"] = metrics
    logger.info("HeroGRAPH: NDCG@10=%.4f | Recall@10=%.4f | Time=%.1fs",
                metrics["ndcg_at_k"], metrics["recall_at_k"], train_time)

    # ── 4. LNAHGN ───────────────────────────────────────────────────────
    logger.info("\n" + "=" * 60)
    logger.info("Training LNAHGN (Content-Guided Neighbor Aggregation)...")
    logger.info("=" * 60)
    t = time.time()
    lnahgn = LNAHGN(
        num_users=len(user_to_idx),
        num_items=len(item_to_idx),
        content_dim=item_content_embeddings.shape[1],
        embedding_dim=128,
        n_layers=3,
        device=config.device,
    )
    lnahgn.set_content_embeddings(item_content_embeddings)
    lnahgn.fit(positive_train_df, user_to_idx, item_to_idx, item_domain_map,
               epochs=args.epochs, lr=0.005, reg_lambda=1e-4)
    train_time = time.time() - t
    t_eval = time.time()
    metrics = evaluate_recommendations(evaluator, lnahgn.recommend)
    metrics["training_time"] = train_time
    metrics["evaluation_time"] = time.time() - t_eval
    results["lnahgn"] = metrics
    logger.info("LNAHGN: NDCG@10=%.4f | Recall@10=%.4f | Time=%.1fs",
                metrics["ndcg_at_k"], metrics["recall_at_k"], train_time)

    # ── 5. CUT ───────────────────────────────────────────────────────────
    logger.info("\n" + "=" * 60)
    logger.info("Training CUT (Cross-domain User Transfer)...")
    logger.info("=" * 60)
    t = time.time()
    cut = CUT(
        num_users=len(user_to_idx),
        num_items=len(item_to_idx),
        embedding_dim=128,
        n_layers=3,
        transfer_rank=32,
        device=config.device,
    )
    cut.fit(positive_train_df, user_to_idx, item_to_idx, item_domain_map,
            epochs=args.epochs, lr=0.005, reg_lambda=1e-4)
    train_time = time.time() - t
    t_eval = time.time()
    metrics = evaluate_recommendations(evaluator, cut.recommend)
    metrics["training_time"] = train_time
    metrics["evaluation_time"] = time.time() - t_eval
    results["cut"] = metrics
    logger.info("CUT: NDCG@10=%.4f | Recall@10=%.4f | Time=%.1fs",
                metrics["ndcg_at_k"], metrics["recall_at_k"], train_time)

    # ── Summary ──────────────────────────────────────────────────────────
    logger.info("\n" + "=" * 90)
    logger.info("THREE-DOMAIN BENCHMARK RESULTS")
    logger.info("=" * 90)
    logger.info("%-15s %-8s %-12s %-12s %-14s %-12s",
                "Model", "Users", "NDCG@10", "Recall@10", "Precision@10", "Train Time")
    logger.info("-" * 90)
    for name, m in results.items():
        logger.info("%-15s %-8d %-12.4f %-12.4f %-14.4f %-12.2f",
                    name, int(m["evaluated_users"]), m["ndcg_at_k"],
                    m["recall_at_k"], m["precision_at_k"], m["training_time"])

    best = max(results, key=lambda n: results[n]["ndcg_at_k"])
    logger.info("\nBest model: %s | NDCG@10=%.4f", best.upper(), results[best]["ndcg_at_k"])

    # Compare vs LightGCN
    lgcn_ndcg = results["lightgcn"]["ndcg_at_k"]
    for name, m in results.items():
        if name == "lightgcn":
            continue
        delta = ((m["ndcg_at_k"] - lgcn_ndcg) / max(lgcn_ndcg, 1e-8)) * 100
        logger.info("%s vs LightGCN: %+.1f%% NDCG@10", name.upper(), delta)

    plot_path = generate_plots(results, config.artifacts_dir, "Books + Movies + Games")

    output = {
        "metrics": results,
        "data_info": {
            "interactions": len(interactions),
            "train": len(train_df),
            "test": len(test_df),
            "users": len(user_to_idx),
            "items": len(item_to_idx),
            "density": density,
            "books": book_count,
            "movies": movie_count,
            "games": game_count,
        },
        "config": {
            "max_reviews": args.max_reviews,
            "epochs": args.epochs,
            "min_user_interactions": args.min_user_interactions,
            "min_item_interactions": args.min_item_interactions,
            "device": config.device,
        },
        "analysis": {
            "best_model": best,
            "total_time": time.time() - t_start,
            "plot_path": str(plot_path),
        },
    }

    results_path = config.artifacts_dir / "three_domain_benchmark_results.json"
    with open(results_path, "w") as f:
        json.dump(output, f, indent=2)

    logger.info("Plot: %s", plot_path)
    logger.info("Results: %s", results_path)
    logger.info("Total time: %.1fs", time.time() - t_start)


if __name__ == "__main__":
    main()
