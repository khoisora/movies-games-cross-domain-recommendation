"""Focused MF vs LightGCN benchmark.

Skips content-feature overhead (no text embeddings, no GraphSAGE, no Two-Tower).
Both models are pure collaborative filtering — only the interaction graph matters.
Uses all available CPU cores for maximum throughput.
"""

from __future__ import annotations

import argparse
import json
import logging
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config.settings import get_settings
from app.utils.logging import setup_logging
from app.utils.seeds import set_global_seed
from ml.config import MLConfig
from ml.data.amazon_dataset import build_unified_dataset
from ml.data.data_splitter import leave_last_out_split
from ml.evaluation.evaluator import Evaluator
from ml.evaluation.metrics import aggregate_metrics, compute_all_metrics
from ml.models.lightgcn import LightGCN
from ml.models.matrix_factorization import MatrixFactorization

logger = logging.getLogger(__name__)
POSITIVE_THRESHOLD = 3.5


def filter_dense_interactions(df, min_user, min_item):
    filtered = df.copy()
    uc = filtered["user_external_id"].value_counts()
    filtered = filtered[filtered["user_external_id"].isin(uc[uc >= min_user].index)]
    ic = filtered["item_external_id"].value_counts()
    filtered = filtered[filtered["item_external_id"].isin(ic[ic >= min_item].index)]
    return filtered.reset_index(drop=True)


def evaluate(evaluator: Evaluator, recommend_fn, k: int = 10) -> dict[str, float]:
    per_user = []
    n_eval = 0
    for user_idx, relevant in evaluator.user_relevant.items():
        if not relevant:
            continue
        exclude = evaluator.user_seen.get(user_idx, set())
        try:
            recs = recommend_fn(user_idx, k, exclude)
        except Exception:
            continue
        per_user.append(compute_all_metrics([i for i, _ in recs], relevant, [k]))
        n_eval += 1
    agg = aggregate_metrics(per_user)
    return {
        "ndcg_at_k": agg.get(f"ndcg@{k}", 0.0),
        "recall_at_k": agg.get(f"recall@{k}", 0.0),
        "precision_at_k": agg.get(f"precision@{k}", 0.0),
        "evaluated_users": n_eval,
    }


def main() -> None:
    setup_logging("INFO")
    parser = argparse.ArgumentParser(description="MF vs LightGCN focused benchmark")
    parser.add_argument("--max-rows", type=int, default=500000,
                        help="Max reviews per domain to load")
    parser.add_argument("--min-user-interactions", type=int, default=5)
    parser.add_argument("--min-item-interactions", type=int, default=10)
    # MF args
    parser.add_argument("--mf-epochs", type=int, default=100)
    parser.add_argument("--mf-dim", type=int, default=128)
    parser.add_argument("--mf-lr", type=float, default=0.005)
    parser.add_argument("--mf-reg", type=float, default=0.01)
    parser.add_argument("--mf-batch", type=int, default=4096)
    # LightGCN args
    parser.add_argument("--lgcn-epochs", type=int, default=500)
    parser.add_argument("--lgcn-dim", type=int, default=128)
    parser.add_argument("--lgcn-layers", type=int, default=4)
    parser.add_argument("--lgcn-lr", type=float, default=0.001)
    parser.add_argument("--lgcn-reg", type=float, default=1e-4)
    parser.add_argument("--lgcn-batch", type=int, default=4096)
    parser.add_argument("--lgcn-neg", type=int, default=1)
    args = parser.parse_args()

    # ── Max CPU utilisation ─────────────────────────────────────────────────
    n_cores = mp.cpu_count()
    torch.set_num_threads(n_cores)
    torch.set_num_interop_threads(max(1, n_cores // 2))
    logger.info("Using %d CPU cores (PyTorch threads=%d)", n_cores, torch.get_num_threads())

    settings = get_settings()
    set_global_seed(settings.ml_seed)
    config = MLConfig.from_settings()

    logger.info("=" * 80)
    logger.info("MF vs LightGCN — pure collaborative filtering benchmark")
    logger.info("max_rows=%d | min_user=%d | min_item=%d",
                args.max_rows, args.min_user_interactions, args.min_item_interactions)
    logger.info("=" * 80)

    # ── Load & filter data (no text embeddings needed) ──────────────────────
    t0 = time.time()
    logger.info("Loading raw data...")
    raw = settings.raw_data_path
    interactions, _ = build_unified_dataset(
        movie_reviews_path=raw / "movies_reviews.jsonl.gz",
        game_reviews_path=raw / "games_reviews.jsonl.gz",
        movie_meta_path=raw / "movies_meta.jsonl.gz",
        game_meta_path=raw / "games_meta.jsonl.gz",
        max_reviews_per_domain=args.max_rows,
    )
    interactions = filter_dense_interactions(
        interactions, args.min_user_interactions, args.min_item_interactions
    )

    train_df, val_df, test_df = leave_last_out_split(interactions, n_val=1, n_test=1)
    all_users = sorted(interactions["user_external_id"].unique())
    all_items = sorted(interactions["item_external_id"].unique())
    user_to_idx = {u: i for i, u in enumerate(all_users)}
    item_to_idx = {it: i for i, it in enumerate(all_items)}

    density = len(interactions) / max(len(all_users) * len(all_items), 1)
    logger.info(
        "Dataset: interactions=%d  train=%d  test=%d  users=%d  items=%d  density=%.5f",
        len(interactions), len(train_df), len(test_df),
        len(all_users), len(all_items), density,
    )
    logger.info("Data loaded in %.1fs", time.time() - t0)

    evaluator = Evaluator(
        test_df, train_df, user_to_idx, item_to_idx,
        k_values=[10], positive_threshold=POSITIVE_THRESHOLD,
    )
    results: dict[str, dict] = {}

    # ── Matrix Factorization ─────────────────────────────────────────────────
    logger.info("\n%s", "─" * 60)
    logger.info("Training Matrix Factorization  (dim=%d, epochs=%d, batch=%d)",
                args.mf_dim, args.mf_epochs, args.mf_batch)
    mf_t0 = time.time()
    mf = MatrixFactorization(
        num_users=len(user_to_idx),
        num_items=len(item_to_idx),
        embedding_dim=args.mf_dim,
        device="cpu",
    )
    mf.fit(
        train_df, user_to_idx, item_to_idx,
        epochs=args.mf_epochs,
        lr=args.mf_lr,
        reg_lambda=args.mf_reg,
        batch_size=args.mf_batch,
    )
    mf_train_time = time.time() - mf_t0
    mf_eval_t0 = time.time()
    mf_metrics = evaluate(evaluator, mf.recommend)
    mf_metrics["training_time"] = mf_train_time
    mf_metrics["evaluation_time"] = time.time() - mf_eval_t0
    results["matrix_factorization"] = mf_metrics
    logger.info("MF done: NDCG@10=%.4f  Recall@10=%.4f  (%.1fs train)",
                mf_metrics["ndcg_at_k"], mf_metrics["recall_at_k"], mf_train_time)

    # ── LightGCN ─────────────────────────────────────────────────────────────
    logger.info("\n%s", "─" * 60)
    logger.info("Training LightGCN  (dim=%d, layers=%d, epochs=%d, batch=%d)",
                args.lgcn_dim, args.lgcn_layers, args.lgcn_epochs, args.lgcn_batch)
    lgcn_t0 = time.time()
    lgcn = LightGCN(
        num_users=len(user_to_idx),
        num_items=len(item_to_idx),
        embedding_dim=args.lgcn_dim,
        n_layers=args.lgcn_layers,
        device="cpu",
    )
    lgcn.fit(
        train_df, user_to_idx, item_to_idx,
        epochs=args.lgcn_epochs,
        lr=args.lgcn_lr,
        reg_lambda=args.lgcn_reg,
        batch_size=args.lgcn_batch,
        num_negatives=args.lgcn_neg,
    )
    lgcn_train_time = time.time() - lgcn_t0
    lgcn_eval_t0 = time.time()
    lgcn_metrics = evaluate(evaluator, lgcn.recommend)
    lgcn_metrics["training_time"] = lgcn_train_time
    lgcn_metrics["evaluation_time"] = time.time() - lgcn_eval_t0
    results["lightgcn"] = lgcn_metrics
    logger.info("LightGCN done: NDCG@10=%.4f  Recall@10=%.4f  (%.1fs train)",
                lgcn_metrics["ndcg_at_k"], lgcn_metrics["recall_at_k"], lgcn_train_time)

    # ── Summary ──────────────────────────────────────────────────────────────
    logger.info("\n%s", "=" * 80)
    logger.info("%-25s %-10s %-12s %-12s %-14s %-12s",
                "Model", "Users", "NDCG@10", "Recall@10", "Precision@10", "Train Time")
    logger.info("%s", "-" * 80)
    for name, m in results.items():
        logger.info("%-25s %-10d %-12.4f %-12.4f %-14.4f %-12.1fs",
                    name, m["evaluated_users"],
                    m["ndcg_at_k"], m["recall_at_k"], m["precision_at_k"],
                    m["training_time"])
    best = max(results, key=lambda k: results[k]["ndcg_at_k"])
    logger.info("\nBest: %s  NDCG@10=%.4f", best.upper(), results[best]["ndcg_at_k"])

    # Save
    artifacts = config.artifacts_dir
    artifacts.mkdir(parents=True, exist_ok=True)
    out = {
        "metrics": results,
        "data_info": {
            "interactions": len(interactions),
            "train": len(train_df),
            "test": len(test_df),
            "users": len(all_users),
            "items": len(all_items),
            "density": density,
        },
        "config": vars(args),
    }
    out_path = artifacts / "mf_vs_lightgcn_results.json"
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    logger.info("Results saved to %s", out_path)
    logger.info("Total time: %.1fs", time.time() - t0)


if __name__ == "__main__":
    main()
