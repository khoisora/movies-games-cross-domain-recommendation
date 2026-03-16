"""Test LightGCN's cross-domain recommendation capability.

Can LightGCN recommend games to users who only rated movies?
We'll:
1. Train on the full dataset (movies + games)
2. Identify movie-only users
3. Measure how many games appear in their top-K recommendations
4. Compare with Matrix Factorization baseline
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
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


def get_domain(item_id: str) -> str:
    """Identify domain from item_external_id prefix."""
    return "game" if item_id.startswith("B0") else "movie"


def filter_dense_interactions(df, min_user, min_item):
    filtered = df.copy()
    uc = filtered["user_external_id"].value_counts()
    filtered = filtered[filtered["user_external_id"].isin(uc[uc >= min_user].index)]
    ic = filtered["item_external_id"].value_counts()
    filtered = filtered[filtered["item_external_id"].isin(ic[ic >= min_item].index)]
    return filtered.reset_index(drop=True)


def analyze_cross_domain_recommendations(
    model, model_name: str, test_df: pd.DataFrame, user_to_idx: dict, item_to_idx: dict, k: int = 20
) -> dict[str, float]:
    """Analyze cross-domain recommendations for movie-only users."""
    # Add domain info to test interactions
    test_df = test_df.copy()
    test_df["domain"] = test_df["item_external_id"].apply(get_domain)

    # Identify movie-only users (only interacted with movies in train+test)
    all_interactions = pd.concat([test_df])  # We'll use test only for this analysis
    user_domains = all_interactions.groupby("user_external_id")["domain"].nunique()
    movie_only_users = set(user_domains[user_domains == 1].index)

    logger.info(f"Found {len(movie_only_users)} movie-only users in test set")

    # Item domain mapping
    item_domains = {iid: get_domain(iid) for iid in item_to_idx.keys()}

    cross_domain_metrics = {"movie_only_users": len(movie_only_users)}
    total_recs = 0
    game_recs = 0
    movie_recs = 0

    for user_external_id in movie_only_users:
        if user_external_id not in user_to_idx:
            continue

        user_idx = user_to_idx[user_external_id]

        # Get recommendations
        try:
            recs = model.recommend(user_idx, top_k=k, exclude_items=set())
        except Exception as e:
            logger.debug(f"Failed to get recs for user {user_external_id}: {e}")
            continue

        # Count domains in recommendations
        for item_idx, score in recs:
            # Map back to external ID
            item_external_id = next(iid for iid, idx in item_to_idx.items() if idx == item_idx)
            domain = item_domains.get(item_external_id, "unknown")
            total_recs += 1
            if domain == "game":
                game_recs += 1
            elif domain == "movie":
                movie_recs += 1

    cross_domain_metrics.update(
        {
            "total_recommendations": total_recs,
            "game_recommendations": game_recs,
            "movie_recommendations": movie_recs,
            "game_recommendation_ratio": game_recs / max(total_recs, 1),
            "movie_recommendation_ratio": movie_recs / max(total_recs, 1),
        }
    )

    logger.info(
        f"{model_name} cross-domain results: "
        f"{game_recs}/{total_recs} ({game_recs/max(total_recs,1):.2%}) games, "
        f"{movie_recs}/{total_recs} ({movie_recs/max(total_recs,1):.2%}) movies"
    )

    return cross_domain_metrics


def main() -> None:
    setup_logging("INFO")
    parser = argparse.ArgumentParser(description="Cross-domain recommendation test")
    parser.add_argument("--max-rows", type=int, default=200000)
    parser.add_argument("--min-user-interactions", type=int, default=5)
    parser.add_argument("--min-item-interactions", type=int, default=10)
    parser.add_argument("--mf-epochs", type=int, default=50)
    parser.add_argument("--lgcn-epochs", type=int, default=200)
    parser.add_argument("--embedding-dim", type=int, default=64)
    args = parser.parse_args()

    settings = get_settings()
    set_global_seed(settings.ml_seed)
    config = MLConfig.from_settings()

    logger.info("=" * 80)
    logger.info("Cross-domain recommendation test")
    logger.info("=" * 80)

    # Load data
    t0 = time.time()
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

    # Add domain analysis
    interactions["domain"] = interactions["item_external_id"].apply(get_domain)
    user_domains = interactions.groupby("user_external_id")["domain"].nunique()
    cross_users = (user_domains > 1).sum()
    movie_only_users = (user_domains == 1).sum()
    game_only_users = len(user_domains) - cross_users - movie_only_users

    item_domains = interactions.groupby("item_external_id")["domain"].first()
    movie_items = (item_domains == "movie").sum()
    game_items = (item_domains == "game").sum()

    logger.info(
        f"Dataset: {len(interactions)} interactions, {len(all_users)} users, {len(all_items)} items"
    )
    logger.info(
        f"Users: {cross_users} cross-domain, {movie_only_users} movie-only, {game_only_users} game-only"
    )
    logger.info(f"Items: {movie_items} movies, {game_items} games")
    logger.info(f"Data loaded in {time.time() - t0:.1f}s")

    results = {}

    # Train Matrix Factorization
    logger.info("\n" + "=" * 60)
    logger.info("Training Matrix Factorization")
    mf_t0 = time.time()
    mf = MatrixFactorization(
        num_users=len(user_to_idx), num_items=len(item_to_idx), embedding_dim=args.embedding_dim, device="cpu"
    )
    mf.fit(train_df, user_to_idx, item_to_idx, epochs=args.mf_epochs, batch_size=2048)
    mf_train_time = time.time() - mf_t0

    # Analyze MF cross-domain recommendations
    mf_cross = analyze_cross_domain_recommendations(mf, "MF", test_df, user_to_idx, item_to_idx)
    mf_cross["training_time"] = mf_train_time
    results["matrix_factorization"] = mf_cross

    # Train LightGCN
    logger.info("\n" + "=" * 60)
    logger.info("Training LightGCN")
    lgcn_t0 = time.time()
    lgcn = LightGCN(
        num_users=len(user_to_idx),
        num_items=len(item_to_idx),
        embedding_dim=args.embedding_dim,
        n_layers=3,
        device="cpu",
    )
    lgcn.fit(train_df, user_to_idx, item_to_idx, epochs=args.lgcn_epochs)
    lgcn_train_time = time.time() - lgcn_t0

    # Analyze LightGCN cross-domain recommendations
    lgcn_cross = analyze_cross_domain_recommendations(lgcn, "LightGCN", test_df, user_to_idx, item_to_idx)
    lgcn_cross["training_time"] = lgcn_train_time
    results["lightgcn"] = lgcn_cross

    # Summary
    logger.info("\n" + "=" * 80)
    logger.info("Cross-domain Recommendation Summary")
    logger.info("=" * 80)
    logger.info("%-20s %-12s %-12s %-12s %-12s", "Model", "Game Rec %", "Movie Rec %", "Total Recs", "Train Time")
    logger.info("%s", "-" * 80)
    for name, metrics in results.items():
        logger.info(
            "%-20s %-12.2f%% %-12.2f%% %-12d %-12.1fs",
            name,
            metrics["game_recommendation_ratio"] * 100,
            metrics["movie_recommendation_ratio"] * 100,
            metrics["total_recommendations"],
            metrics["training_time"],
        )

    # Save results
    artifacts = config.artifacts_dir
    artifacts.mkdir(parents=True, exist_ok=True)
    out_path = artifacts / "cross_domain_results.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    logger.info(f"Results saved to {out_path}")


if __name__ == "__main__":
    main()
