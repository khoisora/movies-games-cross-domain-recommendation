"""Quick benchmark of baseline models on Amazon data."""

import argparse
import logging
import sys
import time
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config.settings import get_settings
from app.utils.logging import setup_logging
from app.utils.seeds import set_global_seed

logger = logging.getLogger(__name__)


def main() -> None:
    setup_logging()
    parser = argparse.ArgumentParser(description="Quick benchmark of baseline models")
    parser.add_argument("--max-rows", type=int, default=1000, help="Max reviews per domain")
    parser.add_argument("--epochs", type=int, default=3, help="Training epochs")
    
    args = parser.parse_args()
    
    settings = get_settings()
    set_global_seed(settings.ml_seed)
    
    logger.info("=" * 60)
    logger.info("QUICK BENCHMARK START")
    logger.info("Max rows per domain: %d, Epochs: %d", args.max_rows, args.epochs)
    logger.info("=" * 60)
    
    t_start = time.time()
    
    # Step 1: Load and process data
    logger.info("[Step 1] Loading data...")
    from ml.data.amazon_dataset import build_unified_dataset
    
    raw_dir = settings.raw_data_path
    interactions, items_df = build_unified_dataset(
        movie_reviews_path=raw_dir / "movies_reviews.jsonl.gz",
        game_reviews_path=raw_dir / "games_reviews.jsonl.gz",
        movie_meta_path=raw_dir / "movies_meta.jsonl.gz",
        game_meta_path=raw_dir / "games_meta.jsonl.gz",
        max_reviews_per_domain=args.max_rows,
    )
    
    logger.info("Loaded %d interactions, %d items", len(interactions), len(items_df))
    
    # Step 2: Split data
    logger.info("[Step 2] Splitting data...")
    from ml.data.data_splitter import temporal_split
    train_df, val_df, test_df = temporal_split(interactions)
    logger.info("Split: train=%d, val=%d, test=%d", len(train_df), len(val_df), len(test_df))
    
    # Step 3: Build mappings
    logger.info("[Step 3] Building mappings...")
    unique_users = sorted(train_df["user_external_id"].unique())
    unique_items = sorted(train_df["item_external_id"].unique())
    
    user_to_idx = {user_external_id: idx for idx, user_external_id in enumerate(unique_users)}
    item_to_idx = {item_external_id: idx for idx, item_external_id in enumerate(unique_items)}
    num_users = len(user_to_idx)
    num_items = len(item_to_idx)
    
    logger.info("Built mappings: %d users, %d items", num_users, num_items)
    
    # Step 4: Train baseline models
    logger.info("[Step 4] Training baseline models...")
    from ml.config import MLConfig
    config = MLConfig.from_settings()
    
    models = {}
    training_times = {}
    
    # Matrix Factorization
    logger.info("Training Matrix Factorization...")
    t0 = time.time()
    from ml.models.matrix_factorization import MatrixFactorization
    mf = MatrixFactorization(
        num_users=num_users,
        num_items=num_items,
        embedding_dim=config.mf_embedding_dim,
        device=settings.ml_device,
    )
    mf.fit(train_df, user_to_idx, item_to_idx, epochs=args.epochs, lr=config.mf_lr, reg_lambda=config.mf_reg_lambda)
    training_times["mf"] = time.time() - t0
    models["mf"] = mf
    
    # Item CF
    logger.info("Training Item CF...")
    t0 = time.time()
    from ml.models.item_cf import ItemBasedCF
    item_cf = ItemBasedCF(
        num_neighbors=config.cf_num_neighbors,
        similarity=config.cf_similarity,
    )
    item_cf.fit(train_df, user_to_idx, item_to_idx)
    training_times["item_cf"] = time.time() - t0
    models["item_cf"] = item_cf
    
    # User CF
    logger.info("Training User CF...")
    t0 = time.time()
    from ml.models.user_cf import UserBasedCF
    user_cf = UserBasedCF(
        num_neighbors=config.cf_num_neighbors,
        similarity=config.cf_similarity,
    )
    user_cf.fit(train_df, user_to_idx, item_to_idx)
    training_times["user_cf"] = time.time() - t0
    models["user_cf"] = user_cf
    
    # Popularity
    logger.info("Training Popularity...")
    t0 = time.time()
    from ml.models.popularity import PopularityModel
    popularity = PopularityModel()
    popularity.fit(train_df, user_to_idx, item_to_idx)
    training_times["popularity"] = time.time() - t0
    models["popularity"] = popularity
    
    # Step 5: Evaluate models
    logger.info("[Step 5] Evaluating models...")
    from ml.evaluation.evaluator import Evaluator
    evaluator = Evaluator(test_df, user_to_idx, item_to_idx, config)
    
    results = {}
    for name, model in models.items():
        logger.info("Evaluating %s...", name)
        t0 = time.time()
        metrics = evaluator.evaluate_model(name, model)
        metrics["training_time"] = training_times[name]
        metrics["evaluation_time"] = time.time() - t0
        results[name] = metrics
        logger.info("%s metrics: %s", name, metrics)
    
    # Step 6: Print comparison
    logger.info("[Step 6] Benchmark Results")
    logger.info("=" * 80)
    
    print(f"{'Model':<12} {'NDCG@10':<10} {'Recall@10':<11} {'Precision@10':<13} {'Train Time':<11} {'Eval Time':<10}")
    print("-" * 80)
    
    for name, metrics in results.items():
        ndcg = metrics.get('ndcg_at_10', 0.0)
        recall = metrics.get('recall_at_10', 0.0)
        precision = metrics.get('precision_at_10', 0.0)
        train_time = metrics.get('training_time', 0.0)
        eval_time = metrics.get('evaluation_time', 0.0)
        print(f"{name:<12} {ndcg:<10.4f} {recall:<11.4f} "
              f"{precision:<13.4f} {train_time:<11.2f} {eval_time:<10.2f}")
    
    # Save results
    import json
    results_file = Path(settings.ml_artifacts_dir) / "benchmark_results.json"
    results_file.parent.mkdir(parents=True, exist_ok=True)
    with open(results_file, "w") as f:
        json.dump(results, f, indent=2)
    
    elapsed = time.time() - t_start
    logger.info("=" * 60)
    logger.info("BENCHMARK COMPLETED in %.1fs", elapsed)
    logger.info("Results saved to %s", results_file)
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
