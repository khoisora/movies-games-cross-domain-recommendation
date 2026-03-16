#!/usr/bin/env python3
"""Fast benchmark with aggressive optimizations for speed."""

import argparse
import logging
import sys
import time
import threading
from pathlib import Path
from typing import Dict
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, as_completed

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns

from app.config.settings import get_settings
from app.utils.logging import setup_logging
from app.utils.seeds import set_global_seed

logger = logging.getLogger(__name__)

def setup_optimal_performance():
    """Configure for maximum speed."""
    torch.set_num_threads(mp.cpu_count())
    device = torch.device("cpu")  # Force CPU for consistency
    logger.info(f"Using CPU with {mp.cpu_count()} cores - OPTIMIZED FOR SPEED")
    return device

def simple_evaluate_model_fast(model, test_df, train_df, user_to_idx, item_to_idx, k=10, max_users=500):
    """Fast evaluation with user sampling."""
    train_item_set = set(train_df['item_external_id'].unique())
    train_user_items = train_df.groupby('user_external_id')['item_external_id'].apply(set).to_dict()
    
    # Sample users for faster evaluation
    test_users = test_df['user_external_id'].unique()
    if len(test_users) > max_users:
        test_users = np.random.choice(test_users, max_users, replace=False)
    
    model_name = model.__class__.__name__
    idx_to_item = {idx: ext for ext, idx in item_to_idx.items()}
    
    total_precision = 0.0
    total_recall = 0.0
    total_ndcg = 0.0
    evaluated_users = 0
    
    for user_external_id in test_users:
        if user_external_id not in user_to_idx:
            continue
            
        user_idx = user_to_idx[user_external_id]
        
        # Ground truth
        all_test_items = set(test_df[test_df['user_external_id'] == user_external_id]['item_external_id'].unique())
        relevant_items = all_test_items & train_item_set
        if not relevant_items:
            continue
        
        # Exclude seen items
        seen_items = train_user_items.get(user_external_id, set())
        seen_indices = {item_to_idx[it] for it in seen_items if it in item_to_idx}
        
        try:
            if model_name == 'PopularityModel':
                recs_with_scores = model.recommend(top_k=k + len(seen_indices), exclude_items=seen_indices)
            else:
                recs_with_scores = model.recommend(user_idx, top_k=k + len(seen_indices), exclude_items=seen_indices)
            
            recs = []
            for idx, score in recs_with_scores:
                ext_id = idx_to_item.get(idx)
                if ext_id and ext_id not in seen_items:
                    recs.append(ext_id)
                if len(recs) >= k:
                    break
            
            if not recs:
                continue
            
            rec_items = set(recs[:k])
            
            # Metrics
            hits = len(rec_items & relevant_items)
            precision = hits / len(rec_items)
            recall = hits / len(relevant_items)
            
            # NDCG
            dcg = 0.0
            for i, item in enumerate(recs[:k]):
                if item in relevant_items:
                    dcg += 1.0 / np.log2(i + 2)
            idcg = sum(1.0 / np.log2(i + 2) for i in range(min(len(relevant_items), k)))
            ndcg = dcg / idcg if idcg > 0 else 0.0
            
            total_precision += precision
            total_recall += recall
            total_ndcg += ndcg
            evaluated_users += 1
            
        except Exception as e:
            continue
    
    if evaluated_users == 0:
        return {}
    
    return {
        'precision_at_k': total_precision / evaluated_users,
        'recall_at_k': total_recall / evaluated_users,
        'ndcg_at_k': total_ndcg / evaluated_users,
        'evaluated_users': evaluated_users,
    }

def main() -> None:
    setup_logging()
    parser = argparse.ArgumentParser(description="Fast benchmark with speed optimizations")
    parser.add_argument("--max-rows", type=int, default=20000, help="Max reviews per domain")
    parser.add_argument("--epochs", type=int, default=15, help="Training epochs for MF")
    parser.add_argument("--min-interactions", type=int, default=5, help="Min interactions per user")
    parser.add_argument("--min-item-interactions", type=int, default=10, help="Min interactions per item")
    parser.add_argument("--max-eval-users", type=int, default=500, help="Max users for evaluation")
    parser.add_argument("--plot", action="store_true", help="Generate comparison plots")
    
    args = parser.parse_args()
    
    device = setup_optimal_performance()
    settings = get_settings()
    set_global_seed(settings.ml_seed)
    
    logger.info("=" * 60)
    logger.info("FAST BENCHMARK START - SPEED OPTIMIZED")
    logger.info(f"Max rows: {args.max_rows}, Epochs: {args.epochs}")
    logger.info(f"Min user interactions: {args.min_interactions}, Min item interactions: {args.min_item_interactions}")
    logger.info("=" * 60)
    
    t_start = time.time()
    
    # Step 1: Load and filter data aggressively
    logger.info("[Step 1] Loading and filtering data...")
    raw_dir = settings.raw_data_path
    
    from ml.data.amazon_dataset import build_unified_dataset
    interactions, items_df = build_unified_dataset(
        movie_reviews_path=raw_dir / "movies_reviews.jsonl.gz",
        game_reviews_path=raw_dir / "games_reviews.jsonl.gz",
        movie_meta_path=raw_dir / "movies_meta.jsonl.gz",
        game_meta_path=raw_dir / "games_meta.jsonl.gz",
        max_reviews_per_domain=args.max_rows,
    )
    
    logger.info(f"Loaded {len(interactions)} interactions")
    
    # Aggressive filtering for speed
    user_counts = interactions['user_external_id'].value_counts()
    active_users = set(user_counts[user_counts >= args.min_interactions].index)
    interactions = interactions[interactions['user_external_id'].isin(active_users)]
    
    item_counts = interactions['item_external_id'].value_counts()
    popular_items = set(item_counts[item_counts >= args.min_item_interactions].index)
    interactions = interactions[interactions['item_external_id'].isin(popular_items)].reset_index(drop=True)
    
    after_users = interactions['user_external_id'].nunique()
    after_items = interactions['item_external_id'].nunique()
    
    logger.info(f"Filtered dataset: {len(interactions)} interactions, {after_users} users, {after_items} items")
    density = len(interactions)/(after_users*after_items) if after_users > 0 and after_items > 0 else 0
    logger.info(f"Density: {density:.4f}")
    
    # Step 2: Split data
    logger.info("[Step 2] Splitting data...")
    from ml.data.data_splitter import leave_last_out_split
    train_df, val_df, test_df = leave_last_out_split(interactions, n_val=1, n_test=1)
    logger.info(f"Split: train={len(train_df)}, test={len(test_df)}")
    
    # Step 3: Build mappings
    logger.info("[Step 3] Building mappings...")
    all_users = sorted(set(train_df["user_external_id"].unique()) | set(test_df["user_external_id"].unique()))
    all_items = sorted(set(train_df["item_external_id"].unique()) | set(test_df["item_external_id"].unique()))
    user_to_idx = {u: i for i, u in enumerate(all_users)}
    item_to_idx = {it: i for i, it in enumerate(all_items)}
    
    num_users = len(all_users)
    num_items = len(all_items)
    
    logger.info(f"Mappings: {num_users} users, {num_items} items")
    
    # Step 4: Train models (fast versions)
    logger.info("[Step 4] Training models (fast mode)...")
    models = {}
    training_times = {}
    
    # Matrix Factorization - reduced epochs
    logger.info("Training Matrix Factorization (fast)...")
    t0 = time.time()
    from ml.models.matrix_factorization import MatrixFactorization
    
    mf = MatrixFactorization(
        num_users=num_users,
        num_items=num_items,
        embedding_dim=32,  # Reduced for speed
        device=device,
    )
    mf.fit(train_df, user_to_idx, item_to_idx, epochs=args.epochs, lr=0.01, reg_lambda=0.01)
    training_times["mf"] = time.time() - t0
    models["mf"] = mf
    
    # Popularity - fastest baseline
    logger.info("Training Popularity (fast)...")
    t0 = time.time()
    from ml.models.popularity import PopularityModel
    popularity = PopularityModel()
    popularity.fit(train_df, item_to_idx)
    training_times["popularity"] = time.time() - t0
    models["popularity"] = popularity
    
    # Skip CF models for speed (they're the bottleneck)
    logger.info("⚡  Skipping CF models for speed (biggest bottleneck)")
    
    # Step 5: Fast evaluation
    logger.info("[Step 5] Fast evaluation...")
    results = {}
    
    for name, model in models.items():
        logger.info(f"Evaluating {name}...")
        t0 = time.time()
        
        metrics = simple_evaluate_model_fast(
            model, test_df, train_df, user_to_idx, item_to_idx, 
            k=10, max_users=args.max_eval_users
        )
        
        metrics["training_time"] = training_times[name]
        metrics["evaluation_time"] = time.time() - t0
        results[name] = metrics
        
        if metrics.get('evaluated_users', 0) > 0:
            logger.info(f"{name}: {metrics['evaluated_users']} users | "
                       f"P@10={metrics['precision_at_k']:.4f} | "
                       f"R@10={metrics['recall_at_k']:.4f} | "
                       f"NDCG@10={metrics['ndcg_at_k']:.4f}")
    
    # Step 6: Results
    logger.info("[Step 6] Results")
    logger.info("=" * 60)
    
    print(f"{'Model':<12} {'Users':<6} {'NDCG@10':<10} {'Recall@10':<11} {'Precision@10':<13} {'Time (s)':<8}")
    print("-" * 70)
    
    for name, metrics in results.items():
        users = metrics.get('evaluated_users', 0)
        ndcg = metrics.get('ndcg_at_k', 0.0)
        recall = metrics.get('recall_at_k', 0.0)
        precision = metrics.get('precision_at_k', 0.0)
        total_time = metrics.get('training_time', 0.0) + metrics.get('evaluation_time', 0.0)
        print(f"{name:<12} {users:<6} {ndcg:<10.4f} {recall:<11.4f} "
              f"{precision:<13.4f} {total_time:<8.1f}")
    
    # Save results
    import json
    results_file = Path(settings.ml_artifacts_dir) / "fast_benchmark_results.json"
    results_file.parent.mkdir(parents=True, exist_ok=True)
    
    full_results = {
        'metrics': results,
        'data_info': {
            'interactions': len(interactions),
            'users': after_users,
            'items': after_items,
            'density': len(interactions)/(after_users*after_items),
        },
        'config': {
            'max_rows': args.max_rows,
            'epochs': args.epochs,
            'min_interactions': args.min_interactions,
            'min_item_interactions': args.min_item_interactions,
            'max_eval_users': args.max_eval_users,
        }
    }
    
    with open(results_file, "w") as f:
        json.dump(full_results, f, indent=2)
    
    elapsed = time.time() - t_start
    logger.info("=" * 60)
    logger.info(f"⚡ FAST BENCHMARK COMPLETED in {elapsed:.1f}s")
    logger.info(f"Results saved to {results_file}")
    logger.info("=" * 60)

if __name__ == "__main__":
    main()
