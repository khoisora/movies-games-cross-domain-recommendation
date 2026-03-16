"""Simple benchmark with robust evaluation."""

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

# Global progress tracking
progress_state = {
    'current_model': '',
    'current_stage': '',
    'start_time': None,
    'last_progress': 0,
    'total_users': 0,
    'evaluated_users': 0
}

def log_progress_interval():
    """Log progress every 10 seconds during long operations."""
    while progress_state['start_time']:
        current_time = time.time()
        elapsed = current_time - progress_state['start_time']
        
        if progress_state['current_stage'] == 'training':
            logger.info(f"  [PROGRESS] Training {progress_state['current_model']}... {elapsed:.1f}s elapsed")
        elif progress_state['current_stage'] == 'evaluation':
            if progress_state['total_users'] > 0:
                progress_pct = (progress_state['evaluated_users'] / progress_state['total_users']) * 100
                rate = progress_state['evaluated_users'] / elapsed if elapsed > 0 else 0
                eta = (progress_state['total_users'] - progress_state['evaluated_users']) / rate if rate > 0 else 0
                logger.info(f"  [PROGRESS] Evaluated {progress_state['evaluated_users']}/{progress_state['total_users']} users ({progress_pct:.1f}%) - {rate:.1f} users/sec - ETA: {eta:.0f}s")
            else:
                logger.info(f"  [PROGRESS] Evaluating {progress_state['current_model']}... {elapsed:.1f}s elapsed")
        
        time.sleep(10)

def start_progress_logging(model: str, stage: str, total: int = 0):
    """Start progress logging for a model/stage."""
    global progress_state
    progress_state.update({
        'current_model': model,
        'current_stage': stage,
        'start_time': time.time(),
        'last_progress': 0,
        'total_users': total,
        'evaluated_users': 0
    })
    
    # Start logging thread
    log_thread = threading.Thread(target=log_progress_interval, daemon=True)
    log_thread.start()
    return log_thread

def update_progress(evaluated: int):
    """Update progress during evaluation."""
    progress_state['evaluated_users'] = evaluated

def stop_progress_logging():
    """Stop progress logging."""
    progress_state['start_time'] = None

def analyze_model_results(results: Dict, data_info: Dict) -> Dict:
    """Analyze and compare model performance with detailed insights."""
    analysis = {
        'best_model': None,
        'rankings': {},
        'performance_tiers': {},
        'insights': [],
        'industry_comparison': {}
    }
    
    # Calculate rankings for each metric
    metrics = ['precision_at_k', 'recall_at_k', 'ndcg_at_k']
    for metric in metrics:
        sorted_models = sorted(
            [(name, data.get(metric, 0)) for name, data in results.items() if metric in data and data.get(metric, 0) > 0],
            key=lambda x: x[1], 
            reverse=True
        )
        analysis['rankings'][metric] = sorted_models
    
    # Determine best model (average rank across metrics)
    model_scores = {}
    for name in results.keys():
        if all(metric in results[name] for metric in metrics):
            # Calculate average rank (lower is better)
            ranks = []
            for metric in metrics:
                rank = next(i for i, (model, _) in enumerate(analysis['rankings'][metric]) if model == name)
                ranks.append(rank)
            model_scores[name] = np.mean(ranks)
    
    if model_scores:
        analysis['best_model'] = min(model_scores, key=model_scores.get)
    
    # Performance tiers
    for metric in metrics:
        if metric in analysis['rankings'] and analysis['rankings'][metric]:
            values = [score for _, score in analysis['rankings'][metric]]
            if values:
                median = np.median(values)
                analysis['performance_tiers'][metric] = {
                    'excellent': median * 1.5,
                    'good': median,
                    'baseline': median * 0.5
                }
    
    # Generate insights
    if analysis['best_model']:
        best_data = results[analysis['best_model']]
        analysis['insights'].append(f"🏆 Best model: {analysis['best_model'].upper()}")
        analysis['insights'].append(f"📊 Best NDCG@10: {best_data.get('ndcg_at_k', 0):.4f}")
        analysis['insights'].append(f"🎯 Best Recall@10: {best_data.get('recall_at_k', 0):.4f}")
    
    # Dataset density analysis
    density = data_info.get('density', 0)
    catalog_size = data_info.get('items', 0)
    analysis['insights'].append(f"📦 Catalog size: {catalog_size:,} items")
    analysis['insights'].append(f"🔥 Data density: {density:.4f} (higher is better)")
    
    # Industry comparison
    analysis['industry_comparison'] = {
        'our_catalog_size': catalog_size,
        'industry_small': '< 1K items (P@10: 0.05-0.15)',
        'industry_medium': '1K-10K items (P@10: 0.01-0.05)',
        'industry_large': '> 10K items (P@10: 0.001-0.01)',
        'our_category': 'industry_medium' if catalog_size < 10000 else 'industry_large',
        'performance_assessment': ''
    }
    
    # Assess performance relative to industry
    if analysis['best_model']:
        best_precision = results[analysis['best_model']].get('precision_at_k', 0)
        if catalog_size < 1000:  # Small catalog
            if best_precision > 0.05:
                assessment = "Excellent - exceeds industry standards for small catalogs"
            elif best_precision > 0.02:
                assessment = "Good - competitive with industry benchmarks"
            else:
                assessment = "Room for improvement - below industry average"
        elif catalog_size < 10000:  # Medium catalog
            if best_precision > 0.02:
                assessment = "Excellent - exceeds industry standards for medium catalogs"
            elif best_precision > 0.01:
                assessment = "Good - competitive with industry benchmarks"
            else:
                assessment = "Room for improvement - below industry average"
        else:  # Large catalog
            if best_precision > 0.005:
                assessment = "Excellent - exceeds industry standards for large catalogs"
            elif best_precision > 0.002:
                assessment = "Good - competitive with industry benchmarks"
            else:
                assessment = "Room for improvement - below industry average"
        
        analysis['industry_comparison']['performance_assessment'] = assessment
    
    return analysis


def setup_optimal_performance():
    """Configure PyTorch and multiprocessing for optimal performance."""
    # Set PyTorch to use all available CPU cores
    torch.set_num_threads(mp.cpu_count())
    
    # Enable GPU if available
    if torch.cuda.is_available():
        device = torch.device("cuda")
        logger.info(f"GPU available: {torch.cuda.get_device_name()}")
        logger.info(f"GPU memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
        # Enable cuDNN benchmark for consistent input sizes
        torch.backends.cudnn.benchmark = True
    else:
        device = torch.device("cpu")
        logger.info(f"Using CPU with {mp.cpu_count()} cores")
    
    return device


def simple_evaluate_model(model, test_df, train_df, user_to_idx, item_to_idx, k=10):
    """Evaluate a model on the test set.
    
    For each test user, generates top-k recommendations (excluding items
    seen during training) and computes Precision@k, Recall@k, NDCG@k.
    
    Only test interactions whose items also appear in training are used as
    ground truth (standard practice to avoid cold-start evaluation bias).
    """
    total_precision = 0.0
    total_recall = 0.0
    total_ndcg = 0.0
    evaluated_users = 0
    skipped_users = 0
    
    idx_to_item = {idx: ext for ext, idx in item_to_idx.items()}
    model_name = model.__class__.__name__
    
    # Items that appeared in training — only these can be meaningfully evaluated
    train_item_set = set(train_df['item_external_id'].unique())
    
    # Pre-compute each user's train items for exclusion
    train_user_items = train_df.groupby('user_external_id')['item_external_id'].apply(set).to_dict()
    
    test_users = test_df['user_external_id'].unique()
    # Reduce logging overhead for large user sets
    if len(test_users) <= 200:
        logger.info("Evaluating %d test users (model=%s)", len(test_users), model_name)
    
    for user_external_id in test_users:
        if user_external_id not in user_to_idx:
            skipped_users += 1
            continue
            
        user_idx = user_to_idx[user_external_id]
        
        # Ground truth: test items that also exist in training (not cold-start)
        all_test_items = set(test_df[test_df['user_external_id'] == user_external_id]['item_external_id'].unique())
        relevant_items = all_test_items & train_item_set
        if not relevant_items:
            skipped_users += 1
            continue
        
        # Items to exclude (already seen during training by this user)
        seen_items = train_user_items.get(user_external_id, set())
        seen_indices = {item_to_idx[it] for it in seen_items if it in item_to_idx}
        
        try:
            # All models return list[(item_idx, score)]
            if model_name == 'PopularityModel':
                recs_with_scores = model.recommend(top_k=k + len(seen_indices), exclude_items=seen_indices)
            else:
                recs_with_scores = model.recommend(user_idx, top_k=k + len(seen_indices), exclude_items=seen_indices)
            
            # Convert item indices → external IDs, skip already-seen items
            recs = []
            for idx, score in recs_with_scores:
                ext_id = idx_to_item.get(idx)
                if ext_id and ext_id not in seen_items:
                    recs.append(ext_id)
                if len(recs) >= k:
                    break
            
            if not recs:
                skipped_users += 1
                continue
            
            rec_items = set(recs[:k])
            
            # Precision@k
            hits = len(rec_items & relevant_items)
            precision = hits / len(rec_items)
            total_precision += precision
            
            # Recall@k
            recall = hits / len(relevant_items)
            total_recall += recall
            
            # NDCG@k (binary relevance, log2 discount)
            dcg = 0.0
            for i, item in enumerate(recs[:k]):
                if item in relevant_items:
                    dcg += 1.0 / np.log2(i + 2)  # i+2 because i is 0-indexed
            idcg = sum(1.0 / np.log2(i + 2) for i in range(min(len(relevant_items), k)))
            ndcg = dcg / idcg if idcg > 0 else 0.0
            total_ndcg += ndcg
            
            evaluated_users += 1
            
        except Exception as e:
            logger.warning("Error evaluating user %s: %s", user_external_id, e)
            skipped_users += 1
            continue
    
    logger.info("Evaluated %d users, skipped %d users", evaluated_users, skipped_users)
    
    if evaluated_users == 0:
        return {}
    
    return {
        'precision_at_k': total_precision / evaluated_users,
        'recall_at_k': total_recall / evaluated_users,
        'ndcg_at_k': total_ndcg / evaluated_users,
        'evaluated_users': evaluated_users,
        'skipped_users': skipped_users
    }


def parallel_evaluate_model(model, test_df, train_df, user_to_idx, item_to_idx, k=10, n_workers=None):
    """Parallel evaluation that handles edge cases."""
    if n_workers is None:
        n_workers = mp.cpu_count()
    
    test_users = test_df['user_external_id'].unique()
    logger.info("Evaluating %d test users with %d workers", len(test_users), n_workers)
    
    # Split users into batches
    batch_size = max(1, len(test_users) // n_workers)
    user_batches = [test_users[i:i + batch_size] for i in range(0, len(test_users), batch_size)]
    
    # Prepare arguments for each worker
    args_list = [(model, batch, test_df, train_df, user_to_idx, item_to_idx, k) for batch in user_batches]
    
    # Evaluate in parallel
    all_results = []
    with ProcessPoolExecutor(max_workers=n_workers) as executor:
        future_to_batch = {executor.submit(evaluate_user_batch, args): args for args in args_list}
        
        for future in as_completed(future_to_batch):
            try:
                batch_results = future.result()
                all_results.extend(batch_results)
            except Exception as e:
                logger.error("Batch evaluation failed: %s", e)
    
    # Aggregate results
    if not all_results:
        return {}
    
    total_precision = sum(r['precision'] for r in all_results)
    total_recall = sum(r['recall'] for r in all_results)
    total_ndcg = sum(r['ndcg'] for r in all_results)
    evaluated_users = len(all_results)
    
    logger.info("Evaluated %d users in parallel", evaluated_users)
    
    return {
        'precision_at_k': total_precision / evaluated_users,
        'recall_at_k': total_recall / evaluated_users,
        'ndcg_at_k': total_ndcg / evaluated_users,
        'evaluated_users': evaluated_users
    }


def evaluate_user_batch(args):
    """Evaluate a batch of users for parallel processing."""
    model, users_batch, test_df, train_df, user_to_idx, item_to_idx, k = args
    results = []
    for user_external_id in users_batch:
        try:
            # Handle different model types
            model_name = model.__class__.__name__
            
            if model_name == 'MatrixFactorization':
                # For MF model, get top-k by scoring all items
                scores = []
                for item_external_id in item_to_idx.keys():
                    if item_external_id in item_to_idx:
                        item_idx = item_to_idx[item_external_id]
                        try:
                            score = model.predict(user_to_idx[user_external_id], item_idx)
                            scores.append((item_external_id, float(score)))
                        except Exception:
                            continue
                
                scores.sort(key=lambda x: x[1], reverse=True)
                recs = [item_id for item_id, _ in scores[:k]]
                
            elif model_name == 'ItemBasedCF':
                user_idx = user_to_idx[user_external_id]
                recs_with_scores = model.recommend(user_idx, k)
                idx_to_external = {idx: ext for ext, idx in item_to_idx.items()}
                recs = [idx_to_external.get(idx, str(idx)) for idx, _ in recs_with_scores]
            elif model_name == 'UserBasedCF':
                user_idx = user_to_idx[user_external_id]
                recs_with_scores = model.recommend(user_idx, k)
                idx_to_external = {idx: ext for ext, idx in item_to_idx.items()}
                recs = [idx_to_external.get(idx, str(idx)) for idx, _ in recs_with_scores]
            elif model_name == 'PopularityModel':
                recs_with_scores = model.recommend(k)
                idx_to_external = {idx: ext for ext, idx in item_to_idx.items()}
                recs = [idx_to_external.get(idx, str(idx)) for idx, _ in recs_with_scores]
            else:
                recs = model.recommend(user_external_id, k, user_to_idx, item_to_idx)
                
            if not recs or len(recs) == 0:
                continue
                
            # Calculate metrics
            user_test = test_df[test_df['user_external_id'] == user_external_id]
            relevant_items = set(user_test['item_external_id'].unique())
            
            if not relevant_items:
                continue
                
            k_int = int(k)
            rec_items = set(recs[:k_int])
            
            precision = len(rec_items & relevant_items) / len(rec_items)
            recall = len(rec_items & relevant_items) / len(relevant_items)
            
            # Simple NDCG@k (binary relevance)
            dcg = 0.0
            idcg = 0.0
            for i, item in enumerate(recs[:k_int]):
                if item in relevant_items:
                    dcg += 1.0 / (i + 1)
            
            for i in range(min(len(relevant_items), k_int)):
                idcg += 1.0 / (i + 1)
            
            ndcg = dcg / idcg if idcg > 0 else 0.0
            
            results.append({
                'precision': precision,
                'recall': recall,
                'ndcg': ndcg
            })
            
        except Exception as e:
            continue
    
    return results


def plot_model_comparison(results, output_dir=None):
    """Create comprehensive comparison plots for model performance."""
    # Prepare data for plotting
    metrics_data = []
    for model_name, metrics in results.items():
        if metrics.get('evaluated_users', 0) > 0:  # Only include models that were evaluated
            metrics_data.append({
                'Model': model_name.upper(),
                'NDCG@10': metrics.get('ndcg_at_k', 0),
                'Recall@10': metrics.get('recall_at_k', 0),
                'Precision@10': metrics.get('precision_at_k', 0),
                'Users Evaluated': metrics.get('evaluated_users', 0),
                'Training Time (s)': metrics.get('training_time', 0),
                'Evaluation Time (s)': metrics.get('evaluation_time', 0)
            })
    
    if not metrics_data:
        logger.warning("No models with valid evaluation results to plot")
        return
    
    df = pd.DataFrame(metrics_data)
    
    # Set up the plotting style
    plt.style.use('seaborn-v0_8')
    sns.set_palette("husl")
    
    # Create figure with subplots
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle('Model Performance Comparison', fontsize=16, fontweight='bold')
    
    # Plot 1: NDCG@10
    ax1 = axes[0, 0]
    bars1 = ax1.bar(df['Model'], df['NDCG@10'], color=sns.color_palette("husl", len(df)))
    ax1.set_title('NDCG@10', fontweight='bold')
    ax1.set_ylabel('Score')
    ax1.tick_params(axis='x', rotation=45)
    # Add value labels on bars
    for bar in bars1:
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height + 0.001,
                f'{height:.4f}', ha='center', va='bottom', fontsize=10)
    
    # Plot 2: Recall@10
    ax2 = axes[0, 1]
    bars2 = ax2.bar(df['Model'], df['Recall@10'], color=sns.color_palette("husl", len(df)))
    ax2.set_title('Recall@10', fontweight='bold')
    ax2.set_ylabel('Score')
    ax2.tick_params(axis='x', rotation=45)
    for bar in bars2:
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height + 0.001,
                f'{height:.4f}', ha='center', va='bottom', fontsize=10)
    
    # Plot 3: Precision@10
    ax3 = axes[0, 2]
    bars3 = ax3.bar(df['Model'], df['Precision@10'], color=sns.color_palette("husl", len(df)))
    ax3.set_title('Precision@10', fontweight='bold')
    ax3.set_ylabel('Score')
    ax3.tick_params(axis='x', rotation=45)
    for bar in bars3:
        height = bar.get_height()
        ax3.text(bar.get_x() + bar.get_width()/2., height + 0.001,
                f'{height:.4f}', ha='center', va='bottom', fontsize=10)
    
    # Plot 4: Users Evaluated
    ax4 = axes[1, 0]
    bars4 = ax4.bar(df['Model'], df['Users Evaluated'], color=sns.color_palette("Greens", len(df)))
    ax4.set_title('Users Evaluated', fontweight='bold')
    ax4.set_ylabel('Count')
    ax4.tick_params(axis='x', rotation=45)
    for bar in bars4:
        height = bar.get_height()
        ax4.text(bar.get_x() + bar.get_width()/2., height + height*0.01,
                f'{int(height)}', ha='center', va='bottom', fontsize=10)
    
    # Plot 5: Training Time
    ax5 = axes[1, 1]
    bars5 = ax5.bar(df['Model'], df['Training Time (s)'], color=sns.color_palette("Oranges", len(df)))
    ax5.set_title('Training Time (seconds)', fontweight='bold')
    ax5.set_ylabel('Time (s)')
    ax5.tick_params(axis='x', rotation=45)
    for bar in bars5:
        height = bar.get_height()
        ax5.text(bar.get_x() + bar.get_width()/2., height + height*0.01,
                f'{height:.2f}', ha='center', va='bottom', fontsize=10)
    
    # Plot 6: Evaluation Time
    ax6 = axes[1, 2]
    bars6 = ax6.bar(df['Model'], df['Evaluation Time (s)'], color=sns.color_palette("Reds", len(df)))
    ax6.set_title('Evaluation Time (seconds)', fontweight='bold')
    ax6.set_ylabel('Time (s)')
    ax6.tick_params(axis='x', rotation=45)
    for bar in bars6:
        height = bar.get_height()
        ax6.text(bar.get_x() + bar.get_width()/2., height + height*0.01,
                f'{height:.2f}', ha='center', va='bottom', fontsize=10)
    
    plt.tight_layout()
    
    # Save the plot
    if output_dir is None:
        output_dir = Path("artifacts")
    else:
        output_dir = Path(output_dir)
    
    output_dir.mkdir(parents=True, exist_ok=True)
    plot_path = output_dir / "model_comparison.png"
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    logger.info(f"Model comparison plot saved to {plot_path}")
    
    # Also create a metrics summary table
    fig2, ax = plt.subplots(figsize=(12, 8))
    ax.axis('tight')
    ax.axis('off')
    
    # Prepare table data
    table_data = []
    headers = ['Model', 'NDCG@10', 'Recall@10', 'Precision@10', 'Users', 'Train Time', 'Eval Time']
    
    for _, row in df.iterrows():
        table_data.append([
            row['Model'],
            f"{row['NDCG@10']:.4f}",
            f"{row['Recall@10']:.4f}",
            f"{row['Precision@10']:.4f}",
            f"{int(row['Users Evaluated'])}",
            f"{row['Training Time (s)']:.2f}s",
            f"{row['Evaluation Time (s)']:.2f}s"
        ])
    
    # Create table
    table = ax.table(cellText=table_data, colLabels=headers, 
                    cellLoc='center', loc='center',
                    colColours=['#f3f3f3']*len(headers))
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1.2, 1.5)
    
    # Style the table
    for i in range(len(headers)):
        table[(0, i)].set_facecolor('#4CAF50')
        table[(0, i)].set_text_props(weight='bold', color='white')
    
    plt.title('Model Performance Summary Table', fontsize=14, fontweight='bold', pad=20)
    
    # Save table
    table_path = output_dir / "model_comparison_table.png"
    plt.savefig(table_path, dpi=300, bbox_inches='tight')
    logger.info(f"Model comparison table saved to {table_path}")
    
    plt.show()
    
    return plot_path, table_path


def main() -> None:
    setup_logging()
    parser = argparse.ArgumentParser(description="Simple benchmark with robust evaluation")
    parser.add_argument("--max-rows", type=int, default=100000, help="Max reviews per domain")
    parser.add_argument("--epochs", type=int, default=50, help="Training epochs for MF")
    parser.add_argument("--min-interactions", type=int, default=5, help="Min interactions per user (filters sparse users)")
    parser.add_argument("--min-item-interactions", type=int, default=10, help="Min interactions per item (creates denser catalog)")
    parser.add_argument("--split", choices=["leave_last_out", "temporal", "random"], default="leave_last_out", help="Data split strategy")
    parser.add_argument("--parallel", action="store_true", default=True, help="Use parallel evaluation (default: enabled)")
    parser.add_argument("--n-workers", type=int, default=None, help="Number of parallel workers (default: all cores)")
    parser.add_argument("--disable-gpu", action="store_true", help="Disable GPU acceleration (use CPU only)")
    parser.add_argument("--plot", action="store_true", help="Generate comparison plots")
    
    args = parser.parse_args()
    
    # Setup optimal performance
    device = setup_optimal_performance()
    if args.disable_gpu:
        device = torch.device("cpu")
        logger.info("GPU disabled, using CPU only")
    
    settings = get_settings()
    set_global_seed(settings.ml_seed)
    
    logger.info("=" * 60)
    logger.info("SIMPLE BENCHMARK START")
    logger.info("Max rows per domain: %d, Epochs: %d", args.max_rows, args.epochs)
    logger.info("Parallel: %s, Workers: %s", args.parallel, args.n_workers or mp.cpu_count())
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
    
    # Step 1b: Filter sparse users and items for denser catalog
    min_inter = args.min_interactions
    min_item_inter = args.min_item_interactions
    
    before_users = len(interactions)
    
    # Filter users first
    if min_inter > 1:
        user_counts = interactions['user_external_id'].value_counts()
        active_users = set(user_counts[user_counts >= min_inter].index)
        interactions = interactions[interactions['user_external_id'].isin(active_users)]
    
    # Then filter popular items
    if min_item_inter > 1:
        item_counts = interactions['item_external_id'].value_counts()
        popular_items = set(item_counts[item_counts >= min_item_inter].index)
        before_items = len(item_counts)
        interactions = interactions[interactions['item_external_id'].isin(popular_items)]
        logger.info("Filtered to %d popular items (>= %d interactions each): %d -> %d items",
                    len(popular_items), min_item_inter, before_items, len(popular_items))
    
    interactions = interactions.reset_index(drop=True)
    after_users = interactions['user_external_id'].nunique()
    after_items = interactions['item_external_id'].nunique()
    
    logger.info("Final dataset: %d interactions, %d users, %d items (density: %.4f)",
                len(interactions), after_users, after_items, 
                len(interactions)/(after_users*after_items))
    
    # Step 2: Split data
    logger.info("[Step 2] Splitting data (strategy=%s)...", args.split)
    from ml.data.data_splitter import temporal_split, random_split, leave_last_out_split
    
    if args.split == "leave_last_out":
        train_df, val_df, test_df = leave_last_out_split(interactions, n_val=1, n_test=1)
    elif args.split == "random":
        train_df, val_df, test_df = random_split(interactions, seed=settings.ml_seed)
    else:
        train_df, val_df, test_df = temporal_split(interactions)
    logger.info("Split: train=%d, val=%d, test=%d", len(train_df), len(val_df), len(test_df))
    
    # Data overlap diagnostics
    train_items = set(train_df['item_external_id'].unique())
    test_items = set(test_df['item_external_id'].unique())
    train_users = set(train_df['user_external_id'].unique())
    test_users_set = set(test_df['user_external_id'].unique())
    item_overlap = train_items & test_items
    user_overlap = train_users & test_users_set
    logger.info("Data overlap: %d/%d test items in train (%.1f%%), %d/%d test users in train (%.1f%%)",
                len(item_overlap), len(test_items), 100*len(item_overlap)/max(len(test_items),1),
                len(user_overlap), len(test_users_set), 100*len(user_overlap)/max(len(test_users_set),1))
    
    # Step 3: Build mappings
    logger.info("[Step 3] Building mappings...")
    # Include both train and test users/items to ensure they can be evaluated
    all_users = sorted(set(train_df["user_external_id"].unique()) | set(test_df["user_external_id"].unique()))
    all_items = sorted(set(train_df["item_external_id"].unique()) | set(test_df["item_external_id"].unique()))
    
    user_to_idx = {user_external_id: idx for idx, user_external_id in enumerate(all_users)}
    item_to_idx = {item_external_id: idx for idx, item_external_id in enumerate(all_items)}
    num_users = len(user_to_idx)
    num_items = len(item_to_idx)
    
    logger.info("Built mappings: %d users (%d train), %d items (%d train)", 
               num_users, len(train_df["user_external_id"].unique()), 
               num_items, len(train_df["item_external_id"].unique()))
    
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
    # Optimize for denser data: larger embeddings, lower learning rate
    mf_embedding_dim = min(128, max(64, num_items // 100))  # Scale with catalog size
    mf_lr = 0.005  # Lower learning rate for denser data
    mf_reg = 0.005  # Lower regularization
    
    logger.info("  MF config: %d dim, lr=%.3f, reg=%.3f", mf_embedding_dim, mf_lr, mf_reg)
    
    mf = MatrixFactorization(
        num_users=num_users,
        num_items=num_items,
        embedding_dim=mf_embedding_dim,
        device=device,  # Use optimal device (GPU if available)
    )
    # Start progress logging for MF training
    log_thread = start_progress_logging("MatrixFactorization", "training")
    mf.fit(train_df, user_to_idx, item_to_idx, epochs=args.epochs, lr=mf_lr, reg_lambda=mf_reg)
    stop_progress_logging()
    training_times["mf"] = time.time() - t0
    models["mf"] = mf
    
    # Item CF
    logger.info("Training Item CF...")
    t0 = time.time()
    from ml.models.item_cf import ItemBasedCF
    # Optimize CF for denser data: more neighbors for better coverage
    cf_neighbors = min(100, max(20, num_items // 50))  # Scale with catalog size
    logger.info("  CF config: %d neighbors, similarity=%s", cf_neighbors, config.cf_similarity)
    
    item_cf = ItemBasedCF(
        num_neighbors=cf_neighbors,
        similarity=config.cf_similarity,
    )
    # Optimize CF with parallel processing
    logger.info("  Computing item similarity (this may take a while...)")
    item_cf.fit(train_df, user_to_idx, item_to_idx)
    training_times["item_cf"] = time.time() - t0
    models["item_cf"] = item_cf
    
    # User CF
    logger.info("Training User CF...")
    t0 = time.time()
    from ml.models.user_cf import UserBasedCF
    user_cf = UserBasedCF(
        num_neighbors=cf_neighbors,
        similarity=config.cf_similarity,
    )
    logger.info("  Computing user similarity (this may take a while...)")
    user_cf.fit(train_df, user_to_idx, item_to_idx)
    training_times["user_cf"] = time.time() - t0
    models["user_cf"] = user_cf
    
    # Popularity
    logger.info("Training Popularity...")
    t0 = time.time()
    from ml.models.popularity import PopularityModel
    popularity = PopularityModel()
    popularity.fit(train_df, item_to_idx)
    training_times["popularity"] = time.time() - t0
    models["popularity"] = popularity
    
    # Step 5: Evaluate models
    logger.info("[Step 5] Evaluating models...")
    results = {}
    
    for name, model in models.items():
        logger.info("Evaluating %s...", name)
        t0 = time.time()
        
        # Use parallel evaluation for all models by default
        n_test_users = len(test_df['user_external_id'].unique())
        if args.parallel and n_test_users > 50:
            n_workers = args.n_workers or min(mp.cpu_count(), n_test_users // 10)
            logger.info("  Parallel evaluation: %d users, %d workers", n_test_users, n_workers)
            # Start progress logging for evaluation
            log_thread = start_progress_logging(name, "evaluation", n_test_users)
            metrics = parallel_evaluate_model(model, test_df, train_df, user_to_idx, item_to_idx, k=10, n_workers=n_workers)
            stop_progress_logging()
        else:
            logger.info("  Serial evaluation: %d users", n_test_users)
            log_thread = start_progress_logging(name, "evaluation", n_test_users)
            metrics = simple_evaluate_model(model, test_df, train_df, user_to_idx, item_to_idx, k=10)
            stop_progress_logging()
            
        metrics["training_time"] = training_times[name]
        metrics["evaluation_time"] = time.time() - t0
        results[name] = metrics
        
        if metrics.get('evaluated_users', 0) > 0:
            logger.info("%s: %d users | P@10=%.4f | R@10=%.4f | NDCG@10=%.4f", 
                       name, metrics['evaluated_users'], 
                       metrics['precision_at_k'], metrics['recall_at_k'], metrics['ndcg_at_k'])
        else:
            logger.warning("%s: No users evaluated", name)
    
    # Step 6: Print comparison
    logger.info("[Step 6] Benchmark Results")
    logger.info("=" * 80)
    
    print(f"{'Model':<12} {'Users':<6} {'NDCG@10':<10} {'Recall@10':<11} {'Precision@10':<13} {'Train Time':<11}")
    print("-" * 80)
    
    for name, metrics in results.items():
        users = metrics.get('evaluated_users', 0)
        ndcg = metrics.get('ndcg_at_k', 0.0)
        recall = metrics.get('recall_at_k', 0.0)
        precision = metrics.get('precision_at_k', 0.0)
        train_time = metrics.get('training_time', 0.0)
        print(f"{name:<12} {users:<6} {ndcg:<10.4f} {recall:<11.4f} "
              f"{precision:<13.4f} {train_time:<11.2f}")
    
    # Step 7: Comprehensive Analysis
    logger.info("[Step 7] Comprehensive Analysis")
    logger.info("=" * 60)
    
    # Prepare data info for analysis
    data_info = {
        'interactions': len(interactions),
        'users': after_users,
        'items': after_items,
        'density': len(interactions)/(after_users*after_items),
        'train_interactions': len(train_df),
        'test_interactions': len(test_df),
        'item_overlap': len(item_overlap),
        'user_overlap': len(user_overlap)
    }
    
    # Analyze results
    analysis = analyze_model_results(results, data_info)
    
    # Print detailed analysis
    logger.info("📊 MODEL PERFORMANCE ANALYSIS")
    logger.info("-" * 40)
    
    # Rankings
    for metric in ['precision_at_k', 'recall_at_k', 'ndcg_at_k']:
        if metric in analysis['rankings']:
            logger.info(f"\n🏆 {metric.upper()} Rankings:")
            for i, (model, score) in enumerate(analysis['rankings'][metric][:3], 1):
                logger.info(f"  {i}. {model.upper()}: {score:.4f}")
    
    # Best model insights
    logger.info("\n" + "=" * 60)
    logger.info("🎯 KEY INSIGHTS")
    logger.info("=" * 60)
    for insight in analysis['insights']:
        logger.info(insight)
    
    # Industry comparison
    industry = analysis['industry_comparison']
    logger.info(f"\n🌐 INDUSTRY COMPARISON")
    logger.info(f"Catalog size: {industry['our_catalog_size']:,} items")
    logger.info(f"Category: {industry['our_category'].replace('_', ' ').title()}")
    logger.info(f"Benchmarks: {industry.get('industry_small', '')}")
    logger.info(f"Assessment: {industry['performance_assessment']}")
    
    # Performance recommendations
    logger.info(f"\n💡 RECOMMENDATIONS")
    if analysis['best_model']:
        best = analysis['best_model']
        logger.info(f"• Use {best.upper()} for production - best overall performance")
        
        # Speed vs quality trade-off
        best_time = results[best]['training_time'] + results[best]['evaluation_time']
        fastest = min(results.keys(), key=lambda k: results[k]['training_time'] + results[k]['evaluation_time'])
        fastest_time = results[fastest]['training_time'] + results[fastest]['evaluation_time']
        
        if best != fastest:
            speedup = fastest_time / best_time
            logger.info(f"• Consider {fastest.upper()} for speed ({speedup:.1f}x faster) with slight quality loss")
        else:
            logger.info(f"• {best.upper()} offers both best quality and good speed")
    
    logger.info(f"• Increase data density for better metrics across all models")
    logger.info(f"• Consider neural approaches (Two-Tower, GraphSAGE) for further improvements")
    
    # Save results
    import json
    results_file = Path(settings.ml_artifacts_dir) / "simple_benchmark_results.json"
    results_file.parent.mkdir(parents=True, exist_ok=True)
    
    # Save results with analysis
    full_results = {
        'metrics': results,
        'analysis': analysis,
        'data_info': data_info,
        'config': {
            'max_rows': args.max_rows,
            'epochs': args.epochs,
            'min_interactions': args.min_interactions,
            'min_item_interactions': args.min_item_interactions,
            'split_strategy': args.split,
            'catalog_size': after_items,
            'density': data_info['density']
        }
    }
    
    with open(results_file, "w") as f:
        json.dump(full_results, f, indent=2)
    
    elapsed = time.time() - t_start
    logger.info("=" * 60)
    logger.info("BENCHMARK COMPLETED in %.1fs", elapsed)
    logger.info("Results saved to %s", results_file)
    
    # Generate plots if requested
    if args.plot:
        logger.info("Generating comparison plots...")
        try:
            plot_path, table_path = plot_model_comparison(results, settings.ml_artifacts_dir)
            logger.info("Plots saved successfully!")
        except Exception as e:
            logger.error("Failed to generate plots: %s", e)
    
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
