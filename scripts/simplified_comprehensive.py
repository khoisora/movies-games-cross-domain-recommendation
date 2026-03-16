#!/usr/bin/env python3
"""Simplified comprehensive benchmark with serial evaluation."""

import argparse
import logging
import sys
import time
from pathlib import Path
from typing import Dict
import multiprocessing as mp

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch_geometric.nn import SAGEConv
import matplotlib.pyplot as plt
import seaborn as sns

from app.config.settings import get_settings
from app.utils.logging import setup_logging
from app.utils.seeds import set_global_seed
from ml.models.matrix_factorization import MatrixFactorization

logger = logging.getLogger(__name__)

def setup_max_resources():
    """Configure for maximum CPU/GPU utilization."""
    torch.set_num_threads(mp.cpu_count())
    
    if torch.cuda.is_available():
        device = torch.device("cuda")
        logger.info(f"🚀 GPU ENABLED: {torch.cuda.get_device_name()}")
        torch.backends.cudnn.benchmark = True
    else:
        device = torch.device("cpu")
        logger.info(f"🚀 CPU MODE: Using {mp.cpu_count()} cores at maximum capacity")
    
    return device

def create_large_dense_dataset(max_rows: int = 50000, min_user_interactions: int = 3, min_item_interactions: int = 5):
    """Create a large, dense dataset."""
    logger.info("🔥 Creating large dense dataset...")
    
    settings = get_settings()
    raw_dir = settings.raw_data_path
    
    from ml.data.amazon_dataset import build_unified_dataset
    interactions, items_df = build_unified_dataset(
        movie_reviews_path=raw_dir / "movies_reviews.jsonl.gz",
        game_reviews_path=raw_dir / "games_reviews.jsonl.gz",
        movie_meta_path=raw_dir / "movies_meta.jsonl.gz",
        game_meta_path=raw_dir / "games_meta.jsonl.gz",
        max_reviews_per_domain=max_rows,
    )
    
    # Filter for density
    user_counts = interactions['user_external_id'].value_counts()
    active_users = set(user_counts[user_counts >= min_user_interactions].index)
    interactions = interactions[interactions['user_external_id'].isin(active_users)]
    
    item_counts = interactions['item_external_id'].value_counts()
    popular_items = set(item_counts[item_counts >= min_item_interactions].index)
    interactions = interactions[interactions['item_external_id'].isin(popular_items)].reset_index(drop=True)
    
    after_users = interactions['user_external_id'].nunique()
    after_items = interactions['item_external_id'].nunique()
    density = len(interactions)/(after_users*after_items) if after_users > 0 and after_items > 0 else 0
    
    logger.info(f"🎯 Dataset: {len(interactions):,} interactions, {after_users:,} users, {after_items:,} items")
    logger.info(f"🔥 Data density: {density:.4f}")
    
    return interactions, items_df, after_users, after_items, density

class SimpleGraphSAGE(nn.Module):
    """Simplified GraphSAGE."""
    
    def __init__(self, num_users, num_items, embedding_dim=64, hidden_dim=128):
        super().__init__()
        self.num_users = num_users
        self.num_items = num_items
        
        self.user_embedding = nn.Embedding(num_users, embedding_dim)
        self.item_embedding = nn.Embedding(num_items, embedding_dim)
        
        self.conv1 = SAGEConv(embedding_dim, hidden_dim)
        self.conv2 = SAGEConv(hidden_dim, embedding_dim)
        
        nn.init.xavier_uniform_(self.user_embedding.weight)
        nn.init.xavier_uniform_(self.item_embedding.weight)
    
    def forward(self, edge_index):
        x = torch.cat([self.user_embedding.weight, self.item_embedding.weight], dim=0)
        x = F.relu(self.conv1(x, edge_index))
        x = F.dropout(x, p=0.1, training=self.training)
        x = self.conv2(x, edge_index)
        
        user_embeddings = x[:self.num_users]
        item_embeddings = x[self.num_users:]
        
        return user_embeddings, item_embeddings
    
    def get_enriched_embeddings(self, edge_index):
        """Get GraphSAGE embeddings."""
        self.eval()
        with torch.no_grad():
            user_emb, item_emb = self(edge_index)
        return user_emb, item_emb
    
    def recommend(self, user_idx, top_k=10, exclude_items=None):
        if exclude_items is None:
            exclude_items = set()
        
        user_vec = self.user_embedding(torch.tensor([user_idx]))
        item_vecs = self.item_embedding.weight
        
        scores = torch.matmul(user_vec, item_vecs.T).squeeze()
        
        for item_idx in exclude_items:
            if item_idx < len(scores):
                scores[item_idx] = -float('inf')
        
        _, top_indices = torch.topk(scores, top_k + len(exclude_items))
        
        recommendations = []
        for idx in top_indices:
            if idx.item() not in exclude_items:
                recommendations.append((idx.item(), scores[idx].item()))
            if len(recommendations) >= top_k:
                break
        
        return recommendations

class SimpleTwoTower(nn.Module):
    """Simplified Two-Tower."""
    
    def __init__(self, num_users, num_items, input_dim=64, hidden_dim=256, output_dim=128):
        super().__init__()
        
        self.user_input_emb = nn.Embedding(num_users, input_dim)
        self.item_input_emb = nn.Embedding(num_items, input_dim)
        
        self.user_tower = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, output_dim)
        )
        
        self.item_tower = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, output_dim)
        )
        
        nn.init.xavier_uniform_(self.user_input_emb.weight)
        nn.init.xavier_uniform_(self.item_input_emb.weight)
    
    def forward(self, user_ids, item_ids):
        user_emb = self.user_input_emb(user_ids)
        item_emb = self.item_input_emb(item_ids)
        
        user_output = self.user_tower(user_emb)
        item_output = self.item_tower(item_emb)
        
        user_output = F.normalize(user_output, p=2, dim=1)
        item_output = F.normalize(item_output, p=2, dim=1)
        
        return user_output, item_output
    
    def recommend(self, user_idx, top_k=10, exclude_items=None):
        if exclude_items is None:
            exclude_items = set()
        
        user_emb = self.user_input_emb(torch.tensor([user_idx]))
        user_output = self.user_tower(user_emb)
        user_output = F.normalize(user_output, p=2, dim=1)
        
        item_emb = self.item_input_emb.weight
        item_output = self.item_tower(item_emb)
        item_output = F.normalize(item_output, p=2, dim=1)
        
        scores = torch.matmul(user_output, item_output.T).squeeze()
        
        for item_idx in exclude_items:
            if item_idx < len(scores):
                scores[item_idx] = -float('inf')
        
        _, top_indices = torch.topk(scores, top_k + len(exclude_items))
        
        recommendations = []
        for idx in top_indices:
            if idx.item() not in exclude_items:
                recommendations.append((idx.item(), scores[idx].item()))
            if len(recommendations) >= top_k:
                break
        
        return recommendations

class SimpleCombined(nn.Module):
    """Combined GraphSAGE + Two-Tower."""
    
    def __init__(self, num_users, num_items, sage_dim=64, tower_hidden=128, tower_output=64):
        super().__init__()
        self.num_users = num_users
        self.num_items = num_items
        
        self.graphsage = SimpleGraphSAGE(num_users, num_items, sage_dim, sage_dim)
        self.two_tower = SimpleTwoTower(num_users, num_items, sage_dim, tower_hidden, tower_output)
    
    def train_combined(self, train_df, user_to_idx, item_to_idx, epochs=15):
        """Train combined model."""
        logger.info("🔥 Training Combined GraphSAGE + Two-Tower...")
        
        # Create edge index
        user_ids = [user_to_idx[u] for u in train_df['user_external_id']]
        item_ids = [item_to_idx[it] for it in train_df['item_external_id']]
        
        edge_index_ui = torch.tensor([user_ids, [i + self.num_users for i in item_ids]])
        edge_index_iu = torch.tensor([[i + self.num_users for i in item_ids], user_ids])
        edge_index = torch.cat([edge_index_ui, edge_index_iu], dim=1)
        
        # Train GraphSAGE
        optimizer = optim.Adam(self.graphsage.parameters(), lr=0.01)
        
        for epoch in range(epochs // 2):
            self.graphsage.train()
            optimizer.zero_grad()
            
            user_embeddings, item_embeddings = self.graphsage(edge_index)
            
            loss = 0.0
            for i in range(0, len(user_ids), 100):
                batch_end = min(i + 100, len(user_ids))
                batch_user_ids = user_ids[i:batch_end]
                batch_item_ids = item_ids[i:batch_end]
                
                for j, (u_idx, i_idx) in enumerate(zip(batch_user_ids, batch_item_ids)):
                    user_vec = user_embeddings[u_idx]
                    item_vec = item_embeddings[i_idx].squeeze()
                    
                    pos_score = torch.matmul(user_vec, item_vec)
                    
                    neg_item_idx = torch.randint(0, self.num_items, (1,))
                    neg_item_vec = item_embeddings[neg_item_idx].squeeze()
                    neg_score = torch.matmul(user_vec, neg_item_vec)
                    
                    loss += torch.relu(1.0 - pos_score + neg_score)
            
            loss = loss / len(user_ids)
            loss.backward()
            optimizer.step()
        
        # Set GraphSAGE embeddings for Two-Tower
        user_embeddings, item_embeddings = self.graphsage.get_enriched_embeddings(edge_index)
        
        with torch.no_grad():
            self.two_tower.user_input_emb.weight.copy_(user_embeddings)
            self.two_tower.item_input_emb.weight.copy_(item_embeddings)
        
        # Train Two-Tower
        optimizer = optim.Adam(self.two_tower.parameters(), lr=0.01)
        criterion = nn.MSELoss()
        
        for epoch in range(epochs // 2):
            self.two_tower.train()
            total_loss = 0.0
            num_batches = 0
            
            train_shuffled = train_df.sample(frac=1.0).reset_index(drop=True)
            
            for i in range(0, len(train_shuffled), 512):
                batch = train_shuffled.iloc[i:i+512]
                
                user_ids_batch = torch.tensor([user_to_idx[u] for u in batch['user_external_id']])
                item_ids_batch = torch.tensor([item_to_idx[it] for it in batch['item_external_id']])
                ratings = torch.tensor(batch['rating'].values, dtype=torch.float32)
                
                optimizer.zero_grad()
                
                user_output, item_output = self.two_tower(user_ids_batch, item_ids_batch)
                scores = torch.sum(user_output * item_output, dim=1)
                
                scores = (scores + 1) / 2
                ratings_normalized = (ratings - ratings.min()) / (ratings.max() - ratings.min())
                
                loss = criterion(scores, ratings_normalized)
                
                loss.backward()
                optimizer.step()
                
                total_loss += loss.item()
                num_batches += 1
        
        logger.info("✅ Combined training complete")
    
    def get_enriched_embeddings(self, edge_index):
        """Get GraphSAGE embeddings."""
        self.eval()
        with torch.no_grad():
            user_emb, item_emb = self.graphsage(edge_index)
        return user_emb, item_emb
    
    def recommend(self, user_idx, top_k=10, exclude_items=None):
        return self.two_tower.recommend(user_idx, top_k, exclude_items)

def evaluate_model_serial(model, test_df, train_df, user_to_idx, item_to_idx, k=10):
    """Serial evaluation for reliability."""
    train_item_set = set(train_df['item_external_id'].unique())
    train_user_items = train_df.groupby('user_external_id')['item_external_id'].apply(set).to_dict()
    idx_to_item = {idx: ext for ext, idx in item_to_idx.items()}
    
    test_users = test_df['user_external_id'].unique()
    
    total_precision = 0.0
    total_recall = 0.0
    total_ndcg = 0.0
    evaluated_users = 0
    
    for i, user_external_id in enumerate(test_users):
        if i % 500 == 0:
            logger.info(f"  Evaluated {i}/{len(test_users)} users...")
        
        if user_external_id not in user_to_idx:
            continue
            
        user_idx = user_to_idx[user_external_id]
        
        # Ground truth
        all_test_items = set(test_df[test_df['user_external_id'] == user_external_id]['item_external_id'].unique())
        relevant_items = all_test_items & train_item_set
        if not relevant_items:
            continue
        
        # Items to exclude
        seen_items = train_user_items.get(user_external_id, set())
        seen_indices = {item_to_idx[it] for it in seen_items if it in item_to_idx}
        
        try:
            recs_with_scores = model.recommend(user_idx, top_k=k + len(seen_indices), exclude_items=seen_indices)
            
            # Convert to external IDs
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
            
            # Calculate metrics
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
        return {'evaluated_users': 0}
    
    return {
        'precision_at_k': total_precision / evaluated_users,
        'recall_at_k': total_recall / evaluated_users,
        'ndcg_at_k': total_ndcg / evaluated_users,
        'evaluated_users': evaluated_users,
    }

def generate_comparison_plots(results: Dict, save_dir: Path):
    """Generate comparison plots."""
    logger.info("📊 Generating comparison plots...")
    
    models = list(results.keys())
    metrics = ['precision_at_k', 'recall_at_k', 'ndcg_at_k']
    
    # Create figure
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle('🚀 Comprehensive Model Comparison: GraphSAGE vs Two-Tower vs Combined vs MF', fontsize=16, fontweight='bold')
    
    # 1. Metrics comparison
    ax1 = axes[0, 0]
    x = np.arange(len(models))
    width = 0.25
    
    for i, metric in enumerate(metrics):
        values = [results[model].get(metric, 0) for model in models]
        ax1.bar(x + i * width, values, width, label=metric.replace('_', '@').title(), alpha=0.8)
    
    ax1.set_xlabel('Models')
    ax1.set_ylabel('Score')
    ax1.set_title('Performance Metrics Comparison')
    ax1.set_xticks(x + width)
    ax1.set_xticklabels([m.upper() for m in models])
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # 2. Training time
    ax2 = axes[0, 1]
    train_times = [results[model].get('training_time', 0) for model in models]
    bars = ax2.bar(models, train_times, color=['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4'], alpha=0.8)
    ax2.set_ylabel('Training Time (seconds)')
    ax2.set_title('Training Time Comparison')
    ax2.set_yscale('log')
    
    for bar, time_val in zip(bars, train_times):
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height, f'{time_val:.2f}s', 
                ha='center', va='bottom' if time_val < 1 else 'top')
    
    plt.setp(ax2.get_xticklabels(), rotation=45, ha='right')
    
    # 3. Radar chart
    ax3 = axes[1, 0]
    angles = np.linspace(0, 2 * np.pi, len(metrics), endpoint=False).tolist()
    angles += angles[:1]
    
    ax3.remove()
    ax3 = fig.add_subplot(2, 2, 3, projection='polar')
    
    colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4']
    
    for i, model in enumerate(models):
        values = [results[model].get(metric, 0) for metric in metrics]
        values += values[:1]
        ax3.plot(angles, values, 'o-', linewidth=2, label=model.upper(), color=colors[i])
        ax3.fill(angles, values, alpha=0.25, color=colors[i])
    
    ax3.set_xticks(angles[:-1])
    ax3.set_xticklabels([m.replace('_', '@').title() for m in metrics])
    ax3.set_ylim(0, 1)
    ax3.set_title('Performance Radar Chart')
    ax3.legend(loc='upper right', bbox_to_anchor=(1.3, 1.0))
    
    # 4. Results table
    ax4 = axes[1, 1]
    ax4.axis('tight')
    ax4.axis('off')
    
    table_data = []
    headers = ['Model', 'Users', 'P@10', 'R@10', 'NDCG@10', 'Time']
    
    for model in models:
        row = [
            model.upper(),
            results[model].get('evaluated_users', 0),
            f"{results[model].get('precision_at_k', 0):.4f}",
            f"{results[model].get('recall_at_k', 0):.4f}",
            f"{results[model].get('ndcg_at_k', 0):.4f}",
            f"{results[model].get('training_time', 0):.2f}s"
        ]
        table_data.append(row)
    
    table = ax4.table(cellText=table_data, colLabels=headers, cellLoc='center', loc='center')
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1.2, 1.5)
    
    for i in range(len(headers)):
        table[(0, i)].set_facecolor('#40466e')
        table[(0, i)].set_text_props(weight='bold', color='white')
    
    # Highlight best model
    valid_models = {k: v for k, v in results.items() if v.get('ndcg_at_k', 0) > 0}
    if valid_models:
        best_model = max(valid_models.keys(), key=lambda k: valid_models[k]['ndcg_at_k'])
        best_idx = models.index(best_model)
        for j in range(len(headers)):
            table[(best_idx + 1, j)].set_facecolor('#4CAF50')
            table[(best_idx + 1, j)].set_text_props(weight='bold', color='white')
    
    plt.tight_layout()
    
    # Save plots
    plot_path = save_dir / "comprehensive_model_comparison.png"
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    logger.info(f"📊 Plot saved to {plot_path}")
    
    plt.close('all')
    return plot_path

def main() -> None:
    setup_logging()
    parser = argparse.ArgumentParser(description="Simplified comprehensive benchmark")
    parser.add_argument("--max-rows", type=int, default=50000, help="Max reviews per domain")
    parser.add_argument("--epochs", type=int, default=15, help="Training epochs")
    parser.add_argument("--min-user-interactions", type=int, default=3, help="Min interactions per user")
    parser.add_argument("--min-item-interactions", type=int, default=5, help="Min interactions per item")
    
    args = parser.parse_args()
    
    device = setup_max_resources()
    settings = get_settings()
    set_global_seed(settings.ml_seed)
    
    logger.info("=" * 100)
    logger.info("🚀 SIMPLIFIED COMPREHENSIVE BENCHMARK")
    logger.info(f"📊 Dataset: {args.max_rows:,} rows per domain")
    logger.info(f"🎯 Training: {args.epochs} epochs")
    logger.info("=" * 100)
    
    t_start = time.time()
    
    # Step 1: Create dataset
    logger.info("[Step 1] 📊 Creating dataset...")
    interactions, items_df, num_users, num_items, density = create_large_dense_dataset(
        args.max_rows, args.min_user_interactions, args.min_item_interactions
    )
    
    # Step 2: Split data
    logger.info("[Step 2] 🔄 Splitting data...")
    from ml.data.data_splitter import leave_last_out_split
    train_df, val_df, test_df = leave_last_out_split(interactions, n_val=1, n_test=1)
    logger.info(f"Split: train={len(train_df):,}, test={len(test_df):,}")
    
    # Step 3: Build mappings
    logger.info("[Step 3] 🗺️ Building mappings...")
    all_users = sorted(set(train_df["user_external_id"].unique()) | set(test_df["user_external_id"].unique()))
    all_items = sorted(set(train_df["item_external_id"].unique()) | set(test_df["item_external_id"].unique()))
    user_to_idx = {u: i for i, u in enumerate(all_users)}
    item_to_idx = {it: i for i, it in enumerate(all_items)}
    
    num_users_mapped = len(all_users)
    num_items_mapped = len(all_items)
    
    logger.info(f"Mappings: {num_users_mapped:,} users, {num_items_mapped:,} items")
    
    # Step 4: Train models
    logger.info("[Step 4] 🧠 Training 4 models...")
    models = {}
    training_times = {}
    
    # Model 1: Matrix Factorization
    logger.info("📈 Training Matrix Factorization...")
    t0 = time.time()
    
    mf = MatrixFactorization(
        num_users=num_users_mapped,
        num_items=num_items_mapped,
        embedding_dim=128,
        device=device,
    )
    mf.fit(train_df, user_to_idx, item_to_idx, epochs=args.epochs, lr=0.005, reg_lambda=0.005)
    training_times["matrix_factorization"] = time.time() - t0
    models["matrix_factorization"] = mf
    
    # Model 2: GraphSAGE
    logger.info("🧠 Training GraphSAGE...")
    t0 = time.time()
    
    graphsage = SimpleGraphSAGE(num_users_mapped, num_items_mapped, embedding_dim=64, hidden_dim=128)
    
    # Train GraphSAGE
    user_ids = [user_to_idx[u] for u in train_df['user_external_id']]
    item_ids = [item_to_idx[it] for it in train_df['item_external_id']]
    
    edge_index_ui = torch.tensor([user_ids, [i + graphsage.num_users for i in item_ids]])
    edge_index_iu = torch.tensor([[i + graphsage.num_users for i in item_ids], user_ids])
    edge_index = torch.cat([edge_index_ui, edge_index_iu], dim=1)
    
    optimizer = optim.Adam(graphsage.parameters(), lr=0.01)
    
    for epoch in range(args.epochs):
        graphsage.train()
        optimizer.zero_grad()
        
        user_embeddings, item_embeddings = graphsage(edge_index)
        
        loss = 0.0
        for i in range(0, len(user_ids), 100):
            batch_end = min(i + 100, len(user_ids))
            batch_user_ids = user_ids[i:batch_end]
            batch_item_ids = item_ids[i:batch_end]
            
            for j, (u_idx, i_idx) in enumerate(zip(batch_user_ids, batch_item_ids)):
                user_vec = user_embeddings[u_idx]
                item_vec = item_embeddings[i_idx].squeeze()
                
                pos_score = torch.matmul(user_vec, item_vec)
                neg_item_idx = torch.randint(0, graphsage.num_items, (1,))
                neg_item_vec = item_embeddings[neg_item_idx].squeeze()
                neg_score = torch.matmul(user_vec, neg_item_vec)
                
                loss += torch.relu(1.0 - pos_score + neg_score)
        
        loss = loss / len(user_ids)
        loss.backward()
        optimizer.step()
        
        if epoch % 5 == 0:
            logger.info(f"  GraphSAGE Epoch {epoch}/{args.epochs}: Loss = {loss.item():.4f}")
    
    training_times["graphsage"] = time.time() - t0
    models["graphsage"] = graphsage
    
    # Model 3: Two-Tower
    logger.info("🏗️ Training Two-Tower...")
    t0 = time.time()
    
    two_tower = SimpleTwoTower(num_users_mapped, num_items_mapped, input_dim=64, hidden_dim=256, output_dim=128)
    
    optimizer = optim.Adam(two_tower.parameters(), lr=0.01)
    criterion = nn.MSELoss()
    
    for epoch in range(args.epochs):
        two_tower.train()
        total_loss = 0.0
        num_batches = 0
        
        train_shuffled = train_df.sample(frac=1.0).reset_index(drop=True)
        
        for i in range(0, len(train_shuffled), 512):
            batch = train_shuffled.iloc[i:i+512]
            
            user_ids_batch = torch.tensor([user_to_idx[u] for u in batch['user_external_id']])
            item_ids_batch = torch.tensor([item_to_idx[it] for it in batch['item_external_id']])
            ratings = torch.tensor(batch['rating'].values, dtype=torch.float32)
            
            optimizer.zero_grad()
            
            user_output, item_output = two_tower(user_ids_batch, item_ids_batch)
            scores = torch.sum(user_output * item_output, dim=1)
            
            scores = (scores + 1) / 2
            ratings_normalized = (ratings - ratings.min()) / (ratings.max() - ratings.min())
            
            loss = criterion(scores, ratings_normalized)
            
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            num_batches += 1
        
        if epoch % 5 == 0:
            avg_loss = total_loss / num_batches if num_batches > 0 else 0
            logger.info(f"  Two-Tower Epoch {epoch}/{args.epochs}: Loss = {avg_loss:.4f}")
    
    training_times["two_tower"] = time.time() - t0
    models["two_tower"] = two_tower
    
    # Model 4: Combined
    logger.info("🔥 Training Combined GraphSAGE + Two-Tower...")
    t0 = time.time()
    
    combined = SimpleCombined(num_users_mapped, num_items_mapped)
    combined.train_combined(train_df, user_to_idx, item_to_idx, epochs=args.epochs)
    
    training_times["combined"] = time.time() - t0
    models["combined"] = combined
    
    # Step 5: Evaluate models
    logger.info("[Step 5] ⚡ Evaluating models...")
    results = {}
    
    for name, model in models.items():
        logger.info(f"Evaluating {name}...")
        t0 = time.time()
        
        metrics = evaluate_model_serial(model, test_df, train_df, user_to_idx, item_to_idx, k=10)
        
        metrics["training_time"] = training_times[name]
        metrics["evaluation_time"] = time.time() - t0
        results[name] = metrics
        
        if metrics.get('evaluated_users', 0) > 0:
            logger.info(f"✅ {name}: {metrics['evaluated_users']} users | "
                       f"P@10={metrics['precision_at_k']:.4f} | "
                       f"R@10={metrics['recall_at_k']:.4f} | "
                       f"NDCG@10={metrics['ndcg_at_k']:.4f}")
        else:
            logger.warning(f"❌ {name}: No users evaluated")
    
    # Step 6: Results and plots
    logger.info("[Step 6] 📊 Results and analysis...")
    
    # Print results
    logger.info("\n" + "=" * 100)
    logger.info("🏆 COMPREHENSIVE BENCHMARK RESULTS")
    logger.info("=" * 100)
    
    print(f"{'Model':<20} {'Users':<8} {'NDCG@10':<12} {'Recall@10':<12} {'Precision@10':<14} {'Train Time':<12}")
    print("-" * 100)
    
    for name, metrics in results.items():
        users = metrics.get('evaluated_users', 0)
        ndcg = metrics.get('ndcg_at_k', 0.0)
        recall = metrics.get('recall_at_k', 0.0)
        precision = metrics.get('precision_at_k', 0.0)
        train_time = metrics.get('training_time', 0.0)
        print(f"{name:<20} {users:<8} {ndcg:<12.4f} {recall:<12.4f} "
              f"{precision:<14.4f} {train_time:<12.2f}")
    
    # Analysis
    valid_models = {k: v for k, v in results.items() if v.get('ndcg_at_k', 0) > 0}
    if valid_models:
        best_model = max(valid_models.keys(), key=lambda k: valid_models[k]['ndcg_at_k'])
        logger.info(f"\n🏆 Best model: {best_model.upper()}")
        logger.info(f"📊 Best NDCG@10: {valid_models[best_model]['ndcg_at_k']:.4f}")
        
        if 'matrix_factorization' in valid_models and best_model != 'matrix_factorization':
            mf_ndcg = valid_models['matrix_factorization']['ndcg_at_k']
            best_ndcg = valid_models[best_model]['ndcg_at_k']
            improvement = (best_ndcg - mf_ndcg) / mf_ndcg * 100 if mf_ndcg > 0 else 0
            logger.info(f"🚀 Improvement over MF: {improvement:.1f}%")
    
    # Generate plots
    logger.info("\n📊 Generating plots...")
    try:
        plot_path = generate_comparison_plots(results, Path(settings.ml_artifacts_dir))
        logger.info(f"📊 Plot saved to {plot_path}")
    except Exception as e:
        logger.error(f"Failed to generate plots: {e}")
    
    # Save results
    import json
    results_file = Path(settings.ml_artifacts_dir) / "simplified_comprehensive_results.json"
    results_file.parent.mkdir(parents=True, exist_ok=True)
    
    full_results = {
        'metrics': results,
        'data_info': {
            'interactions': len(interactions),
            'users': num_users_mapped,
            'items': num_items_mapped,
            'density': density,
        },
        'config': {
            'max_rows': args.max_rows,
            'epochs': args.epochs,
        }
    }
    
    with open(results_file, "w") as f:
        json.dump(full_results, f, indent=2)
    
    logger.info(f"💾 Results saved to {results_file}")
    logger.info(f"⏱️  Total time: {time.time() - t_start:.1f}s")
    logger.info("=" * 100)
    logger.info("🎉 BENCHMARK COMPLETED!")
    logger.info("=" * 100)

if __name__ == "__main__":
    main()
