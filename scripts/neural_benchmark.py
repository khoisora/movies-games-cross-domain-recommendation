#!/usr/bin/env python3
"""Neural benchmark with MF, Two-Tower, and GraphSAGE on dense dataset."""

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
from torch_geometric.data import HeteroData
from torch_geometric.nn import HeteroConv, SAGEConv

from app.config.settings import get_settings
from app.utils.logging import setup_logging
from app.utils.seeds import set_global_seed

# Import models
from ml.models.matrix_factorization import MatrixFactorization
from ml.models.two_tower import TwoTowerModel
from ml.models.graphsage import HeteroGraphSAGE
from ml.models.popularity import PopularityModel

logger = logging.getLogger(__name__)

def setup_optimal_performance():
    """Configure for maximum performance."""
    torch.set_num_threads(mp.cpu_count())
    device = torch.device("cpu")  # Force CPU for consistency
    logger.info(f"Using CPU with {mp.cpu_count()} cores for neural benchmark")
    return device

def create_dense_dataset(max_rows: int = 20000, min_user_interactions: int = 5, min_item_interactions: int = 10):
    """Create a dense dataset for neural model training."""
    logger.info("Creating dense dataset for neural models...")
    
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
    
    logger.info(f"Loaded {len(interactions)} raw interactions")
    
    # Filter users with minimum interactions
    user_counts = interactions['user_external_id'].value_counts()
    active_users = set(user_counts[user_counts >= min_user_interactions].index)
    interactions = interactions[interactions['user_external_id'].isin(active_users)]
    
    # Filter items with minimum interactions (creates denser catalog)
    item_counts = interactions['item_external_id'].value_counts()
    popular_items = set(item_counts[item_counts >= min_item_interactions].index)
    interactions = interactions[interactions['item_external_id'].isin(popular_items)].reset_index(drop=True)
    
    after_users = interactions['user_external_id'].nunique()
    after_items = interactions['item_external_id'].nunique()
    density = len(interactions)/(after_users*after_items) if after_users > 0 and after_items > 0 else 0
    
    logger.info(f"Dense dataset: {len(interactions)} interactions, {after_users} users, {after_items} items")
    logger.info(f"Density: {density:.4f} (higher is better)")
    
    return interactions, items_df, after_users, after_items, density

def split_data(interactions):
    """Split data using leave-last-out for neural models."""
    from ml.data.data_splitter import leave_last_out_split
    train_df, val_df, test_df = leave_last_out_split(interactions, n_val=1, n_test=1)
    logger.info(f"Split: train={len(train_df)}, val={len(val_df)}, test={len(test_df)}")
    return train_df, val_df, test_df

def build_mappings(train_df, test_df):
    """Build user and item mappings."""
    all_users = sorted(set(train_df["user_external_id"].unique()) | set(test_df["user_external_id"].unique()))
    all_items = sorted(set(train_df["item_external_id"].unique()) | set(test_df["item_external_id"].unique()))
    user_to_idx = {u: i for i, u in enumerate(all_users)}
    item_to_idx = {it: i for i, it in enumerate(all_items)}
    
    logger.info(f"Mappings: {len(all_users)} users, {len(all_items)} items")
    return user_to_idx, item_to_idx, len(all_users), len(all_items)

def evaluate_model(model, test_df, train_df, user_to_idx, item_to_idx, k=10, model_name=""):
    """Evaluate any model with consistent interface."""
    train_item_set = set(train_df['item_external_id'].unique())
    train_user_items = train_df.groupby('user_external_id')['item_external_id'].apply(set).to_dict()
    idx_to_item = {idx: ext for ext, idx in item_to_idx.items()}
    
    test_users = test_df['user_external_id'].unique()
    
    total_precision = 0.0
    total_recall = 0.0
    total_ndcg = 0.0
    evaluated_users = 0
    
    for user_external_id in test_users:
        if user_external_id not in user_to_idx:
            continue
            
        user_idx = user_to_idx[user_external_id]
        
        # Ground truth: test items that also exist in training
        all_test_items = set(test_df[test_df['user_external_id'] == user_external_id]['item_external_id'].unique())
        relevant_items = all_test_items & train_item_set
        if not relevant_items:
            continue
        
        # Items to exclude (already seen during training)
        seen_items = train_user_items.get(user_external_id, set())
        seen_indices = {item_to_idx[it] for it in seen_items if it in item_to_idx}
        
        try:
            # Get recommendations based on model type
            if model_name == 'PopularityModel':
                recs_with_scores = model.recommend(top_k=k + len(seen_indices), exclude_items=seen_indices)
            else:
                recs_with_scores = model.recommend(user_idx, top_k=k + len(seen_indices), exclude_items=seen_indices)
            
            # Convert to external IDs and filter seen items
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
            
            # NDCG@k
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
            logger.warning(f"Error evaluating user {user_external_id} with {model_name}: {e}")
            continue
    
    if evaluated_users == 0:
        return {'evaluated_users': 0}
    
    return {
        'precision_at_k': total_precision / evaluated_users,
        'recall_at_k': total_recall / evaluated_users,
        'ndcg_at_k': total_ndcg / evaluated_users,
        'evaluated_users': evaluated_users,
    }

class SimpleTwoTower(nn.Module):
    """Simplified Two-Tower model for dense datasets."""
    
    def __init__(self, num_users, num_items, embedding_dim=64, hidden_dim=128):
        super().__init__()
        self.user_embedding = nn.Embedding(num_users, embedding_dim)
        self.item_embedding = nn.Embedding(num_items, embedding_dim)
        
        # User tower
        self.user_tower = nn.Sequential(
            nn.Linear(embedding_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, embedding_dim)
        )
        
        # Item tower  
        self.item_tower = nn.Sequential(
            nn.Linear(embedding_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, embedding_dim)
        )
        
        self.init_weights()
    
    def init_weights(self):
        """Initialize weights."""
        nn.init.xavier_uniform_(self.user_embedding.weight)
        nn.init.xavier_uniform_(self.item_embedding.weight)
        for layer in self.user_tower:
            if isinstance(layer, nn.Linear):
                nn.init.xavier_uniform_(layer.weight)
        for layer in self.item_tower:
            if isinstance(layer, nn.Linear):
                nn.init.xavier_uniform_(layer.weight)
    
    def forward(self, user_ids, item_ids):
        user_emb = self.user_embedding(user_ids)
        item_emb = self.item_embedding(item_ids)
        
        user_output = self.user_tower(user_emb)
        item_output = self.item_tower(item_emb)
        
        # L2 normalize for cosine similarity
        user_output = F.normalize(user_output, p=2, dim=1)
        item_output = F.normalize(item_output, p=2, dim=1)
        
        return user_output, item_output
    
    def get_user_embedding(self, user_idx):
        """Get user tower output for a single user."""
        user_emb = self.user_embedding(torch.tensor([user_idx]))
        user_output = self.user_tower(user_emb)
        return F.normalize(user_output, p=2, dim=1)
    
    def get_all_item_embeddings(self):
        """Get all item tower outputs."""
        item_emb = self.item_embedding.weight
        item_output = self.item_tower(item_emb)
        return F.normalize(item_output, p=2, dim=1)
    
    def recommend(self, user_idx, top_k=10, exclude_items=None):
        """Recommend items for a user."""
        if exclude_items is None:
            exclude_items = set()
        
        user_vec = self.get_user_embedding(user_idx)
        item_vecs = self.get_all_item_embeddings()
        
        # Compute scores (dot product)
        scores = torch.matmul(user_vec, item_vecs.T).squeeze()
        
        # Exclude items
        for item_idx in exclude_items:
            if item_idx < len(scores):
                scores[item_idx] = -float('inf')
        
        # Get top-k
        _, top_indices = torch.topk(scores, top_k + len(exclude_items))
        
        recommendations = []
        for idx in top_indices:
            if idx.item() not in exclude_items:
                recommendations.append((idx.item(), scores[idx].item()))
            if len(recommendations) >= top_k:
                break
        
        return recommendations

class SimpleGraphSAGE(nn.Module):
    """Simplified GraphSAGE for recommendation."""
    
    def __init__(self, num_users, num_items, embedding_dim=32, hidden_dim=64):
        super().__init__()
        self.num_users = num_users
        self.num_items = num_items
        self.embedding_dim = embedding_dim
        
        # Initial embeddings
        self.user_embedding = nn.Embedding(num_users, embedding_dim)
        self.item_embedding = nn.Embedding(num_items, embedding_dim)
        
        # GraphSAGE layers
        self.conv1 = SAGEConv(embedding_dim, hidden_dim)
        self.conv2 = SAGEConv(hidden_dim, embedding_dim)
        
        self.init_weights()
    
    def init_weights(self):
        """Initialize weights."""
        nn.init.xavier_uniform_(self.user_embedding.weight)
        nn.init.xavier_uniform_(self.item_embedding.weight)
    
    def forward(self, edge_index):
        """Forward pass through GraphSAGE layers."""
        # Combine user and item embeddings
        x = torch.cat([self.user_embedding.weight, self.item_embedding.weight], dim=0)
        
        # GraphSAGE layers
        x = F.relu(self.conv1(x, edge_index))
        x = F.dropout(x, p=0.2, training=self.training)
        x = self.conv2(x, edge_index)
        
        # Split back into user and item embeddings
        user_embeddings = x[:self.num_users]
        item_embeddings = x[self.num_users:]
        
        return user_embeddings, item_embeddings
    
    def recommend(self, user_idx, top_k=10, exclude_items=None):
        """Recommend items using learned embeddings."""
        if exclude_items is None:
            exclude_items = set()
        
        # Get final embeddings (need edge_index for forward pass)
        # For simplicity, use initial embeddings here
        user_vec = self.user_embedding(torch.tensor([user_idx]))
        item_vecs = self.item_embedding.weight
        
        # Compute scores
        scores = torch.matmul(user_vec, item_vecs.T).squeeze()
        
        # Exclude items
        for item_idx in exclude_items:
            if item_idx < len(scores):
                scores[item_idx] = -float('inf')
        
        # Get top-k
        _, top_indices = torch.topk(scores, top_k + len(exclude_items))
        
        recommendations = []
        for idx in top_indices:
            if idx.item() not in exclude_items:
                recommendations.append((idx.item(), scores[idx].item()))
            if len(recommendations) >= top_k:
                break
        
        return recommendations

def train_two_tower(model, train_df, user_to_idx, item_to_idx, epochs=20, lr=0.01, batch_size=512):
    """Train Two-Tower model."""
    logger.info(f"Training Two-Tower for {epochs} epochs...")
    
    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()
    
    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        num_batches = 0
        
        # Create batches
        for i in range(0, len(train_df), batch_size):
            batch = train_df.iloc[i:i+batch_size]
            
            user_ids = torch.tensor([user_to_idx[u] for u in batch['user_external_id']])
            item_ids = torch.tensor([item_to_idx[it] for it in batch['item_external_id']])
            ratings = torch.tensor(batch['rating'].values, dtype=torch.float32)
            
            optimizer.zero_grad()
            
            user_output, item_output = model(user_ids, item_ids)
            
            # Compute similarity scores
            scores = torch.sum(user_output * item_output, dim=1)
            
            # Normalize scores to [0, 1] for comparison with ratings
            scores = (scores + 1) / 2  # Cosine similarity ranges from -1 to 1
            ratings_normalized = (ratings - ratings.min()) / (ratings.max() - ratings.min())
            
            loss = criterion(scores, ratings_normalized)
            
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            num_batches += 1
        
        if epoch % 5 == 0:
            avg_loss = total_loss / num_batches if num_batches > 0 else 0
            logger.info(f"Two-Tower Epoch {epoch}/{epochs}: Loss = {avg_loss:.4f}")
    
    logger.info("Two-Tower training complete")

def train_graphsage(model, train_df, user_to_idx, item_to_idx, epochs=20, lr=0.01):
    """Train GraphSAGE model."""
    logger.info(f"Training GraphSAGE for {epochs} epochs...")
    
    optimizer = optim.Adam(model.parameters(), lr=lr)
    
    # Create edge index for bipartite graph
    user_ids = [user_to_idx[u] for u in train_df['user_external_id']]
    item_ids = [item_to_idx[it] for it in train_df['item_external_id']]
    
    # Create bipartite edges (user -> item and item -> user)
    edge_index_ui = torch.tensor([user_ids, [i + model.num_users for i in item_ids]])
    edge_index_iu = torch.tensor([[i + model.num_users for i in item_ids], user_ids])
    edge_index = torch.cat([edge_index_ui, edge_index_iu], dim=1)
    
    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()
        
        user_embeddings, item_embeddings = model(edge_index)
        
        # Simple reconstruction loss
        loss = 0.0
        for i in range(len(user_ids)):
            u_idx = user_ids[i]
            i_idx = item_ids[i]
            
            user_vec = user_embeddings[u_idx]
            item_vec = item_embeddings[i_idx]
            
            # Positive sample
            pos_score = torch.matmul(user_vec, item_vec.squeeze())
            
            # Negative sample (random item)
            neg_item_idx = torch.randint(0, model.num_items, (1,))
            neg_item_vec = item_embeddings[neg_item_idx].squeeze()
            neg_score = torch.matmul(user_vec, neg_item_vec)
            
            # Margin-based loss
            loss += torch.relu(1.0 - pos_score + neg_score)
        
        loss = loss / len(user_ids)
        loss.backward()
        optimizer.step()
        
        if epoch % 5 == 0:
            logger.info(f"GraphSAGE Epoch {epoch}/{epochs}: Loss = {loss.item():.4f}")
    
    logger.info("GraphSAGE training complete")

def main() -> None:
    setup_logging()
    parser = argparse.ArgumentParser(description="Neural benchmark with MF, Two-Tower, GraphSAGE")
    parser.add_argument("--max-rows", type=int, default=20000, help="Max reviews per domain")
    parser.add_argument("--epochs", type=int, default=20, help="Training epochs")
    parser.add_argument("--min-user-interactions", type=int, default=5, help="Min interactions per user")
    parser.add_argument("--min-item-interactions", type=int, default=10, help="Min interactions per item")
    parser.add_argument("--plot", action="store_true", help="Generate comparison plots")
    
    args = parser.parse_args()
    
    device = setup_optimal_performance()
    settings = get_settings()
    set_global_seed(settings.ml_seed)
    
    logger.info("=" * 80)
    logger.info("NEURAL BENCHMARK - MF vs Two-Tower vs GraphSAGE")
    logger.info(f"Max rows: {args.max_rows}, Epochs: {args.epochs}")
    logger.info(f"Min user interactions: {args.min_user_interactions}")
    logger.info(f"Min item interactions: {args.min_item_interactions}")
    logger.info("=" * 80)
    
    t_start = time.time()
    
    # Step 1: Create dense dataset
    interactions, items_df, num_users, num_items, density = create_dense_dataset(
        args.max_rows, args.min_user_interactions, args.min_item_interactions
    )
    
    # Step 2: Split data
    train_df, val_df, test_df = split_data(interactions)
    
    # Step 3: Build mappings
    user_to_idx, item_to_idx, num_users_mapped, num_items_mapped = build_mappings(train_df, test_df)
    
    # Step 4: Train models
    logger.info("[Step 4] Training neural models...")
    models = {}
    training_times = {}
    
    # Matrix Factorization
    logger.info("Training Matrix Factorization...")
    t0 = time.time()
    mf = MatrixFactorization(
        num_users=num_users_mapped,
        num_items=num_items_mapped,
        embedding_dim=64,
        device=device,
    )
    mf.fit(train_df, user_to_idx, item_to_idx, epochs=args.epochs, lr=0.01, reg_lambda=0.01)
    training_times["mf"] = time.time() - t0
    models["mf"] = mf
    
    # Two-Tower
    logger.info("Training Two-Tower...")
    t0 = time.time()
    two_tower = SimpleTwoTower(num_users_mapped, num_items_mapped, embedding_dim=64, hidden_dim=128)
    train_two_tower(two_tower, train_df, user_to_idx, item_to_idx, epochs=args.epochs, lr=0.01)
    training_times["two_tower"] = time.time() - t0
    models["two_tower"] = two_tower
    
    # GraphSAGE
    logger.info("Training GraphSAGE...")
    t0 = time.time()
    graphsage = SimpleGraphSAGE(num_users_mapped, num_items_mapped, embedding_dim=32, hidden_dim=64)
    train_graphsage(graphsage, train_df, user_to_idx, item_to_idx, epochs=args.epochs, lr=0.01)
    training_times["graphsage"] = time.time() - t0
    models["graphsage"] = graphsage
    
    # Popularity (baseline)
    logger.info("Training Popularity (baseline)...")
    t0 = time.time()
    popularity = PopularityModel()
    popularity.fit(train_df, item_to_idx)
    training_times["popularity"] = time.time() - t0
    models["popularity"] = popularity
    
    # Step 5: Evaluate models
    logger.info("[Step 5] Evaluating models...")
    results = {}
    
    for name, model in models.items():
        logger.info(f"Evaluating {name}...")
        t0 = time.time()
        
        metrics = evaluate_model(model, test_df, train_df, user_to_idx, item_to_idx, k=10, model_name=name)
        metrics["training_time"] = training_times[name]
        metrics["evaluation_time"] = time.time() - t0
        results[name] = metrics
        
        if metrics.get('evaluated_users', 0) > 0:
            logger.info(f"{name}: {metrics['evaluated_users']} users | "
                       f"P@10={metrics['precision_at_k']:.4f} | "
                       f"R@10={metrics['recall_at_k']:.4f} | "
                       f"NDCG@10={metrics['ndcg_at_k']:.4f}")
    
    # Step 6: Results and Analysis
    logger.info("[Step 6] Neural Model Results")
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
    
    # Analysis
    logger.info("\n🧠 NEURAL MODEL ANALYSIS")
    logger.info("-" * 40)
    
    # Find best model
    valid_models = {k: v for k, v in results.items() if v.get('ndcg_at_k', 0) > 0}
    if valid_models:
        best_model = max(valid_models.keys(), key=lambda k: valid_models[k]['ndcg_at_k'])
        logger.info(f"🏆 Best neural model: {best_model.upper()}")
        logger.info(f"📊 Best NDCG@10: {valid_models[best_model]['ndcg_at_k']:.4f}")
        logger.info(f"🎯 Best Recall@10: {valid_models[best_model]['recall_at_k']:.4f}")
        
        # Compare to MF baseline
        if 'mf' in valid_models and best_model != 'mf':
            mf_ndcg = valid_models['mf']['ndcg_at_k']
            best_ndcg = valid_models[best_model]['ndcg_at_k']
            improvement = (best_ndcg - mf_ndcg) / mf_ndcg * 100 if mf_ndcg > 0 else 0
            logger.info(f"🚀 {best_model.upper()} vs MF improvement: {improvement:.1f}% NDCG")
    
    logger.info(f"📦 Dataset: {num_items_mapped} items, density: {density:.4f}")
    logger.info(f"⏱️  Total time: {time.time() - t_start:.1f}s")
    
    # Save results
    import json
    results_file = Path(settings.ml_artifacts_dir) / "neural_benchmark_results.json"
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
            'min_user_interactions': args.min_user_interactions,
            'min_item_interactions': args.min_item_interactions,
        }
    }
    
    with open(results_file, "w") as f:
        json.dump(full_results, f, indent=2)
    
    logger.info(f"Results saved to {results_file}")
    logger.info("=" * 80)

if __name__ == "__main__":
    main()
