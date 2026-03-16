#!/usr/bin/env python3
"""Comprehensive benchmark: GraphSAGE vs Two-Tower vs Combined vs MF with maximum resources."""

import argparse
import logging
import sys
import time
import threading
from pathlib import Path
from typing import Dict, List, Tuple
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, as_completed

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch_geometric.data import HeteroData
from torch_geometric.nn import SAGEConv
import matplotlib.pyplot as plt
import seaborn as sns

from app.config.settings import get_settings
from app.utils.logging import setup_logging
from app.utils.seeds import set_global_seed
from ml.models.matrix_factorization import MatrixFactorization

logger = logging.getLogger(__name__)

# Progress tracking
progress_state = {
    'current_model': '',
    'current_stage': '',
    'start_time': None,
    'total_users': 0,
    'evaluated_users': 0
}

def log_progress_interval():
    """Log progress every 10 seconds."""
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
        
        time.sleep(10)

def start_progress_logging(model: str, stage: str, total: int = 0):
    """Start progress logging."""
    global progress_state
    progress_state.update({
        'current_model': model,
        'current_stage': stage,
        'start_time': time.time(),
        'total_users': total,
        'evaluated_users': 0
    })
    
    log_thread = threading.Thread(target=log_progress_interval, daemon=True)
    log_thread.start()
    return log_thread

def stop_progress_logging():
    """Stop progress logging."""
    progress_state['start_time'] = None

def setup_max_resources():
    """Configure for maximum CPU/GPU utilization."""
    # Use all available CPU cores
    torch.set_num_threads(mp.cpu_count())
    
    # Enable GPU if available
    if torch.cuda.is_available():
        device = torch.device("cuda")
        logger.info(f"🚀 GPU ENABLED: {torch.cuda.get_device_name()}")
        logger.info(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
        torch.backends.cudnn.benchmark = True
        # Enable mixed precision for faster training
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    else:
        device = torch.device("cpu")
        logger.info(f"🚀 CPU MODE: Using {mp.cpu_count()} cores at maximum capacity")
    
    return device

def create_large_dense_dataset(max_rows: int = 100000, min_user_interactions: int = 3, min_item_interactions: int = 5):
    """Create a large, dense dataset for comprehensive benchmarking."""
    logger.info("🔥 Creating large dense dataset for comprehensive benchmark...")
    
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
    
    logger.info(f"📊 Loaded {len(interactions):,} raw interactions")
    
    # Filter for density (less aggressive than before)
    user_counts = interactions['user_external_id'].value_counts()
    active_users = set(user_counts[user_counts >= min_user_interactions].index)
    interactions = interactions[interactions['user_external_id'].isin(active_users)]
    
    item_counts = interactions['item_external_id'].value_counts()
    popular_items = set(item_counts[item_counts >= min_item_interactions].index)
    interactions = interactions[interactions['item_external_id'].isin(popular_items)].reset_index(drop=True)
    
    after_users = interactions['user_external_id'].nunique()
    after_items = interactions['item_external_id'].nunique()
    density = len(interactions)/(after_users*after_items) if after_users > 0 and after_items > 0 else 0
    
    logger.info(f"🎯 Large dense dataset: {len(interactions):,} interactions, {after_users:,} users, {after_items:,} items")
    logger.info(f"🔥 Data density: {density:.4f} (higher is better)")
    
    return interactions, items_df, after_users, after_items, density

class OptimizedGraphSAGE(nn.Module):
    """Optimized GraphSAGE for large-scale recommendation."""
    
    def __init__(self, num_users, num_items, embedding_dim=64, hidden_dim=128):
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
        x = F.dropout(x, p=0.1, training=self.training)
        x = self.conv2(x, edge_index)
        
        # Split back into user and item embeddings
        user_embeddings = x[:self.num_users]
        item_embeddings = x[self.num_users:]
        
        return user_embeddings, item_embeddings
    
    def get_enriched_embeddings(self, edge_index):
        """Get GraphSAGE-enriched embeddings."""
        self.eval()
        with torch.no_grad():
            user_emb, item_emb = self(edge_index)
        return user_emb, item_emb
    
    def recommend(self, user_idx, top_k=10, exclude_items=None):
        """Recommend items using learned embeddings."""
        if exclude_items is None:
            exclude_items = set()
        
        # Use initial embeddings for recommendation (GraphSAGE alone)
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

class OptimizedTwoTower(nn.Module):
    """Optimized Two-Tower model for large-scale recommendation."""
    
    def __init__(self, num_users, num_items, input_dim=64, hidden_dim=256, output_dim=128):
        super().__init__()
        self.num_users = num_users
        self.num_items = num_items
        
        # Input embeddings (can be raw or GraphSAGE-enriched)
        self.user_input_emb = nn.Embedding(num_users, input_dim)
        self.item_input_emb = nn.Embedding(num_items, input_dim)
        
        # User tower (deeper for better representation)
        self.user_tower = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, output_dim),
            nn.BatchNorm1d(output_dim)
        )
        
        # Item tower (deeper for better representation)
        self.item_tower = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, output_dim),
            nn.BatchNorm1d(output_dim)
        )
        
        self.init_weights()
    
    def init_weights(self):
        """Initialize weights."""
        nn.init.xavier_uniform_(self.user_input_emb.weight)
        nn.init.xavier_uniform_(self.item_input_emb.weight)
        for layer in list(self.user_tower) + list(self.item_tower):
            if isinstance(layer, nn.Linear):
                nn.init.xavier_uniform_(layer.weight)
    
    def forward(self, user_ids, item_ids):
        """Forward pass."""
        user_emb = self.user_input_emb(user_ids)
        item_emb = self.item_input_emb(item_ids)
        
        user_output = self.user_tower(user_emb)
        item_output = self.item_tower(item_emb)
        
        # L2 normalize for cosine similarity
        user_output = F.normalize(user_output, p=2, dim=1)
        item_output = F.normalize(item_output, p=2, dim=1)
        
        return user_output, item_output
    
    def set_enriched_embeddings(self, user_embeddings, item_embeddings):
        """Set GraphSAGE-enriched embeddings as input."""
        with torch.no_grad():
            self.user_input_emb.weight.copy_(user_embeddings)
            self.item_input_emb.weight.copy_(item_embeddings)
    
    def recommend(self, user_idx, top_k=10, exclude_items=None):
        """Recommend items for a user."""
        if exclude_items is None:
            exclude_items = set()
        
        # Get user tower output
        user_emb = self.user_input_emb(torch.tensor([user_idx]))
        user_output = self.user_tower(user_emb)
        user_output = F.normalize(user_output, p=2, dim=1)
        
        # Get all item tower outputs
        item_emb = self.item_input_emb.weight
        item_output = self.item_tower(item_emb)
        item_output = F.normalize(item_output, p=2, dim=1)
        
        # Compute scores (dot product)
        scores = torch.matmul(user_output, item_output.T).squeeze()
        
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

class CombinedGraphSAGETwoTower(nn.Module):
    """Combined GraphSAGE + Two-Tower model."""
    
    def __init__(self, num_users, num_items, sage_dim=64, tower_hidden=256, tower_output=128):
        super().__init__()
        self.num_users = num_users
        self.num_items = num_items
        
        # GraphSAGE component
        self.graphsage = OptimizedGraphSAGE(num_users, num_items, sage_dim, sage_dim)
        
        # Two-Tower component (takes GraphSAGE output as input)
        self.two_tower = OptimizedTwoTower(num_users, num_items, sage_dim, tower_hidden, tower_output)
        
        # Connect GraphSAGE to Two-Tower
        self.connect_graphsage_to_tower()
    
    def connect_graphsage_to_tower(self):
        """Initialize Two-Tower with GraphSAGE embeddings."""
        # This will be called after GraphSAGE training
        pass
    
    def train_graphsage(self, train_df, user_to_idx, item_to_idx, epochs=20, lr=0.01):
        """Train GraphSAGE component."""
        logger.info("🧠 Training GraphSAGE component...")
        
        # Create edge index
        user_ids = [user_to_idx[u] for u in train_df['user_external_id']]
        item_ids = [item_to_idx[it] for it in train_df['item_external_id']]
        
        # Bipartite edges
        edge_index_ui = torch.tensor([user_ids, [i + self.num_users for i in item_ids]])
        edge_index_iu = torch.tensor([[i + self.num_users for i in item_ids], user_ids])
        edge_index = torch.cat([edge_index_ui, edge_index_iu], dim=1)
        
        optimizer = optim.Adam(self.graphsage.parameters(), lr=lr)
        
        for epoch in range(epochs):
            self.graphsage.train()
            optimizer.zero_grad()
            
            user_embeddings, item_embeddings = self.graphsage(edge_index)
            
            # Margin-based loss
            loss = 0.0
            for i in range(0, len(user_ids), 100):  # Batch processing
                batch_end = min(i + 100, len(user_ids))
                batch_user_ids = user_ids[i:batch_end]
                batch_item_ids = item_ids[i:batch_end]
                
                for j, (u_idx, i_idx) in enumerate(zip(batch_user_ids, batch_item_ids)):
                    user_vec = user_embeddings[u_idx]
                    item_vec = item_embeddings[i_idx]
                    
                    # Positive sample
                    pos_score = torch.matmul(user_vec, item_vec.squeeze())
                    
                    # Negative sample
                    neg_item_idx = torch.randint(0, self.num_items, (1,))
                    neg_item_vec = item_embeddings[neg_item_idx].squeeze()
                    neg_score = torch.matmul(user_vec, neg_item_vec)
                    
                    loss += torch.relu(1.0 - pos_score + neg_score)
            
            loss = loss / len(user_ids)
            loss.backward()
            optimizer.step()
            
            if epoch % 5 == 0:
                logger.info(f"  GraphSAGE Epoch {epoch}/{epochs}: Loss = {loss.item():.4f}")
        
        # Connect trained GraphSAGE to Two-Tower
        user_embeddings, item_embeddings = self.graphsage.get_enriched_embeddings(edge_index)
        self.two_tower.set_enriched_embeddings(user_embeddings, item_embeddings)
        
        logger.info("✅ GraphSAGE trained and connected to Two-Tower")
    
    def train_two_tower(self, train_df, user_to_idx, item_to_idx, epochs=20, lr=0.01):
        """Train Two-Tower component with GraphSAGE embeddings."""
        logger.info("🏗️ Training Two-Tower component with GraphSAGE embeddings...")
        
        optimizer = optim.Adam(self.two_tower.parameters(), lr=lr)
        criterion = nn.MSELoss()
        batch_size = 512
        
        for epoch in range(epochs):
            self.two_tower.train()
            total_loss = 0.0
            num_batches = 0
            
            # Shuffle training data
            train_shuffled = train_df.sample(frac=1.0).reset_index(drop=True)
            
            for i in range(0, len(train_shuffled), batch_size):
                batch = train_shuffled.iloc[i:i+batch_size]
                
                user_ids = torch.tensor([user_to_idx[u] for u in batch['user_external_id']])
                item_ids = torch.tensor([item_to_idx[it] for it in batch['item_external_id']])
                ratings = torch.tensor(batch['rating'].values, dtype=torch.float32)
                
                optimizer.zero_grad()
                
                user_output, item_output = self.two_tower(user_ids, item_ids)
                
                # Compute similarity scores
                scores = torch.sum(user_output * item_output, dim=1)
                
                # Normalize scores for comparison with ratings
                scores = (scores + 1) / 2  # Cosine similarity ranges from -1 to 1
                ratings_normalized = (ratings - ratings.min()) / (ratings.max() - ratings.min())
                
                loss = criterion(scores, ratings_normalized)
                
                loss.backward()
                optimizer.step()
                
                total_loss += loss.item()
                num_batches += 1
            
            if epoch % 5 == 0:
                avg_loss = total_loss / num_batches if num_batches > 0 else 0
                logger.info(f"  Two-Tower Epoch {epoch}/{epochs}: Loss = {avg_loss:.4f}")
        
        logger.info("✅ Combined model training complete")
    
    def recommend(self, user_idx, top_k=10, exclude_items=None):
        """Recommend using the combined model."""
        return self.two_tower.recommend(user_idx, top_k, exclude_items)

def train_optimized_graphsage(model, train_df, user_to_idx, item_to_idx, epochs=20, lr=0.01):
    """Train optimized GraphSAGE with batching."""
    logger.info(f"🧠 Training Optimized GraphSAGE for {epochs} epochs...")
    
    # Create edge index
    user_ids = [user_to_idx[u] for u in train_df['user_external_id']]
    item_ids = [item_to_idx[it] for it in train_df['item_external_id']]
    
    edge_index_ui = torch.tensor([user_ids, [i + model.num_users for i in item_ids]])
    edge_index_iu = torch.tensor([[i + model.num_users for i in item_ids], user_ids])
    edge_index = torch.cat([edge_index_ui, edge_index_iu], dim=1)
    
    optimizer = optim.Adam(model.parameters(), lr=lr)
    
    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()
        
        user_embeddings, item_embeddings = model(edge_index)
        
        # Efficient batched loss computation
        loss = 0.0
        batch_size = 100
        
        for i in range(0, len(user_ids), batch_size):
            batch_end = min(i + batch_size, len(user_ids))
            batch_user_ids = user_ids[i:batch_end]
            batch_item_ids = item_ids[i:batch_end]
            
            # Vectorized computation for batch
            user_vecs = user_embeddings[batch_user_ids]
            item_vecs = item_embeddings[batch_item_ids].squeeze()
            
            # Positive scores
            pos_scores = torch.sum(user_vecs * item_vecs, dim=1)
            
            # Negative samples (vectorized)
            neg_item_indices = torch.randint(0, model.num_items, (len(batch_user_ids),))
            neg_item_vecs = item_embeddings[neg_item_indices]
            neg_scores = torch.sum(user_vecs * neg_item_vecs, dim=1)
            
            # Margin loss
            batch_loss = torch.mean(torch.relu(1.0 - pos_scores + neg_scores))
            loss += batch_loss
        
        loss = loss / (len(user_ids) // batch_size + 1)
        loss.backward()
        optimizer.step()
        
        if epoch % 5 == 0:
            logger.info(f"  Optimized GraphSAGE Epoch {epoch}/{epochs}: Loss = {loss.item():.4f}")
    
    logger.info("✅ Optimized GraphSAGE training complete")

def train_optimized_two_tower(model, train_df, user_to_idx, item_to_idx, epochs=20, lr=0.01):
    """Train optimized Two-Tower with batching."""
    logger.info(f"🏗️ Training Optimized Two-Tower for {epochs} epochs...")
    
    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()
    batch_size = 1024  # Larger batch for efficiency
    
    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        num_batches = 0
        
        # Shuffle training data
        train_shuffled = train_df.sample(frac=1.0).reset_index(drop=True)
        
        for i in range(0, len(train_shuffled), batch_size):
            batch = train_shuffled.iloc[i:i+batch_size]
            
            user_ids = torch.tensor([user_to_idx[u] for u in batch['user_external_id']])
            item_ids = torch.tensor([item_to_idx[it] for it in batch['item_external_id']])
            ratings = torch.tensor(batch['rating'].values, dtype=torch.float32)
            
            optimizer.zero_grad()
            
            user_output, item_output = model(user_ids, item_ids)
            
            # Compute similarity scores
            scores = torch.sum(user_output * item_output, dim=1)
            
            # Normalize scores for comparison with ratings
            scores = (scores + 1) / 2
            ratings_normalized = (ratings - ratings.min()) / (ratings.max() - ratings.min())
            
            loss = criterion(scores, ratings_normalized)
            
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            num_batches += 1
        
        if epoch % 5 == 0:
            avg_loss = total_loss / num_batches if num_batches > 0 else 0
            logger.info(f"  Optimized Two-Tower Epoch {epoch}/{epochs}: Loss = {avg_loss:.4f}")
    
    logger.info("✅ Optimized Two-Tower training complete")

def evaluate_model_parallel(model, test_df, train_df, user_to_idx, item_to_idx, k=10, model_name="", max_workers=None):
    """Parallel evaluation for large datasets."""
    if max_workers is None:
        max_workers = mp.cpu_count()
    
    train_item_set = set(train_df['item_external_id'].unique())
    train_user_items = train_df.groupby('user_external_id')['item_external_id'].apply(set).to_dict()
    idx_to_item = {idx: ext for ext, idx in item_to_idx.items()}
    
    test_users = test_df['user_external_id'].unique()
    
    # Split users for parallel processing
    batch_size = max(1, len(test_users) // max_workers)
    user_batches = [test_users[i:i + batch_size] for i in range(0, len(test_users), batch_size)]
    
    def evaluate_batch(user_batch):
        """Evaluate a batch of users."""
        total_precision = 0.0
        total_recall = 0.0
        total_ndcg = 0.0
        evaluated_users = 0
        
        for user_external_id in user_batch:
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
    
    # Parallel evaluation
    all_results = []
    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        future_to_batch = {executor.submit(evaluate_batch, batch): batch for batch in user_batches}
        
        for future in as_completed(future_to_batch):
            try:
                batch_results = future.result()
                all_results.append(batch_results)
            except Exception as e:
                logger.error(f"Batch evaluation failed: {e}")
    
    # Aggregate results
    if not all_results:
        return {'evaluated_users': 0}
    
    total_precision = sum(r['precision_at_k'] for r in all_results if 'precision_at_k' in r)
    total_recall = sum(r['recall_at_k'] for r in all_results if 'recall_at_k' in r)
    total_ndcg = sum(r['ndcg_at_k'] for r in all_results if 'ndcg_at_k' in r)
    total_evaluated = sum(r['evaluated_users'] for r in all_results)
    num_valid_batches = len([r for r in all_results if r.get('evaluated_users', 0) > 0])
    
    if num_valid_batches == 0:
        return {'evaluated_users': 0}
    
    return {
        'precision_at_k': total_precision / num_valid_batches,
        'recall_at_k': total_recall / num_valid_batches,
        'ndcg_at_k': total_ndcg / num_valid_batches,
        'evaluated_users': total_evaluated,
    }

def generate_comprehensive_plots(results: Dict, save_dir: Path):
    """Generate comprehensive comparison plots."""
    logger.info("📊 Generating comprehensive comparison plots...")
    
    # Prepare data for plotting
    models = list(results.keys())
    metrics = ['precision_at_k', 'recall_at_k', 'ndcg_at_k']
    
    # Create figure with subplots
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle('🚀 Comprehensive Model Comparison: GraphSAGE vs Two-Tower vs Combined vs MF', fontsize=16, fontweight='bold')
    
    # 1. Metrics comparison bar chart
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
    
    # 2. Training time comparison
    ax2 = axes[0, 1]
    train_times = [results[model].get('training_time', 0) for model in models]
    bars = ax2.bar(models, train_times, color=['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4'], alpha=0.8)
    ax2.set_ylabel('Training Time (seconds)')
    ax2.set_title('Training Time Comparison')
    ax2.set_yscale('log')
    
    # Add value labels on bars
    for bar, time_val in zip(bars, train_times):
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height, f'{time_val:.2f}s', 
                ha='center', va='bottom' if time_val < 1 else 'top')
    
    plt.setp(ax2.get_xticklabels(), rotation=45, ha='right')
    
    # 3. Radar chart for overall performance
    ax3 = axes[1, 0]
    angles = np.linspace(0, 2 * np.pi, len(metrics), endpoint=False).tolist()
    angles += angles[:1]  # Complete the circle
    
    ax3.remove()
    ax3 = fig.add_subplot(2, 2, 3, projection='polar')
    
    colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4']
    
    for i, model in enumerate(models):
        values = [results[model].get(metric, 0) for metric in metrics]
        values += values[:1]  # Complete the circle
        ax3.plot(angles, values, 'o-', linewidth=2, label=model.upper(), color=colors[i])
        ax3.fill(angles, values, alpha=0.25, color=colors[i])
    
    ax3.set_xticks(angles[:-1])
    ax3.set_xticklabels([m.replace('_', '@').title() for m in metrics])
    ax3.set_ylim(0, 1)
    ax3.set_title('Performance Radar Chart')
    ax3.legend(loc='upper right', bbox_to_anchor=(1.3, 1.0))
    
    # 4. Performance vs Speed trade-off
    ax4 = axes[1, 1]
    ndcg_scores = [results[model].get('ndcg_at_k', 0) for model in models]
    eval_times = [results[model].get('evaluation_time', 0) for model in models]
    train_times = [results[model].get('training_time', 0) for model in models]
    total_times = [t + e for t, e in zip(train_times, eval_times)]
    
    scatter = ax4.scatter(total_times, ndcg_scores, s=200, c=colors, alpha=0.7, edgecolors='black')
    ax4.set_xlabel('Total Time (seconds)')
    ax4.set_ylabel('NDCG@10')
    ax4.set_title('Performance vs Speed Trade-off')
    ax4.set_xscale('log')
    ax4.grid(True, alpha=0.3)
    
    # Add model labels
    for i, model in enumerate(models):
        ax4.annotate(model.upper(), (total_times[i], ndcg_scores[i]), 
                    xytext=(5, 5), textcoords='offset points', fontsize=9, fontweight='bold')
    
    plt.tight_layout()
    
    # Save plots
    plot_path = save_dir / "comprehensive_model_comparison.png"
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    logger.info(f"📊 Comprehensive plot saved to {plot_path}")
    
    # Create detailed results table
    fig, ax = plt.subplots(figsize=(14, 8))
    ax.axis('tight')
    ax.axis('off')
    
    # Prepare table data
    table_data = []
    headers = ['Model', 'Evaluated Users', 'Precision@10', 'Recall@10', 'NDCG@10', 'Train Time', 'Eval Time', 'Total Time']
    
    for model in models:
        row = [
            model.upper(),
            results[model].get('evaluated_users', 0),
            f"{results[model].get('precision_at_k', 0):.4f}",
            f"{results[model].get('recall_at_k', 0):.4f}",
            f"{results[model].get('ndcg_at_k', 0):.4f}",
            f"{results[model].get('training_time', 0):.2f}s",
            f"{results[model].get('evaluation_time', 0):.2f}s",
            f"{results[model].get('training_time', 0) + results[model].get('evaluation_time', 0):.2f}s"
        ]
        table_data.append(row)
    
    # Create table
    table = ax.table(cellText=table_data, colLabels=headers, cellLoc='center', loc='center')
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1.2, 1.5)
    
    # Color code the table
    for i in range(len(headers)):
        table[(0, i)].set_facecolor('#40466e')
        table[(0, i)].set_text_props(weight='bold', color='white')
    
    # Highlight best model
    best_model_idx = max(range(len(models)), key=lambda i: results[models[i]].get('ndcg_at_k', 0))
    for j in range(len(headers)):
        table[(best_model_idx + 1, j)].set_facecolor('#4CAF50')
        table[(best_model_idx + 1, j)].set_text_props(weight='bold', color='white')
    
    table_path = save_dir / "comprehensive_results_table.png"
    plt.savefig(table_path, dpi=300, bbox_inches='tight')
    logger.info(f"📊 Results table saved to {table_path}")
    
    plt.close('all')
    return plot_path, table_path

def main() -> None:
    setup_logging()
    parser = argparse.ArgumentParser(description="Comprehensive benchmark: GraphSAGE vs Two-Tower vs Combined vs MF")
    parser.add_argument("--max-rows", type=int, default=100000, help="Max reviews per domain")
    parser.add_argument("--epochs", type=int, default=20, help="Training epochs")
    parser.add_argument("--min-user-interactions", type=int, default=3, help="Min interactions per user")
    parser.add_argument("--min-item-interactions", type=int, default=5, help="Min interactions per item")
    parser.add_argument("--max-workers", type=int, default=None, help="Max parallel workers")
    
    args = parser.parse_args()
    
    # Setup maximum resources
    device = setup_max_resources()
    settings = get_settings()
    set_global_seed(settings.ml_seed)
    
    logger.info("=" * 100)
    logger.info("🚀 COMPREHENSIVE NEURAL BENCHMARK - MAXIMUM RESOURCES")
    logger.info(f"📊 Dataset: {args.max_rows:,} rows per domain")
    logger.info(f"🎯 Training: {args.epochs} epochs")
    logger.info(f"🔥 Density: Min {args.min_user_interactions} user interactions, {args.min_item_interactions} item interactions")
    logger.info("=" * 100)
    
    t_start = time.time()
    
    # Step 1: Create large dense dataset
    logger.info("[Step 1] 📊 Creating large dense dataset...")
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
    user_to_idx, item_to_idx, num_users_mapped, num_items_mapped = build_mappings(train_df, test_df)
    
    # Step 4: Train all 4 models
    logger.info("[Step 4] 🧠 Training 4 models with maximum resources...")
    models = {}
    training_times = {}
    
    # Model 1: Matrix Factorization (Baseline)
    logger.info("📈 Training Matrix Factorization...")
    log_thread = start_progress_logging("MatrixFactorization", "training")
    t0 = time.time()
    
    mf = MatrixFactorization(
        num_users=num_users_mapped,
        num_items=num_items_mapped,
        embedding_dim=128,  # Larger for better performance
        device=device,
    )
    mf.fit(train_df, user_to_idx, item_to_idx, epochs=args.epochs, lr=0.005, reg_lambda=0.005)
    stop_progress_logging()
    training_times["matrix_factorization"] = time.time() - t0
    models["matrix_factorization"] = mf
    
    # Model 2: GraphSAGE Alone
    logger.info("🧠 Training GraphSAGE (Standalone)...")
    log_thread = start_progress_logging("GraphSAGE", "training")
    t0 = time.time()
    
    graphsage = OptimizedGraphSAGE(num_users_mapped, num_items_mapped, embedding_dim=64, hidden_dim=128)
    train_optimized_graphsage(graphsage, train_df, user_to_idx, item_to_idx, epochs=args.epochs, lr=0.01)
    stop_progress_logging()
    training_times["graphsage"] = time.time() - t0
    models["graphsage"] = graphsage
    
    # Model 3: Two-Tower Alone
    logger.info("🏗️ Training Two-Tower (Standalone)...")
    log_thread = start_progress_logging("TwoTower", "training")
    t0 = time.time()
    
    two_tower = OptimizedTwoTower(num_users_mapped, num_items_mapped, input_dim=64, hidden_dim=256, output_dim=128)
    train_optimized_two_tower(two_tower, train_df, user_to_idx, item_to_idx, epochs=args.epochs, lr=0.01)
    stop_progress_logging()
    training_times["two_tower"] = time.time() - t0
    models["two_tower"] = two_tower
    
    # Model 4: Combined GraphSAGE + Two-Tower
    logger.info("🔥 Training Combined GraphSAGE + Two-Tower...")
    log_thread = start_progress_logging("Combined", "training")
    t0 = time.time()
    
    combined = CombinedGraphSAGETwoTower(num_users_mapped, num_items_mapped)
    combined.train_graphsage(train_df, user_to_idx, item_to_idx, epochs=args.epochs//2, lr=0.01)
    combined.train_two_tower(train_df, user_to_idx, item_to_idx, epochs=args.epochs//2, lr=0.01)
    stop_progress_logging()
    training_times["combined"] = time.time() - t0
    models["combined"] = combined
    
    # Step 5: Parallel evaluation
    logger.info("[Step 5] ⚡ Parallel evaluation with maximum workers...")
    results = {}
    max_workers = args.max_workers or mp.cpu_count()
    
    for name, model in models.items():
        logger.info(f"Evaluating {name}...")
        log_thread = start_progress_logging(name, "evaluation", len(test_df['user_external_id'].unique()))
        t0 = time.time()
        
        metrics = evaluate_model_parallel(
            model, test_df, train_df, user_to_idx, item_to_idx, 
            k=10, model_name=name, max_workers=max_workers
        )
        
        metrics["training_time"] = training_times[name]
        metrics["evaluation_time"] = time.time() - t0
        results[name] = metrics
        stop_progress_logging()
        
        if metrics.get('evaluated_users', 0) > 0:
            logger.info(f"✅ {name}: {metrics['evaluated_users']} users | "
                       f"P@10={metrics['precision_at_k']:.4f} | "
                       f"R@10={metrics['recall_at_k']:.4f} | "
                       f"NDCG@10={metrics['ndcg_at_k']:.4f}")
        else:
            logger.warning(f"❌ {name}: No users evaluated")
    
    # Step 6: Comprehensive analysis and plotting
    logger.info("[Step 6] 📊 Comprehensive analysis and plotting...")
    
    # Print results table
    logger.info("\n" + "=" * 120)
    logger.info("🏆 COMPREHENSIVE BENCHMARK RESULTS")
    logger.info("=" * 120)
    
    print(f"{'Model':<20} {'Users':<8} {'NDCG@10':<12} {'Recall@10':<12} {'Precision@10':<14} {'Train Time':<12} {'Eval Time':<12} {'Total Time':<12}")
    print("-" * 120)
    
    for name, metrics in results.items():
        users = metrics.get('evaluated_users', 0)
        ndcg = metrics.get('ndcg_at_k', 0.0)
        recall = metrics.get('recall_at_k', 0.0)
        precision = metrics.get('precision_at_k', 0.0)
        train_time = metrics.get('training_time', 0.0)
        eval_time = metrics.get('evaluation_time', 0.0)
        total_time = train_time + eval_time
        print(f"{name:<20} {users:<8} {ndcg:<12.4f} {recall:<12.4f} "
              f"{precision:<14.4f} {train_time:<12.2f} {eval_time:<12.2f} {total_time:<12.2f}")
    
    # Analysis
    logger.info("\n🧠 COMPREHENSIVE ANALYSIS")
    logger.info("-" * 50)
    
    # Find best model
    valid_models = {k: v for k, v in results.items() if v.get('ndcg_at_k', 0) > 0}
    if valid_models:
        best_model = max(valid_models.keys(), key=lambda k: valid_models[k]['ndcg_at_k'])
        logger.info(f"🏆 Best overall model: {best_model.upper()}")
        logger.info(f"📊 Best NDCG@10: {valid_models[best_model]['ndcg_at_k']:.4f}")
        logger.info(f"🎯 Best Recall@10: {valid_models[best_model]['recall_at_k']:.4f}")
        logger.info(f"💯 Best Precision@10: {valid_models[best_model]['precision_at_k']:.4f}")
        
        # Compare to baseline
        if 'matrix_factorization' in valid_models and best_model != 'matrix_factorization':
            mf_ndcg = valid_models['matrix_factorization']['ndcg_at_k']
            best_ndcg = valid_models[best_model]['ndcg_at_k']
            improvement = (best_ndcg - mf_ndcg) / mf_ndcg * 100 if mf_ndcg > 0 else 0
            logger.info(f"🚀 {best_model.upper()} vs MF improvement: {improvement:.1f}% NDCG")
        
        # Speed analysis
        fastest = min(valid_models.keys(), key=lambda k: valid_models[k]['training_time'] + valid_models[k]['evaluation_time'])
        fastest_time = valid_models[fastest]['training_time'] + valid_models[fastest]['evaluation_time']
        best_time = valid_models[best_model]['training_time'] + valid_models[best_model]['evaluation_time']
        speedup = fastest_time / best_time if best_time > 0 else 1
        
        if best_model != fastest:
            logger.info(f"⚡ {fastest.upper()} is {speedup:.1f}x faster than {best_model.upper()}")
        else:
            logger.info(f"⚡ {best_model.upper()} offers both best performance and good speed")
    
    logger.info(f"📦 Dataset: {num_items_mapped:,} items, {num_users_mapped:,} users, density: {density:.4f}")
    logger.info(f"🔥 Resources used: {max_workers} CPU cores, GPU: {'Yes' if torch.cuda.is_available() else 'No'}")
    logger.info(f"⏱️  Total benchmark time: {time.time() - t_start:.1f}s")
    
    # Generate comprehensive plots
    logger.info("\n📊 Generating comprehensive comparison plots...")
    try:
        plot_path, table_path = generate_comprehensive_plots(results, Path(settings.ml_artifacts_dir))
        logger.info(f"📊 Comprehensive plots saved successfully!")
        logger.info(f"📈 Plot: {plot_path}")
        logger.info(f"📋 Table: {table_path}")
    except Exception as e:
        logger.error(f"Failed to generate plots: {e}")
    
    # Save results
    import json
    results_file = Path(settings.ml_artifacts_dir) / "comprehensive_benchmark_results.json"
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
            'max_workers': max_workers,
            'gpu_available': torch.cuda.is_available(),
        },
        'analysis': {
            'best_model': best_model if valid_models else None,
            'dataset_scale': 'large_dense',
            'resource_utilization': 'maximum'
        }
    }
    
    with open(results_file, "w") as f:
        json.dump(full_results, f, indent=2)
    
    logger.info(f"💾 Results saved to {results_file}")
    logger.info("=" * 120)
    logger.info("🎉 COMPREHENSIVE BENCHMARK COMPLETED SUCCESSFULLY!")
    logger.info("=" * 120)

def build_mappings(train_df, test_df):
    """Build user and item mappings."""
    all_users = sorted(set(train_df["user_external_id"].unique()) | set(test_df["user_external_id"].unique()))
    all_items = sorted(set(train_df["item_external_id"].unique()) | set(test_df["item_external_id"].unique()))
    user_to_idx = {u: i for i, u in enumerate(all_users)}
    item_to_idx = {it: i for i, it in enumerate(all_items)}
    
    logger.info(f"Mappings: {len(all_users):,} users, {len(all_items):,} items")
    return user_to_idx, item_to_idx, len(all_users), len(all_items)

if __name__ == "__main__":
    main()
