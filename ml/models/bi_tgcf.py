"""Bi-TGCF: Bi-directional Transfer Graph Collaborative Filtering.

PyTorch adaptation of the official implementation from:
https://github.com/sunshinelium/Bi-TGCF

Paper: Meng Liu et al. "Cross Domain Recommendation via Bi-directional Transfer
Graph Collaborative Filtering Networks". In CIKM 2020.

Original TensorFlow implementation by: Meng Liu (sunshinel@hust.edu.cn)
PyTorch adaptation for compatibility with the codebase.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from typing import Optional, Tuple
import logging
import time
import scipy.sparse as sp

logger = logging.getLogger(__name__)

class BiTGCFDataset(Dataset):
    """Dataset for Bi-TGCF training."""
    
    def __init__(self, interactions: pd.DataFrame, user_to_idx: dict, item_to_idx: dict, 
                 num_items: int, negative_sampling_ratio: int = 1):
        self.interactions = interactions
        self.user_to_idx = user_to_idx
        self.item_to_idx = item_to_idx
        self.num_items = num_items
        self.negative_sampling_ratio = negative_sampling_ratio
        
        # Prepare positive samples (vectorised)
        mapped = interactions.copy()
        mapped["uid"] = mapped["user_external_id"].map(user_to_idx)
        mapped["iid"] = mapped["item_external_id"].map(item_to_idx)
        mapped = mapped.dropna(subset=["uid", "iid"])
        self.positive_samples = list(zip(
            mapped["uid"].astype(int), mapped["iid"].astype(int),
            [1.0] * len(mapped)))
        
        # Generate negative samples
        self.negative_samples = self._generate_negative_samples()
        
        # Combine positive and negative samples
        self.samples = self.positive_samples + self.negative_samples
        
    def _generate_negative_samples(self) -> list:
        """Generate negative samples."""
        negative_samples = []
        
        # Create set of positive user-item pairs
        positive_pairs = set()
        for uid, iid, _ in self.positive_samples:
            positive_pairs.add((uid, iid))
        
        # Generate negative samples
        for uid, iid, _ in self.positive_samples:
            for _ in range(self.negative_sampling_ratio):
                neg_iid = np.random.randint(0, self.num_items)
                while (uid, neg_iid) in positive_pairs:
                    neg_iid = np.random.randint(0, self.num_items)
                negative_samples.append((uid, neg_iid, 0.0))
        
        return negative_samples
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        uid, iid, label = self.samples[idx]
        return torch.tensor(uid, dtype=torch.long), torch.tensor(iid, dtype=torch.long), torch.tensor(label, dtype=torch.float)

class BiTGCF(nn.Module):
    """Bi-directional Transfer Graph Collaborative Filtering (PyTorch)."""
    
    def __init__(self, num_users: int, num_items: int, embedding_dim: int = 64, 
                 num_layers: int = 2, dropout: float = 0.1):
        super(BiTGCF, self).__init__()
        self.num_users = num_users
        self.num_items = num_items
        self.embedding_dim = embedding_dim
        self.num_layers = num_layers
        self.dropout = dropout
        
        # User and item embeddings
        self.user_embedding = nn.Embedding(num_users, embedding_dim)
        self.item_embedding = nn.Embedding(num_items, embedding_dim)
        
        # Graph convolution layers
        self.gc_layers = nn.ModuleList()
        for i in range(num_layers):
            self.gc_layers.append(nn.Linear(embedding_dim, embedding_dim))
        
        # Initialize weights
        self._init_weights()
    
    def _init_weights(self):
        """Initialize model weights."""
        nn.init.xavier_uniform_(self.user_embedding.weight)
        nn.init.xavier_uniform_(self.item_embedding.weight)
        
        for layer in self.gc_layers:
            nn.init.xavier_uniform_(layer.weight)
    
    def _create_adjacency_matrix(self, edge_index, num_nodes):
        """Create normalized adjacency matrix from edge index."""
        # Convert edge index to adjacency matrix
        row = edge_index[0].cpu().numpy()
        col = edge_index[1].cpu().numpy()
        data = np.ones(len(row))
        
        adj = sp.coo_matrix((data, (row, col)), shape=(num_nodes, num_nodes))
        
        # Add self-loops
        adj = adj + sp.eye(num_nodes)
        
        # Normalize: D^-1/2 * A * D^-1/2
        rowsum = np.array(adj.sum(1))
        d_inv_sqrt = np.power(rowsum, -0.5).flatten()
        d_inv_sqrt[np.isinf(d_inv_sqrt)] = 0.
        d_mat_inv_sqrt = sp.diags(d_inv_sqrt)
        
        norm_adj = d_mat_inv_sqrt.dot(adj).dot(d_mat_inv_sqrt).tocoo()
        
        # Convert to torch sparse tensor
        indices = torch.LongTensor(np.vstack((norm_adj.row, norm_adj.col)))
        values = torch.FloatTensor(norm_adj.data)
        shape = torch.Size(norm_adj.shape)
        
        return torch.sparse_coo_tensor(indices, values, shape)
    
    def forward(self, edge_index, num_nodes):
        """Forward pass through Bi-TGCF layers."""
        # Get initial embeddings
        all_embeddings = torch.cat([
            self.user_embedding.weight,
            self.item_embedding.weight
        ], dim=0)
        
        # Create normalized adjacency matrix
        norm_adj = self._create_adjacency_matrix(edge_index, num_nodes)
        norm_adj = norm_adj.to(all_embeddings.device)
        
        embeddings_list = [all_embeddings]
        
        # Graph convolution layers
        for i in range(self.num_layers):
            # Message passing
            all_embeddings = torch.sparse.mm(norm_adj, all_embeddings)
            
            # Non-linear transformation
            all_embeddings = self.gc_layers[i](all_embeddings)
            all_embeddings = F.relu(all_embeddings)
            all_embeddings = F.dropout(all_embeddings, p=self.dropout, training=self.training)
            
            # L2 normalization
            all_embeddings = F.normalize(all_embeddings, p=2, dim=1)
            
            embeddings_list.append(all_embeddings)
        
        # Concatenate all layer embeddings
        final_embeddings = torch.cat(embeddings_list, dim=1)
        
        # Split into user and item embeddings
        user_embeddings = final_embeddings[:self.num_users]
        item_embeddings = final_embeddings[self.num_users:]
        
        return user_embeddings, item_embeddings

class BiTGCFWrapper:
    """Bi-TGCF wrapper for training and inference."""
    
    def __init__(
        self,
        num_users: int,
        num_items: int,
        embedding_dim: int = 64,
        device: str = "cpu",
    ) -> None:
        self.num_users = num_users
        self.num_items = num_items
        self.embedding_dim = embedding_dim
        self.device = device
        self.model = None
        self.user_embeddings: Optional[np.ndarray] = None
        self.item_embeddings: Optional[np.ndarray] = None
        self.edge_index: Optional[torch.Tensor] = None

    def _prepare_data(
        self,
        interactions: pd.DataFrame,
        user_to_idx: dict[str, int],
        item_to_idx: dict[str, int],
        positive_threshold: float = 3.5,
    ) -> torch.Tensor:
        """Prepare edge index for graph."""
        positive_interactions = interactions[interactions["rating"] >= positive_threshold].copy()
        
        # Vectorised mapping
        positive_interactions["uid"] = positive_interactions["user_external_id"].map(user_to_idx)
        positive_interactions["iid"] = positive_interactions["item_external_id"].map(item_to_idx)
        positive_interactions = positive_interactions.dropna(subset=["uid", "iid"])
        
        user_ids = positive_interactions["uid"].astype(int).tolist()
        item_ids = (positive_interactions["iid"].astype(int) + self.num_users).tolist()
        
        # Create bidirectional edge index
        edge_index = torch.tensor([
            user_ids + item_ids,
            item_ids + user_ids
        ], dtype=torch.long)
        
        return edge_index

    def fit(
        self,
        interactions,
        user_to_idx: dict[str, int],
        item_to_idx: dict[str, int],
        epochs: int = 50,
        lr: float = 0.001,
        reg_lambda: float = 0.01,
        batch_size: int = 4096,
        positive_threshold: float = 3.5,
    ) -> dict[str, float]:
        """Train Bi-TGCF model."""
        try:
            start_time = time.time()
            
            # Set device
            device = torch.device(self.device)
            
            # Filter positive interactions
            positive_interactions = interactions[interactions["rating"] >= positive_threshold].copy()
            
            if len(positive_interactions) == 0:
                logger.warning("No positive interactions found for training")
                return {"final_loss": 0.0, "train_time": 0.0}
            
            # Prepare graph structure
            self.edge_index = self._prepare_data(interactions, user_to_idx, item_to_idx, positive_threshold)
            self.edge_index = self.edge_index.to(device)
            
            # Create dataset
            dataset = BiTGCFDataset(positive_interactions, user_to_idx, item_to_idx, self.num_items)
            dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
            
            # Create model - use the nn.Module class directly
            self.model = BiTGCF(
                self.num_users,
                self.num_items,
                self.embedding_dim
            )
            self.model = self.model.to(device)
            
            # Optimizer
            optimizer = torch.optim.Adam(
                self.model.parameters(),
                lr=lr,
                weight_decay=reg_lambda
            )
            criterion = nn.BCEWithLogitsLoss()
            
            # Training loop
            self.model.train()
            total_loss = 0.0
            num_batches = 0
            
            for epoch in range(epochs):
                epoch_loss = 0.0
                
                for user_ids, item_ids, labels in dataloader:
                    user_ids = user_ids.to(device)
                    item_ids = item_ids.to(device)
                    labels = labels.to(device)
                    
                    optimizer.zero_grad()
                    
                    # Fresh forward pass per batch (creates new computation graph)
                    user_embs, item_embs = self.model(self.edge_index, self.num_users + self.num_items)
                    
                    # Get embeddings for batch
                    batch_user_embs = user_embs[user_ids]
                    batch_item_embs = item_embs[item_ids]
                    
                    # Compute scores
                    scores = (batch_user_embs * batch_item_embs).sum(dim=1)
                    
                    # Compute loss
                    loss = criterion(scores, labels)
                    
                    # Backward pass
                    loss.backward()
                    optimizer.step()
                    
                    epoch_loss += loss.item()
                    total_loss += loss.item()
                    num_batches += 1
                
                avg_epoch_loss = epoch_loss / len(dataloader)
                
                if epoch % 10 == 0:
                    logger.info(f"Epoch {epoch}, Loss: {avg_epoch_loss:.4f}")
            
            # Extract final embeddings
            self.model.eval()
            with torch.no_grad():
                user_embs, item_embs = self.model(self.edge_index, self.num_users + self.num_items)
                self.user_embeddings = user_embs.cpu().numpy()
                self.item_embeddings = item_embs.cpu().numpy()
            
            train_time = time.time() - start_time
            avg_loss = total_loss / num_batches if num_batches > 0 else 0.0
            
            logger.info(f"Bi-TGCF training completed in {train_time:.2f}s")
            logger.info(f"User embeddings shape: {self.user_embeddings.shape}")
            logger.info(f"Item embeddings shape: {self.item_embeddings.shape}")
            
            return {"final_loss": avg_loss, "train_time": train_time}

        except Exception as e:
            logger.error(f"Bi-TGCF training failed: {e}")
            import traceback
            traceback.print_exc()
            raise RuntimeError(f"Bi-TGCF training failed: {e}") from e

    def predict(self, user_idx: int, item_indices: Optional[np.ndarray] = None) -> np.ndarray:
        """Predict scores for a user."""
        if self.user_embeddings is None or self.item_embeddings is None:
            raise ValueError("Model not trained yet - no embeddings available")
        
        user_emb = self.user_embeddings[user_idx]
        
        if item_indices is None:
            scores = self.item_embeddings @ user_emb
        else:
            scores = self.item_embeddings[item_indices] @ user_emb
        
        return scores

    def get_user_embeddings(self) -> np.ndarray:
        """Get user embeddings."""
        if self.user_embeddings is None:
            raise ValueError("Model not trained yet - no embeddings available")
        return self.user_embeddings

    def get_item_embeddings(self) -> np.ndarray:
        """Get item embeddings."""
        if self.item_embeddings is None:
            raise ValueError("Model not trained yet - no embeddings available")
        return self.item_embeddings

# Create wrapper class that has the fit method
class BiTGCFModel:
    """Wrapper class for BiTGCF with fit/predict interface."""
    
    def __init__(self, num_users: int, num_items: int, embedding_dim: int = 64, device: str = "cpu"):
        self.num_users = num_users
        self.num_items = num_items
        self.embedding_dim = embedding_dim
        self.device = device
        self.model = None
        self.user_embeddings: Optional[np.ndarray] = None
        self.item_embeddings: Optional[np.ndarray] = None
    
    def fit(self, interactions, user_to_idx: dict[str, int], item_to_idx: dict[str, int],
            epochs: int = 50, lr: float = 0.001, reg_lambda: float = 0.001, batch_size: int = 4096,
            positive_threshold: float = 3.5) -> dict[str, float]:
        """Train Bi-TGCF model."""
        # Use the BiTGCFWrapper class
        wrapper = BiTGCFWrapper(self.num_users, self.num_items, self.embedding_dim, self.device)
        result = wrapper.fit(interactions, user_to_idx, item_to_idx, epochs, lr, reg_lambda, batch_size, positive_threshold)
        # Store the trained model and embeddings
        self.model = wrapper.model
        self.user_embeddings = wrapper.user_embeddings
        self.item_embeddings = wrapper.item_embeddings
        return result
    
    def predict(self, user_idx: int, item_indices: Optional[np.ndarray] = None) -> np.ndarray:
        """Predict scores for a user."""
        # Use the BiTGCFWrapper class
        wrapper = BiTGCFWrapper(self.num_users, self.num_items, self.embedding_dim, self.device)
        wrapper.model = self.model
        wrapper.user_embeddings = self.user_embeddings
        wrapper.item_embeddings = self.item_embeddings
        return wrapper.predict(user_idx, item_indices)
    
    def get_user_embeddings(self) -> np.ndarray:
        """Get user embeddings."""
        if self.user_embeddings is None:
            raise ValueError("Model not trained yet - no embeddings available")
        return self.user_embeddings

    def get_item_embeddings(self) -> np.ndarray:
        """Get item embeddings."""
        if self.item_embeddings is None:
            raise ValueError("Model not trained yet - no embeddings available")
        return self.item_embeddings
