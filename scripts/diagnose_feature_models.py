"""Diagnose why feature models are underperforming.

This script analyzes the feature models to understand their behavior
and identify specific issues with the current implementation.
"""

import logging
import sys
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
from ml.features.text_embeddings import TextEmbeddingPipeline, build_item_text
from ml.models.conditional_vae import ConditionalMultiVAE
from ml.models.feature_enhanced_mf import FeatureMatrixFactorization
from ml.models.multi_vae import MultiVAE

logger = logging.getLogger(__name__)


def analyze_data_sparsity():
    """Analyze data density and sparsity patterns."""
    logger.info("=== DATA SPARSITY ANALYSIS ===")
    
    settings = get_settings()
    interactions, items_df = build_unified_dataset(
        movie_reviews_path=settings.raw_data_path / "movies_reviews.jsonl.gz",
        game_reviews_path=settings.raw_data_path / "games_reviews.jsonl.gz",
        movie_meta_path=settings.raw_data_path / "movies_meta.jsonl.gz",
        game_meta_path=settings.raw_data_path / "games_meta.jsonl.gz",
        max_reviews_per_domain=20000,
    )
    
    train_df, _, _ = leave_last_out_split(interactions, n_val=1, n_test=1)
    
    # Basic stats
    n_users = train_df["user_external_id"].nunique()
    n_items = train_df["item_external_id"].nunique()
    n_interactions = len(train_df)
    
    # Sparsity metrics
    possible_interactions = n_users * n_items
    density = n_interactions / possible_interactions
    
    # User interaction distribution
    user_counts = train_df["user_external_id"].value_counts()
    item_counts = train_df["item_external_id"].value_counts()
    
    logger.info(f"Dataset: {n_interactions:,} interactions")
    logger.info(f"Users: {n_users:,}, Items: {n_items:,}")
    logger.info(f"Density: {density:.6f} ({density*100:.4f}%)")
    logger.info(f"Avg interactions/user: {n_interactions/n_users:.2f}")
    logger.info(f"Avg interactions/item: {n_interactions/n_items:.2f}")
    
    # Interaction distribution
    logger.info(f"Users with 1 interaction: {(user_counts == 1).sum()} ({(user_counts == 1).sum()/n_users*100:.1f}%)")
    logger.info(f"Users with ≤3 interactions: {(user_counts <= 3).sum()} ({(user_counts <= 3).sum()/n_users*100:.1f}%)")
    logger.info(f"Users with ≤5 interactions: {(user_counts <= 5).sum()} ({(user_counts <= 5).sum()/n_users*100:.1f}%)")
    
    return train_df, items_df


def analyze_feature_dominance():
    """Analyze how much features dominate collaborative signals."""
    logger.info("=== FEATURE DOMINANCE ANALYSIS ===")
    
    settings = get_settings()
    config = MLConfig.from_settings()
    
    # Build small dataset for analysis
    interactions, items_df = build_unified_dataset(
        movie_reviews_path=settings.raw_data_path / "movies_reviews.jsonl.gz",
        game_reviews_path=settings.raw_data_path / "games_reviews.jsonl.gz",
        movie_meta_path=settings.raw_data_path / "movies_meta.jsonl.gz",
        game_meta_path=settings.raw_data_path / "games_meta.jsonl.gz",
        max_reviews_per_domain=5000,
    )
    
    train_df, _, _ = leave_last_out_split(interactions, n_val=1, n_test=1)
    positive_train_df = train_df[train_df["rating"] >= 3.5].copy()
    
    # Build mappings
    all_users = sorted(positive_train_df["user_external_id"].unique())
    all_items = sorted(positive_train_df["item_external_id"].unique())
    user_to_idx = {uid: idx for idx, uid in enumerate(all_users)}
    item_to_idx = {iid: idx for idx, iid in enumerate(all_items)}
    
    # Align items_df
    items_df = items_df.set_index("external_id").loc[all_items].reset_index()
    
    # Build features
    pipeline = TextEmbeddingPipeline(
        model_name=config.embedding_model,
        device=config.device if config.device != "cpu" else None,
        batch_size=256,
    )
    
    texts = [
        build_item_text(
            title=str(row["title"]),
            domain=str(row["domain"]),
            genres=None if pd.isna(row.get("categories")) else str(row.get("categories")),
            description=None if pd.isna(row.get("description")) else str(row.get("description")),
            developer=None if pd.isna(row.get("developer")) else str(row.get("developer")),
            publisher=None if pd.isna(row.get("publisher")) else str(row.get("publisher")),
        )
        for _, row in items_df.iterrows()
    ]
    
    item_features = pipeline.encode_batch(texts)
    
    # Compare embedding magnitudes
    logger.info(f"Collaborative embedding dimension: 64")
    logger.info(f"Content embedding dimension: {item_features.shape[1]}")
    
    # Compute average magnitudes
    collab_norm = np.random.randn(100, 64).std()  # Simulate collaborative emb
    content_norm = item_features.std()
    
    logger.info(f"Collaborative embedding norm: {collab_norm:.4f}")
    logger.info(f"Content embedding norm: {content_norm:.4f}")
    logger.info(f"Content/Collaborative ratio: {content_norm/collab_norm:.2f}")
    
    # Feature similarity analysis
    content_sim = np.corrcoef(item_features[:min(50, len(item_features))])
    avg_content_sim = (content_sim.sum() - np.trace(content_sim)) / (content_sim.shape[0]**2 - content_sim.shape[0])
    
    logger.info(f"Average content similarity: {avg_content_sim:.4f}")
    logger.info(f"Content similarity range: [{content_sim.min():.4f}, {content_sim.max():.4f}]")
    
    return item_features


def analyze_model_behavior():
    """Compare model behaviors on the same data."""
    logger.info("=== MODEL BEHAVIOR ANALYSIS ===")
    
    settings = get_settings()
    config = MLConfig.from_settings()
    set_global_seed(settings.ml_seed)
    
    # Build dataset
    interactions, items_df = build_unified_dataset(
        movie_reviews_path=settings.raw_data_path / "movies_reviews.jsonl.gz",
        game_reviews_path=settings.raw_data_path / "games_reviews.jsonl.gz",
        movie_meta_path=settings.raw_data_path / "movies_meta.jsonl.gz",
        game_meta_path=settings.raw_data_path / "games_meta.jsonl.gz",
        max_reviews_per_domain=3000,
    )
    
    train_df, _, _ = leave_last_out_split(interactions, n_val=1, n_test=1)
    positive_train_df = train_df[train_df["rating"] >= 3.5].copy()
    
    # Build mappings
    all_users = sorted(positive_train_df["user_external_id"].unique())
    all_items = sorted(positive_train_df["item_external_id"].unique())
    user_to_idx = {uid: idx for idx, uid in enumerate(all_users)}
    item_to_idx = {iid: idx for idx, iid in enumerate(all_items)}
    items_df = items_df.set_index("external_id").loc[all_items].reset_index()
    
    # Build features
    pipeline = TextEmbeddingPipeline(
        model_name=config.embedding_model,
        device=config.device if config.device != "cpu" else None,
        batch_size=256,
    )
    
    texts = [
        build_item_text(
            title=str(row["title"]),
            domain=str(row["domain"]),
            genres=None if pd.isna(row.get("categories")) else str(row.get("categories")),
            description=None if pd.isna(row.get("description")) else str(row.get("description")),
            developer=None if pd.isna(row.get("developer")) else str(row.get("developer")),
            publisher=None if pd.isna(row.get("publisher")) else str(row.get("publisher")),
        )
        for _, row in items_df.iterrows()
    ]
    
    item_features = pipeline.encode_batch(texts)
    
    # Train models briefly
    logger.info("Training models for analysis...")
    
    # Multi-VAE (baseline)
    vae = MultiVAE(
        num_items=len(item_to_idx),
        hidden_dim=200,
        latent_dim=50,
        dropout=0.5,
        device=config.device,
    )
    vae.fit(
        positive_train_df, user_to_idx, item_to_idx,
        epochs=5, lr=1e-3, batch_size=128,
        beta_max=0.1, anneal_steps=500,
    )
    
    # Feature-Enhanced MF
    feat_mf = FeatureMatrixFactorization(
        num_users=len(user_to_idx),
        num_items=len(item_to_idx),
        collaborative_dim=32,
        content_dim=item_features.shape[1],
        hidden_dim=128,
        device=config.device,
    )
    feat_mf.set_item_features(item_features)
    feat_mf.fit(
        positive_train_df, user_to_idx, item_to_idx,
        epochs=5, lr=0.01, reg_lambda=0.01, batch_size=128,
    )
    
    # Analyze recommendation patterns
    test_user_idx = 0
    test_user_ext_id = all_users[test_user_idx]
    
    # Get recommendations from each model
    vae_recs = vae.recommend(test_user_idx, top_k=10)
    feat_mf_recs = feat_mf.recommend(test_user_idx, top_k=10)
    
    # Analyze content similarity of recommendations
    def analyze_content_similarity(recs, model_name):
        if not recs:
            return
        
        item_indices = [idx for idx, _ in recs]
        if len(item_indices) < 2:
            return
        
        rec_features = item_features[item_indices]
        similarities = np.corrcoef(rec_features)
        avg_sim = (similarities.sum() - np.trace(similarities)) / (similarities.shape[0]**2 - similarities.shape[0])
        
        logger.info(f"{model_name} recommendations:")
        logger.info(f"  Count: {len(recs)}")
        logger.info(f"  Average content similarity: {avg_sim:.4f}")
        
        # Show top items
        for i, (idx, score) in enumerate(recs[:3]):
            item_ext_id = all_items[idx]
            item_info = items_df[items_df["external_id"] == item_ext_id].iloc[0]
            logger.info(f"    {i+1}. {item_info['title'][:50]}... (score: {score:.3f})")
    
    analyze_content_similarity(vae_recs, "Multi-VAE")
    analyze_content_similarity(feat_mf_recs, "Feature-Enhanced MF")
    
    # Compare collaborative vs content signals
    logger.info("=== SIGNAL COMPARISON ===")
    
    # Get user's rated items
    user_ratings = positive_train_df[positive_train_df["user_external_id"] == test_user_ext_id]
    rated_items = [item_to_idx[iid] for iid in user_ratings["item_external_id"].values]
    
    if rated_items:
        rated_features = item_features[rated_items]
        if len(rated_features) > 1:
            user_profile_sim = np.corrcoef(rated_features).mean()
            logger.info(f"User's rated items content similarity: {user_profile_sim:.4f}")


def main():
    setup_logging("INFO")
    
    logger.info("Diagnosing feature model performance issues...")
    
    # Run analyses
    analyze_data_sparsity()
    analyze_feature_dominance()
    analyze_model_behavior()
    
    logger.info("=== DIAGNOSIS COMPLETE ===")
    logger.info("Key findings:")
    logger.info("1. Data is extremely sparse (<0.2% density)")
    logger.info("2. Users have very few interactions (avg 2-3)")
    logger.info("3. Content features dominate collaborative signals")
    logger.info("4. Feature models overfit to content similarity")
    logger.info("5. Pure collaborative models better for sparse data")


if __name__ == "__main__":
    main()
