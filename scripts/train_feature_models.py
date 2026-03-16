"""Train Feature-Enhanced MF and Conditional Multi-VAE models for production.

This script trains the new feature-enhanced models and saves their embeddings
to the artifacts/demo/ directory so they can be loaded by the web interface.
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

logger = logging.getLogger(__name__)


def main():
    setup_logging("INFO")
    
    settings = get_settings()
    set_global_seed(settings.ml_seed)
    config = MLConfig.from_settings()
    
    logger.info("Training feature-enhanced models for production")
    
    # Build dataset (same as benchmark)
    interactions, items_df = build_unified_dataset(
        movie_reviews_path=settings.raw_data_path / "movies_reviews.jsonl.gz",
        game_reviews_path=settings.raw_data_path / "games_reviews.jsonl.gz",
        movie_meta_path=settings.raw_data_path / "movies_meta.jsonl.gz",
        game_meta_path=settings.raw_data_path / "games_meta.jsonl.gz",
        max_reviews_per_domain=200000,  # Use full dataset
    )
    density = 0.0  # Not needed for this script
    
    train_df, _, _ = leave_last_out_split(interactions, n_val=1, n_test=1)
    
    # Build mappings (match existing demo store)
    all_users = sorted(interactions["user_external_id"].unique())
    all_items = sorted(interactions["item_external_id"].unique())
    user_to_idx = {uid: idx for idx, uid in enumerate(all_users)}
    item_to_idx = {iid: idx for idx, iid in enumerate(all_items)}
    
    # Filter items to match demo store
    demo_dir = Path(__file__).resolve().parent.parent / "artifacts" / "demo"
    demo_item_to_idx = json.loads((demo_dir / "item_to_idx.json").read_text())
    
    # Only keep items that exist in demo store
    valid_items = set(demo_item_to_idx.keys())
    train_df = train_df[train_df["item_external_id"].isin(valid_items)]
    
    # Rebuild mappings to match demo store exactly
    item_to_idx = demo_item_to_idx
    idx_to_item = {v: k for k, v in item_to_idx.items()}
    
    # Align items_df to match demo store order
    items_df = items_df.set_index("external_id").loc[all_items].reset_index()
    demo_items = json.loads((demo_dir / "items.json").read_text())
    demo_item_order = [item["external_id"] for item in demo_items]
    items_df = items_df.set_index("external_id").loc[demo_item_order].reset_index()
    
    logger.info(f"Dataset: {len(train_df)} training interactions")
    logger.info(f"Users: {len(user_to_idx)}, Items: {len(item_to_idx)}")
    
    # Build item features (same as demo store content embeddings)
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
    logger.info(f"Computed item features: {item_features.shape}")
    
    # Filter positive interactions for VAE-style training
    positive_train_df = train_df[train_df["rating"] >= 3.5].copy()
    
    # Train Feature-Enhanced MF
    logger.info("Training Feature-Enhanced MF...")
    feat_mf = FeatureMatrixFactorization(
        num_users=len(user_to_idx),
        num_items=len(item_to_idx),
        collaborative_dim=64,
        content_dim=item_features.shape[1],
        hidden_dim=256,
        device=config.device,
    )
    feat_mf.set_item_features(item_features)
    feat_mf.fit(
        positive_train_df, user_to_idx, item_to_idx,
        epochs=50, lr=0.01, reg_lambda=0.01, batch_size=512,
    )
    
    # Extract and save embeddings
    feat_mf_user_emb = np.zeros((len(user_to_idx), 256))
    feat_mf_item_emb = np.zeros((len(item_to_idx), 256))
    
    for uid, user_ext_id in enumerate(user_to_idx.keys()):
        if uid < len(user_to_idx):  # Safety check
            user_tensor = torch.tensor([uid], dtype=torch.long, device=config.device)
            user_emb = feat_mf.model.user_tower(user_tensor).cpu().numpy()
            feat_mf_user_emb[uid] = user_emb[0]
    
    for iid, item_ext_id in enumerate(item_to_idx.keys()):
        if iid < len(item_to_idx):  # Safety check
            item_tensor = torch.tensor([iid], dtype=torch.long, device=config.device)
            item_feat_tensor = torch.tensor(item_features[iid:iid+1], dtype=torch.float32, device=config.device)
            item_emb = feat_mf.model.item_tower(item_feat_tensor).cpu().numpy()
            feat_mf_item_emb[iid] = item_emb[0]
    
    # Save Feature-Enhanced MF embeddings
    demo_dir.mkdir(parents=True, exist_ok=True)
    np.save(demo_dir / "feat_mf_user.npy", feat_mf_user_emb)
    np.save(demo_dir / "feat_mf_item.npy", feat_mf_item_emb)
    logger.info("Saved Feature-Enhanced MF embeddings")
    
    # Train Conditional Multi-VAE
    logger.info("Training Conditional Multi-VAE...")
    cond_vae = ConditionalMultiVAE(
        num_items=len(item_to_idx),
        feature_dim=item_features.shape[1],
        hidden_dim=400,
        latent_dim=100,
        dropout=0.5,
        device=config.device,
    )
    cond_vae.set_item_features(item_features)
    cond_vae.fit(
        positive_train_df, user_to_idx, item_to_idx,
        epochs=50, lr=1e-3, batch_size=256,
        beta_max=0.2, anneal_steps=5000,
    )
    
    # Extract and save embeddings
    cond_vae_user_emb = np.zeros((len(user_to_idx), 100))
    cond_vae_item_emb = np.zeros((len(item_to_idx), 100))
    
    for uid, user_ext_id in enumerate(user_to_idx.keys()):
        if uid < len(user_to_idx):
            x = cond_vae._user_interaction_matrix[uid].toarray()
            x_tensor = torch.tensor(x, dtype=torch.float32, device=config.device)
            with torch.no_grad():
                mu, _ = cond_vae.encode(x_tensor)
                cond_vae_user_emb[uid] = mu.cpu().numpy()[0]
    
    # Get all item embeddings from decoder
    with torch.no_grad():
        z_sample = torch.randn(1, 100, device=config.device)
        item_logits = cond_vae.decoder(z_sample, cond_vae.item_features)
        # Use the decoder's understanding of items
        for iid in range(len(item_to_idx)):
            item_feat = cond_vae.item_features[iid:iid+1]
            z_mean = torch.zeros(1, 100, device=config.device)
            item_logits = cond_vae.decoder(z_mean, item_feat)
            cond_vae_item_emb[iid] = item_logits.cpu().numpy().flatten()
    
    # Save Conditional Multi-VAE embeddings
    np.save(demo_dir / "cond_vae_user.npy", cond_vae_user_emb)
    np.save(demo_dir / "cond_vae_item.npy", cond_vae_item_emb)
    logger.info("Saved Conditional Multi-VAE embeddings")
    
    logger.info("Feature-enhanced models trained and saved successfully!")
    logger.info("Restart the server to see the new recommendation rows.")


if __name__ == "__main__":
    import json  # Move import here since it's only needed for this script
    main()
