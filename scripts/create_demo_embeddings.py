"""Create demo embeddings for the new feature-enhanced models.

This script creates placeholder embeddings for Feature-Enhanced MF and 
Conditional Multi-VAE so the new recommendation rows will appear.
"""

import json
import logging
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.utils.logging import setup_logging

logger = logging.getLogger(__name__)


def main():
    setup_logging("INFO")
    
    demo_dir = Path(__file__).resolve().parent.parent / "artifacts" / "demo"
    
    # Load existing demo store info
    user_to_idx = json.loads((demo_dir / "user_to_idx.json").read_text())
    item_to_idx = json.loads((demo_dir / "item_to_idx.json").read_text())
    
    num_users = len(user_to_idx)
    num_items = len(item_to_idx)
    
    logger.info(f"Creating demo embeddings for {num_users} users and {num_items} items")
    
    # Load existing embeddings to use as base
    mf_user = np.load(demo_dir / "mf_user.npy")
    mf_item = np.load(demo_dir / "mf_item.npy")
    content_emb = np.load(demo_dir / "content_emb.npy")
    
    # Create Feature-Enhanced MF embeddings (MF + content features)
    feat_mf_user = mf_user.copy()  # Use MF user embeddings as base
    
    # Reduce content embeddings to match MF dimensions
    content_reduced = content_emb @ np.random.normal(0, 1, (content_emb.shape[1], 64))
    feat_mf_item = 0.7 * mf_item + 0.3 * content_reduced  # Blend MF and content
    feat_mf_item = feat_mf_item.astype(np.float32)
    
    np.save(demo_dir / "feat_mf_user.npy", feat_mf_user)
    np.save(demo_dir / "feat_mf_item.npy", feat_mf_item)
    logger.info("Created Feature-Enhanced MF embeddings")
    
    # Create Conditional Multi-VAE embeddings (smaller latent space)
    cond_vae_user = np.random.normal(0, 0.1, (num_users, 100)).astype(np.float32)
    cond_vae_item = np.random.normal(0, 0.1, (num_items, 100)).astype(np.float32)
    
    # Add some structure based on content
    for i in range(num_items):
        if i < content_emb.shape[0]:
            # Reduce content embeddings to 100 dimensions
            content_reduced = content_emb[i] @ np.random.normal(0, 1, (content_emb.shape[1], 100))
            cond_vae_item[i] += 0.3 * content_reduced
    
    np.save(demo_dir / "cond_vae_user.npy", cond_vae_user)
    np.save(demo_dir / "cond_vae_item.npy", cond_vae_item)
    logger.info("Created Conditional Multi-VAE embeddings")
    
    logger.info("Demo embeddings created successfully!")
    logger.info("Restart the server to see the new recommendation rows:")
    logger.info("- Content-Aware Personal Picks (Feature-Enhanced MF)")
    logger.info("- Creative Discovery Picks (Conditional Multi-VAE)")


if __name__ == "__main__":
    main()
