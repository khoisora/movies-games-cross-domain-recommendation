"""Main training pipeline script.

Orchestrates training of the 6 target recommendation algorithms:
  Single-domain: MF, NCF/NeuMF, LightGCN
  Cross-domain:  CMF, EMCDR, Bi-TGCF

For the full benchmark + demo artifact pipeline, use:
    python scripts/train_and_benchmark.py

For the demo portal data prep (data cleaning + training + content embeddings):
    python scripts/prepare_demo_data.py

Usage:
    python scripts/run_training.py
    python scripts/run_training.py --epochs 10
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from backend.config.settings import get_settings
from backend.utils.logging import setup_logging
from backend.utils.seeds import set_global_seed

logger = logging.getLogger(__name__)


def main() -> None:
    setup_logging("INFO")

    parser = argparse.ArgumentParser(description="Train all 6 recommendation algorithms")
    parser.add_argument("--epochs", type=int, default=None, help="Override epoch count for MF-style models")
    args = parser.parse_args()

    settings = get_settings()
    set_global_seed(settings.ml_seed)

    from ml.config import MLConfig
    config = MLConfig.from_settings()

    logger.info("=" * 60)
    logger.info("TRAINING PIPELINE START")
    logger.info("Device: %s | Seed: %d", config.device, config.seed)
    logger.info("=" * 60)

    # Step 1: Load processed data
    logger.info("[Step 1] Loading processed data...")
    processed_dir = settings.processed_data_path
    interactions = pd.read_parquet(processed_dir / "interactions.parquet")

    from ml.data.data_splitter import temporal_split
    train_df, val_df, test_df = temporal_split(interactions)
    logger.info("Split: train=%d, val=%d, test=%d", len(train_df), len(val_df), len(test_df))

    # Step 2: Build ID mappings
    logger.info("[Step 2] Building ID mappings...")
    all_users = sorted(interactions["user_external_id"].unique())
    all_items = sorted(interactions["item_external_id"].unique())
    user_to_idx = {uid: i for i, uid in enumerate(all_users)}
    item_to_idx = {iid: i for i, iid in enumerate(all_items)}
    num_users = len(user_to_idx)
    num_items = len(item_to_idx)
    logger.info("Users: %d, Items: %d", num_users, num_items)

    mappings_dir = config.artifacts_dir / "mappings"
    mappings_dir.mkdir(parents=True, exist_ok=True)
    with open(mappings_dir / "user_to_idx.json", "w") as f:
        json.dump(user_to_idx, f)
    with open(mappings_dir / "item_to_idx.json", "w") as f:
        json.dump(item_to_idx, f)

    mf_epochs = args.epochs or config.mf_epochs
    device = config.device

    # Step 3: Train all 6 models
    logger.info("[Step 3] Training all 6 algorithms...")

    # 3a. MF
    from ml.models.matrix_factorization import MatrixFactorization
    logger.info("Training MF...")
    mf = MatrixFactorization(num_users, num_items, config.mf_embedding_dim, device=device)
    mf.fit(train_df, user_to_idx, item_to_idx, epochs=mf_epochs, lr=config.mf_lr)
    mf.save(config.checkpoint_dir / "mf")

    # 3b. NCF
    from ml.models.ncf import NCF
    logger.info("Training NCF / NeuMF...")
    ncf = NCF(num_users=num_users, num_items=num_items, gmf_dim=32, mlp_dim=32, mlp_layers=(128, 64), device=device)
    ncf.fit(train_df, user_to_idx, item_to_idx, epochs=20, lr=0.001, batch_size=1024, num_negatives=4)
    ncf.save(config.checkpoint_dir / "ncf")

    # 3c. LightGCN
    from ml.models.lightgcn import LightGCN
    logger.info("Training LightGCN...")
    lgcn = LightGCN(num_users=num_users, num_items=num_items, embedding_dim=64, n_layers=3, device=device)
    lgcn.fit(train_df, user_to_idx, item_to_idx, epochs=300, lr=0.001, reg_lambda=1e-4)
    lgcn.save(config.checkpoint_dir / "lightgcn")

    # 3d. CMF
    from ml.models.cmf import CMF
    logger.info("Training CMF...")
    cmf = CMF(num_users=num_users, num_items=num_items, embedding_dim=64, device=device)
    cmf.fit(train_df, user_to_idx, item_to_idx, epochs=mf_epochs, lr=0.005, reg_lambda=0.01, batch_size=4096)
    cmf.save(config.checkpoint_dir / "cmf")

    # 3e. EMCDR
    from ml.models.emcdr import EMCDR
    logger.info("Training EMCDR...")
    emcdr = EMCDR(num_users=num_users, num_items=num_items, embedding_dim=64, device=device)
    emcdr.fit(train_df, user_to_idx, item_to_idx, epochs_mf=30, epochs_map=50, lr=0.01, lr_map=0.001, batch_size=4096)
    emcdr.save(config.checkpoint_dir / "emcdr")

    # 3f. Bi-TGCF
    from ml.models.bi_tgcf import BiTGCF
    logger.info("Training Bi-TGCF...")
    bt = BiTGCF(num_users=num_users, num_items=num_items, embedding_dim=64, n_layers=2, device=device)
    bt.fit(train_df, user_to_idx, item_to_idx, epochs=200, lr=0.001, reg_lambda=1e-4, align_lambda=0.1)
    bt.save(config.checkpoint_dir / "bi_tgcf")

    # Step 4: Evaluate
    logger.info("[Step 4] Running evaluation...")
    from ml.evaluation.evaluator import Evaluator
    evaluator = Evaluator(test_df, train_df, user_to_idx, item_to_idx)
    results = evaluator.evaluate_all(config)
    evaluator.print_comparison(results)
    evaluator.save_results(results, config.artifacts_dir / "evaluation_results.json")

    logger.info("=" * 60)
    logger.info("TRAINING PIPELINE COMPLETE")
    logger.info("Artifacts saved to: %s", config.artifacts_dir)
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
