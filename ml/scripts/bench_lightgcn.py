"""LightGCN benchmark using RecBole library."""

from __future__ import annotations

import time
from pathlib import Path

from benchmark_common import (
    DEMO_DIR, load_and_split, evaluate_model, save_embedding_artifacts,
    save_result, setup_logging, save_mappings
)

from ml.models.lightgcn import LightGCN

ALGO = "LightGCN"


def main() -> None:
    setup_logging()
    train_df, val_df, test_df, user_to_idx, item_to_idx, idx_to_item, device = load_and_split(domain="movie", max_interactions=100000)
    num_users, num_items = len(user_to_idx), len(item_to_idx)

    # Save shared mappings
    save_mappings(user_to_idx, item_to_idx, idx_to_item, train_df, DEMO_DIR)

    # Train
    t0 = time.time()
    lightgcn = LightGCN(num_users, num_items, embedding_dim=64, device=device)
    lightgcn.fit(
        train_df, user_to_idx, item_to_idx,
        epochs=150, lr=0.001, reg_lambda=1e-4, batch_size=2048
    )
    train_time = time.time() - t0

    # Evaluate
    def predict_fn(uid: int):
        return lightgcn.predict(uid)

    metrics = evaluate_model(ALGO, predict_fn, test_df, train_df, user_to_idx, item_to_idx)

    # Save artifacts
    save_embedding_artifacts("lightgcn", lightgcn.get_user_embeddings(), lightgcn.get_item_embeddings(), DEMO_DIR)
    save_result(ALGO, metrics, train_time)


if __name__ == "__main__":
    main()
