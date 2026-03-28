"""Train & benchmark MF (Matrix Factorization)."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from benchmark_common import (
    DEMO_DIR, load_and_split, evaluate_model, save_mappings,
    save_result, setup_logging,
)

from ml.models.matrix_factorization import MatrixFactorization

ALGO = "MF"


def main() -> None:
    setup_logging()
    train_df, val_df, test_df, user_to_idx, item_to_idx, idx_to_item, device = load_and_split(domain="movie")
    num_users, num_items = len(user_to_idx), len(item_to_idx)

    # Save shared mappings (idempotent — OK if multiple scripts do this)
    save_mappings(user_to_idx, item_to_idx, idx_to_item, train_df, DEMO_DIR)

    # Train
    t0 = time.time()
    mf = MatrixFactorization(num_users, num_items, embedding_dim=64, device=device)
    mf.fit(train_df, user_to_idx, item_to_idx, epochs=100, lr=0.005, reg_lambda=0.01, batch_size=4096)
    train_time = time.time() - t0

    # Evaluate
    metrics = evaluate_model(ALGO, lambda uid: mf.predict(uid), test_df, train_df, user_to_idx, item_to_idx)

    # Save artifacts
    DEMO_DIR.mkdir(parents=True, exist_ok=True)
    m = mf.model
    np.save(DEMO_DIR / "mf_user.npy", m.user_embeddings.weight.detach().cpu().numpy())
    np.save(DEMO_DIR / "mf_item.npy", m.item_embeddings.weight.detach().cpu().numpy())
    np.save(DEMO_DIR / "mf_user_bias.npy", m.user_bias.weight.detach().cpu().numpy().flatten())
    np.save(DEMO_DIR / "mf_item_bias.npy", m.item_bias.weight.detach().cpu().numpy().flatten())
    np.save(DEMO_DIR / "mf_global_bias.npy", m.global_bias.detach().cpu().numpy())

    # Save result
    save_result(ALGO, metrics, train_time)


if __name__ == "__main__":
    main()
