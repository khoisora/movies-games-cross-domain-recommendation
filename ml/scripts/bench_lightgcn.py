"""Train & benchmark LightGCN."""

from __future__ import annotations

import time

from benchmark_common import (
    DEMO_DIR, load_and_split, evaluate_model, save_embedding_artifacts,
    save_result, setup_logging,
)

from ml.models.lightgcn import LightGCN

ALGO = "LightGCN"


def main() -> None:
    setup_logging()
    train_df, val_df, test_df, user_to_idx, item_to_idx, idx_to_item, device = load_and_split(domain="movie")
    num_users, num_items = len(user_to_idx), len(item_to_idx)

    # Train
    t0 = time.time()
    lgcn = LightGCN(
        num_users=num_users, num_items=num_items,
        embedding_dim=64, n_layers=3, device=device,
    )
    lgcn.fit(train_df, user_to_idx, item_to_idx, epochs=2400, lr=0.001, reg_lambda=1e-4)
    train_time = time.time() - t0

    # Evaluate
    metrics = evaluate_model(ALGO, lambda uid: lgcn.predict(uid), test_df, train_df, user_to_idx, item_to_idx)

    # Save artifacts
    save_embedding_artifacts("lightgcn", lgcn._user_emb_cache, lgcn._item_emb_cache, DEMO_DIR)

    # Save result
    save_result(ALGO, metrics, train_time)


if __name__ == "__main__":
    main()
