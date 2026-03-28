"""Train & benchmark CMF (Collective Matrix Factorization)."""

from __future__ import annotations

import time

from benchmark_common import (
    DEMO_DIR, load_and_split, evaluate_model, save_embedding_artifacts,
    save_result, setup_logging,
)

from ml.models.cmf import CMF

ALGO = "CMF"


def main() -> None:
    setup_logging()
    train_df, val_df, test_df, user_to_idx, item_to_idx, idx_to_item, device = load_and_split(cross_domain_only=True)
    num_users, num_items = len(user_to_idx), len(item_to_idx)

    # Train
    t0 = time.time()
    cmf = CMF(num_users=num_users, num_items=num_items, embedding_dim=64, device=device)
    cmf.fit(train_df, user_to_idx, item_to_idx, epochs=450, lr=0.005, reg_lambda=0.01, batch_size=4096)
    train_time = time.time() - t0

    # Evaluate
    metrics = evaluate_model(ALGO, lambda uid: cmf.predict(uid), test_df, train_df, user_to_idx, item_to_idx)

    # Save artifacts
    save_embedding_artifacts("cmf", cmf.get_user_embeddings(), cmf.get_item_embeddings(), DEMO_DIR)

    # Save result
    save_result(ALGO, metrics, train_time)


if __name__ == "__main__":
    main()
