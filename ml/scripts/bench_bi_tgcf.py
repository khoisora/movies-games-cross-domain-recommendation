"""Train & benchmark Bi-TGCF."""

from __future__ import annotations

import time

from benchmark_common import (
    DEMO_DIR, load_and_split, evaluate_model, save_embedding_artifacts,
    save_result, setup_logging,
)

from ml.models.bi_tgcf import BiTGCF

ALGO = "Bi-TGCF"


def main() -> None:
    setup_logging()
    train_df, val_df, test_df, user_to_idx, item_to_idx, idx_to_item, device = load_and_split(cross_domain_only=True)
    num_users, num_items = len(user_to_idx), len(item_to_idx)

    # Train
    t0 = time.time()
    bi_tgcf = BiTGCF(
        num_users=num_users, num_items=num_items,
        embedding_dim=64, n_layers=2, device=device,
    )
    bi_tgcf.fit(
        train_df, user_to_idx, item_to_idx,
        epochs=200, lr=0.001, reg_lambda=1e-4, align_lambda=0.01,
    )
    train_time = time.time() - t0

    # Evaluate
    metrics = evaluate_model(ALGO, lambda uid: bi_tgcf.predict(uid), test_df, train_df, user_to_idx, item_to_idx)

    # Save artifacts
    save_embedding_artifacts("bi_tgcf", bi_tgcf.get_user_embeddings(), bi_tgcf.get_item_embeddings(), DEMO_DIR)

    # Save result
    save_result(ALGO, metrics, train_time)


if __name__ == "__main__":
    main()
