"""Train & benchmark DeepAPF."""

from __future__ import annotations

import time

from benchmark_common import (
    DEMO_DIR, load_and_split, evaluate_model, save_embedding_artifacts,
    save_result, setup_logging,
)

from ml.models.deepapf import DeepAPF

ALGO = "DeepAPF"


def main() -> None:
    setup_logging()
    train_df, val_df, test_df, user_to_idx, item_to_idx, idx_to_item, device = load_and_split(cross_domain_only=True, max_interactions=100000)
    num_users, num_items = len(user_to_idx), len(item_to_idx)

    # Train
    t0 = time.time()
    deepapf = DeepAPF(num_users=num_users, num_items=num_items, embedding_dim=64, device=device)
    deepapf.fit(
        train_df, user_to_idx, item_to_idx,
        epochs=20, lr=0.001, reg_lambda=0.001, batch_size=4096,
    )
    train_time = time.time() - t0

    # Evaluate
    def predict_fn(uid: int):
        return deepapf.predict(uid)

    metrics = evaluate_model(ALGO, predict_fn, test_df, train_df, user_to_idx, item_to_idx)

    # Save artifacts
    save_embedding_artifacts("deepapf", deepapf.get_user_embeddings(), deepapf.get_item_embeddings(), DEMO_DIR)
    save_result(ALGO, metrics, train_time)

    print(f"✅ {ALGO} completed: NDCG@10={metrics.get('ndcg@10', 0):.4f}, Recall@10={metrics.get('recall@10', 0):.4f}")


if __name__ == "__main__":
    main()
