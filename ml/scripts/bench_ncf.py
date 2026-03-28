"""Train & benchmark NCF / NeuMF."""

from __future__ import annotations

import time

from benchmark_common import (
    DEMO_DIR, load_and_split, evaluate_model, save_embedding_artifacts,
    save_result, setup_logging,
)

from ml.models.ncf import NCF

ALGO = "NCF"


def main() -> None:
    setup_logging()
    train_df, val_df, test_df, user_to_idx, item_to_idx, idx_to_item, device = load_and_split(domain="movie")
    num_users, num_items = len(user_to_idx), len(item_to_idx)

    # Train
    t0 = time.time()
    ncf = NCF(
        num_users=num_users, num_items=num_items,
        gmf_dim=32, mlp_dim=32, mlp_layers=(128, 64), device=device,
    )
    ncf.fit(
        train_df, user_to_idx, item_to_idx,
        epochs=20, lr=0.001, batch_size=1024, num_negatives=4,
    )
    train_time = time.time() - t0

    # Evaluate
    metrics = evaluate_model(ALGO, lambda uid: ncf.predict(uid), test_df, train_df, user_to_idx, item_to_idx)

    # Save artifacts
    save_embedding_artifacts("ncf", ncf.get_user_embeddings(), ncf.get_item_embeddings(), DEMO_DIR)

    # Save result
    save_result(ALGO, metrics, train_time)


if __name__ == "__main__":
    main()
