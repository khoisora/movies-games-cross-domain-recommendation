"""Train & benchmark EMCDR."""

from __future__ import annotations

import time

from benchmark_common import (
    DEMO_DIR, load_and_split, evaluate_model, save_embedding_artifacts,
    save_result, setup_logging,
)

from ml.models.emcdr import EMCDR

ALGO = "EMCDR"


def main() -> None:
    setup_logging()
    train_df, val_df, test_df, user_to_idx, item_to_idx, idx_to_item, device = load_and_split(cross_domain_only=True)
    num_users, num_items = len(user_to_idx), len(item_to_idx)

    # Train
    t0 = time.time()
    emcdr = EMCDR(num_users=num_users, num_items=num_items, embedding_dim=64, device=device)
    emcdr.fit(
        train_df, user_to_idx, item_to_idx,
        epochs_mf=300, epochs_map=300, lr=0.01, lr_map=0.001, batch_size=4096,
    )
    train_time = time.time() - t0

    # Evaluate
    metrics = evaluate_model(ALGO, lambda uid: emcdr.predict(uid), test_df, train_df, user_to_idx, item_to_idx)

    # Save artifacts
    save_embedding_artifacts("emcdr", emcdr.get_user_embeddings(), emcdr.get_item_embeddings(), DEMO_DIR)

    # Save result
    save_result(ALGO, metrics, train_time)


if __name__ == "__main__":
    main()
