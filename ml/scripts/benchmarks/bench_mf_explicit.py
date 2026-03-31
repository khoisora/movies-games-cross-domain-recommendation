"""MF Explicit (Surprise SVD) — single-domain benchmark."""
from __future__ import annotations
import sys, time
from pathlib import Path

_bench_dir = str(Path(__file__).resolve().parent.parent)
_root = str(Path(__file__).resolve().parent.parent.parent.parent)
for p in (_bench_dir, _root):
    if p not in sys.path:
        sys.path.insert(0, p)

from benchmark_common import (
    load_and_split, evaluate_model,
    save_embedding_artifacts, save_result, save_mappings_simple, setup_logging,
)
from ml.models.matrix_factorization import MatrixFactorizationExplicit

ALGO = "MF_Explicit"


def main() -> None:
    setup_logging()
    # Single-domain: load game data only
    train_df, val_df, test_df, user_to_idx, item_to_idx, idx_to_item, device = \
        load_and_split(domain="game")
    num_users, num_items = len(user_to_idx), len(item_to_idx)
    save_mappings_simple(user_to_idx, item_to_idx, idx_to_item)

    t0 = time.time()
    mf = MatrixFactorizationExplicit(num_users, num_items, embedding_dim=128, device=device)
    mf.fit(train_df, user_to_idx, item_to_idx,
           epochs=100, lr=0.01, reg_lambda=0.005, batch_size=4096)
    train_time = time.time() - t0

    metrics = evaluate_model(ALGO, lambda uid: mf.predict(uid), test_df, train_df, user_to_idx, item_to_idx)

    save_embedding_artifacts("mf_explicit", mf.get_user_embeddings(), mf.get_item_embeddings())
    save_result(ALGO, metrics, train_time)

    print(f"Recall@10={metrics.get('recall@10', 0):.4f}")
    print(f"NDCG@10={metrics.get('ndcg@10', 0):.4f}")
    print(f"HitRate@10={metrics.get('hit_rate@10', 0):.4f}")


if __name__ == "__main__":
    main()
