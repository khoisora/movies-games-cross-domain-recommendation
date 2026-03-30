"""LightGCN (RecBole) — single-domain benchmark."""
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
from ml.models.lightgcn import LightGCN

ALGO = "LightGCN"


def main() -> None:
    setup_logging()
    # Single-domain: load game data only
    train_df, val_df, test_df, user_to_idx, item_to_idx, idx_to_item, device = \
        load_and_split(domain="game")
    num_users, num_items = len(user_to_idx), len(item_to_idx)
    save_mappings_simple(user_to_idx, item_to_idx, idx_to_item)

    t0 = time.time()
    lgcn = LightGCN(num_users, num_items, embedding_dim=64, device=device)
    lgcn.fit(train_df, user_to_idx, item_to_idx,
             epochs=500, lr=0.001, reg_lambda=1e-4, batch_size=2048)
    train_time = time.time() - t0

    metrics = evaluate_model(ALGO, lambda uid: lgcn.predict(uid), test_df, train_df, user_to_idx, item_to_idx)

    save_embedding_artifacts("lightgcn", lgcn.get_user_embeddings(), lgcn.get_item_embeddings())
    save_result(ALGO, metrics, train_time)

    print(f"Recall@10={metrics.get('recall@10', 0):.4f}")
    print(f"NDCG@10={metrics.get('ndcg@10', 0):.4f}")
    print(f"HitRate@10={metrics.get('hit_rate@10', 0):.4f}")


if __name__ == "__main__":
    main()
