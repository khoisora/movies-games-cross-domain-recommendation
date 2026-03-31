"""DeepAPF — cross-domain model."""
from __future__ import annotations
import sys, time
from pathlib import Path

_bench_dir = str(Path(__file__).resolve().parent.parent)
_root = str(Path(__file__).resolve().parent.parent.parent.parent)
for p in (_bench_dir, _root):
    if p not in sys.path:
        sys.path.insert(0, p)

from benchmark_common import (
    load_cross_domain_split, verify_no_leakage, evaluate_cross_domain,
    save_embedding_artifacts, save_result, setup_logging,
)
from ml.models.deepapf import DeepAPF

ALGO = "DeepAPF"


def main() -> None:
    setup_logging()
    data = load_cross_domain_split()
    verify_no_leakage(data)

    t0 = time.time()
    deepapf = DeepAPF(data.num_users, data.num_items, embedding_dim=64, device=data.device)
    # Cross-domain: train on game_train + movie_all
    # reg_lambda=0.0 for BCELoss-based CDR models (internal regularization)
    deepapf.fit(data.cross_train, data.user_to_idx, data.item_to_idx,
                epochs=15, lr=0.001, reg_lambda=0.0, batch_size=8192)
    train_time = time.time() - t0

    metrics = evaluate_cross_domain(ALGO, lambda uid: deepapf.predict(uid), data)

    save_embedding_artifacts("deepapf", deepapf.get_user_embeddings(), deepapf.get_item_embeddings())
    save_result(ALGO, metrics, train_time)

    print(f"Recall@10={metrics.get('recall@10', 0):.4f}")
    print(f"NDCG@10={metrics.get('ndcg@10', 0):.4f}")
    print(f"HitRate@10={metrics.get('hit_rate@10', 0):.4f}")


if __name__ == "__main__":
    main()
