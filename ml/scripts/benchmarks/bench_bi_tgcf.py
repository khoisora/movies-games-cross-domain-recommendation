"""Bi-TGCF — cross-domain model."""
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
    save_embedding_artifacts, save_result, save_mappings, setup_logging,
)
from ml.models.bi_tgcf import BiTGCFWrapper

ALGO = "Bi-TGCF"


def main() -> None:
    setup_logging()
    data = load_cross_domain_split()
    verify_no_leakage(data)
    save_mappings(data)

    t0 = time.time()
    bi_tgcf = BiTGCFWrapper(data.num_users, data.num_items, embedding_dim=64, device="cpu")
    # Cross-domain: train on game_train + movie_all
    # reg_lambda=0.0 for BCELoss-based CDR models (internal regularization via reg_weight)
    bi_tgcf.fit(data.cross_train, data.user_to_idx, data.item_to_idx,
                epochs=30, lr=0.002, reg_lambda=0.0, batch_size=8192)
    train_time = time.time() - t0

    metrics = evaluate_cross_domain(ALGO, lambda uid: bi_tgcf.predict(uid), data)

    save_embedding_artifacts("bi_tgcf", bi_tgcf.get_user_embeddings(), bi_tgcf.get_item_embeddings())
    save_result(ALGO, metrics, train_time)

    print(f"Recall@10={metrics.get('recall@10', 0):.4f}")
    print(f"NDCG@10={metrics.get('ndcg@10', 0):.4f}")
    print(f"HitRate@10={metrics.get('hit_rate@10', 0):.4f}")


if __name__ == "__main__":
    main()
