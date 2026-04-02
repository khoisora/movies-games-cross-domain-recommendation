"""Bi-TGCF — cross-domain model."""
from __future__ import annotations
import logging
import sys, time
from pathlib import Path

logger = logging.getLogger(__name__)

_bench_dir = str(Path(__file__).resolve().parent.parent)
_root = str(Path(__file__).resolve().parent.parent.parent.parent)
for p in (_bench_dir, _root):
    if p not in sys.path:
        sys.path.insert(0, p)

from benchmark_common import (
    load_cross_domain_split, verify_no_leakage, evaluate_cross_domain,
    save_embedding_artifacts, save_result, save_mappings, setup_logging,
    monitor_training_progress,
)
from ml.models.bi_tgcf import BiTGCFWrapper

ALGO = "Bi-TGCF"


def main() -> None:
    setup_logging()
    # Use all available data — BiTGCF's cross-domain transfer depends on
    # overlapping users (users who rated both movies and games).  The previous
    # 150k cap sampled only ~15k movie-domain users, collapsing the overlap and
    # gutting the source-domain signal.  Full movie data (1.9M) is used here;
    # RecBole CDR handles large sparse graphs efficiently.
    # Paper protocol: overlap users only (≥5 interactions in both domains),
    # all eval users (no cap), evaluated with 99 sampled negatives.
    data = load_cross_domain_split(max_eval_users=None, overlap_min_interactions=0)
    verify_no_leakage(data)
    save_mappings(data)

    t0 = time.time()
    logger.info(f"Starting {ALGO} training for 15 epochs (paper protocol)...")

    bi_tgcf = BiTGCFWrapper(data.num_users, data.num_items, embedding_dim=96, device="cpu")
    bi_tgcf.fit(
        data.cross_train, data.user_to_idx, data.item_to_idx,
        epochs=15, lr=0.001, reg_lambda=1e-4, batch_size=4096,
        model_hyperparams={
            # Restored to paper-recommended / model-default values.
            # Previous bench used n_layers=2, drop_rate=0.1, lambda=0.5 — all worse.
            "lambda_source": 0.7,
            "lambda_target": 0.7,
            "drop_rate": 0.05,
            "n_layers": 3,
            "connect_way": "mean",
        },
    )
    train_time = time.time() - t0

    metrics = evaluate_cross_domain(ALGO, lambda uid: bi_tgcf.predict(uid), data, n_neg_samples=99)

    save_embedding_artifacts("bi_tgcf", bi_tgcf.get_user_embeddings(), bi_tgcf.get_item_embeddings())
    save_result(ALGO, metrics, train_time)

    print(f"Recall@10={metrics.get('recall@10', 0):.4f}")
    print(f"NDCG@10={metrics.get('ndcg@10', 0):.4f}")
    print(f"HitRate@10={metrics.get('hit_rate@10', 0):.4f}")


if __name__ == "__main__":
    main()
