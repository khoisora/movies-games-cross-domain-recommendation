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
    # Full split — same as CMF / DeepAPF / LightGCN (cross-domain).  Using
    # max_interactions=200_000 here previously trained on ~10× less data than
    # other benchmarks, which made Bi-TGCF scores look worse than they should.
    data = load_cross_domain_split()
    verify_no_leakage(data)
    save_mappings(data)

    t0 = time.time()
    logger.info(f"Starting {ALGO} training for 80 epochs (full cross-domain data)...")
    
    # Start progress monitoring in background
    import threading
    def progress_monitor():
        while True:
            monitor_training_progress(t0, ALGO, total_epochs=80)
            time.sleep(30)  # Log every 30 seconds
            
    monitor_thread = threading.Thread(target=progress_monitor, daemon=True)
    monitor_thread.start()
    
    # Match tuned LightGCN embedding size; slightly stronger transfer + light L2.
    bi_tgcf = BiTGCFWrapper(data.num_users, data.num_items, embedding_dim=96, device="cpu")
    bi_tgcf.fit(
        data.cross_train, data.user_to_idx, data.item_to_idx,
        epochs=80, lr=0.001, reg_lambda=1e-5, batch_size=4096,
        model_hyperparams={
            "lambda_source": 0.75,
            "lambda_target": 0.75,
            "drop_rate": 0.1,
        },
    )
    train_time = time.time() - t0

    metrics = evaluate_cross_domain(ALGO, lambda uid: bi_tgcf.predict(uid), data)

    save_embedding_artifacts("bi_tgcf", bi_tgcf.get_user_embeddings(), bi_tgcf.get_item_embeddings())
    save_result(ALGO, metrics, train_time)

    print(f"Recall@10={metrics.get('recall@10', 0):.4f}")
    print(f"NDCG@10={metrics.get('ndcg@10', 0):.4f}")
    print(f"HitRate@10={metrics.get('hit_rate@10', 0):.4f}")


if __name__ == "__main__":
    main()
