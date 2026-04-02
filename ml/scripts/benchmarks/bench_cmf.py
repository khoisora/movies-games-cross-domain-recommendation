"""CMF (Collective Matrix Factorization) — cross-domain model."""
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
from ml.models.cmf import CMF

ALGO = "CMF"


def main() -> None:
    setup_logging()
    data = load_cross_domain_split(max_eval_users=None, overlap_min_interactions=0)
    verify_no_leakage(data)
    save_mappings(data)

    t0 = time.time()
    logger.info(f"Starting {ALGO} training for 20 epochs...")
    
    # Start progress monitoring in background
    import threading
    def progress_monitor():
        while True:
            monitor_training_progress(t0, ALGO, total_epochs=20)
            time.sleep(15)  # Log every 15 seconds for faster model
            
    monitor_thread = threading.Thread(target=progress_monitor, daemon=True)
    monitor_thread.start()
    
    cmf = CMF(data.num_users, data.num_items, embedding_dim=64, device=data.device)
    # Cross-domain: train on game_train + movie_all
    # reg_lambda=0.0 for BCELoss-based CDR models (internal regularization)
    cmf.fit(data.cross_train, data.user_to_idx, data.item_to_idx,
            epochs=20, lr=0.02, reg_lambda=0.0, batch_size=8192)
    train_time = time.time() - t0

    metrics = evaluate_cross_domain(ALGO, lambda uid: cmf.predict(uid), data)

    save_embedding_artifacts("cmf", cmf.get_user_embeddings(), cmf.get_item_embeddings())
    save_result(ALGO, metrics, train_time)

    print(f"Recall@10={metrics.get('recall@10', 0):.4f}")
    print(f"NDCG@10={metrics.get('ndcg@10', 0):.4f}")
    print(f"HitRate@10={metrics.get('hit_rate@10', 0):.4f}")


if __name__ == "__main__":
    main()
