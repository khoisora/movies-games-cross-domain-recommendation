"""DeepFM (PyTorch) — single-domain benchmark."""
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
from ml.models.deepfm import DeepFM
import numpy as np

ALGO = "DeepFM"


def main() -> None:
    setup_logging()
    # Use cross-domain split for fair comparison (evaluated on game items only)
    data = load_cross_domain_split()
    verify_no_leakage(data)
    save_mappings(data)
    
    # For single-domain model, only use game training data
    train_df = data.game_train
    user_to_idx = data.user_to_idx
    item_to_idx = data.item_to_idx
    num_users, num_items = len(user_to_idx), len(item_to_idx)
    device = "cpu"  # Use CPU for consistency

    t0 = time.time()
    logger.info(f"Starting {ALGO} training for 20 epochs...")
    
    # Start progress monitoring in background
    import threading
    def progress_monitor():
        while True:
            monitor_training_progress(t0, ALGO, total_epochs=20)
            time.sleep(10)  # Log every 10 seconds for faster model
            
    monitor_thread = threading.Thread(target=progress_monitor, daemon=True)
    monitor_thread.start()
    
    dfm = DeepFM(num_users, num_items, embedding_dim=64, device=device)
    dfm.fit(train_df, user_to_idx, item_to_idx,
            epochs=20, lr=0.001, reg_lambda=0.0, batch_size=4096,
            neg_item_indices=np.array(sorted(data.game_item_indices), dtype=np.int64))
    train_time = time.time() - t0

    metrics = evaluate_cross_domain(ALGO, lambda uid: dfm.predict(uid), data)

    save_embedding_artifacts("deepfm", dfm.get_user_embeddings(), dfm.get_item_embeddings())
    save_result(ALGO, metrics, train_time)

    print(f"Recall@10={metrics.get('recall@10', 0):.4f}")
    print(f"NDCG@10={metrics.get('ndcg@10', 0):.4f}")
    print(f"HitRate@10={metrics.get('hit_rate@10', 0):.4f}")


if __name__ == "__main__":
    main()
