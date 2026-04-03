"""CMF (Collective Matrix Factorization) — cross-domain model."""
from __future__ import annotations
import argparse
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
    BENCHMARK_DOMAIN_PAIR_CHOICES,
    load_cross_domain_split,
    verify_no_leakage, evaluate_cross_domain,
    save_embedding_artifacts, save_result, save_mappings, setup_logging,
    monitor_training_progress, validate_cross_domain_cli_args,
)
from ml.models.cmf import CMF

ALGO = "CMF"
DESCRIPTION = (
    "data: genre filter + domain k-core (movie u≥10/i≥20, game u≥2/i≥10) + overlap-user items; rating≥4; "
    "emb=96, epochs=40, lr=0.01, batch=8192, alpha=0.3 (30% src / 70% tgt loss), lambda=gamma=0.001"
)


def main() -> None:
    parser = argparse.ArgumentParser(description="CMF benchmark")
    parser.add_argument(
        "--domain-pair", choices=BENCHMARK_DOMAIN_PAIR_CHOICES, default="movie_game"
    )
    parser.add_argument("--target", default=None, choices=["game", "movie", "book"])
    args = parser.parse_args()
    validate_cross_domain_cli_args(args.domain_pair, args.target)

    setup_logging()
    data = load_cross_domain_split(
        max_eval_users=None,
        overlap_min_interactions=0,
        target_domain=args.target,
        domain_pair=args.domain_pair,
    )
    verify_no_leakage(data)
    save_mappings(data)

    t0 = time.time()
    logger.info(f"Starting {ALGO} training for 40 epochs...")

    # Start progress monitoring in background
    import threading
    def progress_monitor():
        while True:
            monitor_training_progress(t0, ALGO, total_epochs=40)
            time.sleep(15)

    monitor_thread = threading.Thread(target=progress_monitor, daemon=True)
    monitor_thread.start()

    cmf = CMF(data.num_users, data.num_items, embedding_dim=96, device=data.device)
    cmf.fit(
        data.cross_train,
        data.user_to_idx,
        data.item_to_idx,
        epochs=40,
        lr=0.01,
        reg_lambda=0.0,
        batch_size=8192,
        source_domain=data.cdr_source_domain,
        target_domain=data.cdr_target_domain,
    )
    train_time = time.time() - t0

    metrics = evaluate_cross_domain(ALGO, lambda uid: cmf.predict(uid), data)

    save_embedding_artifacts("cmf", cmf.get_user_embeddings(), cmf.get_item_embeddings())

    save_result(ALGO, metrics, train_time, description=DESCRIPTION)

    print(f"Recall@10={metrics.get('recall@10', 0):.4f}")
    print(f"NDCG@10={metrics.get('ndcg@10', 0):.4f}")


if __name__ == "__main__":
    main()
