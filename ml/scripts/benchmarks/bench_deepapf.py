"""DeepAPF — cross-domain model."""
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
    load_cross_domain_split, verify_no_leakage, evaluate_cross_domain,
    save_embedding_artifacts, save_result, save_mappings, setup_logging,
    monitor_training_progress, validate_cross_domain_cli_args,
)
from ml.models.deepapf import DeepAPF

ALGO = "DeepAPF"


def main() -> None:
    parser = argparse.ArgumentParser(description="DeepAPF benchmark")
    parser.add_argument(
        "--domain-pair", choices=BENCHMARK_DOMAIN_PAIR_CHOICES, default="movie_game"
    )
    parser.add_argument("--target", default=None, choices=["game", "movie", "book"])
    # Defaults tuned on transfer-loose: 150ep + lr=2.5e-4 beats 100ep/200ep on overall R@10.
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--lr", type=float, default=0.00025)
    parser.add_argument("--reg", type=float, default=0.0)
    parser.add_argument("--batch-size", type=int, default=4096)
    args = parser.parse_args()
    validate_cross_domain_cli_args(args.domain_pair, args.target)
    description = (
        "data: genre filter + domain k-core (movie u≥10/i≥20, game u≥2/i≥10) + overlap-user items; rating≥4; "
        f"emb=64, epochs={args.epochs}, lr={args.lr}, reg={args.reg}, batch={args.batch_size}, loss=BCE"
    )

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
    logger.info(f"Starting {ALGO} training for {args.epochs} epochs...")

    # Start progress monitoring in background
    import threading
    def progress_monitor():
        while True:
            monitor_training_progress(t0, ALGO, total_epochs=args.epochs)
            time.sleep(30)

    monitor_thread = threading.Thread(target=progress_monitor, daemon=True)
    monitor_thread.start()

    deepapf = DeepAPF(data.num_users, data.num_items, embedding_dim=64, device=data.device)
    deepapf.fit(
        data.cross_train,
        data.user_to_idx,
        data.item_to_idx,
        epochs=args.epochs,
        lr=args.lr,
        reg_lambda=args.reg,
        batch_size=args.batch_size,
        source_domain=data.cdr_source_domain,
        target_domain=data.cdr_target_domain,
    )
    train_time = time.time() - t0

    metrics = evaluate_cross_domain(ALGO, lambda uid: deepapf.predict(uid), data)

    save_embedding_artifacts("deepapf", deepapf.get_user_embeddings(), deepapf.get_item_embeddings())

    save_result(ALGO, metrics, train_time, description=description)

    print(f"Recall@10={metrics.get('recall@10', 0):.4f}")
    print(f"NDCG@10={metrics.get('ndcg@10', 0):.4f}")


if __name__ == "__main__":
    main()
