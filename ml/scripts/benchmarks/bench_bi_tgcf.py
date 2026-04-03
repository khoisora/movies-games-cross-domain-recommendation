"""Bi-TGCF — cross-domain model."""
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
from ml.models.bi_tgcf import BiTGCFWrapper

ALGO = "Bi-TGCF"
# Best transfer-loose sweep (bitgcf_sweep_quick.json): xfer_strong_100 beat base λ 0.5/0.4.
_DEFAULT_LAMBDA_SOURCE = 0.8
_DEFAULT_LAMBDA_TARGET = 0.2
_DEFAULT_DROP = 0.10
_DEFAULT_N_LAYERS = 3


def main() -> None:
    parser = argparse.ArgumentParser(description="Bi-TGCF benchmark")
    parser.add_argument(
        "--domain-pair",
        choices=BENCHMARK_DOMAIN_PAIR_CHOICES,
        default="movie_game",
        help="movie_game → artifacts/; movie_book → artifacts_movie_book/",
    )
    parser.add_argument(
        "--target",
        default=None,
        choices=["game", "movie", "book"],
        help="Evaluation domain (defaults: movie_game→game, movie_book→movie)",
    )
    parser.add_argument("--epochs", type=int, default=150,
                        help="Training epochs (150 best overall on transfer-loose; 200 can help HSLT only).")
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--reg", type=float, default=1e-4)
    parser.add_argument("--batch-size", type=int, default=4096)
    parser.add_argument("--lambda-source", type=float, default=_DEFAULT_LAMBDA_SOURCE)
    parser.add_argument("--lambda-target", type=float, default=_DEFAULT_LAMBDA_TARGET)
    parser.add_argument("--drop-rate", type=float, default=_DEFAULT_DROP)
    parser.add_argument("--n-layers", type=int, default=_DEFAULT_N_LAYERS)
    parser.add_argument("--connect-way", default="mean", choices=["mean", "concat"])
    args = parser.parse_args()
    validate_cross_domain_cli_args(args.domain_pair, args.target)

    description = (
        "data: genre filter + domain k-core (movie u≥10/i≥20, game u≥2/i≥10) + overlap-user items; rating≥4; "
        f"emb=96, layers={args.n_layers}, epochs={args.epochs}, lr={args.lr}, reg={args.reg}, batch={args.batch_size}, "
        f"λ_src={args.lambda_source}, λ_tgt={args.lambda_target}, drop={args.drop_rate}, connect={args.connect_way}, "
        "optimizer weight_decay=0 (BiTGCF uses reg_weight only), BPR loss"
    )

    setup_logging()
    # Also write to a tailable log file so progress is visible when running as subprocess
    _log_file = Path("/tmp/bitgcf_progress.log")
    _fh = logging.FileHandler(_log_file, mode="w")
    _fh.setFormatter(logging.Formatter("%(asctime)s %(message)s"))
    logging.getLogger().addHandler(_fh)
    logger.info("BiTGCF log: %s", _log_file)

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

    bi_tgcf = BiTGCFWrapper(data.num_users, data.num_items, embedding_dim=96, device="cpu")
    bi_tgcf.fit(
        data.cross_train, data.user_to_idx, data.item_to_idx,
        epochs=args.epochs, lr=args.lr, reg_lambda=args.reg, batch_size=args.batch_size,
        source_domain=data.cdr_source_domain,
        target_domain=data.cdr_target_domain,
        model_hyperparams={
            "lambda_source": args.lambda_source,
            "lambda_target": args.lambda_target,
            "drop_rate": args.drop_rate,
            "n_layers": args.n_layers,
            "connect_way": args.connect_way,
        },
    )
    train_time = time.time() - t0

    metrics = evaluate_cross_domain(ALGO, lambda uid: bi_tgcf.predict(uid), data)

    save_embedding_artifacts("bi_tgcf", bi_tgcf.get_user_embeddings(), bi_tgcf.get_item_embeddings())

    save_result(ALGO, metrics, train_time, description=description)

    print(f"Recall@10={metrics.get('recall@10', 0):.4f}")
    print(f"NDCG@10={metrics.get('ndcg@10', 0):.4f}")


if __name__ == "__main__":
    main()
