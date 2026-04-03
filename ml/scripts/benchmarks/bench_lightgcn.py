"""LightGCN — single-domain benchmark with validation-based early stopping."""
from __future__ import annotations
import argparse
import logging
import sys, time
from pathlib import Path

logger = logging.getLogger(__name__)
import numpy as np

_bench_dir = str(Path(__file__).resolve().parent.parent)
_root = str(Path(__file__).resolve().parent.parent.parent.parent)
for p in (_bench_dir, _root):
    if p not in sys.path:
        sys.path.insert(0, p)

from benchmark_common import (
    BENCHMARK_DOMAIN_PAIR_CHOICES,
    load_cross_domain_split, verify_no_leakage, evaluate_cross_domain,
    evaluate_validation,
    save_embedding_artifacts, save_result, save_mappings, setup_logging,
    validate_cross_domain_cli_args,
)
from ml.models.lightgcn import LightGCN

ALGO = "LightGCN"
DESCRIPTION = (
    "data: genre filter + domain k-core (movie u≥10/i≥20, game u≥5/i≥10) + overlap-user items; "
    "emb=96, layers=3, epochs=80 (early-stop patience=5), lr=0.001, reg=0.001, "
    "dropout=0.1, neg=popularity α=0.75, batch=4096"
)


def main() -> None:
    parser = argparse.ArgumentParser(description=f"{ALGO} benchmark")
    parser.add_argument(
        "--domain-pair", choices=BENCHMARK_DOMAIN_PAIR_CHOICES, default="movie_game"
    )
    parser.add_argument("--domain", default=None, choices=["game", "movie", "book"],
                        help="Target domain (default: game for movie_game, movie for movie_book)")
    args = parser.parse_args()
    validate_cross_domain_cli_args(args.domain_pair, args.domain)

    setup_logging()
    data = load_cross_domain_split(
        target_domain=args.domain,
        max_eval_users=None,
        overlap_min_interactions=0,
        domain_pair=args.domain_pair,
    )
    verify_no_leakage(data)
    save_mappings(data)

    train_df = data.target_train
    num_users, num_items = data.num_users, data.num_items
    device = "cpu"

    def val_ndcg(model: LightGCN) -> float:
        val_metrics = evaluate_validation(
            "LightGCN-val", lambda uid: model.predict(uid), data
        )
        return val_metrics.get("ndcg@10", 0.0)

    t0 = time.time()
    logger.info("Starting %s [domain=%s] training for up to 80 epochs with early stopping...",
                ALGO, data.target_domain)

    lgcn = LightGCN(
        num_users, num_items,
        embedding_dim=96, num_layers=3, device=device, dropout=0.1,
    )
    lgcn.fit(
        train_df, data.user_to_idx, data.item_to_idx,
        epochs=40, lr=0.001, reg_lambda=0.001,
        batch_size=4096, early_stopping_patience=5,
        val_metric_fn=val_ndcg, val_every=3,
        neg_sampling="popularity",
        neg_popularity_alpha=0.75,
        neg_item_indices=np.array(sorted(data.target_item_indices), dtype=np.int64),
    )
    train_time = time.time() - t0

    metrics = evaluate_cross_domain(ALGO, lambda uid: lgcn.predict(uid), data)

    algo_key = f"lightgcn_{data.target_domain}"
    save_embedding_artifacts(algo_key, lgcn.get_user_embeddings(), lgcn.get_item_embeddings())

    save_result(f"{ALGO}_{data.target_domain}", metrics, train_time, description=DESCRIPTION)

    print(f"Recall@10={metrics.get('recall@10', 0):.4f}")
    print(f"NDCG@10={metrics.get('ndcg@10', 0):.4f}")


if __name__ == "__main__":
    main()
