"""NCF / NeuMF (RecBole) — single-domain benchmark."""
from __future__ import annotations
import argparse
import logging
import sys, time
from pathlib import Path
import numpy as np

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
    validate_cross_domain_cli_args,
)
from ml.models.ncf import NCF

ALGO = "NCF"
DESCRIPTION = (
    "data: genre filter + domain k-core (movie u≥10/i≥20, game u≥5/i≥10) + overlap-user items; "
    "emb=64, epochs=50, lr=0.001, reg=0.001, batch=4096"
)


def main() -> None:
    parser = argparse.ArgumentParser(description=f"{ALGO} benchmark")
    parser.add_argument(
        "--domain-pair", choices=BENCHMARK_DOMAIN_PAIR_CHOICES, default="movie_game"
    )
    parser.add_argument("--domain", default=None, choices=["game", "movie", "book"])
    parser.add_argument("--epochs", type=int, default=50,
                        help="Training epochs for NeuMF (default: 50)")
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

    t0 = time.time()
    logger.info("Starting %s [domain=%s] training for %d epochs...", ALGO, data.target_domain, args.epochs)

    ncf = NCF(num_users, num_items, embedding_dim=64, device=device)
    ncf.fit(train_df, data.user_to_idx, data.item_to_idx,
            epochs=args.epochs, lr=0.001, reg_lambda=0.001, batch_size=4096)
    train_time = time.time() - t0

    # IMPORTANT: NeuMF inference is expensive if we score the full unified catalog.
    # For our benchmark protocol we only rank target-domain items, so score only
    # those items and fill the full score vector with -inf elsewhere.
    target_item_indices = np.array(sorted(data.target_item_indices), dtype=np.int64)

    def _predict_target_only(uid: int):
        scores = np.full(data.num_items, -np.inf, dtype=np.float32)
        scores[target_item_indices] = ncf.predict(uid, item_indices=target_item_indices)
        return scores

    metrics = evaluate_cross_domain(ALGO, _predict_target_only, data)

    algo_key = f"ncf_{data.target_domain}"
    save_embedding_artifacts(algo_key, ncf.get_user_embeddings(), ncf.get_item_embeddings())

    save_result(f"{ALGO}_{data.target_domain}", metrics, train_time, description=DESCRIPTION)

    print(f"Recall@10={metrics.get('recall@10', 0):.4f}")
    print(f"NDCG@10={metrics.get('ndcg@10', 0):.4f}")


if __name__ == "__main__":
    main()
