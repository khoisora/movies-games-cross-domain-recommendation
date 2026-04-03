"""MF SGD (implicit) — single-domain benchmark."""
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
    validate_cross_domain_cli_args,
)
from ml.models.matrix_factorization import MatrixFactorization

ALGO = "MF_BPR"
DESCRIPTION = (
    "data: genre filter + domain k-core (movie u≥10/i≥20, game u≥5/i≥10) + overlap-user items; "
    "emb=64, epochs=20, lr=0.005, reg=0.01, batch=4096"
)


def main() -> None:
    parser = argparse.ArgumentParser(description=f"{ALGO} benchmark")
    parser.add_argument(
        "--domain-pair", choices=BENCHMARK_DOMAIN_PAIR_CHOICES, default="movie_game"
    )
    parser.add_argument("--domain", default=None, choices=["game", "movie", "book"],
                        help="Target domain (default: game / movie by pair)")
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
    logger.info("Starting %s [domain=%s] training for 20 epochs...", ALGO, data.target_domain)

    mf = MatrixFactorization(num_users, num_items, embedding_dim=64, device=device)
    mf.fit(train_df, data.user_to_idx, data.item_to_idx,
           epochs=60, lr=0.005, reg_lambda=0.01, batch_size=4096)
    train_time = time.time() - t0

    metrics = evaluate_cross_domain(ALGO, lambda uid: mf.predict(uid), data)

    algo_key = f"mf_bpr_{data.target_domain}"
    save_embedding_artifacts(algo_key, mf.get_user_embeddings(), mf.get_item_embeddings())

    save_result(f"{ALGO}_{data.target_domain}", metrics, train_time, description=DESCRIPTION)

    print(f"Recall@10={metrics.get('recall@10', 0):.4f}")
    print(f"NDCG@10={metrics.get('ndcg@10', 0):.4f}")


if __name__ == "__main__":
    main()
