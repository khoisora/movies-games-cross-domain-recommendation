"""MF Explicit (Surprise SVD) — single-domain benchmark."""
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
    load_cross_domain_split, verify_no_leakage, evaluate_cross_domain,
    save_embedding_artifacts, save_result, save_mappings, setup_logging,
)
from ml.models.matrix_factorization import MatrixFactorizationExplicit

ALGO = "MF_Explicit"


def main() -> None:
    parser = argparse.ArgumentParser(description=f"{ALGO} benchmark")
    parser.add_argument("--domain", choices=["game", "movie"], default="game",
                        help="Target domain to benchmark (default: game)")
    args = parser.parse_args()

    setup_logging()
    data = load_cross_domain_split(target_domain=args.domain, max_eval_users=None, overlap_min_interactions=0)
    verify_no_leakage(data)
    save_mappings(data)

    train_df = data.target_train
    num_users, num_items = data.num_users, data.num_items
    device = "cpu"

    t0 = time.time()
    logger.info("Starting %s [domain=%s] training for 100 epochs...", ALGO, args.domain)

    mf = MatrixFactorizationExplicit(num_users, num_items, embedding_dim=128, device=device)
    mf.fit(train_df, data.user_to_idx, data.item_to_idx,
           epochs=100, lr=0.01, reg_lambda=0.005, batch_size=4096)
    train_time = time.time() - t0

    metrics = evaluate_cross_domain(ALGO, lambda uid: mf.predict(uid), data)

    algo_key = f"mf_explicit_{args.domain}"
    save_embedding_artifacts(algo_key, mf.get_user_embeddings(), mf.get_item_embeddings())
    save_result(f"{ALGO}_{args.domain}", metrics, train_time)

    print(f"Recall@10={metrics.get('recall@10', 0):.4f}")
    print(f"NDCG@10={metrics.get('ndcg@10', 0):.4f}")
    print(f"HitRate@10={metrics.get('hit_rate@10', 0):.4f}")


if __name__ == "__main__":
    main()
