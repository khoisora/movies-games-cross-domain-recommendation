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
    load_cross_domain_split, verify_no_leakage, evaluate_cross_domain,
    save_embedding_artifacts, save_result, save_mappings, setup_logging,
)
from ml.models.lightgcn import LightGCN

ALGO = "LightGCN"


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

    def val_ndcg(model: LightGCN) -> float:
        val_metrics = evaluate_cross_domain(
            "LightGCN-val", lambda uid: model.predict(uid), data
        )
        return val_metrics.get("ndcg@10", 0.0)

    t0 = time.time()
    logger.info("Starting %s [domain=%s] training for up to 80 epochs with early stopping...",
                ALGO, args.domain)

    lgcn = LightGCN(
        num_users, num_items,
        embedding_dim=96, num_layers=3, device=device, dropout=0.1,
    )
    lgcn.fit(
        train_df, data.user_to_idx, data.item_to_idx,
        epochs=80, lr=0.001, reg_lambda=0.001,
        batch_size=4096, early_stopping_patience=5,
        val_metric_fn=val_ndcg, val_every=3,
        neg_sampling="popularity",
        neg_popularity_alpha=0.75,
        neg_item_indices=np.array(sorted(data.target_item_indices), dtype=np.int64),
    )
    train_time = time.time() - t0

    metrics = evaluate_cross_domain(ALGO, lambda uid: lgcn.predict(uid), data, n_neg_samples=99)

    algo_key = f"lightgcn_{args.domain}"
    save_embedding_artifacts(algo_key, lgcn.get_user_embeddings(), lgcn.get_item_embeddings())
    save_result(f"{ALGO}_{args.domain}", metrics, train_time)

    print(f"Recall@10={metrics.get('recall@10', 0):.4f}")
    print(f"NDCG@10={metrics.get('ndcg@10', 0):.4f}")
    print(f"HitRate@10={metrics.get('hit_rate@10', 0):.4f}")


if __name__ == "__main__":
    main()
