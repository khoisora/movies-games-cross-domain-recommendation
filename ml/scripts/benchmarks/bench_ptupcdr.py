"""PTUPCDR — Personalized Transfer of User Preferences for CDR benchmark.

Runs the standard cross-domain evaluation (same split as EMCDR/SSCDR/CMF)
so results are directly comparable against all other models.
"""
from __future__ import annotations
import argparse
import logging
import sys
import time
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
    validate_cross_domain_cli_args,
)
from ml.models.ptupcdr import PTUPCDRWrapper

ALGO = "PTUPCDR"
DESCRIPTION = (
    "data: genre filter + domain k-core (movie u≥10/i≥20, game u≥2/i≥10) + overlap-user items; rating≥4; "
    "emb=64, SOURCE:20 + TARGET:20 epochs + HyperMapper (8 experts, 30 epochs), lr=0.001, reg=1e-4, "
    "batch=4096, MF-MSE; cold-start via personalized mapping(preference_emb); "
    "few-shot blend: source_weight=1/(1+k_games)"
)


def main() -> None:
    parser = argparse.ArgumentParser(description="PTUPCDR benchmark")
    parser.add_argument(
        "--domain-pair", choices=BENCHMARK_DOMAIN_PAIR_CHOICES, default="movie_game"
    )
    parser.add_argument("--target", default=None, choices=["game", "movie", "book"])
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--meta-epochs", type=int, default=30)
    parser.add_argument("--n-experts", type=int, default=8)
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
    logger.info(
        "Starting %s (SOURCE:%d + TARGET:%d + HyperMapper:%d epochs, %d experts)…",
        ALGO, args.epochs, args.epochs, args.meta_epochs, args.n_experts,
    )

    model = PTUPCDRWrapper(data.num_users, data.num_items, embedding_dim=64, device="cpu")
    model.fit(
        data.cross_train,
        data.user_to_idx,
        data.item_to_idx,
        epochs=args.epochs,
        lr=0.001,
        reg_lambda=1e-4,
        batch_size=4096,
        source_domain=data.cdr_source_domain,
        target_domain=data.cdr_target_domain,
        meta_epochs=args.meta_epochs,
        meta_lr=0.001,
        n_experts=args.n_experts,
    )
    train_time = time.time() - t0
    logger.info("%s training completed in %.1fs", ALGO, train_time)

    metrics = evaluate_cross_domain(ALGO, lambda uid: model.predict(uid), data)

    save_embedding_artifacts(ALGO.lower(), model.get_user_embeddings(), model.get_item_embeddings())
    save_result(ALGO, metrics, train_time, description=DESCRIPTION)

    print(f"Recall@10={metrics.get('recall@10', 0):.4f}")
    print(f"NDCG@10={metrics.get('ndcg@10', 0):.4f}")
    for sg, sgm in metrics.get("subgroups", {}).items():
        if sgm:
            print(f"  {sg:40s} Recall@10={sgm.get('recall@10', 0):.4f}")


if __name__ == "__main__":
    main()
