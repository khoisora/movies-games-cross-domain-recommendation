"""EMCDR — cross-domain model (Man et al., IJCAI 2017).

Embedding and Mapping CDR: trains source MF + target MF, then learns an
MLP mapping from source to target embedding space on overlap users.
Cold-start game users (source-only) are scored via mapping(source_emb).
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
from ml.models.emcdr import EMCDRWrapper

ALGO = "EMCDR"
DESCRIPTION = (
    "data: genre filter + domain k-core (movie u≥10/i≥20, game u≥2/i≥10) + overlap-user items; rating≥4; "
    "emb=64, SOURCE:20 + TARGET:20 + OVERLAP:10 epochs, lr=0.001, reg=1e-4, batch=4096, MF-MSE loss; "
    "cold-start via mapping(source_emb)"
)


def main() -> None:
    parser = argparse.ArgumentParser(description="EMCDR benchmark")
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
    logger.info("Starting %s training (SOURCE:20 + TARGET:20 + OVERLAP:10)...", ALGO)

    emcdr = EMCDRWrapper(data.num_users, data.num_items, embedding_dim=64, device="cpu")
    emcdr.fit(
        data.cross_train,
        data.user_to_idx,
        data.item_to_idx,
        epochs=20,
        lr=0.001,
        reg_lambda=1e-4,
        batch_size=4096,
        source_domain=data.cdr_source_domain,
        target_domain=data.cdr_target_domain,
    )
    train_time = time.time() - t0
    logger.info("%s training completed in %.1fs", ALGO, train_time)

    metrics = evaluate_cross_domain(ALGO, lambda uid: emcdr.predict(uid), data)

    save_embedding_artifacts("emcdr", emcdr.get_user_embeddings(), emcdr.get_item_embeddings())
    save_result(ALGO, metrics, train_time, description=DESCRIPTION)

    print(f"Recall@10={metrics.get('recall@10', 0):.4f}")
    print(f"NDCG@10={metrics.get('ndcg@10', 0):.4f}")


if __name__ == "__main__":
    main()
