"""SBERT-CDR — content-based cross-domain recommender.

Variant of SBERT that uses SOURCE-domain (movie) interaction history to build
user profiles, enabling recommendations for users with no target (game) history.

Key difference from single-domain SBERT (bench_sbert.py):
  - User profile = normalised mean of MOVIE item embeddings (source domain)
  - For overlap users: blends source + target item embeddings
  - Works for cold-start users who only have movie history
  - No training required — purely content-based transfer

Since all items (movies + games) are encoded in the SAME SBERT semantic space,
"action movie" and "action game" naturally have similar embeddings, enabling
zero-shot cross-domain recommendation.
"""
from __future__ import annotations

import argparse
import logging
import sys
import time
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
    load_cross_domain_split,
    verify_no_leakage,
    evaluate_cross_domain,
    save_result,
    save_mappings,
    setup_logging,
    DEMO_DIR,
    DATA_DIR,
    load_item_records_for_sbert,
    validate_cross_domain_cli_args,
)
from ml.models.sbert_model import SBERTModel

ALGO = "SBERT-CDR"
DEFAULT_MODEL_NAME = "all-MiniLM-L6-v2"


def compute_cross_domain_user_embeddings(
    model: SBERTModel,
    cross_train,        # all ratings (source + target domains)
    target_train,       # target-domain training ratings only
    user_to_idx: dict,
    item_to_idx: dict,
    source_domain: str = "movie",
    target_domain: str = "game",
    positive_threshold: float = 3.5,
    source_weight: float = 0.5,
) -> None:
    """Build user profiles using cross-domain history.

    Strategy:
      - target-only users (game history): mean of game item embeddings (same as SBERT)
      - source-only users (movie history, no game train): mean of movie item embeddings
      - overlap users (both): weighted blend of source + target item embeddings

    All profiles are L2-normalised for cosine similarity scoring.
    """
    if model.item_embeddings is None:
        raise RuntimeError("Call encode_items() before compute_cross_domain_user_embeddings()")

    num_users = len(user_to_idx)
    dim = model.item_embeddings.shape[1]

    # Separate accumulators for source and target signals
    src_accum = np.zeros((num_users, dim), dtype=np.float64)
    tgt_accum = np.zeros((num_users, dim), dtype=np.float64)
    src_counts = np.zeros(num_users, dtype=np.int32)
    tgt_counts = np.zeros(num_users, dtype=np.int32)

    pos_all = cross_train[cross_train["rating"] >= positive_threshold]
    logger.info("Building CDR user profiles from %d positive cross-domain ratings…", len(pos_all))

    for _, row in pos_all.iterrows():
        u_idx = user_to_idx.get(str(row["user_id"]))
        i_idx = item_to_idx.get(str(row["item_id"]))
        if u_idx is None or i_idx is None:
            continue
        domain = str(row.get("domain", ""))
        if domain == source_domain:
            src_accum[u_idx] += model.item_embeddings[i_idx]
            src_counts[u_idx] += 1
        elif domain == target_domain:
            tgt_accum[u_idx] += model.item_embeddings[i_idx]
            tgt_counts[u_idx] += 1

    # Blend: overlap users get weighted mix; single-domain users get their domain only
    user_emb = np.zeros((num_users, dim), dtype=np.float64)
    has_src = src_counts > 0
    has_tgt = tgt_counts > 0

    # Source-only (cold-start): use source profile → this is the CDR transfer
    mask_src_only = has_src & ~has_tgt
    user_emb[mask_src_only] = src_accum[mask_src_only] / src_counts[mask_src_only, np.newaxis]

    # Target-only: use target profile (same as baseline SBERT)
    mask_tgt_only = has_tgt & ~has_src
    user_emb[mask_tgt_only] = tgt_accum[mask_tgt_only] / tgt_counts[mask_tgt_only, np.newaxis]

    # Overlap: weighted blend of source + target signals
    mask_both = has_src & has_tgt
    src_mean = np.where(src_counts[:, np.newaxis] > 0, src_accum / np.maximum(src_counts[:, np.newaxis], 1), 0)
    tgt_mean = np.where(tgt_counts[:, np.newaxis] > 0, tgt_accum / np.maximum(tgt_counts[:, np.newaxis], 1), 0)
    user_emb[mask_both] = (
        source_weight * src_mean[mask_both] +
        (1 - source_weight) * tgt_mean[mask_both]
    )

    # L2-normalise
    norms = np.linalg.norm(user_emb, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    model.user_embeddings = (user_emb / norms).astype(np.float32)
    model.num_users = num_users

    n_src_only = mask_src_only.sum()
    n_tgt_only = mask_tgt_only.sum()
    n_both = mask_both.sum()
    n_none = (~has_src & ~has_tgt).sum()
    logger.info(
        "User profile breakdown: source-only=%d, target-only=%d, overlap=%d, no-history=%d",
        n_src_only, n_tgt_only, n_both, n_none,
    )


def _sg(metrics: dict, name: str, key: str = "recall@10") -> float:
    sub = (metrics.get("subgroups") or {}).get(name) or {}
    v = sub.get(key)
    return float(v) if v is not None else float("nan")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=f"{ALGO} benchmark",
        epilog=(
            "Tuning: overlap users blend movie/game profile with --source-weight. "
            "Cold-start (source-only) users ignore this knob. "
            "Use --sweep-source-weight to encode once and try several weights."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--domain-pair", choices=BENCHMARK_DOMAIN_PAIR_CHOICES, default="movie_game"
    )
    parser.add_argument("--target", default=None, choices=["game", "movie", "book"])
    parser.add_argument(
        "--source-weight", type=float, default=0.5,
        help="Weight for source (movie) mean in overlap-user blend; target weight is 1−w (default=0.5)",
    )
    parser.add_argument(
        "--sweep-source-weight",
        type=float,
        nargs="+",
        metavar="W",
        help="If set: encode items once, then evaluate each weight and save the best overall Recall@10",
    )
    parser.add_argument(
        "--positive-threshold",
        type=float,
        default=3.5,
        help="Minimum rating to count as positive when building profiles (default=3.5)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=64,
        help="SBERT encode batch size (default=64)",
    )
    parser.add_argument(
        "--model-name",
        default=DEFAULT_MODEL_NAME,
        help=f"sentence-transformers model id (default={DEFAULT_MODEL_NAME})",
    )
    parser.add_argument(
        "--no-save",
        action="store_true",
        help="Do not append to results JSON (useful when sweeping manually)",
    )
    args = parser.parse_args()
    validate_cross_domain_cli_args(args.domain_pair, args.target)

    if args.sweep_source_weight:
        for w in args.sweep_source_weight:
            if not 0.0 <= w <= 1.0:
                raise SystemExit(f"source weight must be in [0,1], got {w}")
    elif not 0.0 <= args.source_weight <= 1.0:
        raise SystemExit(f"--source-weight must be in [0,1], got {args.source_weight}")

    setup_logging()
    data = load_cross_domain_split(
        target_domain=args.target,
        max_eval_users=None,
        overlap_min_interactions=0,
        domain_pair=args.domain_pair,
    )
    verify_no_leakage(data)
    save_mappings(data)

    logger.info("Loading item metadata for SBERT-CDR …")
    items = load_item_records_for_sbert(DATA_DIR)
    from collections import Counter
    dom_counts = Counter(str(it.get("domain") or "") for it in items)
    logger.info("Loaded %d items by domain: %s", len(items), dict(dom_counts))

    t0 = time.time()
    logger.info("Starting %s encoding with model '%s' …", ALGO, args.model_name)

    model = SBERTModel(model_name=args.model_name)
    model.encode_items(items, data.item_to_idx, batch_size=args.batch_size)
    encode_time = time.time() - t0
    logger.info("Item encoding done in %.1fs", encode_time)

    weights: list[float]
    if args.sweep_source_weight:
        weights = args.sweep_source_weight
    else:
        weights = [args.source_weight]

    results: list[tuple[float, dict]] = []
    for w in weights:
        logger.info(
            "Building cross-domain user profiles (source_weight=%.3f, pos_threshold=%.2f) …",
            w,
            args.positive_threshold,
        )
        compute_cross_domain_user_embeddings(
            model,
            data.cross_train,
            data.target_train,
            data.user_to_idx,
            data.item_to_idx,
            source_domain=data.cdr_source_domain,
            target_domain=data.cdr_target_domain,
            positive_threshold=args.positive_threshold,
            source_weight=w,
        )
        metrics = evaluate_cross_domain(ALGO, lambda uid: model.predict(uid), data)
        results.append((w, metrics))

    total_time = time.time() - t0
    logger.info("Encoding + all profile/eval passes: %.1fs total", total_time)

    if len(results) > 1:
        print(f"\n=== {ALGO} source_weight sweep (overall + key subgroups) ===")
        print(
            f"{'w_src':>6}  {'R@10':>7}  {'N@10':>7}  "
            f"{'1shot_R10':>10}  {'hiLo_R10':>10}"
        )
        for w, m in results:
            print(
                f"{w:6.2f}  {m.get('recall@10', 0):7.4f}  {m.get('ndcg@10', 0):7.4f}  "
                f"{_sg(m, 'one_shot_target_user'):10.4f}  {_sg(m, 'high_source_low_target'):10.4f}"
            )
        best_w, best_metrics = max(results, key=lambda t: t[1].get("recall@10", 0.0))
        print(
            f"\nBest overall Recall@10: source_weight={best_w:.3f}  "
            f"R@10={best_metrics.get('recall@10', 0):.4f}"
        )
        chosen_w, metrics = best_w, best_metrics
        if not args.no_save:
            save_result(
                f"{ALGO}_{data.target_domain}",
                metrics,
                total_time,
                description=(
                    f"SBERT cross-domain; sweep picked source_weight={chosen_w}; "
                    f"pos_threshold={args.positive_threshold}; model={args.model_name}; "
                    f"sweep_grid={weights!r}"
                ),
            )
    else:
        chosen_w, metrics = results[0]
        if not args.no_save:
            save_result(
                f"{ALGO}_{data.target_domain}",
                metrics,
                total_time,
                description=(
                    f"SBERT cross-domain: cold-start from source; overlap blend "
                    f"source_weight={chosen_w}; pos_threshold={args.positive_threshold}; "
                    f"model={args.model_name}"
                ),
            )

    print(f"\n=== {ALGO} Results (source_weight={chosen_w:.3f}) ===")
    print(f"Recall@10   = {metrics.get('recall@10', 0):.4f}")
    print(f"NDCG@10     = {metrics.get('ndcg@10', 0):.4f}")
    for sg, sgm in metrics.get("subgroups", {}).items():
        if sgm:
            print(f"  {sg:40s} Recall@10={sgm.get('recall@10', 0):.4f}")


if __name__ == "__main__":
    main()
