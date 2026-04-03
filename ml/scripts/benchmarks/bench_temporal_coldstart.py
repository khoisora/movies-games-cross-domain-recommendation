"""Temporal cold-start benchmark.

Proves CDR advantage in the scenario where it matters most:
  users with rich movie history who are NEW to gaming (zero game interactions
  before a cutoff date T).

Split:
  Train: ALL movie interactions  +  game interactions before T
  Test:  first game interaction after T for users with 0 game before T
         and >= min_movie_interactions movies

Models compared:
  LightGCN  — single-domain; no game signal for cold users → popularity bias
  SBERT-CDR — content-based CDR; zero-shot genre transfer from movies
  EMCDR     — collaborative CDR; learned mapping from movie to game space
  BiTGCF    — graph CDR; bi-directional transfer through overlap users

Usage:
  python bench_temporal_coldstart.py
  python bench_temporal_coldstart.py --cutoff 2022-01-01 --min-movies 10
  python bench_temporal_coldstart.py --models lightgcn sbert_cdr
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
for _p in (_bench_dir, _root):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from benchmark_common import (
    load_temporal_cold_start_split,
    evaluate_cross_domain,
    save_result,
    setup_logging,
    DATA_DIR,
    load_item_records_for_sbert,
)

AVAILABLE_MODELS = ["lightgcn", "sbert_cdr", "emcdr", "bi_tgcf", "deepapf"]


# ── LightGCN (game-only, no movie signal) ────────────────────────────────────

def run_lightgcn(data, epochs: int = 50) -> dict:
    from ml.models.lightgcn import LightGCN as LightGCNWrapper
    t0 = time.time()
    logger.info("Training LightGCN on game-before-T interactions only …")
    model = LightGCNWrapper(
        num_users=data.num_users,
        num_items=data.num_items,
        embedding_dim=64,
        num_layers=3,
        device="cpu",
    )
    model.fit(
        data.game_train,        # only game-before-T; cold-start users have nothing here
        data.user_to_idx,
        data.item_to_idx,
        epochs=epochs,
        lr=0.001,
        reg_lambda=1e-4,
        batch_size=4096,
    )
    train_time = time.time() - t0
    logger.info("LightGCN trained in %.1fs", train_time)
    metrics = evaluate_cross_domain("LightGCN-temporal", lambda uid: model.predict(uid), data)
    save_result("LightGCN-temporal-cold", metrics, train_time,
                description=f"LightGCN single-domain; cutoff={data.domain_pair}; "
                            "game-only train; cold users → popularity bias")
    return metrics


# ── SBERT-CDR (content-based, no game training needed) ───────────────────────

def run_sbert_cdr(data, model_name: str = "all-MiniLM-L6-v2", batch_size: int = 64) -> dict:
    from ml.models.sbert_model import SBERTModel
    from bench_sbert_cdr import compute_cross_domain_user_embeddings
    t0 = time.time()
    logger.info("Running SBERT-CDR (content-based cross-domain) …")
    items = load_item_records_for_sbert(DATA_DIR)
    model = SBERTModel(model_name=model_name)
    model.encode_items(items, data.item_to_idx, batch_size=batch_size)
    compute_cross_domain_user_embeddings(
        model,
        data.cross_train,
        data.game_train,
        data.user_to_idx,
        data.item_to_idx,
        source_domain="movie",
        target_domain="game",
        positive_threshold=3.5,
        source_weight=0.5,
    )
    train_time = time.time() - t0
    logger.info("SBERT-CDR done in %.1fs", train_time)
    metrics = evaluate_cross_domain("SBERT-CDR-temporal", lambda uid: model.predict(uid), data)
    save_result("SBERT-CDR-temporal-cold", metrics, train_time,
                description=f"SBERT-CDR content-based; model={model_name}; "
                            "cold users → movie profile embedding")
    return metrics


# ── EMCDR ────────────────────────────────────────────────────────────────────

def run_emcdr(data, epochs: int = 20) -> dict:
    from ml.models.emcdr import EMCDRWrapper
    t0 = time.time()
    logger.info("Training EMCDR on cross_train (movie + game-before-T) …")
    model = EMCDRWrapper(data.num_users, data.num_items, embedding_dim=64, device="cpu")
    model.fit(
        data.cross_train,
        data.user_to_idx,
        data.item_to_idx,
        epochs=epochs,
        lr=0.001,
        reg_lambda=1e-4,
        batch_size=4096,
        source_domain="movie",
        target_domain="game",
    )
    train_time = time.time() - t0
    logger.info("EMCDR trained in %.1fs", train_time)
    metrics = evaluate_cross_domain("EMCDR-temporal", lambda uid: model.predict(uid), data)
    save_result("EMCDR-temporal-cold", metrics, train_time,
                description="EMCDR; cold users → mapping(source_emb)")
    return metrics


# ── BiTGCF ───────────────────────────────────────────────────────────────────

def run_bi_tgcf(data, epochs: int = 50) -> dict:
    from ml.models.bi_tgcf import BiTGCFWrapper
    t0 = time.time()
    logger.info("Training BiTGCF on cross_train (movie + game-before-T) …")
    model = BiTGCFWrapper(data.num_users, data.num_items, embedding_dim=64, device="cpu")
    model.fit(
        data.cross_train,
        data.user_to_idx,
        data.item_to_idx,
        epochs=epochs,
        lr=0.001,
        reg_lambda=1e-3,
        batch_size=4096,
        source_domain="movie",
        target_domain="game",
    )
    train_time = time.time() - t0
    logger.info("BiTGCF trained in %.1fs", train_time)
    metrics = evaluate_cross_domain("BiTGCF-temporal", lambda uid: model.predict(uid), data)
    save_result("BiTGCF-temporal-cold", metrics, train_time,
                description="BiTGCF graph CDR; cold users via source propagation")
    return metrics


# ── DeepAPF ──────────────────────────────────────────────────────────────────

def run_deepapf(data, epochs: int = 20) -> dict:
    from ml.models.deepapf import DeepAPF as DeepAPFWrapper
    t0 = time.time()
    logger.info("Training DeepAPF on cross_train (movie + game-before-T) …")
    model = DeepAPFWrapper(data.num_users, data.num_items, embedding_dim=64, device="cpu")
    model.fit(
        data.cross_train,
        data.user_to_idx,
        data.item_to_idx,
        epochs=epochs,
        lr=0.001,
        reg_lambda=1e-4,
        batch_size=4096,
        source_domain="movie",
        target_domain="game",
    )
    train_time = time.time() - t0
    logger.info("DeepAPF trained in %.1fs", train_time)
    metrics = evaluate_cross_domain("DeepAPF-temporal", lambda uid: model.predict(uid), data)
    save_result("DeepAPF-temporal-cold", metrics, train_time,
                description="DeepAPF graph CDR; cold users via attention gate")
    return metrics


# ── Popularity baseline ───────────────────────────────────────────────────────

def run_popularity(data) -> dict:
    """Rank game items by train popularity; upper bound for LightGCN cold-start."""
    from collections import Counter
    t0 = time.time()
    logger.info("Building popularity baseline …")
    pop_counts = Counter()
    for _, row in data.game_train.iterrows():
        iid = data.item_to_idx.get(str(row["item_id"]))
        if iid is not None and iid in data.game_item_indices:
            pop_counts[iid] += 1

    game_items = sorted(data.game_item_indices)
    pop_scores = np.array([pop_counts.get(i, 0) for i in range(data.num_items)], dtype=np.float64)

    def predict(uid):
        scores = pop_scores.copy()
        scores[list(set(range(data.num_items)) - data.game_item_indices)] = -np.inf
        return scores

    train_time = time.time() - t0
    metrics = evaluate_cross_domain("Popularity-temporal", predict, data)
    save_result("Popularity-temporal-cold", metrics, train_time,
                description="Popularity baseline; rank by train interaction count")
    return metrics


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Temporal cold-start benchmark: CDR vs LightGCN for new gamers",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--cutoff", default="2020-01-01",
        help="Game interaction cutoff date ISO YYYY-MM-DD (default: 2020-01-01)",
    )
    parser.add_argument(
        "--domain-pair", default="movie_game_transfer_loose",
        choices=["movie_game", "movie_game_transfer_loose", "movie_game_transfer_strict"],
        help="Dataset to use (default: movie_game_transfer_loose — 100%% overlap users)",
    )
    parser.add_argument(
        "--min-movies", type=int, default=5,
        help="Minimum movie interactions for a user to be a test user (default: 5)",
    )
    parser.add_argument(
        "--models", nargs="+", choices=AVAILABLE_MODELS, default=AVAILABLE_MODELS,
        help=f"Models to run (default: all). Choices: {AVAILABLE_MODELS}",
    )
    parser.add_argument(
        "--lgcn-epochs", type=int, default=50,
        help="LightGCN training epochs (default: 50)",
    )
    parser.add_argument(
        "--cdr-epochs", type=int, default=20,
        help="EMCDR / BiTGCF training epochs (default: 20)",
    )
    parser.add_argument(
        "--sbert-model", default="all-MiniLM-L6-v2",
        help="sentence-transformers model id for SBERT-CDR",
    )
    args = parser.parse_args()

    setup_logging()
    logger.info("=== Temporal cold-start benchmark (cutoff=%s) ===", args.cutoff)

    data = load_temporal_cold_start_split(
        cutoff_date=args.cutoff,
        min_movie_interactions=args.min_movies,
        domain_pair=args.domain_pair,
    )

    n_test = len(data.eval_user_indices)
    logger.info(
        "Test population: %d cold-start users (0 game before %s, ≥%d movies)",
        n_test, args.cutoff, args.min_movies,
    )
    if n_test < 50:
        logger.warning(
            "Only %d test users — results will be noisy. Consider an earlier --cutoff.", n_test
        )

    all_results: dict[str, dict] = {}

    if "lightgcn" in args.models:
        all_results["LightGCN"] = run_lightgcn(data, epochs=args.lgcn_epochs)

    if "sbert_cdr" in args.models:
        all_results["SBERT-CDR"] = run_sbert_cdr(data, model_name=args.sbert_model)

    if "emcdr" in args.models:
        all_results["EMCDR"] = run_emcdr(data, epochs=args.cdr_epochs)

    if "bi_tgcf" in args.models:
        all_results["BiTGCF"] = run_bi_tgcf(data, epochs=args.lgcn_epochs)

    if "deepapf" in args.models:
        all_results["DeepAPF"] = run_deepapf(data, epochs=args.cdr_epochs)

    # Always add popularity baseline for reference
    all_results["Popularity"] = run_popularity(data)

    # ── Summary ───────────────────────────────────────────────────────────
    print(f"\n{'='*70}")
    print(f"Temporal Cold-Start Benchmark  (cutoff={args.cutoff}, n_users={n_test})")
    print(f"{'='*70}")
    print(f"{'Model':<16} {'R@5':>7} {'R@10':>7} {'R@20':>7} {'NDCG@10':>8}")
    print("-" * 50)
    for name, m in all_results.items():
        print(
            f"{name:<16} "
            f"{m.get('recall@5', 0):7.4f} "
            f"{m.get('recall@10', 0):7.4f} "
            f"{m.get('recall@20', 0):7.4f} "
            f"{m.get('ndcg@10', 0):8.4f}"
        )
    print()

    # Subgroup breakdown
    sgs = ["temporal_cold_start", "cold_start_low_movies",
           "cold_start_med_movies", "cold_start_rich_movies"]
    for sg in sgs:
        has_sg = any((m.get("subgroups") or {}).get(sg) for m in all_results.values())
        if not has_sg:
            continue
        print(f"\n  Subgroup: {sg}")
        print(f"  {'Model':<16} {'R@10':>7} {'n_users':>8}")
        for name, m in all_results.items():
            sg_m = (m.get("subgroups") or {}).get(sg) or {}
            n_sg = sg_m.get("n_users", "?")
            print(f"  {name:<16} {sg_m.get('recall@10', 0):7.4f} {str(n_sg):>8}")


if __name__ == "__main__":
    main()
