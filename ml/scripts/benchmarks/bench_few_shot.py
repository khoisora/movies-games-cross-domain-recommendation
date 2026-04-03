"""Few-shot game benchmark: CDR models vs LightGCN for users with 1–9 games in training.

Tests the regime where users have a few game interactions and also rich movie history.
Shows at which point single-domain LightGCN catches up to CDR models.

Models:
  LightGCN  — uses only sparse game signal; no movie signal
  EMCDR     — maps movie embedding; ignores actual game interactions
  CMF       — joint factorization; shared embedding updated by both domains
  PTUPCDR   — personalized movie-preference mapping + blend with game embedding
  Popularity — global popularity baseline

Split design:
  Few-shot eval users: 2–10 total game interactions (1–9 in training)
  Warm users: >10 game interactions (all in training, no eval)
  Subgroups: k1 (1 game in train), k2 (2), k3-5 (3-5), k6-9 (6-9)
"""
from __future__ import annotations

import argparse
import logging
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

_bench_dir = str(Path(__file__).resolve().parent.parent)
_root = str(Path(__file__).resolve().parent.parent.parent.parent)
for _p in (_bench_dir, _root):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from benchmark_common import (
    load_few_shot_split,
    evaluate_cross_domain,
    save_result,
    setup_logging,
)


def run_lightgcn(data, epochs: int = 50) -> dict:
    from ml.models.lightgcn import LightGCN
    t0 = time.time()
    logger.info("Training LightGCN on game_train (few-shot users have k-1 games) …")
    model = LightGCN(data.num_users, data.num_items, embedding_dim=64, num_layers=3, device="cpu")
    model.fit(
        data.game_train, data.user_to_idx, data.item_to_idx,
        epochs=epochs, lr=0.001, reg_lambda=1e-4, batch_size=4096,
    )
    train_time = time.time() - t0
    metrics = evaluate_cross_domain("LightGCN-fewshot", lambda uid: model.predict(uid), data)
    save_result("LightGCN-fewshot", metrics, train_time,
                description="LightGCN game-only; few-shot users have sparse game signal")
    return metrics


def run_emcdr(data, epochs: int = 20) -> dict:
    from ml.models.emcdr import EMCDRWrapper
    t0 = time.time()
    logger.info("Training EMCDR on cross_train …")
    model = EMCDRWrapper(data.num_users, data.num_items, embedding_dim=64, device="cpu")
    model.fit(
        data.cross_train, data.user_to_idx, data.item_to_idx,
        epochs=epochs, lr=0.001, reg_lambda=1e-4, batch_size=4096,
        source_domain="movie", target_domain="game",
    )
    train_time = time.time() - t0
    metrics = evaluate_cross_domain("EMCDR-fewshot", lambda uid: model.predict(uid), data)
    save_result("EMCDR-fewshot", metrics, train_time,
                description="EMCDR; few-shot users → mapping(movie_emb), ignores actual games")
    return metrics


def run_cmf(data, epochs: int = 50) -> dict:
    from ml.models.cmf import CMF
    t0 = time.time()
    logger.info("Training CMF on cross_train …")
    model = CMF(data.num_users, data.num_items, embedding_dim=64, device="cpu")
    model.fit(
        data.cross_train, data.user_to_idx, data.item_to_idx,
        epochs=epochs, lr=0.001, reg_lambda=1e-4, batch_size=4096,
        source_domain="movie", target_domain="game",
    )
    train_time = time.time() - t0
    metrics = evaluate_cross_domain("CMF-fewshot", lambda uid: model.predict(uid), data)
    save_result("CMF-fewshot", metrics, train_time,
                description="CMF; joint embedding trained on movies + sparse game signal")
    return metrics


def run_ptupcdr(data, epochs: int = 20, meta_epochs: int = 30) -> dict:
    from ml.models.ptupcdr import PTUPCDRWrapper
    t0 = time.time()
    logger.info("Training PTUPCDR on cross_train …")
    model = PTUPCDRWrapper(data.num_users, data.num_items, embedding_dim=64, device="cpu")
    model.fit(
        data.cross_train, data.user_to_idx, data.item_to_idx,
        epochs=epochs, lr=0.001, reg_lambda=1e-4, batch_size=4096,
        source_domain="movie", target_domain="game",
        meta_epochs=meta_epochs, meta_lr=0.001, n_experts=8,
    )
    train_time = time.time() - t0
    metrics = evaluate_cross_domain("PTUPCDR-fewshot", lambda uid: model.predict(uid), data)
    save_result("PTUPCDR-fewshot", metrics, train_time,
                description="PTUPCDR; personalized movie-pref mapping + blend with game emb")
    return metrics


def run_popularity(data) -> dict:
    t0 = time.time()
    pop_counts: Counter = Counter()
    for _, row in data.game_train.iterrows():
        iid = data.item_to_idx.get(str(row["item_id"]))
        if iid is not None:
            pop_counts[iid] += 1
    pop_scores = np.array([pop_counts.get(i, 0) for i in range(data.num_items)], dtype=np.float64)
    metrics = evaluate_cross_domain("Popularity-fewshot", lambda uid: pop_scores.copy(), data)
    save_result("Popularity-fewshot", metrics, time.time() - t0,
                description="Popularity baseline; warm+few-shot game train count")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Few-shot game benchmark")
    parser.add_argument("--min-games", type=int, default=2,
                        help="Min total game interactions for few-shot users (default: 2)")
    parser.add_argument("--max-games", type=int, default=10,
                        help="Max total game interactions for few-shot users (default: 10)")
    parser.add_argument("--min-movies", type=int, default=5)
    parser.add_argument("--lgcn-epochs", type=int, default=50)
    parser.add_argument("--cdr-epochs", type=int, default=20)
    parser.add_argument("--meta-epochs", type=int, default=30,
                        help="PTUPCDR hypernetwork training epochs")
    parser.add_argument("--models", nargs="+",
                        choices=["lightgcn", "emcdr", "cmf", "ptupcdr", "popularity"],
                        default=["lightgcn", "emcdr", "cmf", "ptupcdr"])
    args = parser.parse_args()

    setup_logging()
    data = load_few_shot_split(
        min_games=args.min_games,
        max_games=args.max_games,
        min_movie_interactions=args.min_movies,
    )

    n_test = len(data.eval_user_indices)
    sg = data.user_subgroups
    logger.info(
        "Few-shot eval: %d users | k1=%d k2=%d k3-5=%d k6-9=%d",
        n_test,
        len(sg.get("k1_game_train", [])),
        len(sg.get("k2_game_train", [])),
        len(sg.get("k3_5_game_train", [])),
        len(sg.get("k6_9_game_train", [])),
    )

    results: dict[str, dict] = {}

    if "lightgcn" in args.models:
        results["LightGCN"] = run_lightgcn(data, args.lgcn_epochs)
    if "emcdr" in args.models:
        results["EMCDR"] = run_emcdr(data, args.cdr_epochs)
    if "cmf" in args.models:
        results["CMF"] = run_cmf(data, args.lgcn_epochs)
    if "ptupcdr" in args.models:
        results["PTUPCDR"] = run_ptupcdr(data, args.cdr_epochs, args.meta_epochs)
    results["Popularity"] = run_popularity(data)

    print(f"\n{'='*70}")
    print(f"Few-Shot Benchmark  (k_train=1–{args.max_games - 1}, n={n_test})")
    print(f"{'='*70}")
    print(f"{'Model':<14} {'R@5':>7} {'R@10':>7} {'R@20':>7} {'NDCG@10':>8} {'NDCG@99':>8}")
    print("-" * 58)
    for name, m in results.items():
        print(f"{name:<14} {m.get('recall@5',0):7.4f} {m.get('recall@10',0):7.4f} "
              f"{m.get('recall@20',0):7.4f} {m.get('ndcg@10',0):8.4f} {m.get('ndcg@99',0):8.4f}")

    # Subgroup breakdown
    for sg_key, label in [
        ("k1_game_train",   "k=1 game in train"),
        ("k2_game_train",   "k=2 games in train"),
        ("k3_5_game_train", "k=3-5 games in train"),
        ("k6_9_game_train", "k=6-9 games in train"),
    ]:
        has = any((m.get("subgroups") or {}).get(sg_key) for m in results.values())
        if not has:
            continue
        n_sg = len(data.user_subgroups.get(sg_key, []))
        print(f"\n  Subgroup: {label}  (n={n_sg})")
        print(f"  {'Model':<14} {'R@10':>7} {'NDCG@10':>8} {'NDCG@99':>8}")
        for name, m in results.items():
            sg_m = (m.get("subgroups") or {}).get(sg_key) or {}
            print(f"  {name:<14} {sg_m.get('recall@10',0):7.4f} {sg_m.get('ndcg@10',0):8.4f} {sg_m.get('ndcg@99',0):8.4f}")


if __name__ == "__main__":
    main()
