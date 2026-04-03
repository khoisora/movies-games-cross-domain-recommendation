"""User-split cold-start benchmark: CDR models vs LightGCN.

Cleanest CDR advantage proof:
  - 80% of users are "warm" — their game interactions go into training
  - 20% are "cold-start eval" — ALL game history hidden during training,
    only their movie history is available as cross-domain signal
  - Test item: cold-start users' last game (leave-last-out)
  - All test items are KNOWN to the model (warm users touched the same games)
    → no new-item problem

Evaluation:
  Full-rank: rank test item against all ~6,908 game items
  Sampled:   rank test item against 99 random negatives (100-item candidate set)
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
    load_user_split_cold_start_split,
    evaluate_cross_domain,
    evaluate_sampled_negatives,
    save_result,
    setup_logging,
    ARTIFACTS_DIR,
)


def _eval(name: str, predict_fn, data, train_time: float, save_key: str, description: str) -> dict:
    """Run both full-rank and sampled-negative evaluation, merge results."""
    metrics = evaluate_cross_domain(name, predict_fn, data)
    sampled = evaluate_sampled_negatives(name, predict_fn, data, n_negatives=99)
    merged = {**metrics, **sampled}
    save_result(save_key, merged, train_time, description=description)
    return merged


def run_lightgcn(data, epochs: int = 50) -> dict:
    from ml.models.lightgcn import LightGCN
    t0 = time.time()
    logger.info("Training LightGCN on warm-user game interactions only …")
    model = LightGCN(data.num_users, data.num_items, embedding_dim=64, num_layers=3, device="cpu")
    model.fit(
        data.game_train, data.user_to_idx, data.item_to_idx,
        epochs=epochs, lr=0.001, reg_lambda=1e-4, batch_size=4096,
    )
    train_time = time.time() - t0
    return _eval("LightGCN-cold", lambda uid: model.predict(uid), data, train_time,
                 "LightGCN-usersplit-cold",
                 "LightGCN game-only; cold users invisible → popularity bias")


def run_bi_tgcf(data, epochs: int = 50) -> dict:
    from ml.models.bi_tgcf import BiTGCFWrapper
    t0 = time.time()
    logger.info("Training BiTGCF on cross_train (all movies + warm game) …")
    model = BiTGCFWrapper(data.num_users, data.num_items, embedding_dim=64, device="cpu")
    model.fit(
        data.cross_train, data.user_to_idx, data.item_to_idx,
        epochs=epochs, lr=0.001, reg_lambda=1e-3, batch_size=4096,
        source_domain="movie", target_domain="game",
    )
    train_time = time.time() - t0
    return _eval("BiTGCF-cold", lambda uid: model.predict(uid), data, train_time,
                 "BiTGCF-usersplit-cold",
                 "BiTGCF CDR; cold users via source propagation blend")


def run_emcdr(data, epochs: int = 20) -> dict:
    from ml.models.emcdr import EMCDRWrapper
    t0 = time.time()
    logger.info("Training EMCDR on cross_train (all movies + warm game) …")
    model = EMCDRWrapper(data.num_users, data.num_items, embedding_dim=64, device="cpu")
    model.fit(
        data.cross_train, data.user_to_idx, data.item_to_idx,
        epochs=epochs, lr=0.001, reg_lambda=1e-4, batch_size=4096,
        source_domain="movie", target_domain="game",
    )
    train_time = time.time() - t0
    return _eval("EMCDR-cold", lambda uid: model.predict(uid), data, train_time,
                 "EMCDR-usersplit-cold",
                 "EMCDR CDR; cold users via mapping(source_emb)")


def run_sscdr(data, epochs: int = 20) -> dict:
    from ml.models.sscdr import SSCDRWrapper
    t0 = time.time()
    logger.info("Training SSCDR on cross_train (all movies + warm game) …")
    model = SSCDRWrapper(data.num_users, data.num_items, embedding_dim=64, device="cpu")
    model.fit(
        data.cross_train, data.user_to_idx, data.item_to_idx,
        epochs=epochs, lr=0.001, reg_lambda=1e-4, batch_size=4096,
        source_domain="movie", target_domain="game",
        semi_epochs=10, semi_lr=0.001,
    )
    train_time = time.time() - t0
    return _eval("SSCDR-cold", lambda uid: model.predict(uid), data, train_time,
                 "SSCDR-usersplit-cold",
                 "SSCDR CDR; cold users via mapping + SEMI consistency phase")


def run_cmf(data, epochs: int = 50) -> dict:
    from ml.models.cmf import CMF
    t0 = time.time()
    logger.info("Training CMF on cross_train (all movies + warm game) …")
    model = CMF(data.num_users, data.num_items, embedding_dim=64, device="cpu")
    model.fit(
        data.cross_train, data.user_to_idx, data.item_to_idx,
        epochs=epochs, lr=0.001, reg_lambda=1e-4, batch_size=4096,
        source_domain="movie", target_domain="game",
    )
    train_time = time.time() - t0
    return _eval("CMF-cold", lambda uid: model.predict(uid), data, train_time,
                 "CMF-usersplit-cold",
                 "CMF joint factorization; shared user emb trained on movies+games")


def run_ptupcdr(data, epochs: int = 20, meta_epochs: int = 30) -> dict:
    from ml.models.ptupcdr import PTUPCDRWrapper
    t0 = time.time()
    logger.info("Training PTUPCDR on cross_train (all movies + warm game) …")
    model = PTUPCDRWrapper(data.num_users, data.num_items, embedding_dim=64, device="cpu")
    model.fit(
        data.cross_train, data.user_to_idx, data.item_to_idx,
        epochs=epochs, lr=0.001, reg_lambda=1e-4, batch_size=4096,
        source_domain="movie", target_domain="game",
        meta_epochs=meta_epochs, meta_lr=0.001, n_experts=8,
    )
    train_time = time.time() - t0
    return _eval("PTUPCDR-cold", lambda uid: model.predict(uid), data, train_time,
                 "PTUPCDR-usersplit-cold",
                 "PTUPCDR; personalized movie-pref mapping via HyperMapper")


def run_popularity(data) -> dict:
    t0 = time.time()
    pop_counts: Counter = Counter()
    for _, row in data.game_train.iterrows():
        iid = data.item_to_idx.get(str(row["item_id"]))
        if iid is not None:
            pop_counts[iid] += 1
    pop_scores = np.array([pop_counts.get(i, 0) for i in range(data.num_items)], dtype=np.float64)
    return _eval("Popularity-cold", lambda uid: pop_scores.copy(), data, time.time() - t0,
                 "Popularity-usersplit-cold",
                 "Popularity baseline; warm-user interaction count")


def main() -> None:
    parser = argparse.ArgumentParser(description="User-split cold-start benchmark")
    parser.add_argument("--cold-ratio", type=float, default=0.2)
    parser.add_argument("--min-game", type=int, default=2)
    parser.add_argument("--min-movies", type=int, default=5)
    parser.add_argument("--lgcn-epochs", type=int, default=50)
    parser.add_argument("--cdr-epochs", type=int, default=20)
    parser.add_argument("--meta-epochs", type=int, default=30)
    parser.add_argument("--models", nargs="+",
                        choices=["lightgcn", "bi_tgcf", "emcdr", "sscdr", "cmf", "ptupcdr"],
                        default=["lightgcn", "emcdr", "sscdr", "cmf", "ptupcdr"])
    args = parser.parse_args()

    setup_logging()
    data = load_user_split_cold_start_split(
        cold_start_ratio=args.cold_ratio,
        min_game_interactions=args.min_game,
        min_movie_interactions=args.min_movies,
    )

    n_test = len(data.eval_user_indices)
    sg = data.user_subgroups
    logger.info(
        "Cold-start eval: %d users | low_movies=%d med=%d rich=%d",
        n_test,
        len(sg.get("cs_low_movies", [])),
        len(sg.get("cs_med_movies", [])),
        len(sg.get("cs_rich_movies", [])),
    )

    results: dict[str, dict] = {}

    if "lightgcn" in args.models:
        results["LightGCN"] = run_lightgcn(data, args.lgcn_epochs)
    if "bi_tgcf" in args.models:
        results["BiTGCF"] = run_bi_tgcf(data, args.lgcn_epochs)
    if "emcdr" in args.models:
        results["EMCDR"] = run_emcdr(data, args.cdr_epochs)
    if "sscdr" in args.models:
        results["SSCDR"] = run_sscdr(data, args.cdr_epochs)
    if "cmf" in args.models:
        results["CMF"] = run_cmf(data, args.lgcn_epochs)
    if "ptupcdr" in args.models:
        results["PTUPCDR"] = run_ptupcdr(data, args.cdr_epochs, args.meta_epochs)

    results["Popularity"] = run_popularity(data)

    print(f"\n{'='*75}")
    print(f"User-Split Cold-Start  (cold_ratio={args.cold_ratio}, n={n_test})")
    print(f"{'='*75}")
    print(f"{'Model':<12} {'R@10':>7} {'NDCG@10':>8} │ {'HR@1':>6} {'HR@5':>6} {'HR@10':>6} {'NDCG@10(s)':>10}")
    print(f"{'':12} {'':7} {'':8} │ {'':6} {'':6} {'':6} {'[sampled@99]':>10}")
    print("-" * 75)
    for name, m in results.items():
        print(
            f"{name:<12} "
            f"{m.get('recall@10',0):7.4f} {m.get('ndcg@10',0):8.4f} │ "
            f"{m.get('sampled_hr@1',0):6.4f} {m.get('sampled_hr@5',0):6.4f} "
            f"{m.get('sampled_hr@10',0):6.4f} {m.get('sampled_ndcg@10',0):10.4f}"
        )


if __name__ == "__main__":
    main()
