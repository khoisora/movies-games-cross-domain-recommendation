"""Hyperparameter search for PTUPCDR on the transfer_loose dataset.

Uses the validation split for tuning (test set untouched).
Searches over the most impactful parameters:
  - embedding_dim      : representation capacity
  - n_experts          : HyperMapper personalisation capacity
  - meta_epochs        : HyperMapper training budget
  - meta_lr            : HyperMapper learning rate
  - epochs             : source + target MF training epochs
  - reg_lambda         : L2 regularisation

Strategy: grid search over ~30 configs ranked by val Recall@10.
Best config is then re-evaluated once on the test set.
"""
from __future__ import annotations

import argparse
import itertools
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
    load_cross_domain_split,
    evaluate_cross_domain,
    evaluate_validation,
    save_result,
    setup_logging,
)
from ml.models.ptupcdr import PTUPCDRWrapper

DOMAIN_PAIR = "movie_game_transfer_loose"


def train_and_eval_val(data, cfg: dict) -> float:
    """Train PTUPCDR with cfg, return val Recall@10."""
    model = PTUPCDRWrapper(
        data.num_users, data.num_items,
        embedding_dim=cfg["embedding_dim"], device="cpu",
    )
    model.fit(
        data.cross_train, data.user_to_idx, data.item_to_idx,
        epochs=cfg["epochs"],
        lr=cfg["lr"],
        reg_lambda=cfg["reg_lambda"],
        batch_size=4096,
        source_domain="movie", target_domain="game",
        meta_epochs=cfg["meta_epochs"],
        meta_lr=cfg["meta_lr"],
        n_experts=cfg["n_experts"],
    )
    val_metrics = evaluate_validation("PTUPCDR-val", lambda uid: model.predict(uid), data)
    return val_metrics.get("recall@10", 0.0), model


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true",
                        help="Smaller grid for quick testing")
    args = parser.parse_args()

    setup_logging()
    logger.info("Loading %s …", DOMAIN_PAIR)
    data = load_cross_domain_split(
        max_eval_users=None,
        overlap_min_interactions=0,
        domain_pair=DOMAIN_PAIR,
    )

    # ── Search grid ───────────────────────────────────────────────────────
    if args.quick:
        grid = {
            "embedding_dim": [64, 128],
            "n_experts":     [8, 16],
            "meta_epochs":   [50, 100],
            "meta_lr":       [0.001, 0.0005],
            "epochs":        [20, 30],
            "reg_lambda":    [1e-4],
        }
    else:
        grid = {
            "embedding_dim": [64, 128],
            "n_experts":     [8, 16, 32],
            "meta_epochs":   [50, 100, 200],
            "meta_lr":       [0.001, 0.0005, 0.0002],
            "epochs":        [20, 30],
            "reg_lambda":    [1e-4, 1e-5],
        }

    keys = list(grid.keys())
    combos = list(itertools.product(*[grid[k] for k in keys]))
    configs = [dict(zip(keys, c)) for c in combos]
    # Add base lr (fixed)
    for cfg in configs:
        cfg["lr"] = 0.001

    logger.info("Search space: %d configurations", len(configs))

    results = []
    for i, cfg in enumerate(configs):
        t0 = time.time()
        try:
            val_r10, _ = train_and_eval_val(data, cfg)
        except Exception as e:
            logger.warning("Config %d failed: %s", i, e)
            val_r10 = 0.0
        elapsed = time.time() - t0
        results.append((val_r10, cfg))
        logger.info(
            "[%2d/%d] val_R@10=%.4f  emb=%d  experts=%d  meta_ep=%d  "
            "meta_lr=%.4f  ep=%d  reg=%.0e  (%.1fs)",
            i + 1, len(configs), val_r10,
            cfg["embedding_dim"], cfg["n_experts"], cfg["meta_epochs"],
            cfg["meta_lr"], cfg["epochs"], cfg["reg_lambda"], elapsed,
        )

    # ── Rank by val Recall@10 ─────────────────────────────────────────────
    results.sort(key=lambda x: x[0], reverse=True)

    print(f"\n{'='*75}")
    print("PTUPCDR Hyperparameter Search — Top 10 by Val Recall@10")
    print(f"{'='*75}")
    print(f"{'Rank':>4}  {'Val R@10':>9}  {'emb':>4}  {'exp':>4}  "
          f"{'m_ep':>5}  {'m_lr':>7}  {'ep':>4}  {'reg':>7}")
    print("-" * 75)
    for rank, (val_r10, cfg) in enumerate(results[:10], 1):
        print(
            f"{rank:>4}  {val_r10:>9.4f}  "
            f"{cfg['embedding_dim']:>4}  {cfg['n_experts']:>4}  "
            f"{cfg['meta_epochs']:>5}  {cfg['meta_lr']:>7.4f}  "
            f"{cfg['epochs']:>4}  {cfg['reg_lambda']:>7.0e}"
        )

    # ── Re-evaluate best config on test set ───────────────────────────────
    best_val, best_cfg = results[0]
    logger.info("Re-training best config on full data for test evaluation…")
    logger.info("Best config: %s", best_cfg)

    t0 = time.time()
    best_model = PTUPCDRWrapper(
        data.num_users, data.num_items,
        embedding_dim=best_cfg["embedding_dim"], device="cpu",
    )
    best_model.fit(
        data.cross_train, data.user_to_idx, data.item_to_idx,
        epochs=best_cfg["epochs"],
        lr=best_cfg["lr"],
        reg_lambda=best_cfg["reg_lambda"],
        batch_size=4096,
        source_domain="movie", target_domain="game",
        meta_epochs=best_cfg["meta_epochs"],
        meta_lr=best_cfg["meta_lr"],
        n_experts=best_cfg["n_experts"],
    )
    train_time = time.time() - t0

    test_metrics = evaluate_cross_domain(
        "PTUPCDR-tuned", lambda uid: best_model.predict(uid), data
    )
    save_result("PTUPCDR-tuned", test_metrics, train_time,
                description=f"PTUPCDR best config from HP search: {best_cfg}")

    print(f"\n{'='*75}")
    print("Best config — Test Results")
    print(f"{'='*75}")
    print(f"Config: {best_cfg}")
    print(f"Val  Recall@10 = {best_val:.4f}")
    print(f"Test Recall@10 = {test_metrics.get('recall@10', 0):.4f}")
    print(f"Test NDCG@10   = {test_metrics.get('ndcg@10', 0):.4f}")
    print()
    print("Subgroup breakdown:")
    for sg, sgm in test_metrics.get("subgroups", {}).items():
        if sgm:
            print(f"  {sg:<42} R@10={sgm.get('recall@10', 0):.4f}  NDCG@10={sgm.get('ndcg@10', 0):.4f}")

    # Baseline comparison
    print(f"\n{'='*75}")
    print("Comparison: PTUPCDR baseline vs tuned (test Recall@10)")
    print(f"{'='*75}")
    print(f"  Baseline (emb=64, exp=8, m_ep=30): 0.0383")
    print(f"  Tuned    {best_cfg}:")
    print(f"    Test Recall@10 = {test_metrics.get('recall@10', 0):.4f}  "
          f"(+{(test_metrics.get('recall@10',0)/0.0383 - 1)*100:.1f}%)")


if __name__ == "__main__":
    main()
