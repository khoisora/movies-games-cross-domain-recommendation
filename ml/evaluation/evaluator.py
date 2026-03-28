"""Unified evaluator for all recommendation models.

Runs evaluation experiments across:
- In-domain movie recommendations
- In-domain game recommendations
- Cross-domain movie→game transfer
- Cross-domain game→movie transfer
- Cold-start scenarios
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd

from ml.config import MLConfig
from ml.evaluation.metrics import aggregate_metrics, compute_all_metrics

logger = logging.getLogger(__name__)


class Evaluator:
    """Evaluates recommendation models on test data.

    Provides a unified interface to evaluate all model types
    (hybrid, MF, item CF, user CF, popularity) on the same
    test split for fair comparison.
    """

    def __init__(
        self,
        test_df: pd.DataFrame,
        train_df: Optional[pd.DataFrame],
        user_to_idx: dict[str, int],
        item_to_idx: dict[str, int],
        k_values: Optional[list[int]] = None,
        positive_threshold: float = 3.5,
    ) -> None:
        """
        Args:
            test_df: Test interactions DataFrame.
            train_df: Training interactions DataFrame used to exclude seen items.
            user_to_idx: User ID mapping.
            item_to_idx: Item ID mapping.
            k_values: K cutoffs for evaluation metrics.
            positive_threshold: Rating threshold for positive relevance.
        """
        self.test_df = test_df
        self.train_df = train_df
        self.user_to_idx = user_to_idx
        self.item_to_idx = item_to_idx
        self.k_values = k_values or [5, 10, 20, 50]
        self.positive_threshold = positive_threshold

        # Build ground truth per user
        self.user_relevant: dict[int, set[int]] = {}
        self.user_relevant_by_domain: dict[int, dict[str, set[int]]] = {}
        self.user_seen: dict[int, set[int]] = {}

        if train_df is not None:
            for _, row in train_df.iterrows():
                uid = user_to_idx.get(row["user_external_id"])
                iid = item_to_idx.get(row["item_external_id"])
                if uid is None or iid is None:
                    continue
                self.user_seen.setdefault(uid, set()).add(iid)

        for _, row in test_df.iterrows():
            uid = user_to_idx.get(row["user_external_id"])
            iid = item_to_idx.get(row["item_external_id"])
            if uid is None or iid is None:
                continue
            if float(row["rating"]) >= positive_threshold:
                self.user_relevant.setdefault(uid, set()).add(iid)
                domain = row.get("domain", "unknown")
                self.user_relevant_by_domain.setdefault(uid, {}).setdefault(
                    domain, set()
                ).add(iid)

        logger.info(
            "Evaluator initialized: %d test users with relevant items, %d users with seen-item exclusions",
            len(self.user_relevant),
            len(self.user_seen),
        )

    def evaluate_model(
        self,
        model_name: str,
        recommend_fn,
        domain: Optional[str] = None,
        max_users: Optional[int] = None,
    ) -> dict[str, float]:
        """Evaluate a model using a recommendation function.

        Args:
            model_name: Name for logging.
            recommend_fn: Callable(user_idx, top_k, exclude_items) -> list[(item_id, score)].
            domain: Optional domain filter for evaluation.
            max_users: Limit number of users to evaluate (for speed).

        Returns:
            Aggregated metrics dict.
        """
        per_user = []
        users_to_eval = list(self.user_relevant.keys())
        if max_users:
            users_to_eval = users_to_eval[:max_users]

        for uid in users_to_eval:
            if domain:
                relevant = self.user_relevant_by_domain.get(uid, {}).get(domain, set())
            else:
                relevant = self.user_relevant.get(uid, set())

            if not relevant:
                continue

            try:
                max_k = max(self.k_values)
                exclude = self.user_seen.get(uid, set())
                recs = recommend_fn(uid, max_k, exclude)
                rec_ids = [item_id for item_id, _ in recs]
                metrics = compute_all_metrics(rec_ids, relevant, self.k_values)
                per_user.append(metrics)
            except Exception as e:
                logger.debug("Error evaluating user %d: %s", uid, e)
                continue

        if not per_user:
            logger.warning("No users evaluated for %s (domain=%s)", model_name, domain)
            return {}

        aggregated = aggregate_metrics(per_user)
        logger.info(
            "%s [domain=%s]: %d users evaluated | NDCG@10=%.4f | Recall@10=%.4f",
            model_name,
            domain or "all",
            len(per_user),
            aggregated.get("ndcg@10", 0),
            aggregated.get("recall@10", 0),
        )
        return aggregated

    def evaluate_all(self, config: MLConfig) -> dict[str, Any]:
        """Run evaluation on all available models.

        Attempts to load each model type from checkpoints and evaluate.
        Returns a comparison dict.

        Args:
            config: ML configuration with artifact paths.

        Returns:
            Dict mapping model names to their metrics.
        """
        results: dict[str, Any] = {}

        # MF
        try:
            from ml.models.matrix_factorization import MatrixFactorization
            mf = MatrixFactorization(0, 0)
            mf.load(config.checkpoint_dir / "mf")
            def mf_recommend(uid, top_k, exclude):
                return mf.recommend(uid, top_k=top_k, exclude_items=exclude)
            results["mf"] = self.evaluate_model("MF", mf_recommend)
        except Exception as e:
            logger.warning("MF evaluation skipped: %s", e)

        # NCF / NeuMF
        try:
            from ml.models.ncf import NCF
            ncf = NCF(0, 0)
            ncf.load(config.checkpoint_dir / "ncf")
            def ncf_recommend(uid, top_k, exclude):
                return ncf.recommend(uid, top_k=top_k, exclude_items=exclude)
            results["ncf"] = self.evaluate_model("NCF", ncf_recommend)
        except Exception as e:
            logger.warning("NCF evaluation skipped: %s", e)

        # LightGCN
        try:
            from ml.models.lightgcn import LightGCN
            lgcn = LightGCN(0, 0)
            lgcn.load(config.checkpoint_dir / "lightgcn")
            def lgcn_recommend(uid, top_k, exclude):
                return lgcn.recommend(uid, top_k=top_k, exclude_items=exclude)
            results["lightgcn"] = self.evaluate_model("LightGCN", lgcn_recommend)
        except Exception as e:
            logger.warning("LightGCN evaluation skipped: %s", e)

        # CMF
        try:
            from ml.models.cmf import CMF
            cmf = CMF(0, 0)
            cmf.load(config.checkpoint_dir / "cmf")
            def cmf_recommend(uid, top_k, exclude):
                return cmf.recommend(uid, top_k=top_k, exclude_items=exclude)
            results["cmf"] = self.evaluate_model("CMF", cmf_recommend)
        except Exception as e:
            logger.warning("CMF evaluation skipped: %s", e)

        # EMCDR
        try:
            from ml.models.emcdr import EMCDR
            emcdr = EMCDR(0, 0)
            emcdr.load(config.checkpoint_dir / "emcdr")
            def emcdr_recommend(uid, top_k, exclude):
                return emcdr.recommend(uid, top_k=top_k, exclude_items=exclude)
            results["emcdr"] = self.evaluate_model("EMCDR", emcdr_recommend)
        except Exception as e:
            logger.warning("EMCDR evaluation skipped: %s", e)

        # Bi-TGCF
        try:
            from ml.models.bi_tgcf import BiTGCF
            bt = BiTGCF(0, 0)
            bt.load(config.checkpoint_dir / "bi_tgcf")
            def bt_recommend(uid, top_k, exclude):
                return bt.recommend(uid, top_k=top_k, exclude_items=exclude)
            results["bi_tgcf"] = self.evaluate_model("Bi-TGCF", bt_recommend)
        except Exception as e:
            logger.warning("Bi-TGCF evaluation skipped: %s", e)

        return results

    @staticmethod
    def save_results(results: dict[str, Any], path: Path) -> None:
        """Save evaluation results to JSON."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(results, f, indent=2, default=str)
        logger.info("Saved evaluation results to %s", path)

    @staticmethod
    def print_comparison(results: dict[str, Any]) -> None:
        """Print a formatted comparison table of model metrics."""
        print("\n" + "=" * 80)
        print("MODEL COMPARISON")
        print("=" * 80)

        # Collect all metric keys
        all_metrics: set[str] = set()
        for model_results in results.values():
            if isinstance(model_results, dict):
                all_metrics.update(model_results.keys())

        key_metrics = sorted(
            [m for m in all_metrics if "@10" in m],
            key=lambda x: x.split("@")[0],
        )

        # Header
        header = f"{'Model':<25}"
        for metric in key_metrics:
            header += f" {metric:>12}"
        print(header)
        print("-" * len(header))

        # Rows
        for model_name, model_results in sorted(results.items()):
            if not isinstance(model_results, dict) or not model_results:
                continue
            row = f"{model_name:<25}"
            for metric in key_metrics:
                val = model_results.get(metric, 0.0)
                row += f" {val:>12.4f}"
            print(row)

        print("=" * 80 + "\n")
