"""Standalone evaluation script.

Evaluates all available models on the test split and prints
a comparison table. Saves results to artifacts/evaluation_results.json.

Usage:
    python scripts/run_evaluation.py [--max-users 500]
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

# Ensure project root on PYTHONPATH
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from backend.config.settings import get_settings
from ml.config import MLConfig

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate recommendation models")
    parser.add_argument("--max-users", type=int, default=500, help="Max users to evaluate")
    parser.add_argument("--k-values", type=str, default="5,10,20,50", help="Comma-separated K cutoffs")
    args = parser.parse_args()

    k_values = [int(k) for k in args.k_values.split(",")]

    settings = get_settings()
    config = MLConfig.from_settings()

    import pandas as pd

    processed_dir = settings.processed_data_path

    # Load test data
    test_path = processed_dir / "test.parquet"
    if not test_path.exists():
        logger.error("No test data found at %s. Run training first.", test_path)
        sys.exit(1)

    test_df = pd.read_parquet(test_path)
    logger.info("Loaded test data: %d interactions", len(test_df))

    # Load items for ID mapping
    items_path = processed_dir / "items.parquet"
    if not items_path.exists():
        logger.error("No items data found at %s", items_path)
        sys.exit(1)

    items_df = pd.read_parquet(items_path)

    # Build ID mappings
    train_path = processed_dir / "train.parquet"
    if train_path.exists():
        train_df = pd.read_parquet(train_path)
        all_users = sorted(
            set(train_df["user_external_id"].unique()) | set(test_df["user_external_id"].unique())
        )
    else:
        all_users = sorted(test_df["user_external_id"].unique())

    all_items = sorted(items_df["external_id"].unique())
    user_to_idx = {uid: i for i, uid in enumerate(all_users)}
    item_to_idx = {iid: i for i, iid in enumerate(all_items)}

    logger.info("Users: %d, Items: %d", len(user_to_idx), len(item_to_idx))

    # Run evaluation
    from ml.evaluation.evaluator import Evaluator

    evaluator = Evaluator(
        test_df=test_df,
        user_to_idx=user_to_idx,
        item_to_idx=item_to_idx,
        k_values=k_values,
    )

    results = evaluator.evaluate_all(config)

    # Print comparison
    evaluator.print_comparison(results)

    # Save results
    output_path = config.artifacts_dir / "evaluation_results.json"
    evaluator.save_results(results, output_path)
    logger.info("Done. Results saved to %s", output_path)


if __name__ == "__main__":
    main()
