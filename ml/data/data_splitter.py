"""Train/validation/test splitting utilities.

Supports temporal splits (preferred for recommender systems) and
random splits as fallback.
"""

from __future__ import annotations

import logging
from typing import Optional

import pandas as pd

logger = logging.getLogger(__name__)


def temporal_split(
    interactions: pd.DataFrame,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    timestamp_col: str = "timestamp",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split interactions by timestamp into train/val/test sets.

    Args:
        interactions: DataFrame with interaction data.
        val_ratio: Fraction of data for validation.
        test_ratio: Fraction of data for test.
        timestamp_col: Column name containing timestamps.

    Returns:
        (train_df, val_df, test_df)
    """
    df = interactions.copy()

    # Sort by timestamp; rows without timestamps go to training
    has_ts = df[timestamp_col].notna()
    df_with_ts = df[has_ts].sort_values(timestamp_col)
    df_no_ts = df[~has_ts]

    n = len(df_with_ts)
    n_test = int(n * test_ratio)
    n_val = int(n * val_ratio)
    n_train_ts = n - n_val - n_test

    train_ts = df_with_ts.iloc[:n_train_ts]
    val = df_with_ts.iloc[n_train_ts : n_train_ts + n_val]
    test = df_with_ts.iloc[n_train_ts + n_val :]

    # Combine no-timestamp rows with training set
    train = pd.concat([df_no_ts, train_ts], ignore_index=True)

    logger.info(
        "Temporal split: train=%d, val=%d, test=%d", len(train), len(val), len(test)
    )
    return train, val, test


def random_split(
    interactions: pd.DataFrame,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split interactions randomly into train/val/test sets.

    Args:
        interactions: DataFrame with interaction data.
        val_ratio: Fraction of data for validation.
        test_ratio: Fraction of data for test.
        seed: Random seed for reproducibility.

    Returns:
        (train_df, val_df, test_df)
    """
    df = interactions.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    n = len(df)
    n_test = int(n * test_ratio)
    n_val = int(n * val_ratio)

    test = df.iloc[:n_test]
    val = df.iloc[n_test : n_test + n_val]
    train = df.iloc[n_test + n_val :]

    logger.info(
        "Random split: train=%d, val=%d, test=%d", len(train), len(val), len(test)
    )
    return train, val, test


def leave_last_out_split(
    interactions: pd.DataFrame,
    user_col: str = "user_external_id",
    timestamp_col: str = "timestamp",
    n_val: int = 1,
    n_test: int = 1,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Leave-last-out split: for each user, hold out their last
    n_test interactions for test and n_val for validation.

    This is the standard evaluation protocol for sequential recommender
    systems.

    Args:
        interactions: DataFrame with interaction data.
        user_col: Column name for user identifier.
        timestamp_col: Column name containing timestamps.
        n_val: Number of last interactions per user for validation.
        n_test: Number of last interactions per user for test.

    Returns:
        (train_df, val_df, test_df)
    """
    df = interactions.copy()

    # For users without timestamps, use row order
    if df[timestamp_col].isna().all():
        df["_sort_key"] = range(len(df))
    else:
        df["_sort_key"] = df[timestamp_col].fillna(pd.Timestamp.min)

    df = df.sort_values([user_col, "_sort_key"])

    test_rows = []
    val_rows = []
    train_rows = []

    for _, group in df.groupby(user_col):
        n = len(group)
        if n <= n_val + n_test:
            # Not enough interactions; all go to train
            train_rows.append(group)
            continue
        train_rows.append(group.iloc[: n - n_val - n_test])
        val_rows.append(group.iloc[n - n_val - n_test : n - n_test])
        test_rows.append(group.iloc[n - n_test :])

    train = pd.concat(train_rows, ignore_index=True).drop(columns=["_sort_key"])
    val = (
        pd.concat(val_rows, ignore_index=True).drop(columns=["_sort_key"])
        if val_rows
        else pd.DataFrame(columns=df.columns).drop(columns=["_sort_key"])
    )
    test = (
        pd.concat(test_rows, ignore_index=True).drop(columns=["_sort_key"])
        if test_rows
        else pd.DataFrame(columns=df.columns).drop(columns=["_sort_key"])
    )

    logger.info(
        "Leave-last-out split: train=%d, val=%d, test=%d",
        len(train), len(val), len(test),
    )
    return train, val, test
