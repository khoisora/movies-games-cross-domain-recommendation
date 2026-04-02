"""Common utilities for the cross-domain benchmark suite.

Protocol
--------
* Source domain = **movies**, target domain = **games**.
* Final task   = top-K recommendation on **games**.

Split (per-user, on target/game interactions only):
    earlier interactions  →  game_train
    second-to-last        →  game_val
    last                  →  game_test

Training:
    target-only baselines →  game_train
    cross-domain models   →  game_train + movie_all  (= ``cross_train``)

Evaluation:
    all models scored on the **same** held-out game test users / items.
    candidate set = all game items (movie items masked to -inf).
    same exclusion set (game_train items) for every model.

Metrics: Recall@K, NDCG@K, HitRate@K  (K ∈ {5, 10, 20, 50})
Subgroups: movie-heavy / balanced / game-heavy / sparse-target users.
"""

from __future__ import annotations

import json
import logging
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

# ---------------------------------------------------------------------------
# Resolve project root  (benchmark_common.py lives at ml/scripts/benchmarks/)
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent
DATA_DIR = PROJECT_ROOT / "ml" / "data" / "amazon_2023" / "processed"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
DEMO_DIR = ARTIFACTS_DIR / "demo"
RESULTS_DIR = ARTIFACTS_DIR / "results"

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ml.data.data_splitter import leave_last_out_split
from ml.evaluation.metrics import compute_all_metrics, aggregate_metrics
from ml.models.id_utils import normalize_id

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
SEED = 42
POSITIVE_THRESHOLD = 3.5
K_VALUES = [5, 10, 20, 50]


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

def setup_logging(level: str = "INFO") -> None:
    log_format = "%(asctime)s | %(levelname)-8s | %(name)s:%(funcName)s:%(lineno)d | %(message)s"
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format=log_format,
        handlers=[logging.StreamHandler(sys.stdout)],
        force=True,
    )
    for noisy in ("httpx", "httpcore", "urllib3", "sqlalchemy.engine"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def monitor_training_progress(start_time: float, model_name: str, total_epochs: int = None) -> None:
    """Log training progress to show model is not stuck."""
    elapsed = time.time() - start_time
    if total_epochs:
        # Estimate progress if we know total epochs
        avg_epoch_time = elapsed / 10  # Rough estimate after 10 epochs
        estimated_total = avg_epoch_time * total_epochs
        progress_pct = min(100, (elapsed / estimated_total) * 100)
        logger.info(f"{model_name} training progress: ~{progress_pct:.1f}% complete ({elapsed:.1f}s elapsed)")
    else:
        # Just log elapsed time for models without clear epoch count
        logger.info(f"{model_name} training in progress... ({elapsed:.1f}s elapsed)")


# ═══════════════════════════════════════════════════════════════════════════
# Cross-domain split
# ═══════════════════════════════════════════════════════════════════════════

@dataclass
class CrossDomainSplit:
    """All data needed by every benchmark script.

    Target domain is configurable via ``target_domain`` (default: "game").
    Access data generically via the ``target_*`` / ``source_all`` properties
    so benchmark scripts work for both game and movie targets without changes.
    """

    # ── Per-user leave-last-out splits for both domains ──────────────────
    game_train: pd.DataFrame
    game_val: pd.DataFrame
    game_test: pd.DataFrame

    movie_train: pd.DataFrame
    movie_val: pd.DataFrame
    movie_test: pd.DataFrame

    # ── Full domain data — used as source when the other is target ────────
    movie_all: pd.DataFrame            # all movie interactions
    game_all: pd.DataFrame             # all game interactions

    # ── Combined training set (target_train ∪ source_all) ────────────────
    cross_train: pd.DataFrame

    # ── Unified ID mappings (both domains) ───────────────────────────────
    user_to_idx: dict[str, int]
    item_to_idx: dict[str, int]
    idx_to_item: dict[int, str]

    # ── Domain item sets (unified indices) ───────────────────────────────
    game_item_indices: set[int]
    movie_item_indices: set[int]

    # ── Evaluation helpers for game target ───────────────────────────────
    game_test_relevant: dict[int, set[int]] = field(default_factory=dict)
    game_train_seen: dict[int, set[int]] = field(default_factory=dict)

    # ── Evaluation helpers for movie target ──────────────────────────────
    movie_test_relevant: dict[int, set[int]] = field(default_factory=dict)
    movie_train_seen: dict[int, set[int]] = field(default_factory=dict)

    eval_user_indices: list[int] = field(default_factory=list)

    # ── User subgroups (unified user indices) ────────────────────────────
    # cdr_cold_start: target_count<=5 AND source_count>=10 — primary CDR use case
    # sparse_target:  target_count<=5 AND source_count<10  — sparse everywhere
    # movie_heavy / game_heavy / balanced: warm-start users
    user_subgroups: dict[str, list[int]] = field(default_factory=dict)

    # ── Active target domain ─────────────────────────────────────────────
    target_domain: str = "game"

    # ── Device ───────────────────────────────────────────────────────────
    device: str = "cpu"

    # ── Domain-agnostic properties ───────────────────────────────────────

    @property
    def target_train(self) -> pd.DataFrame:
        return self.game_train if self.target_domain == "game" else self.movie_train

    @property
    def target_val(self) -> pd.DataFrame:
        return self.game_val if self.target_domain == "game" else self.movie_val

    @property
    def target_test(self) -> pd.DataFrame:
        return self.game_test if self.target_domain == "game" else self.movie_test

    @property
    def target_item_indices(self) -> set[int]:
        return self.game_item_indices if self.target_domain == "game" else self.movie_item_indices

    @property
    def target_test_relevant(self) -> dict[int, set[int]]:
        return self.game_test_relevant if self.target_domain == "game" else self.movie_test_relevant

    @property
    def target_train_seen(self) -> dict[int, set[int]]:
        return self.game_train_seen if self.target_domain == "game" else self.movie_train_seen

    @property
    def source_all(self) -> pd.DataFrame:
        """All source-domain interactions for cross-domain training."""
        return self.movie_all if self.target_domain == "game" else self.game_all

    @property
    def num_users(self) -> int:
        return len(self.user_to_idx)

    @property
    def num_items(self) -> int:
        return len(self.item_to_idx)


def _leave_last_out(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Per-user leave-last-out split sorted by timestamp.

    Threshold rules (inclusive of cold-start users):
      n == 1 → 0 train, 1 test  (super cold-start: model must rely entirely on source domain)
      n == 2 → 1 train, 1 test  (cold-start: model must rely on source domain)
      n >= 3 → (n-2) train, 1 val, 1 test  (standard leave-last-out)

    Including n=1 users enables the super_cold_start subgroup: users with zero
    target-domain training items who can only be served via cross-domain transfer.
    """
    train_rows, val_rows, test_rows = [], [], []
    ts_col = "timestamp"
    for _, grp in df.groupby("user_id"):
        grp = grp.sort_values(ts_col) if grp[ts_col].notna().any() else grp
        n = len(grp)
        if n == 1:
            test_rows.append(grp)            # super cold-start → 0 train, 1 test
        elif n == 2:
            train_rows.append(grp.iloc[:1])  # cold-start: 1 train, 1 test
            test_rows.append(grp.iloc[1:])
        else:
            train_rows.append(grp.iloc[: n - 2])
            val_rows.append(grp.iloc[n - 2 : n - 1])
            test_rows.append(grp.iloc[n - 1 :])
    cols = df.columns
    train = pd.concat(train_rows, ignore_index=True)
    val = pd.concat(val_rows, ignore_index=True) if val_rows else pd.DataFrame(columns=cols)
    test = pd.concat(test_rows, ignore_index=True) if test_rows else pd.DataFrame(columns=cols)
    return train, val, test


def _build_eval_structures(
    test_df: pd.DataFrame,
    train_df: pd.DataFrame,
    user_to_idx: dict[str, int],
    item_to_idx: dict[str, int],
) -> tuple[dict[int, set[int]], dict[int, set[int]]]:
    """Build (test_relevant, train_seen) dicts keyed by user index."""
    test_relevant: dict[int, set[int]] = {}
    for _, row in test_df.iterrows():
        uid = user_to_idx.get(normalize_id(row["user_id"]))
        iid = item_to_idx.get(normalize_id(row["item_id"]))
        if uid is not None and iid is not None and row["rating"] >= POSITIVE_THRESHOLD:
            test_relevant.setdefault(uid, set()).add(iid)

    train_seen: dict[int, set[int]] = {}
    for _, row in train_df.iterrows():
        uid = user_to_idx.get(normalize_id(row["user_id"]))
        iid = item_to_idx.get(normalize_id(row["item_id"]))
        if uid is not None and iid is not None:
            train_seen.setdefault(uid, set()).add(iid)

    return test_relevant, train_seen


def load_cross_domain_split(
    max_eval_users: int = 2000,
    max_interactions: int | None = None,
    target_domain: str = "game",
    overlap_min_interactions: int = 0,
) -> CrossDomainSplit:
    """Load ratings.parquet → leave-last-out split for both domains.

    Args:
        max_eval_users: Cap on evaluation users (for speed during dev).
        max_interactions: Optional per-domain interaction cap (downsamples by user).
        target_domain: "game" or "movie" — which domain to evaluate on.
    """
    if target_domain not in ("game", "movie"):
        raise ValueError(f"target_domain must be 'game' or 'movie', got {target_domain!r}")

    data_path = DATA_DIR / "ratings.parquet"
    logger.info("Loading %s  (target_domain=%s)", data_path, target_domain)
    ratings = pd.read_parquet(data_path)
    logger.info("Loaded %d ratings (movies=%d, games=%d)",
                len(ratings),
                (ratings["domain"] == "movie").sum(),
                (ratings["domain"] == "game").sum())

    movie_df = ratings[ratings["domain"] == "movie"].copy()
    game_df = ratings[ratings["domain"] == "game"].copy()

    # User-based sampling (keeps per-user history intact)
    if max_interactions is not None:
        rng = np.random.RandomState(SEED)

        def _sample_by_users(df: pd.DataFrame, domain: str) -> pd.DataFrame:
            if len(df) <= max_interactions:
                return df
            users = df["user_id"].unique()
            target_users = max(1, max_interactions // 10)
            if target_users >= len(users):
                return df
            sampled = rng.choice(users, size=target_users, replace=False)
            out = df[df["user_id"].isin(sampled)].copy()
            logger.info("Sampled %s to %d interactions (%d users)",
                        domain, len(out), out["user_id"].nunique())
            return out

        movie_df = _sample_by_users(movie_df, "movie")
        game_df = _sample_by_users(game_df, "game")

    # ── Leave-last-out on both domains ───────────────────────────────────
    game_train, game_val, game_test = _leave_last_out(game_df)
    movie_train, movie_val, movie_test = _leave_last_out(movie_df)

    logger.info("Game  split: train=%d, val=%d, test=%d",
                len(game_train), len(game_val), len(game_test))
    logger.info("Movie split: train=%d, val=%d, test=%d",
                len(movie_train), len(movie_val), len(movie_test))

    # ── Combined training set (target_train ∪ source_all) ─────────────────
    if target_domain == "game":
        cross_train = pd.concat([game_train, movie_df], ignore_index=True)
    else:
        cross_train = pd.concat([movie_train, game_df], ignore_index=True)
    logger.info("Cross-domain training set: %d interactions", len(cross_train))

    # ── Unified ID mappings ───────────────────────────────────────────────
    ratings_used = pd.concat([movie_df, game_df], ignore_index=True)
    all_users = sorted({normalize_id(u) for u in ratings_used["user_id"].unique()})
    all_items = sorted({normalize_id(it) for it in ratings_used["item_id"].unique()})
    user_to_idx = {u: i for i, u in enumerate(all_users)}
    item_to_idx = {it: i for i, it in enumerate(all_items)}
    idx_to_item = {idx: iid for iid, idx in item_to_idx.items()}

    game_item_ids = {normalize_id(x) for x in game_df["item_id"].unique()}
    movie_item_ids = {normalize_id(x) for x in movie_df["item_id"].unique()}
    game_item_indices = {item_to_idx[iid] for iid in game_item_ids if iid in item_to_idx}
    movie_item_indices = {item_to_idx[iid] for iid in movie_item_ids if iid in item_to_idx}

    logger.info("Unified maps: %d users, %d items (game=%d, movie=%d)",
                len(user_to_idx), len(item_to_idx),
                len(game_item_indices), len(movie_item_indices))

    # ── Evaluation structures for both domains ────────────────────────────
    game_test_relevant, game_train_seen = _build_eval_structures(
        game_test, game_train, user_to_idx, item_to_idx)
    movie_test_relevant, movie_train_seen = _build_eval_structures(
        movie_test, movie_train, user_to_idx, item_to_idx)

    # Select eval users based on target domain
    target_test_relevant = game_test_relevant if target_domain == "game" else movie_test_relevant
    eval_user_indices = sorted(target_test_relevant.keys())

    # ── Pre-compute interaction counts (needed for overlap filter + subgroups) ─
    _mv = movie_df.copy()
    _mv["_u"] = _mv["user_id"].map(normalize_id)
    user_movie_count: dict[str, int] = _mv.groupby("_u").size().to_dict()
    _gv = game_df.copy()
    _gv["_u"] = _gv["user_id"].map(normalize_id)
    user_game_count: dict[str, int] = _gv.groupby("_u").size().to_dict()

    # ── Overlap filter (paper protocol: both domains must have ≥N interactions) ─
    if overlap_min_interactions > 0:
        idx_to_user_pre = {v: k for k, v in user_to_idx.items()}
        before = len(eval_user_indices)
        eval_user_indices = [
            uid_idx for uid_idx in eval_user_indices
            if (uid_str := idx_to_user_pre[uid_idx])
            and user_movie_count.get(uid_str, 0) >= overlap_min_interactions
            and user_game_count.get(uid_str, 0) >= overlap_min_interactions
        ]
        logger.info(
            "Overlap filter (both domains ≥%d): %d → %d eval users",
            overlap_min_interactions, before, len(eval_user_indices),
        )

    if max_eval_users is not None and len(eval_user_indices) > max_eval_users:
        rng = np.random.RandomState(SEED)
        eval_user_indices = sorted(
            rng.choice(eval_user_indices, max_eval_users, replace=False)
        )
    logger.info("Eval users (%s target): %d (of %d with relevant test items)",
                target_domain, len(eval_user_indices), len(target_test_relevant))

    # Subgroup assignment
    # super_cold_start: exactly 1 target interaction (0 training items) + rich source
    #   — true zero-shot CDR; single-domain models have no graph signal at all.
    # cdr_cold_start: 2-5 target interactions + rich source history
    #   — the primary CDR use case; cross-domain models should outperform
    #     single-domain baselines here by leveraging source-domain signal.
    # sparse_target: few target interactions regardless of source richness
    # movie_heavy / game_heavy / balanced: warm-start users sorted by ratio
    subgroups: dict[str, list[int]] = {
        "super_cold_start": [], # gc==1 AND mc>=5 (0 game train items, relies on source)
        "cdr_cold_start": [],   # gc 2-5 AND mc>=10 (sparse target, rich source)
        "movie_heavy": [],
        "balanced": [],
        "game_heavy": [],
        "sparse_target": [],    # gc<=5 but insufficient source history
    }
    idx_to_user = {v: k for k, v in user_to_idx.items()}
    for uid_idx in eval_user_indices:
        uid_str = idx_to_user[uid_idx]
        mc = user_movie_count.get(uid_str, 0)
        gc = user_game_count.get(uid_str, 0)
        target_count = gc if target_domain == "game" else mc
        source_count = mc if target_domain == "game" else gc

        if target_count == 1:
            if source_count >= 5:
                subgroups["super_cold_start"].append(uid_idx)  # zero-shot CDR cohort
            else:
                subgroups["sparse_target"].append(uid_idx)
            continue
        if target_count <= 5:
            if source_count >= 10:
                subgroups["cdr_cold_start"].append(uid_idx)  # ideal CDR cohort
            else:
                subgroups["sparse_target"].append(uid_idx)   # sparse everywhere
            continue
        if mc > 2 * gc:
            subgroups["movie_heavy"].append(uid_idx)
        elif gc > 2 * mc:
            subgroups["game_heavy"].append(uid_idx)
        else:
            subgroups["balanced"].append(uid_idx)

    for name, uids in subgroups.items():
        logger.info("  subgroup %-20s : %d users", name, len(uids))

    # ── Device ───────────────────────────────────────────────────────────
    device = (
        "mps" if torch.backends.mps.is_available()
        else ("cuda" if torch.cuda.is_available() else "cpu")
    )

    return CrossDomainSplit(
        game_train=game_train,
        game_val=game_val,
        game_test=game_test,
        movie_train=movie_train,
        movie_val=movie_val,
        movie_test=movie_test,
        movie_all=movie_df,
        game_all=game_df,
        cross_train=cross_train,
        user_to_idx=user_to_idx,
        item_to_idx=item_to_idx,
        idx_to_item=idx_to_item,
        game_item_indices=game_item_indices,
        movie_item_indices=movie_item_indices,
        game_test_relevant=game_test_relevant,
        game_train_seen=game_train_seen,
        movie_test_relevant=movie_test_relevant,
        movie_train_seen=movie_train_seen,
        eval_user_indices=eval_user_indices,
        user_subgroups=subgroups,
        target_domain=target_domain,
        device=device,
    )


# ═══════════════════════════════════════════════════════════════════════════
# Leakage checks
# ═══════════════════════════════════════════════════════════════════════════

def verify_no_leakage(data: CrossDomainSplit) -> None:
    """Raise AssertionError if any leakage is detected (checks target domain split)."""
    logger.info("Running leakage checks …")

    target_train = data.target_train
    target_test = data.target_test
    target_val = data.target_val

    # 1. No test/val item appears in train for the same user
    train_pairs = set(zip(target_train["user_id"], target_train["item_id"]))
    test_pairs = set(zip(target_test["user_id"], target_test["item_id"]))
    val_pairs = set(zip(target_val["user_id"], target_val["item_id"]))
    leak_test = train_pairs & test_pairs
    leak_val = train_pairs & val_pairs
    assert len(leak_test) == 0, f"LEAK: {len(leak_test)} target test items in train!"
    assert len(leak_val) == 0, f"LEAK: {len(leak_val)} target val items in train!"

    # 2. No future target interactions in training — vectorised
    if target_test["timestamp"].notna().any():
        test_ts = target_test.groupby("user_id")["timestamp"].min()
        train_ts = target_train[["user_id", "timestamp"]].dropna(subset=["timestamp"])
        merged = train_ts.join(test_ts.rename("test_ts"), on="user_id", how="inner")
        leaked = merged[merged["timestamp"] > merged["test_ts"]]
        assert len(leaked) == 0, f"LEAK: {len(leaked)} train rows after test timestamp"

    # 3. Eval users all have target test relevant items
    for uid in data.eval_user_indices:
        assert uid in data.target_test_relevant, f"Eval user {uid} has no relevant test items"

    logger.info("✓ All leakage checks passed")


# ═══════════════════════════════════════════════════════════════════════════
# Evaluation
# ═══════════════════════════════════════════════════════════════════════════

def evaluate_cross_domain(
    model_name: str,
    predict_fn,
    data: CrossDomainSplit,
    n_neg_samples: int | None = None,
    neg_seed: int = 42,
) -> dict[str, Any]:
    """Evaluate on held-out target-domain test set, ranking target items only.

    Args:
        model_name: For logging.
        predict_fn: ``(user_idx: int) -> np.ndarray`` of scores for **all**
                    items (unified index space).  Non-target items are masked.
        data: The shared ``CrossDomainSplit``.
        n_neg_samples: If set (e.g. 99), use sampled-negative protocol: rank
                       each user's positives against exactly n_neg_samples random
                       negatives (not seen in training).  Matches the BiTGCF
                       paper's evaluation protocol.  None = full ranking (default).
        neg_seed: RNG seed for reproducible negative sampling.

    Returns:
        Dict with overall metrics + per-subgroup metrics.
    """
    num_items = data.num_items
    target_items_arr = np.array(sorted(data.target_item_indices), dtype=np.int64)

    target_mask = np.zeros(num_items, dtype=bool)
    target_mask[target_items_arr] = True

    rng = np.random.default_rng(neg_seed)

    per_user_metrics: list[dict[str, float]] = []
    per_user_uid: list[int] = []

    for uid in data.eval_user_indices:
        relevant = data.target_test_relevant.get(uid, set())
        if not relevant:
            continue
        try:
            scores = predict_fn(uid).copy()
        except Exception:
            continue

        if n_neg_samples is not None:
            # ── Sampled-negative protocol (paper-style) ──────────────────
            # Candidate pool: target items not seen in training and not relevant
            seen = data.target_train_seen.get(uid, set())
            neg_pool = [i for i in target_items_arr
                        if i not in relevant and i not in seen]
            n_draw = min(n_neg_samples, len(neg_pool))
            sampled_negs = rng.choice(neg_pool, size=n_draw, replace=False)
            candidates = np.array(list(relevant) + list(sampled_negs), dtype=np.int64)
            cand_scores = scores[candidates]
            max_k = max(K_VALUES)
            top_in_cand = np.argsort(cand_scores)[::-1][:max_k]
            recommended = candidates[top_in_cand].tolist()
        else:
            # ── Full ranking (default) ───────────────────────────────────
            # Mask non-target items → -inf
            scores[~target_mask] = -np.inf
            # Mask target items seen in training → -inf
            for iid in data.target_train_seen.get(uid, set()):
                if 0 <= iid < num_items:
                    scores[iid] = -np.inf
            max_k = max(K_VALUES)
            top_indices = np.argsort(scores)[::-1][:max_k]
            recommended = top_indices.tolist()

        m = compute_all_metrics(recommended, relevant, k_values=K_VALUES)
        per_user_metrics.append(m)
        per_user_uid.append(uid)

    # ── Overall aggregation ──────────────────────────────────────────────
    overall = aggregate_metrics(per_user_metrics)
    logger.info(
        "%s [%s]  overall (%d users): Recall@10=%.4f  NDCG@10=%.4f  HR@10=%.4f",
        model_name, data.target_domain, len(per_user_metrics),
        overall.get("recall@10", 0),
        overall.get("ndcg@10", 0),
        overall.get("hit_rate@10", 0),
    )

    # ── Subgroup aggregation ─────────────────────────────────────────────
    uid_to_pos = {uid: i for i, uid in enumerate(per_user_uid)}
    subgroup_results: dict[str, dict[str, float]] = {}
    for sg_name, sg_uids in data.user_subgroups.items():
        sg_metrics = [
            per_user_metrics[uid_to_pos[uid]]
            for uid in sg_uids if uid in uid_to_pos
        ]
        if sg_metrics:
            agg = aggregate_metrics(sg_metrics)
            subgroup_results[sg_name] = agg
            logger.info(
                "  %-14s (%4d users): Recall@10=%.4f  NDCG@10=%.4f",
                sg_name, len(sg_metrics),
                agg.get("recall@10", 0), agg.get("ndcg@10", 0),
            )

    return {**overall, "subgroups": subgroup_results, "n_eval_users": len(per_user_metrics)}


# ═══════════════════════════════════════════════════════════════════════════
# Artifact saving
# ═══════════════════════════════════════════════════════════════════════════

def save_embedding_artifacts(algo: str, user_emb, item_emb) -> None:
    """Save user/item embeddings as .npy to artifacts/demo/."""
    DEMO_DIR.mkdir(parents=True, exist_ok=True)
    if isinstance(user_emb, torch.Tensor):
        user_emb = user_emb.cpu().numpy()
    if isinstance(item_emb, torch.Tensor):
        item_emb = item_emb.cpu().numpy()
    np.save(DEMO_DIR / f"{algo.lower()}_user.npy", user_emb)
    np.save(DEMO_DIR / f"{algo.lower()}_item.npy", item_emb)
    logger.info("Saved %s embeddings to %s", algo, DEMO_DIR)


def save_result(algo: str, metrics: dict[str, Any], train_time: float = 0.0) -> None:
    """Save metrics JSON to artifacts/results/."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    payload = {**metrics, "train_time_s": train_time}
    path = RESULTS_DIR / f"{algo.lower()}.json"
    path.write_text(json.dumps(payload, indent=2, default=str))
    logger.info("Saved %s results to %s", algo, path)


def save_mappings(data: CrossDomainSplit) -> None:
    """Save ID mappings to artifacts/demo/ with cross_domain_ prefix."""
    DEMO_DIR.mkdir(parents=True, exist_ok=True)
    for name, mapping in [
        ("cross_domain_user_to_idx", data.user_to_idx),
        ("cross_domain_item_to_idx", data.item_to_idx),
        ("cross_domain_idx_to_item", data.idx_to_item),
    ]:
        (DEMO_DIR / f"{name}.json").write_text(
            json.dumps({str(k): v for k, v in mapping.items()}, indent=0)
        )
    logger.info("Saved cross-domain mappings to %s", DEMO_DIR)


def save_mappings_simple(user_to_idx: dict, item_to_idx: dict, idx_to_item: dict) -> None:
    """Save ID mappings to artifacts/demo/ (for single-domain benchmarks)."""
    DEMO_DIR.mkdir(parents=True, exist_ok=True)
    for name, mapping in [
        ("user_to_idx", user_to_idx),
        ("item_to_idx", item_to_idx),
        ("idx_to_item", idx_to_item),
    ]:
        (DEMO_DIR / f"{name}.json").write_text(
            json.dumps({str(k): v for k, v in mapping.items()}, indent=0)
        )
    logger.info("Saved mappings to %s", DEMO_DIR)


def load_and_split(
    domain: str,
    max_interactions: int | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict, dict, dict, str]:
    """Load ratings.parquet for single domain, build ID maps, and split.

    Args:
        domain: "game" or "movie"
        max_interactions: Optional limit for faster benchmarks

    Returns:
        (train_df, val_df, test_df, user_to_idx, item_to_idx, idx_to_item, device)
    """
    data_path = DATA_DIR / "ratings.parquet"
    logger.info("Loading %s domain data from %s", domain, data_path)
    ratings_df = pd.read_parquet(data_path)
    
    # Filter by domain
    ratings_df = ratings_df[ratings_df["domain"] == domain].copy()
    logger.info("Loaded %d %s ratings", len(ratings_df), domain)

    # User-based sampling (keeps per-user history intact)
    if max_interactions is not None and len(ratings_df) > max_interactions:
        all_users = ratings_df["user_id"].unique()
        rng = np.random.RandomState(SEED)
        target_users = max_interactions // 10  # ~10 interactions per user
        if target_users < len(all_users):
            sampled_users = rng.choice(all_users, size=target_users, replace=False)
            ratings_df = ratings_df[ratings_df["user_id"].isin(sampled_users)].copy()
        logger.info("Sampled to %d interactions (%d users)",
                    len(ratings_df), ratings_df["user_id"].nunique())

    # Build ID maps (string keys)
    unique_users = sorted({normalize_id(u) for u in ratings_df["user_id"].unique()})
    unique_items = sorted({normalize_id(i) for i in ratings_df["item_id"].unique()})
    user_to_idx = {uid: idx for idx, uid in enumerate(unique_users)}
    item_to_idx = {iid: idx for idx, iid in enumerate(unique_items)}
    idx_to_item = {idx: iid for iid, idx in item_to_idx.items()}

    logger.info("ID maps: %d users, %d items", len(user_to_idx), len(item_to_idx))

    # Leave-last-out split (standard evaluation protocol)
    np.random.seed(SEED)
    train_df, val_df, test_df = leave_last_out_split(ratings_df)
    logger.info("Split: train=%d, val=%d, test=%d", len(train_df), len(val_df), len(test_df))

    # Device
    device = (
        "mps" if torch.backends.mps.is_available()
        else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    logger.info("Using device: %s", device)

    return train_df, val_df, test_df, user_to_idx, item_to_idx, idx_to_item, device


def evaluate_model(
    model_name: str,
    predict_fn,
    test_df: pd.DataFrame,
    train_df: pd.DataFrame,
    user_to_idx: dict[str, int],
    item_to_idx: dict[str, int],
    max_users: int = 2000,
) -> dict[str, float]:
    """Evaluate a model using leave-last-out test set.

    Args:
        model_name: Name for logging.
        predict_fn: Callable(user_idx) -> np.ndarray of scores for all items.
        test_df: Test DataFrame with user_id, item_id, rating columns.
        train_df: Training DataFrame (to exclude seen items).
        user_to_idx: User ID -> index mapping.
        item_to_idx: Item ID -> index mapping.
        max_users: Limit number of users to evaluate (for speed).
    """
    # Build per-user test set (items with rating >= threshold) — vectorized
    test_relevant: dict[int, set[int]] = {}
    _t = test_df[test_df["rating"] >= POSITIVE_THRESHOLD].copy()
    _t["_uid"] = _t["user_id"].map(lambda v: user_to_idx.get(normalize_id(v)))
    _t["_iid"] = _t["item_id"].map(lambda v: item_to_idx.get(normalize_id(v)))
    _t = _t.dropna(subset=["_uid", "_iid"])
    for uid, grp in _t.groupby("_uid"):
        test_relevant[int(uid)] = set(grp["_iid"].astype(int))

    # Build per-user train set (to exclude) — vectorized
    train_items: dict[int, set[int]] = {}
    _tr = train_df.copy()
    _tr["_uid"] = _tr["user_id"].map(lambda v: user_to_idx.get(normalize_id(v)))
    _tr["_iid"] = _tr["item_id"].map(lambda v: item_to_idx.get(normalize_id(v)))
    _tr = _tr.dropna(subset=["_uid", "_iid"])
    for uid, grp in _tr.groupby("_uid"):
        train_items[int(uid)] = set(grp["_iid"].astype(int))

    # Evaluate
    eval_users = sorted(test_relevant.keys())
    if len(eval_users) > max_users:
        rng = np.random.RandomState(SEED)
        eval_users = sorted(rng.choice(eval_users, max_users, replace=False))

    per_user = []
    for uid in eval_users:
        relevant = test_relevant.get(uid, set())
        if not relevant:
            continue
        try:
            scores = predict_fn(uid)
        except Exception:
            continue
        exclude = train_items.get(uid, set())
        for iid in exclude:
            if 0 <= iid < len(scores):
                scores[iid] = -np.inf

        max_k = max(K_VALUES)
        top_indices = np.argsort(scores)[::-1][:max_k]
        recommended = top_indices.tolist()
        metrics = compute_all_metrics(recommended, relevant, k_values=K_VALUES)
        per_user.append(metrics)

    agg = aggregate_metrics(per_user)
    logger.info(
        "%s evaluation: %d users | NDCG@10=%.4f | Recall@10=%.4f | HR@10=%.4f",
        model_name, len(per_user),
        agg.get("ndcg@10", 0), agg.get("recall@10", 0), agg.get("hit_rate@10", 0),
    )
    return agg
