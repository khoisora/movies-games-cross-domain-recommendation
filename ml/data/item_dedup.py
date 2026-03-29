"""Item deduplication for cross-format / cross-platform variants.

Movies: DVD vs Blu-ray vs Digital vs 4K UHD → single canonical item.
Games: PS3/PS4/PS5/Xbox/Switch/PC variants → single canonical item.

The module normalises titles, groups duplicates, picks a canonical
representative (most ratings + best metadata), and remaps all
interactions to the canonical item.
"""

from __future__ import annotations

import logging
import re
from typing import Optional

import pandas as pd

logger = logging.getLogger(__name__)

# ── Universal patterns to strip ───────────────────────────────────────────────

_BRACKET_CONTENT = re.compile(r"\s*\[[^\]]*\]", re.IGNORECASE)
_PAREN_CONTENT = re.compile(r"\s*\([^)]*\)", re.IGNORECASE)

# ── Year patterns (keep for explicit year removal) ───────────────────────────────

_YEAR_BRACKET = re.compile(r"\s*\[\d{4}\]")
_YEAR_PAREN = re.compile(r"\s*\(\d{4}\)")


def normalise_title(title: str, domain: str) -> str:
    """Strip format / platform suffixes to get the canonical title."""
    t = title.strip()

    # Apply universal patterns to both domains
    t = _BRACKET_CONTENT.sub("", t)
    t = _PAREN_CONTENT.sub("", t)
    
    # Apply year patterns (redundant but explicit)
    t = _YEAR_BRACKET.sub("", t)
    t = _YEAR_PAREN.sub("", t)

    # General cleanup
    t = re.sub(r"\s+", " ", t).strip()
    t = t.rstrip(" -–:")

    # Normalise punctuation for fuzzy matching:
    # "Part 2" vs ", Part 2" vs " - Part 2"
    t = re.sub(r"\s*[,;]\s*", " ", t)
    t = re.sub(r"\s+", " ", t).strip()

    # if title != t:
        # log the normalization change
        # print(f"'{title}' → '{t}'")
    
    return t


def _pick_canonical(group: list[dict]) -> dict:
    """Pick the best representative from a group of duplicate items.

    Prefers: most ratings → longest description → first alphabetically.
    """
    return max(
        group,
        key=lambda x: (
            x.get("rating_count", 0),
            len(str(x.get("description", ""))),
            len(str(x.get("categories", ""))),
        ),
    )


def build_dedup_mapping(
    items_df: pd.DataFrame,
) -> tuple[dict[str, str], pd.DataFrame]:
    """Build a mapping from duplicate external_ids to canonical external_ids.

    Args:
        items_df: DataFrame with columns [external_id, domain, title, ...].

    Returns:
        (ext_id_remap, deduped_items_df)
        - ext_id_remap: {old_ext_id: canonical_ext_id} for ALL items
          (identity for non-duplicates).
        - deduped_items_df: items_df with duplicates removed, keeping only
          the canonical representative per group.
    """
    # Normalise titles
    items_df = items_df.copy()
    items_df["_norm_title"] = items_df.apply(
        lambda r: normalise_title(str(r.get("title", "")), str(r.get("domain", ""))),
        axis=1,
    )

    # Group by (normalised title, domain) and pick canonical representatives
    ext_id_remap: dict[str, str] = {}
    canonical_ids: set[str] = set()
    merge_count = 0

    grouped = items_df.groupby(["_norm_title", "domain"])
    for (norm_title, domain), group_df in grouped:
        group = group_df.to_dict("records")
        canonical = _pick_canonical(group)
        canon_id = canonical["external_id"]
        canonical_ids.add(canon_id)

        for item in group:
            ext_id_remap[item["external_id"]] = canon_id

        if len(group) > 1:
            merge_count += 1
            variants = [g["title"][:60] for g in group if g["external_id"] != canon_id]
            logger.debug(
                "Merged %d variants of '%s' → %s: %s",
                len(group) - 1, norm_title, canon_id, variants,
            )

    # Build deduped items df — keep only canonical rows, use normalised title
    deduped_df = items_df[items_df["external_id"].isin(canonical_ids)].copy()
    deduped_df["title"] = deduped_df["_norm_title"]
    deduped_df.drop(columns=["_norm_title"], inplace=True)

    logger.info(
        "Item dedup: %d items → %d unique (%d merge groups, %d items merged away)",
        len(items_df), len(deduped_df), merge_count,
        len(items_df) - len(deduped_df),
    )
    return ext_id_remap, deduped_df


def remap_interactions(
    interactions: pd.DataFrame,
    ext_id_remap: dict[str, str],
) -> pd.DataFrame:
    """Remap item external IDs in interactions to canonical IDs.

    When a user has ratings for multiple variants of the same item,
    keep the highest rating (user's best experience with that content).
    """
    df = interactions.copy()
    before = len(df)

    # Remap item IDs
    df["item_external_id"] = df["item_external_id"].map(ext_id_remap).fillna(df["item_external_id"])

    # Deduplicate: same user + same canonical item → keep highest rating
    df = df.sort_values("rating", ascending=False)
    df = df.drop_duplicates(subset=["user_external_id", "item_external_id"], keep="first")
    df = df.reset_index(drop=True)

    logger.info(
        "Interaction remap: %d → %d (removed %d duplicate user-item pairs)",
        before, len(df), before - len(df),
    )
    return df


def deduplicate_dataset(
    interactions: pd.DataFrame,
    items_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Full deduplication pipeline: normalise, group, merge, remap.

    Args:
        interactions: raw interactions DataFrame.
        items_df: item metadata DataFrame.

    Returns:
        (deduped_interactions, deduped_items_df)
    """
    ext_id_remap, deduped_items = build_dedup_mapping(items_df)
    deduped_interactions = remap_interactions(interactions, ext_id_remap)

    # Only keep interactions for items that survived dedup
    valid_items = set(deduped_items["external_id"])
    before = len(deduped_interactions)
    deduped_interactions = deduped_interactions[
        deduped_interactions["item_external_id"].isin(valid_items)
    ].copy()

    if len(deduped_interactions) < before:
        logger.info(
            "Filtered %d interactions for items without metadata",
            before - len(deduped_interactions),
        )

    return deduped_interactions, deduped_items
