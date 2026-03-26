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
from collections import defaultdict
from typing import Optional

import pandas as pd

logger = logging.getLogger(__name__)

# ── Movie format patterns to strip ──────────────────────────────────────────

_MOVIE_BRACKET_FORMATS = re.compile(
    r"\s*\[(?:"
    r"DVD|Blu-?[Rr]ay|VHS|4K[^\]]*|UHD[^\]]*|3D[^\]]*"
    r")(?:\s*[+&]\s*(?:DVD|Blu-?[Rr]ay|Digital[^\]]*|HD[^\]]*|Copy[^\]]*))*\]",
    re.IGNORECASE,
)

_MOVIE_PAREN_FORMATS = re.compile(
    r"\s*\((?:"
    r"Blu-?[Rr]ay|BD|DVD|Digital|Feature|Platinum|Special|Collector|"
    r"Ultimate|Anniversary|Widescreen|Full\s*Screen|Mastered|Remastered"
    r")[^)]*\)",
    re.IGNORECASE,
)

_MOVIE_TRAILING_FORMATS = re.compile(
    r"\s*[-–]\s*\(?\s*(?:Blu-?ray|DVD|Digital|4K|BD\+|UHD).*$",
    re.IGNORECASE,
)

# ── Game platform patterns to strip ─────────────────────────────────────────

_GAME_PLATFORM_DASH = re.compile(
    r"\s*[-–]\s*(?:"
    r"PlayStation\s*\d*(?:\s*Pro)?|Playstation\s*\d*|PS[2345V]?(?:\s*Pro)?|"
    r"Xbox\s*(?:One|360|Series\s*[SX]?)?|"
    r"Nintendo\s*(?:Switch|3DS|Wii\s*U?|DS|64)?|"
    r"PC|Switch|Wii\s*U?|GameCube|Game\s*Boy"
    r")\s*"
    r"(?:Standard|Deluxe|Gold|Ultimate|Limited|Digital|Edition|"
    r"Vol\.?\s*\d+|Code|[^\-]*)?$",
    re.IGNORECASE,
)

_GAME_PLATFORM_PAREN = re.compile(
    r"\s*\((?:"
    r"PS[2345V]?|XB[1X]?|PlayStation|Xbox|Nintendo|PC|Switch|Physical"
    r")[^)]*\)",
    re.IGNORECASE,
)

_DIGITAL_CODE_TAG = re.compile(r"\s*\[Digital Code\]", re.IGNORECASE)

_EDITION_SUFFIX = re.compile(
    r"\s*[-–]?\s*(?:Standard|Deluxe|Gold|Ultimate|Limited|Legendary|Game of the Year|GOTY|Launch|Day One|Complete|Premium)\s*Edition",
    re.IGNORECASE,
)

_YEAR_BRACKET = re.compile(r"\s*\[\d{4}\]")


def normalise_title(title: str, domain: str) -> str:
    """Strip format / platform suffixes to get the canonical title."""
    t = title.strip()

    if domain == "movie":
        t = _MOVIE_BRACKET_FORMATS.sub("", t)
        t = _MOVIE_PAREN_FORMATS.sub("", t)
        t = _MOVIE_TRAILING_FORMATS.sub("", t)
        t = _YEAR_BRACKET.sub("", t)
    elif domain == "game":
        t = _DIGITAL_CODE_TAG.sub("", t)
        t = _EDITION_SUFFIX.sub("", t)
        t = _GAME_PLATFORM_DASH.sub("", t)
        t = _GAME_PLATFORM_PAREN.sub("", t)

    # General cleanup
    t = re.sub(r"\s+", " ", t).strip()
    t = t.rstrip(" -–:")

    # Normalise punctuation for fuzzy matching:
    # "Part 2" vs ", Part 2" vs " - Part 2"
    t = re.sub(r"\s*[,;]\s*", " ", t)
    t = re.sub(r"\s+", " ", t).strip()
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

    # Group by (normalised title, domain)
    groups: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for _, row in items_df.iterrows():
        key = (row["_norm_title"], row["domain"])
        groups[key].append(row.to_dict())

    ext_id_remap: dict[str, str] = {}
    canonical_ids: set[str] = set()
    merge_count = 0

    for (norm_title, domain), group in groups.items():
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

    # Build deduped items df
    deduped_df = items_df[items_df["external_id"].isin(canonical_ids)].copy()
    deduped_df.drop(columns=["_norm_title"], inplace=True)

    # Update canonical titles to the clean normalised version
    norm_lookup = {}
    for (norm_title, domain), group in groups.items():
        canon = _pick_canonical(group)
        norm_lookup[canon["external_id"]] = norm_title
    deduped_df["title"] = deduped_df["external_id"].map(norm_lookup).fillna(deduped_df["title"])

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
