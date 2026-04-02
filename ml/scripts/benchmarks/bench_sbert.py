"""SBERT content-based similarity — cross-domain benchmark.

Uses a pre-trained Sentence-BERT model (all-MiniLM-L6-v2) to encode item
metadata (title, domain, categories, description) into dense L2-normalised
embeddings.

At inference time only the item embeddings are used — the "user embedding"
for a request is computed on-the-fly as the normalised mean of seed items.
For benchmark evaluation we build per-user mean embeddings from their
training interactions (in-memory only, not persisted to disk).

Run:
    python ml/scripts/benchmarks/bench_sbert.py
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
for p in (_bench_dir, _root):
    if p not in sys.path:
        sys.path.insert(0, p)

from benchmark_common import (
    load_cross_domain_split,
    verify_no_leakage,
    evaluate_cross_domain,
    save_result,
    save_mappings,
    setup_logging,
    DEMO_DIR,
)
from ml.models.sbert_model import SBERTModel

ALGO = "SBERT"
MODEL_NAME = "all-MiniLM-L6-v2"   # 80 MB download, 384-dim, fast on CPU


def main() -> None:
    parser = argparse.ArgumentParser(description=f"{ALGO} benchmark")
    parser.add_argument("--domain", choices=["game", "movie"], default="game",
                        help="Target domain to benchmark (default: game)")
    args = parser.parse_args()

    setup_logging()
    data = load_cross_domain_split(target_domain=args.domain)
    verify_no_leakage(data)
    save_mappings(data)

    # Load ALL item metadata from SQLite so SBERT can encode every item
    from backend.db.database import db_service
    logger.info("Loading item metadata from SQLite …")
    items = db_service.get_items(limit=100_000)   # covers both domains (~28 k)
    logger.info(
        "Loaded %d items (%d movies, %d games)",
        len(items),
        sum(1 for it in items if it.get("domain") == "movie"),
        sum(1 for it in items if it.get("domain") == "game"),
    )

    t0 = time.time()
    logger.info("Starting %s encoding with model '%s' …", ALGO, MODEL_NAME)

    model = SBERTModel(model_name=MODEL_NAME)

    # Step 1: encode all item metadata → (num_items, 384) L2-normalised matrix
    model.encode_items(items, data.item_to_idx, batch_size=64)

    encode_time = time.time() - t0
    logger.info("Item encoding done in %.1fs", encode_time)

    # Step 2: build user embeddings IN-MEMORY for benchmark evaluation only.
    # These are NOT saved to disk — at inference we compute user vectors
    # on-the-fly from the seed items (last N rated), so no user file is needed.
    logger.info("Building in-memory user embeddings for evaluation …")
    model.compute_user_embeddings(
        data.target_train,
        data.user_to_idx,
        data.item_to_idx,
        positive_threshold=3.5,
    )

    total_time = time.time() - t0
    logger.info("Encoding + user embeddings: %.1fs total", total_time)

    # Step 3: evaluate (predict = cosine sim of user mean-vec vs all item vecs)
    metrics = evaluate_cross_domain(ALGO, lambda uid: model.predict(uid), data)

    # Step 4: persist ONLY item embeddings — that's all the backend needs
    DEMO_DIR.mkdir(parents=True, exist_ok=True)
    item_path = DEMO_DIR / "sbert_item.npy"
    np.save(item_path, model.get_item_embeddings())
    logger.info("Saved sbert_item.npy  shape=%s  → %s", model.get_item_embeddings().shape, item_path)

    save_result(f"{ALGO}_{args.domain}", metrics, total_time)

    print(f"\n=== {ALGO} Results ===")
    print(f"Recall@10   = {metrics.get('recall@10', 0):.4f}")
    print(f"NDCG@10     = {metrics.get('ndcg@10', 0):.4f}")
    print(f"HitRate@10  = {metrics.get('hit_rate@10', 0):.4f}")
    print(f"Item encoding time: {encode_time:.1f}s  |  Total: {total_time:.1f}s")


if __name__ == "__main__":
    main()
