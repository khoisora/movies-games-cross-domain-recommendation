"""Approximate Nearest Neighbor index using FAISS.

Precomputes and indexes item embeddings for fast retrieval.
Supports domain-filtered retrieval and versioned index management.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Optional

import faiss
import numpy as np

logger = logging.getLogger(__name__)


class FAISSIndex:
    """FAISS-based ANN index for item retrieval.

    Supports:
    - Full index over all items
    - Domain-filtered retrieval (movie-only, game-only)
    - Versioned save/load
    """

    def __init__(
        self,
        dimension: int,
        nlist: int = 100,
        nprobe: int = 10,
        use_gpu: bool = False,
    ) -> None:
        """
        Args:
            dimension: Embedding vector dimension.
            nlist: Number of Voronoi cells for IVF index.
            nprobe: Number of cells to probe during search.
            use_gpu: Whether to use GPU for FAISS.
        """
        self.dimension = dimension
        self.nlist = nlist
        self.nprobe = nprobe
        self.use_gpu = use_gpu
        self.index: Optional[faiss.Index] = None
        self.item_ids: Optional[np.ndarray] = None
        self.item_domains: Optional[np.ndarray] = None
        self.num_items: int = 0
        self.version: Optional[str] = None

    def build(
        self,
        embeddings: np.ndarray,
        item_ids: Optional[np.ndarray] = None,
        item_domains: Optional[list[str]] = None,
        version: Optional[str] = None,
    ) -> None:
        """Build the FAISS index from item embeddings.

        Args:
            embeddings: Item embeddings of shape (num_items, dimension).
            item_ids: Optional array of item IDs (default: 0..N-1).
            item_domains: Optional list of domain strings per item.
            version: Version string for this index.
        """
        self.num_items = embeddings.shape[0]
        self.version = version

        # Ensure contiguous float32
        embeddings = np.ascontiguousarray(embeddings, dtype=np.float32)

        if item_ids is not None:
            self.item_ids = np.array(item_ids, dtype=np.int64)
        else:
            self.item_ids = np.arange(self.num_items, dtype=np.int64)

        if item_domains is not None:
            self.item_domains = np.array(item_domains)

        # Choose index type based on dataset size
        if self.num_items < 1000:
            # For small datasets, use flat (exact) index
            self.index = faiss.IndexFlatIP(self.dimension)
            logger.info("Using Flat index (exact search) for %d items", self.num_items)
        else:
            # IVF index for larger datasets
            nlist = min(self.nlist, self.num_items // 4)
            quantizer = faiss.IndexFlatIP(self.dimension)
            self.index = faiss.IndexIVFFlat(
                quantizer, self.dimension, nlist, faiss.METRIC_INNER_PRODUCT
            )
            self.index.train(embeddings)
            self.index.nprobe = self.nprobe
            logger.info(
                "Using IVF index: nlist=%d, nprobe=%d for %d items",
                nlist, self.nprobe, self.num_items,
            )

        self.index.add(embeddings)
        logger.info("FAISS index built with %d vectors", self.index.ntotal)

    def search(
        self,
        query: np.ndarray,
        top_k: int = 50,
        domain: Optional[str] = None,
        exclude_ids: Optional[set[int]] = None,
    ) -> list[tuple[int, float]]:
        """Search for nearest neighbors to a query vector.

        Args:
            query: Query embedding of shape (dimension,) or (1, dimension).
            top_k: Number of results to return.
            domain: Optional domain filter ('movie' or 'game').
            exclude_ids: Item IDs to exclude from results.

        Returns:
            List of (item_id, score) tuples sorted by score descending.
        """
        if self.index is None:
            raise RuntimeError("Index not built")

        if query.ndim == 1:
            query = query.reshape(1, -1)
        query = np.ascontiguousarray(query, dtype=np.float32)

        # Fetch more results to account for filtering
        fetch_k = top_k * 3 if (domain or exclude_ids) else top_k
        fetch_k = min(fetch_k, self.num_items)

        scores, indices = self.index.search(query, fetch_k)
        scores = scores[0]
        indices = indices[0]

        results = []
        for score, idx in zip(scores, indices):
            if idx < 0:
                continue
            item_id = int(self.item_ids[idx])

            # Apply filters
            if exclude_ids and item_id in exclude_ids:
                continue
            if domain and self.item_domains is not None:
                if self.item_domains[idx] != domain:
                    continue

            results.append((item_id, float(score)))
            if len(results) >= top_k:
                break

        return results

    def search_batch(
        self,
        queries: np.ndarray,
        top_k: int = 50,
    ) -> list[list[tuple[int, float]]]:
        """Batch search for multiple query vectors.

        Args:
            queries: Query embeddings of shape (batch_size, dimension).
            top_k: Number of results per query.

        Returns:
            List of result lists, each containing (item_id, score) tuples.
        """
        if self.index is None:
            raise RuntimeError("Index not built")

        queries = np.ascontiguousarray(queries, dtype=np.float32)
        scores, indices = self.index.search(queries, top_k)

        results = []
        for batch_scores, batch_indices in zip(scores, indices):
            batch_results = []
            for score, idx in zip(batch_scores, batch_indices):
                if idx >= 0:
                    batch_results.append((int(self.item_ids[idx]), float(score)))
            results.append(batch_results)
        return results

    def save(self, path: Path) -> None:
        """Save the FAISS index and metadata to disk."""
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)

        faiss.write_index(self.index, str(path / "faiss.index"))
        np.save(path / "item_ids.npy", self.item_ids)
        if self.item_domains is not None:
            np.save(path / "item_domains.npy", self.item_domains)

        meta = {
            "dimension": self.dimension,
            "num_items": self.num_items,
            "nlist": self.nlist,
            "nprobe": self.nprobe,
            "version": self.version,
        }
        with open(path / "index_meta.json", "w") as f:
            json.dump(meta, f, indent=2)

        logger.info("Saved FAISS index (v=%s) to %s", self.version, path)

    def load(self, path: Path) -> None:
        """Load a FAISS index and metadata from disk."""
        path = Path(path)

        self.index = faiss.read_index(str(path / "faiss.index"))
        self.item_ids = np.load(path / "item_ids.npy")

        domains_path = path / "item_domains.npy"
        if domains_path.exists():
            self.item_domains = np.load(domains_path, allow_pickle=True)

        with open(path / "index_meta.json") as f:
            meta = json.load(f)

        self.dimension = meta["dimension"]
        self.num_items = meta["num_items"]
        self.nlist = meta["nlist"]
        self.nprobe = meta["nprobe"]
        self.version = meta.get("version")

        if hasattr(self.index, "nprobe"):
            self.index.nprobe = self.nprobe

        logger.info(
            "Loaded FAISS index (v=%s): %d items, dim=%d",
            self.version, self.num_items, self.dimension,
        )
