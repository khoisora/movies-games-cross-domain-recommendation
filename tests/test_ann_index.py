"""Tests for the FAISS ANN index."""

import numpy as np
import pytest

from ml.retrieval.ann_index import FAISSIndex


class TestFAISSIndex:
    def test_build_and_search(self):
        dim = 16
        n_items = 50
        embeddings = np.random.randn(n_items, dim).astype(np.float32)
        # L2 normalize for inner product
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        embeddings = embeddings / norms

        index = FAISSIndex(dimension=dim)
        index.build(embeddings)

        query = embeddings[0]  # Search for the first item itself
        results = index.search(query, top_k=5)

        assert len(results) == 5
        # The first item should be the closest to itself
        assert results[0][0] == 0
        assert results[0][1] > 0.99  # Nearly perfect similarity

    def test_domain_filter(self):
        dim = 8
        embeddings = np.random.randn(10, dim).astype(np.float32)
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        embeddings = embeddings / norms

        domains = ["movie"] * 5 + ["game"] * 5
        index = FAISSIndex(dimension=dim)
        index.build(embeddings, item_domains=domains)

        query = embeddings[0]
        results = index.search(query, top_k=10, domain="movie")

        for item_id, _ in results:
            assert domains[item_id] == "movie"

    def test_exclude_items(self):
        dim = 8
        embeddings = np.random.randn(10, dim).astype(np.float32)
        index = FAISSIndex(dimension=dim)
        index.build(embeddings)

        exclude = {0, 1, 2}
        results = index.search(embeddings[0], top_k=5, exclude_ids=exclude)
        result_ids = {r[0] for r in results}
        assert len(result_ids & exclude) == 0

    def test_batch_search(self):
        dim = 8
        embeddings = np.random.randn(20, dim).astype(np.float32)
        index = FAISSIndex(dimension=dim)
        index.build(embeddings)

        queries = embeddings[:3]
        results = index.search_batch(queries, top_k=5)
        assert len(results) == 3
        for batch_res in results:
            assert len(batch_res) <= 5

    def test_save_and_load(self, tmp_path):
        dim = 8
        embeddings = np.random.randn(10, dim).astype(np.float32)
        domains = ["movie"] * 5 + ["game"] * 5

        idx = FAISSIndex(dimension=dim)
        idx.build(embeddings, item_domains=domains, version="v1")
        idx.save(tmp_path / "test_index")

        loaded = FAISSIndex(dimension=0)
        loaded.load(tmp_path / "test_index")

        assert loaded.dimension == dim
        assert loaded.num_items == 10
        assert loaded.version == "v1"

        # Search should still work
        results = loaded.search(embeddings[0], top_k=3)
        assert len(results) == 3
